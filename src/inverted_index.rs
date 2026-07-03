use crate::index_traits::{
    ComponentFor, EncoderFor, SeismicBuildDataset, SeismicSearchDataset, ValueFor,
};
pub use crate::posting_list::EeStats;
use crate::posting_list::{PackedPostingBlock, PostingList};
use crate::utils::KHeap;

use toolkit::{BitField, BitFieldGrowable};

use vectorium::IndexSerializer;
use vectorium::dataset::{ConvertFrom, ConvertInto};
use vectorium::vector_encoder::{SparseDataEncoder, SparseVectorEncoder};
use vectorium::{
    Dataset, Distance, DotProduct, QueryEvaluator, ScoredRange, ScoredVectorDotProduct, SpaceUsage,
    SparseData, SparseVectorView, VectorEncoder,
};

use indicatif::ParallelProgressIterator;

use itertools::Itertools;
use num_traits::{AsPrimitive, ToPrimitive};
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::cmp;

use mem_dbg::{MemSize, SizeFlags};
use rustc_hash::FxHashSet;
use std::collections::HashMap;
use std::time::Instant;

use std::io::Result as IoResult;

pub const VOCAB_SIZE: usize = 32768;

/// Dense lookup table for fast query-document dot products.
/// Replaces merge-scan with indexed gather: O(nnz_doc) instead of O(nnz_q + nnz_doc).
pub struct QueryLookup {
    pub(crate) table: Vec<f32>,
}

impl QueryLookup {
    pub fn new() -> Self {
        Self {
            table: vec![0.0f32; VOCAB_SIZE],
        }
    }

    #[inline]
    pub fn build<C: AsPrimitive<usize> + Copy>(&mut self, components: &[C], values: &[f32]) {
        for (&c, &v) in components.iter().zip(values.iter()) {
            self.table[c.as_()] = v;
        }
    }

    #[inline]
    pub fn clear<C: AsPrimitive<usize> + Copy>(&mut self, components: &[C]) {
        for &c in components {
            self.table[c.as_()] = 0.0;
        }
    }
}

pub use crate::configurations::{
    BlockingStrategy, ClusteringAlgorithm, Configuration, KnnConfiguration, PruningStrategy,
    SummarizationStrategy,
};

/// Compressed Document Codes: top-T components per doc for fast pre-filtering.
/// Before reading a doc's full vector from the forward index (expensive on disk),
/// score its CDC code (in RAM) against the query lookup table. If the approximate
/// score is below `cdc_ratio * heap_threshold`, skip the doc entirely.
pub struct CdcCodes {
    components: Vec<u16>,   // n_docs × t, row-major
    values: Vec<f32>,       // n_docs × t, row-major (pre-converted from f16)
    nnz: Vec<u8>,           // actual nnz per doc (may be < t)
    t: usize,
}

impl CdcCodes {
    /// Score a doc's CDC code against a query lookup table. O(t) per doc.
    #[inline]
    pub fn score(&self, doc_id: u32, lookup: &[f32]) -> f32 {
        let base = doc_id as usize * self.t;
        let n = self.nnz[doc_id as usize] as usize;
        let mut s = 0.0f32;
        for i in 0..n {
            let c = unsafe { *self.components.get_unchecked(base + i) } as usize;
            let v = unsafe { *self.values.get_unchecked(base + i) };
            let qv = unsafe { *lookup.get_unchecked(c) };
            s += v * qv;
        }
        s
    }

    pub fn ram_bytes(&self) -> usize {
        self.components.len() * 2 + self.values.len() * 4 + self.nnz.len()
    }
}

/// Trait for resolving a posting entry's `range.start` offset to a `doc_id`.
/// Two implementations:
///   - `FxHashMap<usize, u32>`: O(1) amortized, ~294 MB, cache-unfriendly
///   - `DocIdLookup`: O(1) expected via coarse bucket index, ~104 MB, cache-friendly
pub trait RangeResolver {
    fn resolve(&self, range_start: usize) -> u32;
}

impl RangeResolver for rustc_hash::FxHashMap<usize, u32> {
    #[inline]
    fn resolve(&self, range_start: usize) -> u32 {
        unsafe { *self.get(&range_start).unwrap_unchecked() }
    }
}

/// Coarse-bucket direct lookup: O(1) expected, cache-friendly.
///
/// Stores a copy of the forward index's offset array (sorted by doc_id) plus
/// a coarse bucket index. Lookup: index into bucket → get approximate doc_id →
/// linear scan 1-2 entries in the offsets array.
///
/// RAM: offsets (n_docs × 8 bytes) + buckets (n_buckets × 4 bytes).
/// For 8.8M docs with bucket_shift=7: ~70 MB offsets + ~34 MB buckets ≈ 104 MB.
pub struct DocIdLookup {
    offsets: Vec<usize>,   // offsets[doc_id] = range.start for that doc
    buckets: Vec<u32>,     // buckets[offset >> bucket_shift] = first doc_id at or before that offset
    bucket_shift: u32,
}

impl DocIdLookup {
    /// Build from the forward index's per-doc offsets.
    /// `bucket_shift` controls granularity: bucket_size = 1 << bucket_shift.
    /// Recommended: 7 (128 elements per bucket ≈ 1 doc average).
    pub fn build<S: Dataset>(fi: &S, bucket_shift: u32) -> Self {
        let n_docs = fi.len();
        let mut offsets = Vec::with_capacity(n_docs + 1);
        for i in 0..n_docs {
            offsets.push(fi.range_from_id(i as u64).start);
        }
        // Sentinel: one past the last doc
        let last_end = if n_docs > 0 {
            fi.range_from_id((n_docs - 1) as u64).end
        } else {
            0
        };
        offsets.push(last_end);

        let max_offset = *offsets.last().unwrap();
        let n_buckets = (max_offset >> bucket_shift) + 2;
        let mut buckets = vec![0u32; n_buckets];

        // Fill: for each doc, mark its bucket (last writer wins = lowest doc_id)
        for doc_id in (0..n_docs).rev() {
            let bucket = offsets[doc_id] >> bucket_shift;
            buckets[bucket] = doc_id as u32;
        }
        // Forward-fill: empty buckets inherit from previous non-empty bucket
        let mut last = 0u32;
        for b in buckets.iter_mut() {
            if *b == 0 && last > 0 {
                // Check if bucket 0 is genuinely doc 0 or unfilled
                *b = last;
            }
            last = *b;
        }

        let ram = offsets.len() * 8 + buckets.len() * 4;
        eprintln!(
            "DocIdLookup built: {} docs, {} buckets (shift={}), {:.1} MB",
            n_docs,
            n_buckets,
            bucket_shift,
            ram as f64 / 1e6,
        );

        DocIdLookup {
            offsets,
            buckets,
            bucket_shift,
        }
    }

    /// O(1) expected lookup: coarse bucket → linear scan.
    #[inline]
    pub fn get(&self, range_start: usize) -> u32 {
        let bucket = range_start >> self.bucket_shift;
        let mut doc = unsafe { *self.buckets.get_unchecked(bucket) } as usize;
        // Linear scan — usually 1-2 iterations since bucket_size ≈ avg doc length
        loop {
            let off = unsafe { *self.offsets.get_unchecked(doc) };
            if off == range_start {
                return doc as u32;
            }
            doc += 1;
        }
    }

    pub fn ram_bytes(&self) -> usize {
        self.offsets.len() * std::mem::size_of::<usize>()
            + self.buckets.len() * std::mem::size_of::<u32>()
    }
}

impl RangeResolver for DocIdLookup {
    #[inline]
    fn resolve(&self, range_start: usize) -> u32 {
        self.get(range_start)
    }
}

#[derive(Default, PartialEq, Clone, Serialize, Deserialize)]
pub struct InvertedIndexBase<S>
where
    S: SparseData,
    EncoderFor<S>: SparseDataEncoder,
{
    forward_index: S,
    #[serde(bound(
        serialize = "ComponentFor<S>: Serialize",
        deserialize = "ComponentFor<S>: DeserializeOwned"
    ))]
    posting_lists: Box<[PostingList<ComponentFor<S>>]>,
    config: Configuration,
    knn: Option<Knn>,
}

impl<S> IndexSerializer for InvertedIndexBase<S>
where
    S: SparseData,
    EncoderFor<S>: SparseDataEncoder,
{
}

impl<S> SpaceUsage for InvertedIndexBase<S>
where
    S: SparseData + SpaceUsage,
    EncoderFor<S>: SparseDataEncoder,
    ComponentFor<S>: SpaceUsage,
{
    fn space_usage_bytes(&self) -> usize {
        let forward = SpaceUsage::space_usage_bytes(&self.forward_index);

        let postings: usize = self
            .posting_lists
            .iter()
            .map(|list| list.space_usage_bytes())
            .sum();
        let knn_size = match &self.knn {
            Some(knn) => knn.space_usage_bytes(),
            None => 0,
        };

        forward + postings + knn_size
    }
}

impl<S> InvertedIndexBase<S>
where
    S: SparseData,
    EncoderFor<S>: SparseDataEncoder,
{
    /// Number of posting lists.
    pub fn n_posting_lists(&self) -> usize {
        self.posting_lists.len()
    }

    /// Return cluster (block) sizes for a given posting list.
    /// Each element is the number of documents in that block.
    pub fn cluster_sizes(&self, list_id: usize) -> Vec<usize> {
        let offsets = self.posting_lists[list_id].block_offsets();
        offsets.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Total number of documents in a posting list.
    pub fn posting_list_len(&self, list_id: usize) -> usize {
        self.posting_lists[list_id].packed_postings().len()
    }

    /// Compute summary distances for all blocks in a posting list.
    pub fn posting_list_distances<'q, V: vectorium::ValueType>(
        &self,
        pl_idx: usize,
        query: &SparseVectorView<'q, ComponentFor<S>, V>,
    ) -> Vec<f32> {
        self.posting_lists[pl_idx].summaries().distances(query)
    }

    /// Get forward-index ranges for all docs in a specific block.
    pub fn block_doc_ranges(
        &self,
        pl_idx: usize,
        block_id: usize,
    ) -> Vec<std::ops::Range<usize>> {
        let pl = &self.posting_lists[pl_idx];
        let offsets = pl.block_offsets();
        let packed = &pl.packed_postings()[offsets[block_id]..offsets[block_id + 1]];
        packed.iter().map(|p| p.unpack()).collect()
    }

    /// Map a forward-index range to a doc_id.
    pub fn doc_id_from_range(&self, range: std::ops::Range<usize>) -> u64 {
        self.forward_index.id_from_range(range)
    }

    /// Borrow the forward index dataset.
    pub fn forward_index_ref(&self) -> &S {
        &self.forward_index
    }

    pub fn get_doc_ids_in_postings(&self, list_id: usize) -> Vec<usize> {
        assert!(
            list_id < self.posting_lists.len(),
            "Invalid list_id: {}",
            list_id
        );
        self.posting_lists[list_id]
            .get_all_doc_ranges()
            .into_iter()
            .map(|range| self.forward_index.id_from_range(range) as usize)
            .collect()
    }

    /// Help function to print the space usage of the index.
    pub fn print_space_usage_byte(&self)
    where
        S: SpaceUsage,
        ComponentFor<S>: SpaceUsage,
    {
        println!("Space Usage:");
        let forward = SpaceUsage::space_usage_bytes(&self.forward_index);
        println!("\tForward Index: {:} Bytes", forward);

        // Breakdown dettagliato delle posting lists
        let mut total_packed_postings = 0;
        let mut total_block_offsets = 0;
        let mut total_summaries = 0;

        for posting_list in self.posting_lists.iter() {
            total_packed_postings += SpaceUsage::space_usage_bytes(posting_list.packed_postings());
            total_block_offsets += SpaceUsage::space_usage_bytes(posting_list.block_offsets());
            total_summaries += posting_list.summaries().space_usage_bytes();
        }

        let postings_total = total_packed_postings + total_block_offsets + total_summaries;

        println!("\tPosting Lists: {:} Bytes", postings_total);
        println!(
            "\t  ├─ packed_postings: {:} Bytes ({:.2}%)",
            total_packed_postings,
            total_packed_postings as f64 / postings_total as f64 * 100.0
        );
        println!(
            "\t  ├─ block_offsets: {:} Bytes ({:.2}%)",
            total_block_offsets,
            total_block_offsets as f64 / postings_total as f64 * 100.0
        );
        println!(
            "\t  └─ summaries: {:} Bytes ({:.2}%)",
            total_summaries,
            total_summaries as f64 / postings_total as f64 * 100.0
        );

        let knn_size = match &self.knn {
            Some(knn) => knn.space_usage_bytes(),
            None => 0,
        };

        println!("\tKnn: {:} Bytes", knn_size);
        println!("\tTotal: {:} Bytes", forward + postings_total + knn_size);
    }

    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn search<'q>(
        &'q self,
        query: SparseVectorView<'q, ComponentFor<S>, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
        first_sorted: bool,
    ) -> Vec<ScoredVectorDotProduct>
    where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        self.search_counted(query, k, query_cut, heap_factor, n_knn, first_sorted)
            .0
    }

    /// Identical to [`search`](Self::search) but also returns the number of
    /// documents scored (`visited.len()`), i.e. docs/query. Used by an UNTIMED
    /// measurement pass so the timed `search` path is never perturbed.
    pub fn search_counted<'q>(
        &'q self,
        query: SparseVectorView<'q, ComponentFor<S>, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
        first_sorted: bool,
    ) -> (Vec<ScoredVectorDotProduct>, usize)
    where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        let query_components = query.components();
        let query_values = query.values();

        // Assert that query components are sorted in case of using a mergsort like strategy for the dot product
        assert!(
            query_components.is_sorted(),
            "Query components must be sorted in ascending order."
        );

        let query_for_eval: <EncoderFor<S> as VectorEncoder>::QueryVector<'q> = query.into();
        let mut evaluator = self.forward_index.encoder().query_evaluator(query_for_eval);

        let mut heap = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        ); // TODO: 5000 should be n_postings

        // Evaluate the posting list only for the top score query terms
        let mut iter = query_components
            .iter()
            .zip(query_values)
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1));
        if first_sorted && let Some((&component_id, _value)) = iter.next() {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].sort_and_search(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
            );
        }
        for (&component_id, _value) in iter {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].search(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
            );
        }
        if n_knn > 0
            && let Some(knn) = self.knn.as_ref()
        {
            knn.refine(
                &mut evaluator,
                &mut heap,
                &mut visited,
                &self.forward_index,
                n_knn,
            );
        }

        let docs_scored = visited.len();
        let out = heap
            .into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect();
        (out, docs_scored)
    }

    /// Identical to [`search`](Self::search) but drives the single-hop refine
    /// from a DISK-resident k-NN graph (`DiskKnn`) instead of the in-RAM `Knn`.
    /// The block traversal, seeds, `visited`/heap semantics, and scoring are the
    /// same; only the SOURCE of the neighbour adjacency bytes differs (disk vs
    /// the in-RAM bit-packed field). Results are byte-identical to `search` with
    /// the same `(query_cut, heap_factor, n_knn, first_sorted)`. The index and
    /// forward index remain fully in RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn search_disk_knn<'q>(
        &'q self,
        query: SparseVectorView<'q, ComponentFor<S>, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
        first_sorted: bool,
        disk_knn: &DiskKnn,
    ) -> Vec<ScoredVectorDotProduct>
    where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        let query_components = query.components();
        let query_values = query.values();

        assert!(
            query_components.is_sorted(),
            "Query components must be sorted in ascending order."
        );

        let query_for_eval: <EncoderFor<S> as VectorEncoder>::QueryVector<'q> = query.into();
        let mut evaluator = self.forward_index.encoder().query_evaluator(query_for_eval);

        let mut heap = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );

        let mut iter = query_components
            .iter()
            .zip(query_values)
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1));
        if first_sorted && let Some((&component_id, _value)) = iter.next() {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].sort_and_search(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
            );
        }
        for (&component_id, _value) in iter {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].search(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
            );
        }
        // Only the refine source differs from `search`: the graph is on disk.
        if n_knn > 0 {
            disk_knn.refine(
                &mut evaluator,
                &mut heap,
                &mut visited,
                &self.forward_index,
                n_knn,
            );
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect()
    }

    /// Search with intra-block early exit optimization.
    ///
    /// After scoring `early_exit_m` docs in a block, if the best score
    /// is below `early_exit_alpha * heap_threshold`, skip remaining docs.
    /// Uses the standard evaluator for dot products.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn search_ee<'q>(
        &'q self,
        query: SparseVectorView<'q, ComponentFor<S>, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
        first_sorted: bool,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
    ) -> Vec<ScoredVectorDotProduct>
    where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        let query_components = query.components();
        let query_values = query.values();

        assert!(
            query_components.is_sorted(),
            "Query components must be sorted in ascending order."
        );

        let query_for_eval: <EncoderFor<S> as VectorEncoder>::QueryVector<'q> = query.into();
        let mut evaluator = self.forward_index.encoder().query_evaluator(query_for_eval);

        let mut heap = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );

        let mut iter = query_components
            .iter()
            .zip(query_values)
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1));
        if first_sorted && let Some((&component_id, _value)) = iter.next() {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].sort_and_search_ee(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
                early_exit_m,
                early_exit_alpha,
                adaptive_m,
            );
        }
        for (&component_id, _value) in iter {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].search_ee(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
                early_exit_m,
                early_exit_alpha,
                adaptive_m,
            );
        }
        if n_knn > 0
            && let Some(knn) = self.knn.as_ref()
        {
            knn.refine(
                &mut evaluator,
                &mut heap,
                &mut visited,
                &self.forward_index,
                n_knn,
            );
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect()
    }

    /// Instrumented EE search returning both results and I/O statistics.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn search_ee_stats<'q>(
        &'q self,
        query: SparseVectorView<'q, ComponentFor<S>, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
        first_sorted: bool,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
    ) -> (Vec<ScoredVectorDotProduct>, EeStats)
    where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        let query_components = query.components();
        let query_values = query.values();

        assert!(
            query_components.is_sorted(),
            "Query components must be sorted in ascending order."
        );

        let query_for_eval: <EncoderFor<S> as VectorEncoder>::QueryVector<'q> = query.into();
        let mut evaluator = self.forward_index.encoder().query_evaluator(query_for_eval);

        let mut heap = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );
        let mut stats = EeStats::default();

        let mut iter = query_components
            .iter()
            .zip(query_values)
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1));
        if first_sorted && let Some((&component_id, _value)) = iter.next() {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].sort_and_search_ee_stats(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
                early_exit_m,
                early_exit_alpha,
                adaptive_m,
                &mut stats,
            );
        }
        for (&component_id, _value) in iter {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].search_ee_stats(
                &mut evaluator,
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
                early_exit_m,
                early_exit_alpha,
                adaptive_m,
                &mut stats,
            );
        }
        if n_knn > 0
            && let Some(knn) = self.knn.as_ref()
        {
            knn.refine(
                &mut evaluator,
                &mut heap,
                &mut visited,
                &self.forward_index,
                n_knn,
            );
        }

        let results = heap
            .into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect();
        (results, stats)
    }

    /// Search with early exit and dense lookup table optimizations.
    ///
    /// - **Lookup table**: builds a per-query f32[32K] dense array and uses indexed gather
    ///   instead of merge-scan for dot products (3x speedup on compute-bound portion).
    /// - **Early exit**: after scoring `early_exit_m` docs in a block, if the best score
    ///   is below `early_exit_alpha * heap_threshold`, skip remaining docs.
    ///
    /// Requires `SparseVectorEncoder` (i.e., PlainSparseDataset, not packed/dotvbyte).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn search_ee_lookup<'q>(
        &'q self,
        query: SparseVectorView<'q, ComponentFor<S>, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
        first_sorted: bool,
        early_exit_m: usize,
        early_exit_alpha: f32,
        lookup: &mut QueryLookup,
    ) -> Vec<ScoredVectorDotProduct>
    where
        S: SeismicSearchDataset,
        EncoderFor<S>: SparseVectorEncoder + VectorEncoder<Distance = DotProduct>,
        <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        let query_components = query.components();
        let query_values = query.values();

        assert!(
            query_components.is_sorted(),
            "Query components must be sorted in ascending order."
        );

        // Build lookup table
        lookup.build(query_components, query_values);

        let mut heap = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );

        // Evaluate the posting list only for the top score query terms
        let mut iter = query_components
            .iter()
            .zip(query_values)
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1));
        if first_sorted && let Some((&component_id, _value)) = iter.next() {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].sort_and_search_ee_lookup(
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
                early_exit_m,
                early_exit_alpha,
                &lookup.table,
            );
        }
        for (&component_id, _value) in iter {
            let component_idx: usize = component_id.as_();
            self.posting_lists[component_idx].search_ee_lookup(
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                &self.forward_index,
                early_exit_m,
                early_exit_alpha,
                &lookup.table,
            );
        }

        // Clear lookup table
        lookup.clear(query_components);

        // Knn refine using evaluator (if needed)
        if n_knn > 0
            && let Some(knn) = self.knn.as_ref()
        {
            let query_for_eval: <EncoderFor<S> as VectorEncoder>::QueryVector<'q> = query.into();
            let mut evaluator = self.forward_index.encoder().query_evaluator(query_for_eval);
            knn.refine(
                &mut evaluator,
                &mut heap,
                &mut visited,
                &self.forward_index,
                n_knn,
            );
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect()
    }

    /// Convert the `InvertedIndexBase`'s dataset to another one.
    pub fn convert_dataset_from<T>(inverted_index: InvertedIndexBase<T>) -> Self
    where
        S: Dataset + SparseData + ConvertFrom<T>,
        T: Dataset + SparseData,
        EncoderFor<T>: SparseDataEncoder<OutputComponentType = ComponentFor<S>>,
    {
        let InvertedIndexBase {
            forward_index,
            mut posting_lists,
            config,
            knn,
        } = inverted_index;
        let old_packs: Vec<_> = (0..forward_index.len())
            .map(|i| PackedPostingBlock::pack(forward_index.range_from_id(i as u64)))
            .collect();
        let new_dataset = ConvertInto::<S>::convert_into(forward_index);
        let new_packs: Vec<_> = (0..new_dataset.len())
            .map(|i| PackedPostingBlock::pack(new_dataset.range_from_id(i as u64)))
            .collect();
        assert_eq!(
            old_packs.len(),
            new_packs.len(),
            "Converted dataset length mismatch."
        );
        let packs_map: HashMap<_, _> = old_packs.into_iter().zip(new_packs).collect();

        for posting in posting_lists.iter_mut() {
            for pack in posting.packed_postings_mut().iter_mut() {
                *pack = packs_map[pack];
            }
        }

        Self {
            forward_index: new_dataset,
            posting_lists,
            config,
            knn,
        }
    }

    /// Convert the `InvertedIndexBase`'s dataset to another one.
    pub fn convert_dataset_into<T>(self) -> InvertedIndexBase<T>
    where
        T: Dataset + SparseData + ConvertFrom<S>,
        EncoderFor<T>: SparseDataEncoder<OutputComponentType = ComponentFor<S>>,
    {
        InvertedIndexBase::<T>::convert_dataset_from(self)
    }

    // Add a precomputed knn graph to the index, limiting the number of neighbours to limit if it is not None
    //pub fn add_knn(&mut self, knn: Knn, limit: Option<usize>) {
    pub fn add_knn(&mut self, knn: Knn) {
        self.knn = Some(knn);
    }

    // Implementation of the pruning strategy that selects the top-`n_postings` from each posting list
    fn fixed_pruning(dataset: &S, n_postings: usize) -> Vec<Vec<(ValueFor<S>, usize)>>
    where
        S: SeismicBuildDataset,
        ValueFor<S>: vectorium::FromF32,
    {
        let mut inverted_pairs: Vec<KHeap<ScoredVectorDotProduct>> =
            vec![KHeap::new(n_postings); dataset.input_dim()];

        for (i, posting) in dataset.iter().enumerate() {
            let components = posting.components();
            let values = posting.values();
            for (&component, &value) in components.iter().zip(values) {
                let score = DotProduct::from(value.to_f32().unwrap());
                inverted_pairs[component.as_()].push(ScoredVectorDotProduct {
                    distance: score,
                    vector: i as u64,
                });
            }
        }

        inverted_pairs
            .into_iter()
            .map(|k| {
                k.into_sorted_vec()
                    .into_iter()
                    .map(|ScoredVectorDotProduct { distance, vector }| {
                        (
                            <ValueFor<S> as vectorium::FromF32>::from_f32_saturating(
                                distance.distance(),
                            ),
                            vector as usize,
                        )
                    })
                    .collect()
            })
            .collect()
    }

    // Implementation of the pruning strategy that selects the top-x posting from each posting list where x is alpha times the number of postings in the list or max_n_posting if too big.
    #[allow(unused)]
    fn coi_pruning<V: PartialOrd + Send>(
        inverted_pairs: &mut Vec<Vec<(V, usize)>>,
        alpha: f32,
        max_n_postings: usize,
    ) {
        inverted_pairs.par_iter_mut().for_each(|posting_list| {
            if posting_list.is_empty() {
                return;
            }
            posting_list
                .sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(cmp::Ordering::Equal));

            let cur_n_postings =
                max_n_postings.min((posting_list.len() as f32 * alpha) as usize + 1);
            posting_list.truncate(cur_n_postings);

            posting_list.shrink_to_fit();
        })
    }

    // Implementation of the pruning strategy that selects the `n_postings*dim` top postings globally, with a limit of `n_postings*max_fraction` per posting.
    fn global_threshold_pruning(
        dataset: &S,
        n_postings: usize,
        max_fraction: f32,
    ) -> Vec<Vec<(ValueFor<S>, usize)>>
    where
        S: SeismicBuildDataset,
    {
        let mut new_inverted_pairs = vec![Vec::new(); dataset.input_dim()];
        let tot_postings = dataset.input_dim() * n_postings;

        let largest_entries = dataset
            .iter()
            .enumerate()
            .flat_map(|(i, posting)| {
                posting
                    .components()
                    .iter()
                    .copied()
                    .zip(posting.values().iter().copied())
                    .map(move |(c, v)| (i, (c, v)))
            })
            .k_largest_by(tot_postings, |(_, (_, score_a)), (_, (_, score_b))| {
                score_a.partial_cmp(score_b).unwrap()
            });

        for (doc, (component, value)) in largest_entries {
            if new_inverted_pairs[component.as_()].len()
                < (n_postings as f32 * max_fraction) as usize
            {
                new_inverted_pairs[component.as_()].push((value, doc))
            };
        }

        new_inverted_pairs
    }

    /// Returns the sparse dataset
    pub fn dataset(&self) -> &S {
        &self.forward_index
    }

    /// Returns knn graph if present
    pub fn knn(&self) -> Option<&Knn> {
        self.knn.as_ref()
    }

    /// Returns the id of the largest component, i.e., the dimensionality of the vectors in the dataset.
    pub fn dim(&self) -> usize {
        self.forward_index.input_dim()
    }

    /// Returns the number of non-zero components in the dataset.
    pub fn nnz(&self) -> usize {
        self.forward_index.nnz()
    }

    /// Returns the number of vectors in the dataset
    pub fn len(&self) -> usize {
        self.forward_index.len()
    }

    /// Checks if the dataset is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of neighbors in the knn graph, 0 if knn graph is not present.
    pub fn knn_len(&self) -> usize {
        match &self.knn {
            Some(knn) => knn.dim,
            None => 0,
        }
    }
}

// ── Disk-simulation PoC: mmap-backed forward index search ──────────────

/// Flat binary file header for the mmap'd forward index.
/// Format: [total_nnz: u64][components: total_nnz * 2B][values: total_nnz * 2B]
/// Ranges from PackedPostingBlock index directly into these flat arrays.
pub struct MmapForwardIndex {
    mmap: memmap2::Mmap,
    total_nnz: u64,
    fd: std::os::unix::io::RawFd,
    _file: std::fs::File,
}

impl MmapForwardIndex {
    /// Open a flat forward index file for mmap-based search.
    pub fn open(path: &str) -> IoResult<Self> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path)?;
        let fd = file.as_raw_fd();
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let total_nnz = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
        Ok(Self {
            mmap,
            total_nnz,
            fd,
            _file: file,
        })
    }

    /// Total nonzeros across all docs (values-region base = 8 + total_nnz*2 bytes).
    #[inline]
    pub fn total_nnz_pub(&self) -> u64 {
        self.total_nnz
    }

    /// Get the raw u16 components slice for a given range.
    #[inline]
    pub fn components_slice(&self, range: &std::ops::Range<usize>) -> &[u16] {
        let base = 8; // after header
        let byte_start = base + range.start * 2;
        let byte_end = base + range.end * 2;
        let bytes = &self.mmap[byte_start..byte_end];
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, range.len()) }
    }

    /// Get the raw f16 values slice for a given range.
    #[inline]
    pub fn values_slice(&self, range: &std::ops::Range<usize>) -> &[half::f16] {
        let base = 8 + self.total_nnz as usize * 2; // after header + components
        let byte_start = base + range.start * 2;
        let byte_end = base + range.end * 2;
        let bytes = &self.mmap[byte_start..byte_end];
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const half::f16, range.len()) }
    }

    /// Issue madvise(MADV_WILLNEED) for the pages covering a doc vector's components and values.
    #[inline]
    fn prefetch(&self, range: &std::ops::Range<usize>) {
        let page_size = 4096usize;

        // Components region
        let comp_base = 8 + range.start * 2;
        let comp_end = 8 + range.end * 2;
        let comp_page_start = comp_base & !(page_size - 1);
        let comp_len = comp_end - comp_page_start;
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(comp_page_start) as *mut libc::c_void,
                comp_len,
                libc::MADV_WILLNEED,
            );
        }

        // Values region
        let val_base = 8 + self.total_nnz as usize * 2 + range.start * 2;
        let val_end = 8 + self.total_nnz as usize * 2 + range.end * 2;
        let val_page_start = val_base & !(page_size - 1);
        let val_len = val_end - val_page_start;
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(val_page_start) as *mut libc::c_void,
                val_len,
                libc::MADV_WILLNEED,
            );
        }
    }

    /// Batch prefetch: issue one madvise per region covering all ranges.
    /// Ranges must be sorted. Merges overlapping/adjacent page-aligned regions.
    pub fn prefetch_batch(&self, ranges: &[std::ops::Range<usize>]) {
        if ranges.is_empty() {
            return;
        }
        let page_size = 4096usize;
        let page_mask = !(page_size - 1);

        // Components
        let mut comp_start = (8 + ranges[0].start * 2) & page_mask;
        let mut comp_end = 8 + ranges[0].end * 2;
        for r in &ranges[1..] {
            let s = (8 + r.start * 2) & page_mask;
            let e = 8 + r.end * 2;
            if s <= comp_end + page_size {
                comp_end = comp_end.max(e);
            } else {
                unsafe {
                    libc::madvise(
                        self.mmap.as_ptr().add(comp_start) as *mut libc::c_void,
                        comp_end - comp_start,
                        libc::MADV_WILLNEED,
                    );
                }
                comp_start = s;
                comp_end = e;
            }
        }
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(comp_start) as *mut libc::c_void,
                comp_end - comp_start,
                libc::MADV_WILLNEED,
            );
        }

        // Values
        let val_off = 8 + self.total_nnz as usize * 2;
        let mut val_start = (val_off + ranges[0].start * 2) & page_mask;
        let mut val_end = val_off + ranges[0].end * 2;
        for r in &ranges[1..] {
            let s = (val_off + r.start * 2) & page_mask;
            let e = val_off + r.end * 2;
            if s <= val_end + page_size {
                val_end = val_end.max(e);
            } else {
                unsafe {
                    libc::madvise(
                        self.mmap.as_ptr().add(val_start) as *mut libc::c_void,
                        val_end - val_start,
                        libc::MADV_WILLNEED,
                    );
                }
                val_start = s;
                val_end = e;
            }
        }
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(val_start) as *mut libc::c_void,
                val_end - val_start,
                libc::MADV_WILLNEED,
            );
        }
    }

    /// Evict all pages from page cache (true cold: madvise + posix_fadvise).
    pub fn evict_all(&self) {
        unsafe {
            libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_DONTNEED,
            );
            libc::posix_fadvise(self.fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }

    /// Compute dot product between a doc vector (from mmap) and a dense query lookup table.
    #[inline]
    pub fn dot_with_lookup(&self, range: &std::ops::Range<usize>, lookup: &[f32]) -> f32 {
        let components = self.components_slice(range);
        let values = self.values_slice(range);
        let mut score = 0.0f32;
        for (&c, &v) in components.iter().zip(values.iter()) {
            let qv = unsafe { *lookup.get_unchecked(c as usize) };
            if qv != 0.0 {
                score += half::f16::to_f32(v) * qv;
            }
        }
        score
    }
}

type PlainDS = vectorium::PlainSparseDataset<u16, half::f16, DotProduct>;

impl InvertedIndexBase<PlainDS> {
    pub fn dump_forward_index(&self, path: &str) -> IoResult<()> {
        use std::io::Write;

        let total_nnz = self.forward_index.nnz();
        let n_docs = self.forward_index.len();
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);

        // Header
        file.write_all(&(total_nnz as u64).to_le_bytes())?;

        // Components: iterate all docs and write their component IDs as u16
        for doc_id in 0..n_docs {
            let range = self.forward_index.range_from_id(doc_id as u64);
            let vec = self.forward_index.get_with_range(range);
            for &c in vec.components() {
                file.write_all(&c.to_le_bytes())?;
            }
        }

        // Values: iterate all docs and write their values as f16 (2 bytes each)
        for doc_id in 0..n_docs {
            let range = self.forward_index.range_from_id(doc_id as u64);
            let vec = self.forward_index.get_with_range(range);
            for &v in vec.values() {
                file.write_all(&v.to_le_bytes())?;
            }
        }

        file.flush()?;
        println!("Dumped forward index: {n_docs} docs, {total_nnz} nnz, {} bytes",
            8 + total_nnz * 4);
        Ok(())
    }

    /// Build CDC codes from the forward index: extract top-T components by value per doc.
    pub fn build_cdc_codes(&self, t: usize) -> CdcCodes {
        let fi = &self.forward_index;
        let n_docs = fi.len();
        let mut components = vec![0u16; n_docs * t];
        let mut values = vec![0.0f32; n_docs * t];
        let mut nnz = vec![0u8; n_docs];
        for doc_id in 0..n_docs {
            let doc = fi.get(doc_id as u64);
            let comps = doc.components();
            let vals = doc.values();
            let mut cv: Vec<(u16, f32)> = comps
                .iter()
                .zip(vals.iter())
                .map(|(&c, &v)| (c, half::f16::to_f32(v)))
                .collect();
            cv.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let n = cv.len().min(t);
            let base = doc_id * t;
            for i in 0..n {
                components[base + i] = cv[i].0;
                values[base + i] = cv[i].1;
            }
            nnz[doc_id] = n as u8;
        }
        CdcCodes {
            components,
            values,
            nnz,
            t,
        }
    }

    /// Build a range.start → doc_id HashMap for O(1) lookup from posting entries.
    pub fn build_range_to_id(&self) -> rustc_hash::FxHashMap<usize, u32> {
        let fi = &self.forward_index;
        let n_docs = fi.len();
        let mut map = rustc_hash::FxHashMap::with_capacity_and_hasher(n_docs, Default::default());
        for i in 0..n_docs {
            let range = fi.range_from_id(i as u64);
            map.insert(range.start, i as u32);
        }
        map
    }

    /// Build a coarse-bucket DocIdLookup for fast offset→doc_id resolution.
    /// `bucket_shift` controls granularity (default 7 = 128 elements/bucket ≈ 1 doc).
    pub fn build_doc_id_lookup(&self, bucket_shift: u32) -> DocIdLookup {
        DocIdLookup::build(&self.forward_index, bucket_shift)
    }

    /// Search with EE + lookup table + CDC pre-filtering.
    ///
    /// For each block that passes summary pruning, score every unvisited doc's
    /// CDC code (in RAM) before reading its full vector. Reject docs whose CDC
    /// score is below `cdc_ratio * heap_threshold`. Only survivors get FI access.
    #[allow(clippy::too_many_arguments)]
    pub fn search_ee_lookup_cdc<R: RangeResolver>(
        &self,
        query: SparseVectorView<'_, u16, f32>,
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        first_sorted: bool,
        early_exit_m: usize,
        early_exit_alpha: f32,
        lookup: &mut QueryLookup,
        cdc: &CdcCodes,
        range_to_id: &R,
        cdc_ratio: f32,
    ) -> Vec<ScoredVectorDotProduct> {
        let query_components = query.components();
        let query_values = query.values();
        assert!(
            query_components.is_sorted(),
            "Query components must be sorted in ascending order."
        );

        lookup.build(query_components, query_values);

        let mut heap = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );

        let mut iter = query_components
            .iter()
            .zip(query_values)
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1));

        if first_sorted {
            if let Some((&component_id, _)) = iter.next() {
                self.eval_pl_cdc(
                    &self.posting_lists[component_id as usize],
                    &query,
                    k,
                    heap_factor,
                    &mut heap,
                    &mut visited,
                    early_exit_m,
                    early_exit_alpha,
                    &lookup.table,
                    cdc,
                    range_to_id,
                    cdc_ratio,
                    true,
                );
            }
        }
        for (&component_id, _) in iter {
            self.eval_pl_cdc(
                &self.posting_lists[component_id as usize],
                &query,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                early_exit_m,
                early_exit_alpha,
                &lookup.table,
                cdc,
                range_to_id,
                cdc_ratio,
                false,
            );
        }

        lookup.clear(query_components);

        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_pl_cdc<R: RangeResolver>(
        &self,
        pl: &PostingList<u16>,
        query: &SparseVectorView<u16, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        early_exit_m: usize,
        early_exit_alpha: f32,
        lookup: &[f32],
        cdc: &CdcCodes,
        range_to_id: &R,
        cdc_ratio: f32,
        sort_blocks: bool,
    ) {
        let dots = pl.summaries().distances(query);

        let block_order: Vec<(usize, f32)> = if sort_blocks {
            let mut v: Vec<_> = dots.into_iter().enumerate().collect();
            v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            v
        } else {
            dots.into_iter().enumerate().collect()
        };

        for (block_id, dot) in block_order {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = pl.block_offsets();
            let packed =
                &pl.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            // CDC pre-filter: test all unvisited docs in RAM before any FI access
            let use_cdc = cdc_ratio > 0.0 && heap.len() == k;
            let cdc_thresh = if use_cdc {
                cdc_ratio * heap.peek().distance.distance()
            } else {
                0.0
            };

            // Phase 1: identify survivors via CDC (no FI access)
            // Phase 2: prefetch survivors
            // Phase 3: score survivors with EE
            //
            // We avoid a separate Vec by doing two passes over packed:
            // Pass 1 (prefetch): CDC-check + prefetch survivors
            // Pass 2 (score): CDC-check again + score (the branch predictor will cache the pattern)

            for pack in packed.iter() {
                let range = pack.unpack();
                if visited.contains(&range.start) {
                    continue;
                }
                if use_cdc {
                    let doc_id = range_to_id.resolve(range.start);
                    if cdc.score(doc_id, lookup) < cdc_thresh {
                        continue;
                    }
                }
                self.forward_index.prefetch_with_range(range);
            }

            let mut max_score = f32::NEG_INFINITY;
            let mut scored = 0usize;

            for pack in packed.iter() {
                let range = pack.unpack();
                if visited.contains(&range.start) {
                    continue;
                }
                if use_cdc {
                    let doc_id = range_to_id.resolve(range.start);
                    if cdc.score(doc_id, lookup) < cdc_thresh {
                        continue;
                    }
                }

                if visited.insert(range.start) {
                    let vector = self.forward_index.get_with_range(range.clone());
                    let mut score = 0.0f32;
                    for (&c, &v) in vector.components().iter().zip(vector.values().iter()) {
                        let qv = unsafe { *lookup.get_unchecked(c as usize) };
                        if qv != 0.0 {
                            score += half::f16::to_f32(v) * qv;
                        }
                    }
                    let distance = DotProduct::from(score);
                    heap.push(ScoredRange { distance, range });
                    scored += 1;
                    if score > max_score {
                        max_score = score;
                    }

                    if scored >= early_exit_m
                        && heap.len() == k
                        && max_score < early_exit_alpha * heap.peek().distance.distance()
                    {
                        break;
                    }
                }
            }
        }
    }

    /// Search using mmap'd forward index with madvise prefetch + EE cancellation.
    /// This simulates disk-resident search: summaries/posting lists in RAM, vectors on disk.
    #[allow(clippy::too_many_arguments)]
    pub fn search_mmap(
        &self,
        query_components: &[u16],
        query_values: &[f32],
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
        first_sorted: bool,
        mmap_fi: &MmapForwardIndex,
    ) -> Vec<ScoredVectorDotProduct> {
        assert!(
            query_components.is_sorted(),
            "Query components must be sorted."
        );

        // Build lookup table
        let mut lookup = vec![0.0f32; VOCAB_SIZE];
        for (&c, &v) in query_components.iter().zip(query_values.iter()) {
            lookup[c as usize] = v;
        }

        let query_view = SparseVectorView::new(query_components, query_values);

        let mut heap: KHeap<ScoredRange<DotProduct>> = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );

        // Select top query_cut terms by value
        let top_terms: Vec<_> = query_components
            .iter()
            .zip(query_values.iter())
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1))
            .collect();

        let mut term_iter = top_terms.iter();

        // First sorted (if enabled)
        if first_sorted {
            if let Some(&(&component_id, _value)) = term_iter.next() {
                let component_idx = component_id as usize;
                self.search_pl_mmap(
                    &self.posting_lists[component_idx],
                    &query_view,
                    k,
                    heap_factor,
                    &mut heap,
                    &mut visited,
                    early_exit_m,
                    early_exit_alpha,
                    adaptive_m,
                    mmap_fi,
                    &lookup,
                    true, // sort blocks by summary dot
                );
            }
        }

        for &(&component_id, _value) in term_iter {
            let component_idx = component_id as usize;
            self.search_pl_mmap(
                &self.posting_lists[component_idx],
                &query_view,
                k,
                heap_factor,
                &mut heap,
                &mut visited,
                early_exit_m,
                early_exit_alpha,
                adaptive_m,
                mmap_fi,
                &lookup,
                false,
            );
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn search_pl_mmap(
        &self,
        pl: &PostingList<u16>,
        query: &SparseVectorView<u16, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
        mmap_fi: &MmapForwardIndex,
        lookup: &[f32],
        sort_blocks: bool,
    ) {
        let dots = pl.summaries().distances(query);

        let block_order: Vec<(usize, f32)> = if sort_blocks {
            let mut v: Vec<_> = dots.into_iter().enumerate().collect();
            v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            v
        } else {
            dots.into_iter().enumerate().collect()
        };

        for (block_id, dot) in block_order {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = pl.block_offsets();
            let packed_posting_block =
                &pl.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            // Adaptive-M
            let effective_m = if adaptive_m && heap.len() == k && dot > 0.0 {
                let threshold = heap.peek().distance.distance();
                if threshold > 0.0 {
                    let r = dot / threshold;
                    if r > 2.0 {
                        packed_posting_block.len()
                    } else if r < 1.0 {
                        3usize.max(early_exit_m.min(3))
                    } else {
                        let frac = (r - 1.0).clamp(0.0, 1.0);
                        let m = 3.0 + frac * (early_exit_m as f32 - 3.0);
                        (m as usize).max(3)
                    }
                } else {
                    early_exit_m
                }
            } else {
                early_exit_m
            };

            // Stage 1: batch madvise prefetch first M unvisited docs
            let mut stage1_end = 0;
            let mut stage1_count = 0usize;
            let mut stage1_ranges = Vec::new();
            for (i, pack) in packed_posting_block.iter().enumerate() {
                if stage1_count >= effective_m {
                    break;
                }
                let range = pack.unpack();
                if !visited.contains(&range.start) {
                    stage1_ranges.push(range);
                    stage1_count += 1;
                }
                stage1_end = i + 1;
            }
            stage1_ranges.sort_by_key(|r| r.start);
            mmap_fi.prefetch_batch(&stage1_ranges);

            // Score stage 1
            let mut max_score_in_block = f32::NEG_INFINITY;
            let mut scored_count = 0usize;

            for pack in packed_posting_block[..stage1_end].iter() {
                let range = pack.unpack();
                if visited.insert(range.start) {
                    let score = mmap_fi.dot_with_lookup(&range, lookup);
                    let distance = DotProduct::from(score);
                    heap.push(ScoredRange { distance, range });
                    scored_count += 1;
                    if score > max_score_in_block {
                        max_score_in_block = score;
                    }
                }
            }

            // EE check
            if scored_count >= effective_m
                && heap.len() == k
                && max_score_in_block < early_exit_alpha * heap.peek().distance.distance()
            {
                continue; // Cancel remaining I/O
            }

            // Stage 2: batch prefetch + score remaining
            let mut stage2_ranges = Vec::new();
            for pack in packed_posting_block[stage1_end..].iter() {
                let range = pack.unpack();
                if !visited.contains(&range.start) {
                    stage2_ranges.push(range);
                }
            }
            stage2_ranges.sort_by_key(|r| r.start);
            mmap_fi.prefetch_batch(&stage2_ranges);

            for pack in packed_posting_block[stage1_end..].iter() {
                let range = pack.unpack();
                if visited.insert(range.start) {
                    let score = mmap_fi.dot_with_lookup(&range, lookup);
                    let distance = DotProduct::from(score);
                    heap.push(ScoredRange { distance, range });
                }
            }
        }
    }

    /// Search using mmap'd forward index + CDC pre-filtering.
    /// CDC codes are scored in RAM; only survivors trigger disk I/O via mmap.
    #[allow(clippy::too_many_arguments)]
    pub fn search_mmap_cdc<R: RangeResolver>(
        &self,
        query_components: &[u16],
        query_values: &[f32],
        k: usize,
        query_cut: usize,
        heap_factor: f32,
        early_exit_m: usize,
        early_exit_alpha: f32,
        first_sorted: bool,
        mmap_fi: &MmapForwardIndex,
        cdc: &CdcCodes,
        range_to_id: &R,
        cdc_ratio: f32,
    ) -> Vec<ScoredVectorDotProduct> {
        assert!(query_components.is_sorted());

        let mut lookup = vec![0.0f32; VOCAB_SIZE];
        for (&c, &v) in query_components.iter().zip(query_values.iter()) {
            lookup[c as usize] = v;
        }

        let query_view = SparseVectorView::new(query_components, query_values);

        let mut heap: KHeap<ScoredRange<DotProduct>> = KHeap::new(k);
        let mut visited = FxHashSet::with_capacity_and_hasher(
            query_cut.min(query_components.len()) * 5000,
            Default::default(),
        );

        let top_terms: Vec<_> = query_components
            .iter()
            .zip(query_values.iter())
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(b.1))
            .collect();

        for (term_idx, &(&component_id, _)) in top_terms.iter().enumerate() {
            let pl = &self.posting_lists[component_id as usize];
            let dots = pl.summaries().distances(&query_view);

            let block_order: Vec<(usize, f32)> = if term_idx == 0 && first_sorted {
                let mut v: Vec<_> = dots.into_iter().enumerate().collect();
                v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                v
            } else {
                dots.into_iter().enumerate().collect()
            };

            for (block_id, dot) in block_order {
                if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                    continue;
                }

                let block_offsets = pl.block_offsets();
                let packed =
                    &pl.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

                // CDC pre-filter: identify survivors in RAM
                let use_cdc = cdc_ratio > 0.0 && heap.len() == k;
                let cdc_thresh = if use_cdc {
                    cdc_ratio * heap.peek().distance.distance()
                } else {
                    0.0
                };

                // Collect survivor ranges, then batch prefetch
                let mut survivors: Vec<std::ops::Range<usize>> = Vec::new();
                for pack in packed.iter() {
                    let range = pack.unpack();
                    if visited.contains(&range.start) {
                        continue;
                    }
                    if use_cdc {
                        let doc_id = range_to_id.resolve(range.start);
                        if cdc.score(doc_id, &lookup) < cdc_thresh {
                            continue;
                        }
                    }
                    survivors.push(range);
                }

                if survivors.is_empty() {
                    continue;
                }

                // Batch prefetch survivors (sorted for sequential I/O)
                survivors.sort_by_key(|r| r.start);
                mmap_fi.prefetch_batch(&survivors);

                // Score survivors with EE
                let mut max_score = f32::NEG_INFINITY;
                let mut scored = 0usize;

                for range in survivors {
                    if visited.insert(range.start) {
                        let score = mmap_fi.dot_with_lookup(&range, &lookup);
                        let distance = DotProduct::from(score);
                        heap.push(ScoredRange { distance, range });
                        scored += 1;
                        if score > max_score {
                            max_score = score;
                        }

                        if scored >= early_exit_m
                            && heap.len() == k
                            && max_score
                                < early_exit_alpha * heap.peek().distance.distance()
                        {
                            break;
                        }
                    }
                }
            }
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| ScoredVectorDotProduct {
                distance: scored.distance,
                vector: self.forward_index.id_from_range(scored.range),
            })
            .collect()
    }
}

#[derive(PartialEq, Debug, Clone, Serialize, Deserialize, Default)]
pub struct Knn {
    n_vecs: usize,
    dim: usize,
    neighbours: BitField,
}

impl IndexSerializer for Knn {}

impl SpaceUsage for Knn {
    fn space_usage_bytes(&self) -> usize {
        self.neighbours.mem_size(SizeFlags::empty())
            + SpaceUsage::space_usage_bytes(&self.n_vecs)
            + SpaceUsage::space_usage_bytes(&self.dim)
    }
}

impl Knn {
    /// Number of neighbours stored per document.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of documents in the graph.
    pub fn n_vecs(&self) -> usize {
        self.n_vecs
    }

    /// Append the (up to `n_knn`) stored neighbour doc-ids of `doc_id` into `out`.
    /// Neighbours are stored in descending-similarity order. Used to drive an
    /// out-of-core / disk refine where the caller batches the neighbour fetches.
    pub fn neighbours_into(&self, doc_id: usize, n_knn: usize, out: &mut Vec<u64>) {
        let n = n_knn.min(self.dim);
        let base_pos = doc_id * self.dim;
        for i in 0..n {
            if let Some(nbr) = self.neighbours.get(base_pos + i) {
                out.push(nbr);
            }
        }
    }

    pub fn new<S>(index: &InvertedIndexBase<S>, dim: usize) -> Self
    where
        S: SeismicBuildDataset + SeismicSearchDataset,
        for<'q> <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        // Defaults that reproduce the SeismicWave approximate graph.
        Self::new_with_params(index, dim, 10, 0.7)
    }

    /// Like [`Knn::new`] but exposes the per-document self-query search params.
    ///
    /// Setting `knn_query_cut` >= the max document nnz and `knn_heap_factor` = 0.0
    /// disables all *query-time* pruning, yielding the best k-NN graph the
    /// (build-time, posting-list-truncated) inverted index can produce. This
    /// removes only the query_cut/heap_factor approximation; the index's own
    /// posting-list truncation still bounds reachability, so it is NOT the exact
    /// O(n^2) graph.
    pub fn new_with_params<S>(
        index: &InvertedIndexBase<S>,
        dim: usize,
        knn_query_cut: usize,
        knn_heap_factor: f32,
    ) -> Self
    where
        S: SeismicBuildDataset + SeismicSearchDataset,
        for<'q> <EncoderFor<S> as VectorEncoder>::QueryVector<'q>:
            From<SparseVectorView<'q, ComponentFor<S>, f32>>,
    {
        let n_vecs = index.len();
        print!("Computing kNN: ");
        let docs_search_results: Vec<_> = (0..index.forward_index.len())
            .into_par_iter()
            .progress_count(index.forward_index.len() as u64)
            .map(|my_doc_id| {
                let vec = index.forward_index.get(my_doc_id as u64);

                let components = vec.components();
                let values = vec.values();
                let f32_values: Vec<_> = values.iter().map(|v| v.to_f32().unwrap()).collect();
                let components = components.to_vec();
                let query = SparseVectorView::new(components.as_slice(), f32_values.as_slice());

                index
                    .search(
                        query,
                        dim + 1, // +1 to filter the document itself if present
                        knn_query_cut,
                        knn_heap_factor,
                        0,
                        false,
                    )
                    .into_iter()
                    .filter(|result| result.vector != my_doc_id as u64) // remove the document itself
                    .take(dim)
                    .collect::<Vec<_>>()
            })
            .collect();

        let neighbours: Vec<u64> = docs_search_results
            .into_iter()
            .flatten()
            .map(|result| result.vector)
            .collect();

        let bitfield = BitField::from(neighbours);

        Self {
            n_vecs,
            dim,
            neighbours: bitfield,
        }
    }

    /// Build a `Knn` directly from a flat, row-major list of neighbour ids
    /// (`n_vecs * dim` entries, doc `id`'s neighbours at `ids[id*dim .. id*dim+dim]`).
    /// Used to import an externally-refined graph (e.g. offline NN-Descent) into the
    /// native serialized form without recomputing neighbours. Byte-identical to what
    /// `new`/`new_with_params` would produce for the same ids.
    pub fn from_flat_ids(n_vecs: usize, dim: usize, ids: Vec<u64>) -> Self {
        assert_eq!(
            ids.len(),
            n_vecs * dim,
            "expected n_vecs*dim = {} ids, got {}",
            n_vecs * dim,
            ids.len()
        );
        Self {
            n_vecs,
            dim,
            neighbours: BitField::from(ids),
        }
    }

    pub fn new_from_serialized(path: &str, limit: Option<usize>) -> Self {
        println!("Reading KNN from file: {:}", path);
        let knn: Knn = Knn::load_index(path)
            .unwrap_or_else(|err| panic!("Failed to load KNN index from {path}: {err:?}"));

        println!("Number of vectors: {:}", knn.n_vecs);
        println!("Number of neighbors in the file: {:}", knn.dim);

        let nknn = limit.unwrap_or(knn.dim);

        assert!(
            nknn <= knn.dim,
            "The number of neighbors to include for each vector of the dataset can't be greater than the number of neighbours in the precomputed knn file."
        );

        if nknn == knn.dim {
            return knn;
        } else {
            println!("We only take {:} neighbors per element!", nknn);
        }

        let mut neighbours =
            BitFieldGrowable::with_capacity(knn.n_vecs, knn.neighbours.field_width());

        for id in 0..knn.n_vecs {
            let base_pos = id * knn.dim;
            for i in 0..nknn {
                let neighbor = knn.neighbours.get(base_pos + i).unwrap();
                neighbours.push(neighbor);
            }
        }
        let bitfield = BitField::from(neighbours);

        Knn {
            n_vecs: knn.n_vecs,
            dim: nknn,
            neighbours: bitfield,
        }
    }

    pub fn serialize(&self, output_file: &str) -> IoResult<()> {
        let path = output_file.to_string() + ".knn.seismic";
        println!("Saving ... {}", path.as_str());
        self.save_index(path.as_str())
            .map_err(|err| std::io::Error::other(format!("{err:?}")))?;
        Ok(())
    }

    #[inline]
    pub(crate) fn refine<'a, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'a>,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'a S,
        in_n_knn: usize,
    ) where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        for<'b> <EncoderFor<S> as VectorEncoder>::Evaluator<'b>: QueryEvaluator<
                <EncoderFor<S> as VectorEncoder>::EncodedVector<'b>,
                Distance = DotProduct,
            >,
    {
        let n_knn = cmp::min(self.dim, in_n_knn);

        let neighbours: Vec<_> = heap.clone().into_sorted_vec();

        for ScoredRange::<DotProduct> {
            distance: _distance,
            range,
        } in neighbours.into_iter()
        {
            let id = forward_index.id_from_range(range.clone()) as usize;
            let base_pos = id * self.dim;

            for i in 0..n_knn {
                // SAFETY: we are sure the position is valid
                debug_assert!(base_pos + i < self.neighbours.len());
                // SAFETY: base_pos + i is within neighbours bounds (validated via debug assert).
                let neighbour = unsafe { self.neighbours.get_unchecked(base_pos + i) };

                let range = forward_index.range_from_id(neighbour);

                if visited.insert(range.start) {
                    let vector = forward_index.get_with_range(range.clone());
                    let distance = evaluator.compute_distance(vector);
                    heap.push(ScoredRange { distance, range });
                }
            }
        }
    }
}

// ===========================================================================
// Out-of-core (disk-resident) k-NN graph for single-hop refinement.
//
// Motivation: the k-NN refine is SINGLE-HOP — the seeds (top-k) are known
// before any neighbour is read, so all adjacency rows can be fetched in ONE
// batched round with no dependent reads (unlike a DiskANN beam walk). That
// makes the graph a natural candidate to keep on disk at v2 scale (a ~4.6 GB
// graph need not be RAM-resident), fetched once per query during refine.
//
// `DiskKnn` reads neighbour rows from the flat file produced by
// `export_knn_flat` (header: magic,u64 n_vecs,u64 dim; then n_vecs rows of
// `dim` × u32). The neighbour ids it returns are byte-identical to the values
// the in-RAM `Knn` exposes, so `DiskKnn::refine` reproduces `Knn::refine`'s
// top-k EXACTLY — only the SOURCE of the adjacency bytes (disk vs in-RAM
// bit-packed field) differs. The index + forward index stay fully in RAM.
//
// Two fetch modes bracket reality:
//   * Warm  — mmap; after first touch the OS page cache serves rows at ~RAM
//             speed. Models "graph on disk but it fits/caches" (this corpus).
//   * Cold  — O_DIRECT, page-aligned exact reads, no readahead/page cache.
//             Models the v2 regime where the graph is too big to stay resident
//             and every row is a true random device read. Reads are coalesced
//             to the minimum distinct 4 KiB pages and issued as one batch; the
//             per-query page count is recorded (the architecture-independent
//             metric — an overlapped io_uring submission of the same pages
//             costs ≈ one device latency regardless of count).
// ===========================================================================

const DISK_KNN_MAGIC: u64 = 0x4b4e_4e46_4c41_5430; // "KNNFLAT0"
const DISK_KNN_HEADER: usize = 24; // magic + n_vecs + dim, all u64
const DISK_PAGE: usize = 4096;

/// Fetch backend for [`DiskKnn`].
pub enum DiskKnnFetch {
    /// mmap-backed; OS page cache warms after first touch.
    Warm(memmap2::Mmap),
    /// O_DIRECT-backed; every read bypasses the page cache and hits the device.
    Cold(std::fs::File),
}

/// A disk-resident k-NN adjacency graph used to drive single-hop refine without
/// holding the graph in the process's RAM footprint.
pub struct DiskKnn {
    n_vecs: usize,
    dim: usize,
    fetch: DiskKnnFetch,
    // Per-run counters (read by the bench to report avg pages/rows per query).
    pub total_rows: std::sync::atomic::AtomicU64,
    pub total_pages: std::sync::atomic::AtomicU64,
    pub total_refines: std::sync::atomic::AtomicU64,
}

/// A heap buffer aligned to `DISK_PAGE`, required for O_DIRECT reads (offset,
/// length, and buffer address must all be block-aligned).
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len, DISK_PAGE).unwrap();
        // SAFETY: len > 0 (callers pass a positive page-multiple), layout valid.
        let ptr = unsafe { std::alloc::alloc(layout) };
        assert!(!ptr.is_null(), "aligned alloc failed for {len} bytes");
        Self { ptr, layout, len }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr/len describe a single live allocation.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: ptr/layout are exactly those returned by alloc.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

#[inline]
fn decode_row_le(bytes: &[u8], dim: usize) -> Vec<u64> {
    debug_assert_eq!(bytes.len(), dim * 4);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64)
        .collect()
}

impl DiskKnn {
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn n_vecs(&self) -> usize {
        self.n_vecs
    }

    /// Byte offset and length of document `id`'s adjacency row in the flat file.
    #[inline]
    fn row_span(&self, id: usize) -> (usize, usize) {
        (DISK_KNN_HEADER + id * self.dim * 4, self.dim * 4)
    }

    /// Append the (up to `n_knn`) stored neighbour doc-ids of `doc_id` into `out`,
    /// fetching the row from disk. Mirrors `Knn::neighbours_into` so an external
    /// caller (e.g. SII refine) can drive a disk-backed single-hop expansion.
    /// Records one fetched row and its distinct 4 KiB page(s) for the read-count
    /// metric. Warm mode reads via mmap; cold mode issues one O_DIRECT pread.
    pub fn neighbours_into(&self, doc_id: usize, n_knn: usize, out: &mut Vec<u64>) {
        let rows = self.fetch_rows(&[doc_id]);
        let n = n_knn.min(self.dim);
        for &nbr in rows[0].iter().take(n) {
            out.push(nbr);
        }
    }

    /// Open a flat k-NN graph file in the given mode (`"warm"` → mmap,
    /// `"cold"` → O_DIRECT).
    pub fn open(path: &str, mode: &str) -> std::io::Result<Self> {
        use std::io::Read;
        // Read+validate header from a normal handle first.
        let mut hf = std::fs::File::open(path)?;
        let mut hdr = [0u8; DISK_KNN_HEADER];
        hf.read_exact(&mut hdr)?;
        let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        assert_eq!(
            magic, DISK_KNN_MAGIC,
            "{path} is not a flat k-NN graph (bad magic)"
        );
        let n_vecs = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let dim = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;

        let fetch = match mode {
            "warm" => {
                let f = std::fs::File::open(path)?;
                // SAFETY: file is read-only for the lifetime of the mmap.
                let mmap = unsafe { memmap2::Mmap::map(&f)? };
                DiskKnnFetch::Warm(mmap)
            }
            "cold" => {
                use std::os::unix::fs::OpenOptionsExt;
                let f = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(path)?;
                DiskKnnFetch::Cold(f)
            }
            other => panic!("unknown DiskKnn mode {other:?} (expected warm|cold)"),
        };

        Ok(Self {
            n_vecs,
            dim,
            fetch,
            total_rows: std::sync::atomic::AtomicU64::new(0),
            total_pages: std::sync::atomic::AtomicU64::new(0),
            total_refines: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Fetch the adjacency rows for `seed_ids` in ONE batched round.
    /// Returns rows parallel to `seed_ids` (each `dim` neighbour ids).
    /// Records rows fetched and distinct 4 KiB pages touched.
    fn fetch_rows(&self, seed_ids: &[usize]) -> Vec<Vec<u64>> {
        use std::sync::atomic::Ordering;

        // Distinct pages touched this query (for the portable read-count metric).
        let mut pages: Vec<usize> = Vec::with_capacity(seed_ids.len() * 2);
        for &id in seed_ids {
            let (off, len) = self.row_span(id);
            let p0 = off / DISK_PAGE;
            let p1 = (off + len - 1) / DISK_PAGE;
            for p in p0..=p1 {
                pages.push(p);
            }
        }
        pages.sort_unstable();
        pages.dedup();
        self.total_pages
            .fetch_add(pages.len() as u64, Ordering::Relaxed);
        self.total_rows
            .fetch_add(seed_ids.len() as u64, Ordering::Relaxed);
        self.total_refines.fetch_add(1, Ordering::Relaxed);

        match &self.fetch {
            DiskKnnFetch::Warm(mmap) => seed_ids
                .iter()
                .map(|&id| {
                    let (off, len) = self.row_span(id);
                    decode_row_le(&mmap[off..off + len], self.dim)
                })
                .collect(),
            DiskKnnFetch::Cold(file) => {
                use std::os::unix::io::AsRawFd;
                let fd = file.as_raw_fd();
                // Coalesce contiguous pages into runs, read each run once with a
                // single page-aligned O_DIRECT pread (minimum distinct reads),
                // then slice each seed's row out of the in-memory pages.
                let mut runs: Vec<(usize, usize)> = Vec::new(); // (page_start, page_count)
                for &p in &pages {
                    match runs.last_mut() {
                        Some((s, c)) if *s + *c == p => *c += 1,
                        _ => runs.push((p, 1)),
                    }
                }
                // page_start (in pages) -> buffer holding that run.
                let mut buffers: Vec<(usize, AlignedBuf)> = Vec::with_capacity(runs.len());
                for (pstart, pcount) in runs {
                    let byte_off = pstart * DISK_PAGE;
                    let nbytes = pcount * DISK_PAGE;
                    let mut buf = AlignedBuf::new(nbytes);
                    // SAFETY: buf is page-aligned and nbytes is a page multiple,
                    // byte_off is page-aligned — all O_DIRECT requirements met.
                    let n = unsafe {
                        libc::pread(
                            fd,
                            buf.as_mut_slice().as_mut_ptr() as *mut libc::c_void,
                            nbytes,
                            byte_off as libc::off_t,
                        )
                    };
                    assert!(
                        n >= 0,
                        "O_DIRECT pread failed at off {byte_off} len {nbytes}: {}",
                        std::io::Error::last_os_error()
                    );
                    buffers.push((pstart, buf));
                }
                // Resolve each seed's row from whichever run contains its pages.
                seed_ids
                    .iter()
                    .map(|&id| {
                        let (off, len) = self.row_span(id);
                        let page = off / DISK_PAGE;
                        let (pstart, buf) = buffers
                            .iter()
                            .find(|(ps, b)| *ps <= page && page < *ps + b.len / DISK_PAGE)
                            .expect("seed row not covered by any read run");
                        let local = off - pstart * DISK_PAGE;
                        let slice = &buf.as_mut_slice_ref()[local..local + len];
                        decode_row_le(slice, self.dim)
                    })
                    .collect()
            }
        }
    }

    /// Disk-backed single-hop refine. A faithful mirror of [`Knn::refine`]: same
    /// seeds (the current heap), same iteration order, same shared `visited`/
    /// `heap`, same scoring — only the neighbour ids come from disk. Therefore
    /// the resulting top-k is byte-identical to the in-RAM refine.
    #[inline]
    pub(crate) fn refine<'a, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'a>,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'a S,
        in_n_knn: usize,
    ) where
        S: SeismicSearchDataset,
        EncoderFor<S>: VectorEncoder<Distance = DotProduct>,
        for<'b> <EncoderFor<S> as VectorEncoder>::Evaluator<'b>: QueryEvaluator<
                <EncoderFor<S> as VectorEncoder>::EncodedVector<'b>,
                Distance = DotProduct,
            >,
    {
        let n_knn = cmp::min(self.dim, in_n_knn);

        // Seeds, in the SAME ascending order Knn::refine uses.
        let neighbours: Vec<_> = heap.clone().into_sorted_vec();
        let seed_ids: Vec<usize> = neighbours
            .iter()
            .map(|sr| forward_index.id_from_range(sr.range.clone()) as usize)
            .collect();

        // ONE batched fetch of all seed adjacency rows.
        let rows = self.fetch_rows(&seed_ids);

        // Replay Knn::refine's exact push order, reading neighbour ids from the
        // fetched rows instead of the in-RAM bit-packed field.
        for row in rows.into_iter() {
            for i in 0..n_knn {
                let neighbour = row[i];
                let range = forward_index.range_from_id(neighbour);
                if visited.insert(range.start) {
                    let vector = forward_index.get_with_range(range.clone());
                    let distance = evaluator.compute_distance(vector);
                    heap.push(ScoredRange { distance, range });
                }
            }
        }
    }
}

impl AlignedBuf {
    // Immutable view used after the pread has populated the buffer.
    fn as_mut_slice_ref(&self) -> &[u8] {
        // SAFETY: ptr/len describe a single live allocation; no aliasing mut.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<S> InvertedIndexBase<S>
where
    S: SeismicBuildDataset + SeismicSearchDataset,
    for<'a> <EncoderFor<S> as VectorEncoder>::Evaluator<'a>:
        QueryEvaluator<<EncoderFor<S> as VectorEncoder>::EncodedVector<'a>, Distance = DotProduct>,
{
    /// `n_postings`: minimum number of postings to select for each component
    pub fn build(dataset: S, config: Configuration) -> Self
    where
        for<'a> <EncoderFor<S> as VectorEncoder>::QueryVector<'a>:
            From<SparseVectorView<'a, ComponentFor<S>, f32>>,
        ValueFor<S>: vectorium::FromF32,
    {
        print!("Distributing and pruning postings: ");
        let time = Instant::now();

        // Distribute pairs (score, doc_id) to corresponding components.
        //
        // The pruning strategy chosses how to filter out low-scoring postings.
        let inverted_pairs = match config.pruning {
            PruningStrategy::FixedSize { n_postings } => Self::fixed_pruning(&dataset, n_postings),
            PruningStrategy::GlobalThreshold {
                n_postings,
                max_fraction,
            } => Self::global_threshold_pruning(&dataset, n_postings, max_fraction),
            // Partial pruning for CoiThreshold is not implemented yet. Need to estimate the number of postings in the final list
            PruningStrategy::CoiThreshold {
                alpha: _,
                n_postings: _,
            } => {
                todo!()
            }
        };

        let elapsed = time.elapsed();
        println!("{} secs", elapsed.as_secs());

        println!("Number of posting lists: {}", inverted_pairs.len());

        let avg_list_length = inverted_pairs.iter().map(|l| l.len()).sum::<usize>() as f32
            / inverted_pairs.len() as f32;
        println!("Avg posting list length: {:.2}", avg_list_length);

        print!("Building summaries: ");
        let time = Instant::now();
        // Build summaries and blocks for each posting list
        let posting_lists: Vec<_> = inverted_pairs
            .par_iter()
            .progress_count(inverted_pairs.len() as u64)
            .enumerate()
            .map(|(_component_id, posting_list)| {
                PostingList::build(&dataset, posting_list, &config)
            })
            .collect();

        let elapsed = time.elapsed();
        println!("{} secs", elapsed.as_secs());

        if config.knn.nknn == 0 && config.knn.knn_path.is_none() {
            return Self {
                forward_index: dataset,
                posting_lists: posting_lists.into_boxed_slice(),
                config: config.clone(),
                knn: None,
            };
        }

        let me = InvertedIndexBase::<S> {
            forward_index: dataset,
            posting_lists: posting_lists.into_boxed_slice(),
            config: config.clone(),
            knn: None,
        };

        let time = Instant::now();
        let knn_config = config.knn.clone();
        let knn = if let Some(knn_path) = knn_config.knn_path {
            Knn::new_from_serialized(&knn_path, Some(knn_config.nknn))
        } else {
            Knn::new(&me, knn_config.nknn)
        };

        let elapsed = time.elapsed();
        println!("{} secs", elapsed.as_secs());
        Self {
            forward_index: me.forward_index,
            posting_lists: me.posting_lists,
            config,
            knn: Some(knn),
        }
    }

    /// Convenience function to build InvertedIndexBase using a dataset as a base, then converting it.
    pub fn from_base_dataset<T>(dataset: T, config: Configuration) -> Self
    where
        S: ConvertFrom<T>,
        T: SeismicBuildDataset + SeismicSearchDataset,
        EncoderFor<T>: SparseVectorEncoder<OutputComponentType = ComponentFor<S>>,
        for<'a> <EncoderFor<T> as VectorEncoder>::QueryVector<'a>:
            From<SparseVectorView<'a, ComponentFor<T>, f32>>,
        for<'a> <EncoderFor<T> as VectorEncoder>::Evaluator<'a>: QueryEvaluator<
                <EncoderFor<T> as VectorEncoder>::EncodedVector<'a>,
                Distance = DotProduct,
            >,
        ValueFor<T>: vectorium::FromF32,
    {
        let inverted_index = InvertedIndexBase::<T>::build(dataset, config);
        Self::convert_dataset_from(inverted_index)
    }
}

// ── Interleaved mmap forward index (v2) ─────────────────────────────────
//
// File format:
//   [magic: u32 = 0x46493032]
//   [n_docs: u64]
//   [total_nnz: u64]
//   [offsets: (n_docs+1) × u64]         -- cumulative nnz counts
//   [data: for each doc i, [components: nnz_i × u16][values: nnz_i × f16]]
//
// Each element slot occupies 4 bytes in the data section (2B comp + 2B val per element).
// Doc i's data starts at data_section_offset + offsets[i] * 4.

const FI_V2_MAGIC: u32 = 0x46493032;

pub struct MmapForwardIndexV2 {
    mmap: memmap2::Mmap,
    n_docs: u64,
    total_nnz: u64,
    offsets_byte_offset: usize,
    data_byte_offset: usize,
    fd: std::os::unix::io::RawFd,
    _file: std::fs::File,
}

impl MmapForwardIndexV2 {
    pub fn open(path: &str) -> std::io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path)?;
        let fd = file.as_raw_fd();
        let mmap = unsafe { memmap2::Mmap::map(&file)? };

        let magic = u32::from_le_bytes(mmap[0..4].try_into().unwrap());
        assert_eq!(magic, FI_V2_MAGIC, "Invalid FI v2 magic");

        let n_docs = u64::from_le_bytes(mmap[4..12].try_into().unwrap());
        let total_nnz = u64::from_le_bytes(mmap[12..20].try_into().unwrap());

        let offsets_byte_offset = 20;
        let data_byte_offset = offsets_byte_offset + (n_docs as usize + 1) * 8;

        Ok(Self { mmap, n_docs, total_nnz, offsets_byte_offset, data_byte_offset, fd, _file: file })
    }

    #[inline]
    fn offsets_slice(&self) -> &[u64] {
        let count = self.n_docs as usize + 1;
        let ptr = self.mmap[self.offsets_byte_offset..].as_ptr() as *const u64;
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }

    #[inline]
    pub fn get_view(&self, range: &std::ops::Range<usize>) -> SparseVectorView<'_, u16, half::f16> {
        let nnz = range.end - range.start;
        let byte_base = self.data_byte_offset + range.start * 4;
        let comps = unsafe {
            std::slice::from_raw_parts(
                self.mmap[byte_base..].as_ptr() as *const u16,
                nnz,
            )
        };
        let vals = unsafe {
            std::slice::from_raw_parts(
                self.mmap[byte_base + nnz * 2..].as_ptr() as *const half::f16,
                nnz,
            )
        };
        SparseVectorView::new(comps, vals)
    }

    #[inline]
    pub fn id_from_range(&self, range: &std::ops::Range<usize>) -> u64 {
        let offsets = self.offsets_slice();
        let target = range.start as u64;
        let idx = offsets.binary_search(&target).unwrap();
        idx as u64
    }

    #[inline]
    pub fn prefetch(&self, range: &std::ops::Range<usize>) {
        let nnz = range.end - range.start;
        let byte_base = self.data_byte_offset + range.start * 4;
        let len = nnz * 4;
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(byte_base) as *mut libc::c_void,
                len,
                libc::MADV_WILLNEED,
            );
        }
    }

    pub fn prefetch_batch(&self, ranges: &[std::ops::Range<usize>]) {
        if ranges.is_empty() {
            return;
        }
        let page_size = 4096usize;
        let page_mask = !(page_size - 1);

        let byte_start = |r: &std::ops::Range<usize>| self.data_byte_offset + r.start * 4;
        let byte_end = |r: &std::ops::Range<usize>| self.data_byte_offset + r.start * 4 + (r.end - r.start) * 4;

        let mut cur_start = byte_start(&ranges[0]) & page_mask;
        let mut cur_end = byte_end(&ranges[0]);

        for r in &ranges[1..] {
            let s = byte_start(r) & page_mask;
            let e = byte_end(r);
            if s <= cur_end + page_size {
                cur_end = cur_end.max(e);
            } else {
                unsafe {
                    libc::madvise(
                        self.mmap.as_ptr().add(cur_start) as *mut libc::c_void,
                        cur_end - cur_start,
                        libc::MADV_WILLNEED,
                    );
                }
                cur_start = s;
                cur_end = e;
            }
        }
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(cur_start) as *mut libc::c_void,
                cur_end - cur_start,
                libc::MADV_WILLNEED,
            );
        }
    }

    pub fn evict_all(&self) {
        unsafe {
            libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_DONTNEED,
            );
            libc::posix_fadvise(self.fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }

    pub fn n_docs(&self) -> u64 { self.n_docs }
    pub fn total_nnz(&self) -> u64 { self.total_nnz }
    pub fn file_size(&self) -> usize { self.mmap.len() }
    pub fn data_byte_offset(&self) -> usize { self.data_byte_offset }
    pub fn mmap_ptr(&self) -> *const u8 { self.mmap.as_ptr() }
}

// ── Fixed overhead index (posting lists + config, no forward index) ─────

#[derive(Serialize, Deserialize)]
pub struct FixedOverheadIndex {
    posting_lists: Box<[PostingList<u16>]>,
    config: crate::configurations::Configuration,
    knn: Option<Knn>,
    n_docs: usize,
}

impl FixedOverheadIndex {
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        let config = bincode::config::standard()
            .with_fixed_int_encoding()
            .with_little_endian();
        bincode::serde::encode_into_std_write(self, &mut writer, config)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        Ok(())
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let mut reader = std::io::BufReader::new(file);
        let config = bincode::config::standard()
            .with_fixed_int_encoding()
            .with_little_endian();
        let decoded = bincode::serde::decode_from_std_read::<Self, _, _>(&mut reader, config)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        Ok(decoded)
    }

    pub fn n_posting_lists(&self) -> usize {
        self.posting_lists.len()
    }

    pub fn len(&self) -> usize {
        self.n_docs
    }

    pub fn posting_list_distances(
        &self,
        pl_idx: usize,
        query: &SparseVectorView<'_, u16, f32>,
    ) -> Vec<f32> {
        self.posting_lists[pl_idx].summaries().distances(query)
    }

    pub fn block_doc_ranges(
        &self,
        pl_idx: usize,
        block_id: usize,
    ) -> Vec<std::ops::Range<usize>> {
        let pl = &self.posting_lists[pl_idx];
        let offsets = pl.block_offsets();
        let packed = &pl.packed_postings()[offsets[block_id]..offsets[block_id + 1]];
        packed.iter().map(|p| p.unpack()).collect()
    }

    /// Per-block document counts for a posting list (block sizes = cluster sizes).
    pub fn cluster_sizes(&self, pl_idx: usize) -> Vec<usize> {
        let offsets = self.posting_lists[pl_idx].block_offsets();
        offsets.windows(2).map(|w| w[1] - w[0]).collect()
    }
}

impl InvertedIndexBase<PlainDS> {
    pub fn dump_fixed_overhead(&self, path: &str) -> std::io::Result<()> {
        let fixed = FixedOverheadIndex {
            posting_lists: self.posting_lists.clone(),
            config: self.config.clone(),
            knn: self.knn.clone(),
            n_docs: self.forward_index.len(),
        };
        fixed.save(path)
    }

    pub fn dump_forward_index_v2(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let fi = &self.forward_index;
        let n_docs = fi.len() as u64;
        let total_nnz = fi.nnz() as u64;

        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);

        file.write_all(&FI_V2_MAGIC.to_le_bytes())?;
        file.write_all(&n_docs.to_le_bytes())?;
        file.write_all(&total_nnz.to_le_bytes())?;

        let mut cumulative = 0u64;
        file.write_all(&cumulative.to_le_bytes())?;
        for doc_id in 0..n_docs {
            let range = fi.range_from_id(doc_id);
            cumulative += range.len() as u64;
            file.write_all(&cumulative.to_le_bytes())?;
        }

        for doc_id in 0..n_docs {
            let vec = fi.get(doc_id);
            for &c in vec.components() {
                file.write_all(&c.to_le_bytes())?;
            }
            for &v in vec.values() {
                file.write_all(&v.to_le_bytes())?;
            }
        }

        file.flush()?;
        let total_bytes = 4 + 8 + 8 + (n_docs + 1) * 8 + total_nnz * 4;
        eprintln!(
            "Dumped FI v2 (interleaved): {} docs, {} nnz, {} bytes ({:.2} GB)",
            n_docs, total_nnz, total_bytes, total_bytes as f64 / 1e9
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectorium::{
        DatasetGrowable, DotProduct, PlainSparseDataset, PlainSparseDatasetGrowable,
        PlainSparseQuantizer, SparseVectorView,
    };

    // Test pushing empty vectors.
    #[test]
    fn test_empty_vectors() {
        let quantizer = PlainSparseQuantizer::<u16, f32, DotProduct>::new(5, 5);
        let mut dataset = PlainSparseDatasetGrowable::new(quantizer);

        // Push a single vector
        let components = vec![0, 2, 4];
        let values = vec![1.0, 2.0, 3.0];
        dataset.push(SparseVectorView::new(
            components.as_slice(),
            values.as_slice(),
        ));
        assert_eq!(dataset.len(), 1);
        assert_eq!(dataset.input_dim(), 5);
        assert_eq!(dataset.nnz(), 3);

        // Push another vector
        let c = Vec::new();
        let v = Vec::new();

        dataset.push(SparseVectorView::new(c.as_slice(), v.as_slice()));
        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.input_dim(), 5);
        assert_eq!(dataset.nnz(), 3);

        dataset.push(SparseVectorView::new(c.as_slice(), v.as_slice()));
        assert_eq!(dataset.len(), 3);
        assert_eq!(dataset.input_dim(), 5);
        assert_eq!(dataset.nnz(), 3);

        // Push a fourth vector
        let components = vec![0, 1, 2, 3];
        let values = vec![1.0, 2.0, 3.0, 4.0];
        dataset.push(SparseVectorView::new(
            components.as_slice(),
            values.as_slice(),
        ));
        assert_eq!(dataset.len(), 4);
        assert_eq!(dataset.input_dim(), 5);
        assert_eq!(dataset.nnz(), 7);

        let dataset: PlainSparseDataset<u16, f32, DotProduct> = dataset.into();

        let index = InvertedIndexBase::build(dataset, Configuration::default());
        assert_eq!(index.len(), 4);
        assert_eq!(index.dim(), 5);
        assert_eq!(index.nnz(), 7);

        let components = vec![0_u16, 1, 2, 3];
        let values = vec![1.0, 2.0, 3.0, 4.0];
        let query = SparseVectorView::new(components.as_slice(), values.as_slice());
        let results = index.search(query.into(), 10, 5, 0.7, 0, false);

        assert_eq!(results.len(), 2); // Empty vectors are never retrieved because they do not belong to any posting list!
        assert_eq!(results[0].vector, 3);
        assert_eq!(results[1].vector, 0);
    }

    #[test]
    fn test_convert_dataset_preserves_postings() {
        let quantizer = PlainSparseQuantizer::<u16, f32, DotProduct>::new(4, 4);
        let mut dataset = PlainSparseDatasetGrowable::new(quantizer);
        let components = vec![0, 2];
        let values = vec![1.0, 2.0];
        dataset.push(SparseVectorView::new(
            components.as_slice(),
            values.as_slice(),
        ));
        let components = vec![1, 3];
        let values = vec![3.0, 4.0];
        dataset.push(SparseVectorView::new(
            components.as_slice(),
            values.as_slice(),
        ));
        let dataset: PlainSparseDataset<u16, f32, DotProduct> = dataset.into();

        let index = InvertedIndexBase::build(dataset, Configuration::default());
        let dim = index.dim();
        let len = index.len();

        // Verify postings are correctly populated after build
        let doc_ids_per_list: Vec<_> = (0..dim).map(|i| index.get_doc_ids_in_postings(i)).collect();

        // Each document should appear in some posting lists
        let all_doc_ids: std::collections::HashSet<_> =
            doc_ids_per_list.iter().flatten().copied().collect();
        assert!(!all_doc_ids.is_empty(), "Postings should contain documents");
        assert!(
            all_doc_ids.iter().all(|&id| id < len),
            "Doc IDs should be valid"
        );
    }
}
