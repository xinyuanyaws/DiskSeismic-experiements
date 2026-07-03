use rustc_hash::FxHashSet;
use std::hash::Hash;

use crate::QuantizedSummary;
use crate::configurations::{
    BlockingStrategy, ClusteringAlgorithm, Configuration, SummarizationStrategy,
};
use crate::index_traits::{
    ComponentFor, EncoderFor, SeismicBuildDataset, SeismicSearchDataset, ValueFor,
};
use crate::utils::{
    KHeap, do_random_kmeans_on_docids, do_random_kmeans_on_docids_ii_approx_cosine,
    do_random_kmeans_on_docids_ii_approx_dot_product, do_random_kmeans_on_docids_ii_dot_product,
};

use itertools::Itertools;
use serde::{Deserialize, Serialize};

use num_traits::{AsPrimitive, ToPrimitive};
use vectorium::dataset::ScoredRange;
use vectorium::{
    ComponentType, DatasetGrowable, Distance, DotProduct, QueryEvaluator, SpaceUsage,
    SparseDataset, SparseDatasetGrowable, SparseVectorEncoder, SparseVectorView, VectorEncoder,
};

/// Per-query early-exit I/O statistics for disk-mode analysis.
#[derive(Default, Debug, Clone)]
pub struct EeStats {
    pub total_blocks: usize,
    pub pruned_blocks: usize,
    pub pruned_docs: usize,
    pub visited_blocks: usize,
    pub total_docs_in_visited: usize,
    pub docs_scored: usize,
    pub ee_triggered_blocks: usize,
    pub ee_cancelled_docs: usize,
}

/// Instead of storing doc_ids we store their offsets in the forward_index and the lengths of the vectors
/// This allows us to save the random accesses that would be needed to access exactly these values from the
/// forward index. The values of each doc are packed into a single u64 in `packed_postings`.
/// We use 48 bits for the offset and 16 bits for the length. This choice limits the size of the dataset to be 1<<48.
/// We use the forward index to convert the offsets of the top-k back to the id of the corresponding documents.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Hash, Ord, PartialOrd)]
pub(crate) struct PackedPostingBlock {
    n: u64,
}

impl PackedPostingBlock {
    #[inline]
    pub fn pack(range: std::ops::Range<usize>) -> Self {
        let start = range.start as u64;
        assert!(
            start < (1u64 << 48),
            "range.start exceeds 48-bit packing limit"
        );
        let len = range.len();
        assert!(
            len <= u16::MAX as usize,
            "range length exceeds 16-bit packing limit"
        );
        Self {
            n: (start << 16) | (len as u64),
        }
    }

    #[inline]
    pub fn unpack(&self) -> std::ops::Range<usize> {
        let start = (self.n >> 16) as usize;
        let len = (self.n & (u16::MAX as u64)) as usize;
        start..(start + len)
    }
}

impl SpaceUsage for PackedPostingBlock {
    fn space_usage_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

#[derive(Default, PartialEq, Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PostingList<C: ComponentType> {
    packed_postings: Box<[PackedPostingBlock]>,
    block_offsets: Box<[usize]>,
    summaries: QuantizedSummary<C>,
}

impl<C: ComponentType + SpaceUsage> SpaceUsage for PostingList<C> {
    fn space_usage_bytes(&self) -> usize {
        SpaceUsage::space_usage_bytes(&self.packed_postings)
            + SpaceUsage::space_usage_bytes(&self.block_offsets)
            + self.summaries.space_usage_bytes()
    }
}

impl<C: ComponentType> PostingList<C> {
    #[inline]
    #[allow(clippy::borrowed_box)]
    pub(crate) fn packed_postings(&self) -> &Box<[PackedPostingBlock]> {
        &self.packed_postings
    }

    #[inline]
    pub(crate) fn packed_postings_mut(&mut self) -> &mut [PackedPostingBlock] {
        &mut self.packed_postings
    }

    #[inline]
    #[allow(clippy::borrowed_box)]
    pub(crate) fn block_offsets(&self) -> &Box<[usize]> {
        &self.block_offsets
    }

    #[inline]
    pub(crate) fn summaries(&self) -> &QuantizedSummary<C> {
        &self.summaries
    }
    pub(crate) fn get_all_doc_ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut ranges = Vec::with_capacity(self.packed_postings().len());
        for pack in self.packed_postings().iter() {
            ranges.push(pack.unpack());
        }

        ranges
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search<'e, 'q, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
    ) where
        S: SeismicSearchDataset,
    {
        let dots = self.summaries().distances(query);

        for (block_id, dot) in dots.into_iter().enumerate() {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            self.evaluate_posting_block(
                evaluator,
                packed_posting_block,
                heap,
                visited,
                forward_index,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sort_and_search<'e, 'q, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
    ) where
        S: SeismicSearchDataset,
    {
        let dots = self.summaries().distances(query);
        let dots: Vec<_> = dots
            .into_iter()
            .enumerate()
            .sorted_unstable_by(|&(_, a), &(_, b)| b.total_cmp(&a))
            .collect();

        for (block_id, dot) in dots {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            self.evaluate_posting_block(
                evaluator,
                packed_posting_block,
                heap,
                visited,
                forward_index,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_posting_block<'e, S>(
        &self,
        evaluator: &<EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        packed_posting_block: &[PackedPostingBlock],
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
    ) where
        S: SeismicSearchDataset,
    {
        for pack in packed_posting_block.iter() {
            let range = pack.unpack();
            if visited.contains(&range.start) {
                continue;
            }
            forward_index.prefetch_with_range(range);
        }

        for pack in packed_posting_block.iter() {
            let range = pack.unpack();

            if visited.insert(range.start) {
                let vector = forward_index.get_with_range(range.clone());
                let distance = evaluator.compute_distance(vector);
                heap.push(ScoredRange { distance, range });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_ee<'e, 'q, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
    ) where
        S: SeismicSearchDataset,
    {
        let dots = self.summaries().distances(query);

        for (block_id, dot) in dots.into_iter().enumerate() {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            self.evaluate_posting_block_ee(
                evaluator,
                packed_posting_block,
                heap,
                visited,
                forward_index,
                k,
                early_exit_m,
                early_exit_alpha,
                if adaptive_m { dot } else { 0.0 },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sort_and_search_ee<'e, 'q, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
    ) where
        S: SeismicSearchDataset,
    {
        let dots = self.summaries().distances(query);
        let dots: Vec<_> = dots
            .into_iter()
            .enumerate()
            .sorted_unstable_by(|&(_, a), &(_, b)| b.total_cmp(&a))
            .collect();

        for (block_id, dot) in dots {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            self.evaluate_posting_block_ee(
                evaluator,
                packed_posting_block,
                heap,
                visited,
                forward_index,
                k,
                early_exit_m,
                early_exit_alpha,
                if adaptive_m { dot } else { 0.0 },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_posting_block_ee<'e, S>(
        &self,
        evaluator: &<EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        packed_posting_block: &[PackedPostingBlock],
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        k: usize,
        early_exit_m: usize,
        early_exit_alpha: f32,
        summary_dot: f32,
    ) where
        S: SeismicSearchDataset,
    {
        // Adaptive-M: vary M based on how marginal this block is.
        // R = summary_dot / heap_threshold. If R is near 1.0, the block
        // barely passed pruning — use small M (aggressive EE). If R >> 1,
        // the block is likely valuable — use large M or skip EE.
        let effective_m = if heap.len() == k && summary_dot > 0.0 {
            let threshold = heap.peek().distance.distance();
            if threshold > 0.0 {
                let r = summary_dot / threshold;
                if r > 2.0 {
                    packed_posting_block.len() // No EE for high-value blocks
                } else if r < 1.0 {
                    3usize.max(early_exit_m.min(3)) // Very aggressive for marginal
                } else {
                    // Linear interpolation: M_min=3 at R=1.0, M_max at R=2.0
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

        // Two-stage prefetch-cancel: only prefetch first M unvisited docs
        // before scoring. If EE triggers, remaining docs are never fetched.
        // In disk mode (mmap), this avoids issuing I/O for skipped docs.
        let mut stage1_end = 0;
        let mut stage1_count = 0usize;
        for (i, pack) in packed_posting_block.iter().enumerate() {
            if stage1_count >= effective_m {
                break;
            }
            let range = pack.unpack();
            if !visited.contains(&range.start) {
                forward_index.prefetch_with_range(range);
                stage1_count += 1;
            }
            stage1_end = i + 1;
        }

        // Score stage 1 docs
        let mut max_score_in_block = f32::NEG_INFINITY;
        let mut scored_count = 0usize;

        for pack in packed_posting_block[..stage1_end].iter() {
            let range = pack.unpack();
            if visited.insert(range.start) {
                let vector = forward_index.get_with_range(range.clone());
                let distance = evaluator.compute_distance(vector);
                let score = distance.distance();
                heap.push(ScoredRange { distance, range });

                scored_count += 1;
                if score > max_score_in_block {
                    max_score_in_block = score;
                }
            }
        }

        // EE check after stage 1
        if scored_count >= effective_m
            && heap.len() == k
            && max_score_in_block < early_exit_alpha * heap.peek().distance.distance()
        {
            return; // Early exit: never prefetched remaining docs
        }

        // Stage 2: prefetch and score remaining docs
        for pack in packed_posting_block[stage1_end..].iter() {
            let range = pack.unpack();
            if !visited.contains(&range.start) {
                forward_index.prefetch_with_range(range);
            }
        }
        for pack in packed_posting_block[stage1_end..].iter() {
            let range = pack.unpack();
            if visited.insert(range.start) {
                let vector = forward_index.get_with_range(range.clone());
                let distance = evaluator.compute_distance(vector);
                heap.push(ScoredRange { distance, range });
            }
        }
    }

    /// Instrumented EE search that collects per-query I/O statistics.
    /// Returns (blocks_visited, total_docs_in_blocks, docs_scored, docs_cancelled).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_ee_stats<'e, 'q, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
        stats: &mut EeStats,
    ) where
        S: SeismicSearchDataset,
    {
        let dots = self.summaries().distances(query);

        for (block_id, dot) in dots.into_iter().enumerate() {
            stats.total_blocks += 1;
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                let block_offsets = self.block_offsets();
                let block_docs =
                    block_offsets[block_id + 1] - block_offsets[block_id];
                stats.pruned_blocks += 1;
                stats.pruned_docs += block_docs;
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            stats.visited_blocks += 1;
            stats.total_docs_in_visited += packed_posting_block.len();

            self.evaluate_posting_block_ee_stats(
                evaluator,
                packed_posting_block,
                heap,
                visited,
                forward_index,
                k,
                early_exit_m,
                early_exit_alpha,
                if adaptive_m { dot } else { 0.0 },
                stats,
            );
        }
    }

    /// Same as `search_ee_stats` but visits blocks best-first (summary dot
    /// descending). Mirrors `sort_and_search_ee`; used for the first query
    /// term when `first_sorted` is set, so the heap threshold rises faster.
    /// With M=MAX/alpha=0/adaptive=false this is traversal-identical to
    /// `sort_and_search` (the path real `search(first_sorted=true)` uses).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sort_and_search_ee_stats<'e, 'q, S>(
        &self,
        evaluator: &mut <EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        early_exit_m: usize,
        early_exit_alpha: f32,
        adaptive_m: bool,
        stats: &mut EeStats,
    ) where
        S: SeismicSearchDataset,
    {
        let dots = self.summaries().distances(query);
        let dots: Vec<_> = dots
            .into_iter()
            .enumerate()
            .sorted_unstable_by(|&(_, a), &(_, b)| b.total_cmp(&a))
            .collect();

        for (block_id, dot) in dots {
            stats.total_blocks += 1;
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                let block_offsets = self.block_offsets();
                let block_docs =
                    block_offsets[block_id + 1] - block_offsets[block_id];
                stats.pruned_blocks += 1;
                stats.pruned_docs += block_docs;
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            stats.visited_blocks += 1;
            stats.total_docs_in_visited += packed_posting_block.len();

            self.evaluate_posting_block_ee_stats(
                evaluator,
                packed_posting_block,
                heap,
                visited,
                forward_index,
                k,
                early_exit_m,
                early_exit_alpha,
                if adaptive_m { dot } else { 0.0 },
                stats,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_posting_block_ee_stats<'e, S>(
        &self,
        evaluator: &<EncoderFor<S> as VectorEncoder>::Evaluator<'e>,
        packed_posting_block: &[PackedPostingBlock],
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        k: usize,
        early_exit_m: usize,
        early_exit_alpha: f32,
        summary_dot: f32,
        stats: &mut EeStats,
    ) where
        S: SeismicSearchDataset,
    {
        let effective_m = if heap.len() == k && summary_dot > 0.0 {
            let threshold = heap.peek().distance.distance();
            if threshold > 0.0 {
                let r = summary_dot / threshold;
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

        // Stage 1: prefetch first M unvisited docs
        let mut stage1_end = 0;
        let mut stage1_count = 0usize;
        for (i, pack) in packed_posting_block.iter().enumerate() {
            if stage1_count >= effective_m {
                break;
            }
            let range = pack.unpack();
            if !visited.contains(&range.start) {
                forward_index.prefetch_with_range(range);
                stage1_count += 1;
            }
            stage1_end = i + 1;
        }

        let mut max_score_in_block = f32::NEG_INFINITY;
        let mut scored_count = 0usize;

        for pack in packed_posting_block[..stage1_end].iter() {
            let range = pack.unpack();
            if visited.insert(range.start) {
                let vector = forward_index.get_with_range(range.clone());
                let distance = evaluator.compute_distance(vector);
                let score = distance.distance();
                heap.push(ScoredRange { distance, range });
                scored_count += 1;
                if score > max_score_in_block {
                    max_score_in_block = score;
                }
            }
        }

        stats.docs_scored += scored_count;

        // EE check
        if scored_count >= effective_m
            && heap.len() == k
            && max_score_in_block < early_exit_alpha * heap.peek().distance.distance()
        {
            // Count cancelled docs (remaining unvisited in this block)
            let mut cancelled = 0usize;
            for pack in packed_posting_block[stage1_end..].iter() {
                let range = pack.unpack();
                if !visited.contains(&range.start) {
                    cancelled += 1;
                }
            }
            stats.ee_cancelled_docs += cancelled;
            stats.ee_triggered_blocks += 1;
            return;
        }

        // Stage 2: prefetch and score remaining
        for pack in packed_posting_block[stage1_end..].iter() {
            let range = pack.unpack();
            if !visited.contains(&range.start) {
                forward_index.prefetch_with_range(range);
            }
        }
        let mut stage2_scored = 0usize;
        for pack in packed_posting_block[stage1_end..].iter() {
            let range = pack.unpack();
            if visited.insert(range.start) {
                let vector = forward_index.get_with_range(range.clone());
                let distance = evaluator.compute_distance(vector);
                heap.push(ScoredRange { distance, range });
                stage2_scored += 1;
            }
        }
        stats.docs_scored += stage2_scored;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_ee_lookup<'e, 'q, S>(
        &self,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        early_exit_m: usize,
        early_exit_alpha: f32,
        lookup_table: &[f32],
    ) where
        S: SeismicSearchDataset,
        EncoderFor<S>: SparseVectorEncoder,
    {
        let dots = self.summaries().distances(query);

        for (block_id, dot) in dots.into_iter().enumerate() {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            self.evaluate_posting_block_ee_lookup(
                packed_posting_block,
                heap,
                visited,
                forward_index,
                k,
                early_exit_m,
                early_exit_alpha,
                lookup_table,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sort_and_search_ee_lookup<'e, 'q, S>(
        &self,
        query: &SparseVectorView<'q, C, f32>,
        k: usize,
        heap_factor: f32,
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        early_exit_m: usize,
        early_exit_alpha: f32,
        lookup_table: &[f32],
    ) where
        S: SeismicSearchDataset,
        EncoderFor<S>: SparseVectorEncoder,
    {
        let dots = self.summaries().distances(query);
        let dots: Vec<_> = dots
            .into_iter()
            .enumerate()
            .sorted_unstable_by(|&(_, a), &(_, b)| b.total_cmp(&a))
            .collect();

        for (block_id, dot) in dots {
            if heap.len() == k && dot < heap_factor * heap.peek().distance.distance() {
                continue;
            }

            let block_offsets = self.block_offsets();
            let packed_posting_block =
                &self.packed_postings()[block_offsets[block_id]..block_offsets[block_id + 1]];

            self.evaluate_posting_block_ee_lookup(
                packed_posting_block,
                heap,
                visited,
                forward_index,
                k,
                early_exit_m,
                early_exit_alpha,
                lookup_table,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_posting_block_ee_lookup<'e, S>(
        &self,
        packed_posting_block: &[PackedPostingBlock],
        heap: &mut KHeap<ScoredRange<DotProduct>>,
        visited: &mut FxHashSet<usize>,
        forward_index: &'e S,
        k: usize,
        early_exit_m: usize,
        early_exit_alpha: f32,
        lookup_table: &[f32],
    ) where
        S: SeismicSearchDataset,
        EncoderFor<S>: SparseVectorEncoder,
    {
        // Prefetch all docs in block
        for pack in packed_posting_block.iter() {
            let range = pack.unpack();
            if visited.contains(&range.start) {
                continue;
            }
            forward_index.prefetch_with_range(range);
        }

        let mut max_score_in_block = f32::NEG_INFINITY;
        let mut scored_count = 0usize;

        for pack in packed_posting_block.iter() {
            let range = pack.unpack();

            if visited.insert(range.start) {
                let vector = forward_index.get_with_range(range.clone());
                // Compute dot product using lookup table (indexed gather)
                let mut score = 0.0f32;
                for (&c, &v) in vector.components().iter().zip(vector.values().iter()) {
                    let qv = unsafe { *lookup_table.get_unchecked(c.as_()) };
                    if qv != 0.0 {
                        score += v.to_f32().unwrap() * qv;
                    }
                }
                let distance = DotProduct::from(score);
                heap.push(ScoredRange { distance, range });

                scored_count += 1;
                if score > max_score_in_block {
                    max_score_in_block = score;
                }

                // Early exit: after M docs, if best score is well below threshold, skip rest
                if scored_count >= early_exit_m
                    && heap.len() == k
                    && max_score_in_block < early_exit_alpha * heap.peek().distance.distance()
                {
                    break;
                }
            }
        }
    }

    fn fixed_size_blocking(posting_list: &[usize], block_size: usize) -> Vec<usize> {
        let mut result: Vec<_> = (0..posting_list.len() / block_size)
            .map(|i| i * block_size)
            .collect();
        if result.last() != Some(&posting_list.len()) {
            result.push(posting_list.len());
        }
        result
    }

    fn blocking_with_random_kmeans<S>(
        posting_list: &mut [usize],
        centroid_fraction: f32,
        min_cluster_size: usize,
        dataset: &S,
        clustering_algorithm: ClusteringAlgorithm,
    ) -> Vec<usize>
    where
        S: SeismicBuildDataset,
    {
        if posting_list.is_empty() {
            return Vec::new();
        }

        let n_centroids = ((centroid_fraction * posting_list.len() as f32) as usize).max(1);

        assert!(
            n_centroids <= u16::MAX as usize,
            "In the current implementation the number of centroids cannot be greater than u16::MAX. This is due that the quantized summary uses u16 to store the centroids ids (aka summaries ids).\n Please, decrease centroid_fraction!"
        );

        let mut reordered_posting_list = Vec::<_>::with_capacity(posting_list.len());
        let mut block_offsets = Vec::<_>::with_capacity(n_centroids + 1);
        block_offsets.push(0);

        // Build k-means clusters on the posting list
        let mut clusters = match clustering_algorithm {
            ClusteringAlgorithm::RandomKmeans {} => {
                do_random_kmeans_on_docids(posting_list, n_centroids, dataset, min_cluster_size)
            }
            ClusteringAlgorithm::RandomKmeansInvertedIndex {
                pruning_factor,
                doc_cut,
            } => do_random_kmeans_on_docids_ii_dot_product(
                posting_list,
                n_centroids,
                dataset,
                min_cluster_size,
                pruning_factor,
                doc_cut,
            ),
            ClusteringAlgorithm::RandomKmeansInvertedIndexApprox { doc_cut } => {
                do_random_kmeans_on_docids_ii_approx_dot_product(
                    posting_list,
                    n_centroids,
                    dataset,
                    min_cluster_size,
                    doc_cut,
                )
            }
            ClusteringAlgorithm::RandomKmeansInvertedIndexApproxCosine { doc_cut } => {
                do_random_kmeans_on_docids_ii_approx_cosine(
                    posting_list,
                    n_centroids,
                    dataset,
                    min_cluster_size,
                    doc_cut,
                )
            }
        };

        clusters.sort_unstable_by_key(|a| a.0);

        for group in
            clusters.chunk_by(|&(centroid_id_a, _doc_id_a), &(centroid_id_b, _doc_id_b)| {
                centroid_id_a == centroid_id_b
            })
        {
            let centroid_id = group[0].0;
            // Sort docs within block by centroid similarity (descending).
            // Best-matching docs first improves intra-block early exit:
            // if even the top-M docs score below threshold, remaining docs
            // are almost certainly below threshold too.
            let centroid_vec = dataset.get(centroid_id as u64);
            let mut group_with_scores: Vec<(usize, f32)> = group
                .iter()
                .map(|&(_, doc_id)| {
                    let doc_vec = dataset.get(doc_id as u64);
                    let evaluator = dataset.encoder().vector_evaluator(doc_vec);
                    let dot = evaluator.compute_distance(centroid_vec).distance();
                    (doc_id, dot)
                })
                .collect();
            group_with_scores
                .sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (doc_id, _) in group_with_scores {
                reordered_posting_list.push(doc_id);
            }
            block_offsets.push(reordered_posting_list.len());
        }

        posting_list.copy_from_slice(&reordered_posting_list);

        if *block_offsets.last().unwrap_or(&0) != posting_list.len() {
            block_offsets.push(posting_list.len());
        }

        block_offsets
    }

    fn fixed_size_summary<S>(
        dataset: &S,
        block: &[usize],
        n_components: usize,
        skip_singletons: bool,
    ) -> Vec<(ComponentFor<S>, f32)>
    where
        S: SeismicBuildDataset,
    {
        let mut hash: std::collections::HashMap<ComponentFor<S>, (f32, u16)> = std::collections::HashMap::new();
        for &doc_id in block.iter() {
            let posting = dataset.get(doc_id as u64);
            let components = posting.components();
            let values = posting.values();
            for (&c, &v) in components.iter().zip(values) {
                let v = v.to_f32().unwrap();
                hash.entry(c)
                    .and_modify(|(h, count)| {
                        if v > *h { *h = v; }
                        *count += 1;
                    })
                    .or_insert((v, 1));
            }
        }

        let iter = hash.into_iter()
            .filter(|(_, (_, count))| !skip_singletons || block.len() <= 1 || *count > 1)
            .map(|(c, (v, _))| (c, v));

        iter.k_largest_by(n_components, |a, b| a.1.total_cmp(&b.1))
            .sorted_unstable_by_key(|&(id, _)| id)
            .collect()
    }

    fn energy_preserving_summary<S>(
        dataset: &S,
        block: &[usize],
        fraction: f32,
        skip_singletons: bool,
    ) -> Vec<(ComponentFor<S>, f32)>
    where
        S: SeismicBuildDataset,
    {
        let mut hash: std::collections::HashMap<ComponentFor<S>, (f32, u16)> = std::collections::HashMap::new();
        for &doc_id in block.iter() {
            let posting = dataset.get(doc_id as u64);
            let components = posting.components();
            let values = posting.values();
            for (&c, &v) in components.iter().zip(values) {
                let v = v.to_f32().unwrap();
                hash.entry(c)
                    .and_modify(|(h, count)| {
                        if v > *h { *h = v; }
                        *count += 1;
                    })
                    .or_insert((v, 1));
            }
        }

        let mut components_values: Vec<_> = hash.into_iter()
            .filter(|(_, (_, count))| !skip_singletons || block.len() <= 1 || *count > 1)
            .map(|(c, (v, _))| (c, v))
            .collect();

        components_values.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let total_sum: f32 = components_values
            .iter()
            .map(|(_, x)| x.to_f32().unwrap())
            .sum();

        let until = total_sum * fraction;
        let mut acc = 0_f32;
        components_values
            .into_iter()
            .take_while_inclusive(|(_, v)| {
                acc += v.to_f32().unwrap();
                acc < until
            })
            .sorted_unstable_by_key(|&(id, _)| id)
            .collect()
    }
}

impl<C> PostingList<C>
where
    C: ComponentType + std::hash::Hash,
{
    pub(crate) fn build<S>(
        dataset: &S,
        postings: &[(ValueFor<S>, usize)],
        config: &Configuration,
    ) -> Self
    where
        S: SeismicBuildDataset,
        EncoderFor<S>: SparseVectorEncoder<OutputComponentType = C>,
    {
        let mut posting_list: Vec<_> = postings.iter().map(|(_, docid)| *docid).collect();

        let block_offsets = match config.blocking {
            BlockingStrategy::FixedSize { block_size } => {
                Self::fixed_size_blocking(&posting_list, block_size)
            }

            BlockingStrategy::RandomKmeans {
                centroid_fraction,
                min_cluster_size,
                clustering_algorithm,
            } => Self::blocking_with_random_kmeans(
                &mut posting_list,
                centroid_fraction,
                min_cluster_size,
                dataset,
                clustering_algorithm,
            ),
        };

        let quantizer = vectorium::PlainSparseQuantizer::<C, f32, vectorium::DotProduct>::new(
            dataset.input_dim(),
            dataset.input_dim(),
        );
        let mut summary = SparseDatasetGrowable::new(quantizer);
        for (components, values) in
            block_offsets
                .array_windows()
                .map(|&[block_start, block_end]| {
                    let summary_vec = match config.summarization {
                        SummarizationStrategy::FixedSize { n_components } => {
                            Self::fixed_size_summary(
                                dataset,
                                &posting_list[block_start..block_end],
                                n_components,
                                config.skip_singletons,
                            )
                        }

                        SummarizationStrategy::EnergyPreserving {
                            summary_energy: fraction,
                        } => Self::energy_preserving_summary(
                            dataset,
                            &posting_list[block_start..block_end],
                            fraction,
                            config.skip_singletons,
                        ),
                    };
                    let (components, values): (Vec<C>, Vec<f32>) = summary_vec.into_iter().unzip();
                    (components, values)
                })
        {
            summary.push(SparseVectorView::new(
                components.as_slice(),
                values.as_slice(),
            ));
        }

        let packed_postings: Vec<_> = posting_list
            .iter()
            .map(|&doc_id| PackedPostingBlock::pack(dataset.range_from_id(doc_id as u64)))
            .collect();

        Self {
            packed_postings: packed_postings.into_boxed_slice(),
            block_offsets: block_offsets.into_boxed_slice(),
            summaries: QuantizedSummary::from(SparseDataset::from(summary)),
        }
    }
}
