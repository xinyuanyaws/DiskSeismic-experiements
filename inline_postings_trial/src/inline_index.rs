//! SPANN-style INLINE posting-list index for disk-SII (isolated trial).
//!
//! Contrast with the shared forward index (FI): the FI stores each doc ONCE in
//! doc-id order; SII posting-list blocks hold only doc-id ranges, so scoring a
//! block's docs = scattered random reads into the FI. Here we INLINE each doc's
//! full sparse vector contiguously inside its block's on-disk record, so reading
//! a block = ONE contiguous O_DIRECT read (SPANN's design). A doc in K blocks is
//! physically duplicated K times (the honest storage/dedup cost).
//!
//! On-disk file (`inline_postings.bin`), page-aligned so each block = 1 read:
//! ```
//!   [header, padded to 4096]:
//!       u64 magic = 0x53_49_49_4E_4C_49_4E_30  ("SIINLIN0")
//!       u64 n_blocks
//!       u64 page_size (4096)
//!   then for each block b (in directory order), starting at a 4096-aligned offset:
//!       u32 n_docs
//!       repeat n_docs times (doc-contiguous):
//!           u32 doc_id
//!           u32 nnz
//!           nnz * u16 component
//!           nnz * f16 value
//!       (zero-padded to the next 4096 boundary)
//! ```
//! The RAM-side directory maps (pl_idx, block_id) -> (byte_offset, byte_len,
//! page_count). It is tiny (~16 B/block) and is what a deployed system would keep
//! resident (the SII summaries already live in RAM; this is the same order).

use std::io::{Result as IoResult, Write};
use std::os::unix::io::AsRawFd;

pub const INLINE_PAGE: usize = 4096;
const INLINE_MAGIC: u64 = 0x5349_494E_4C49_4E30; // "SIINLIN0"

/// RAM-resident directory: one entry per (pl, block), in build order.
#[derive(Clone)]
pub struct BlockLoc {
    pub pl_idx: u32,
    pub block_id: u32,
    pub byte_off: u64, // 4096-aligned
    pub page_count: u32,
    pub n_docs: u32,
}

pub struct InlineDirectory {
    /// key = (pl_idx, block_id) packed as u64 -> index into `locs`.
    map: rustc_hash::FxHashMap<u64, u32>,
    pub locs: Vec<BlockLoc>,
    pub total_bytes: u64,
}

#[inline]
fn key(pl: usize, block: usize) -> u64 {
    ((pl as u64) << 32) | (block as u64)
}

impl InlineDirectory {
    #[inline]
    pub fn get(&self, pl: usize, block: usize) -> Option<&BlockLoc> {
        self.map.get(&key(pl, block)).map(|&i| &self.locs[i as usize])
    }

    /// Reconstruct from persisted locs (rebuilds the (pl,block)->idx map).
    pub fn from_locs(locs: Vec<BlockLoc>, total_bytes: u64) -> Self {
        let mut map = rustc_hash::FxHashMap::default();
        for (i, l) in locs.iter().enumerate() {
            map.insert(key(l.pl_idx as usize, l.block_id as usize), i as u32);
        }
        InlineDirectory { map, locs, total_bytes }
    }
}

/// One doc parsed out of an inline block record.
pub struct InlineDoc<'a> {
    pub doc_id: u32,
    pub components: &'a [u16],
    pub values: &'a [half::f16],
}

// ── Builder ────────────────────────────────────────────────────────────────

/// Build the inline file + directory from a loaded SII index and its mmap FI.
/// `fetch_doc(range) -> (doc_id, comps, vals)` supplies each doc's full vector.
pub fn build_inline<F>(
    out_path: &str,
    n_pls: usize,
    block_ranges: impl Fn(usize) -> Vec<(usize, Vec<std::ops::Range<usize>>)>, // pl -> [(block_id, ranges)]
    mut fetch_doc: F,
) -> IoResult<InlineDirectory>
where
    F: FnMut(&std::ops::Range<usize>) -> (u32, Vec<u16>, Vec<half::f16>),
{
    let mut file = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(out_path)?);
    let mut locs: Vec<BlockLoc> = Vec::new();
    let mut map = rustc_hash::FxHashMap::default();

    // Header (padded to one page).
    let mut header = vec![0u8; INLINE_PAGE];
    header[0..8].copy_from_slice(&INLINE_MAGIC.to_le_bytes());
    header[16..24].copy_from_slice(&(INLINE_PAGE as u64).to_le_bytes());
    // n_blocks patched after (written into header[8..16]) — we re-open at end.
    file.write_all(&header)?;
    let mut cursor: u64 = INLINE_PAGE as u64;

    let mut scratch: Vec<u8> = Vec::with_capacity(1 << 16);
    for pl in 0..n_pls {
        for (block_id, ranges) in block_ranges(pl) {
            scratch.clear();
            scratch.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
            for r in &ranges {
                let (doc_id, comps, vals) = fetch_doc(r);
                debug_assert_eq!(comps.len(), vals.len());
                scratch.extend_from_slice(&doc_id.to_le_bytes());
                scratch.extend_from_slice(&(comps.len() as u32).to_le_bytes());
                for &c in &comps {
                    scratch.extend_from_slice(&c.to_le_bytes());
                }
                for &v in &vals {
                    scratch.extend_from_slice(&v.to_le_bytes());
                }
            }
            let rec_len = scratch.len();
            let page_count = rec_len.div_ceil(INLINE_PAGE);
            let padded = page_count * INLINE_PAGE;
            scratch.resize(padded, 0u8); // zero-pad to page boundary
            file.write_all(&scratch)?;

            let idx = locs.len() as u32;
            map.insert(key(pl, block_id), idx);
            locs.push(BlockLoc {
                pl_idx: pl as u32,
                block_id: block_id as u32,
                byte_off: cursor,
                page_count: page_count as u32,
                n_docs: ranges.len() as u32,
            });
            cursor += padded as u64;
        }
    }
    file.flush()?;
    drop(file);

    // Patch n_blocks into the header.
    {
        use std::io::{Seek, SeekFrom};
        let mut f = std::fs::OpenOptions::new().write(true).open(out_path)?;
        f.seek(SeekFrom::Start(8))?;
        f.write_all(&(locs.len() as u64).to_le_bytes())?;
        f.flush()?;
    }

    Ok(InlineDirectory { map, locs, total_bytes: cursor })
}

// ── O_DIRECT reader (reuses the AlignedBuf/pread pattern from DiskKnn) ───────

/// Page-aligned heap buffer for O_DIRECT (addr/len/offset must be 4096-aligned).
pub struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    len: usize,
}
impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len.max(INLINE_PAGE), INLINE_PAGE).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) };
        assert!(!ptr.is_null(), "aligned alloc failed for {len}");
        Self { ptr, layout, len: len.max(INLINE_PAGE) }
    }
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

pub struct InlineReader {
    file: std::fs::File, // opened O_DIRECT
    pub directory: InlineDirectory,
}

impl InlineReader {
    /// Open the inline file with O_DIRECT (true cold reads, bypasses page cache).
    pub fn open(path: &str, directory: InlineDirectory) -> IoResult<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Ok(Self { file, directory })
    }

    /// Evict the whole file from page cache (true cold between queries).
    pub fn evict_all(&self) {
        let fd = self.file.as_raw_fd();
        unsafe {
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }

    /// Read ONE block's contiguous record via a single page-aligned O_DIRECT pread,
    /// invoking `f(doc)` for each inlined doc. Returns bytes read (page-multiple).
    /// This is the inline arm's per-block cost: 1 read, `page_count` pages.
    pub fn read_block<F: FnMut(InlineDoc<'_>)>(&self, loc: &BlockLoc, buf: &mut AlignedBuf, mut f: F) -> usize {
        let nbytes = loc.page_count as usize * INLINE_PAGE;
        let fd = self.file.as_raw_fd();
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                nbytes,
                loc.byte_off as libc::off_t,
            )
        };
        assert!(n >= 0, "inline O_DIRECT pread failed off {} len {}: {}",
            loc.byte_off, nbytes, std::io::Error::last_os_error());
        // Parse the record.
        let data = buf.as_slice();
        let mut p = 0usize;
        let n_docs = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        for _ in 0..n_docs {
            let doc_id = u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
            p += 4;
            let nnz = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let comp_bytes = nnz * 2;
            let comps = unsafe {
                std::slice::from_raw_parts(data[p..].as_ptr() as *const u16, nnz)
            };
            p += comp_bytes;
            let vals = unsafe {
                std::slice::from_raw_parts(data[p..].as_ptr() as *const half::f16, nnz)
            };
            p += nnz * 2;
            f(InlineDoc { doc_id, components: comps, values: vals });
        }
        nbytes
    }
}

// ── Fair scattered-FI O_DIRECT baseline reader ──────────────────────────────
//
// Reads the SAME flat forward_index_v2.flat as the mmap path, but via O_DIRECT
// preads (identical API to the inline arm — the ONLY difference is layout).
// FI layout: [u64 total_nnz][components: total_nnz*u16][values: total_nnz*f16].
// A doc with element-range r touches bytes [8 + r.start*2, 8 + r.end*2) in the
// components region and [val_off + r.start*2, val_off + r.end*2) in the values
// region, val_off = 8 + total_nnz*2. Scattered because docs are in doc-id order.

pub struct ScatteredDirectReader {
    file: std::fs::File, // O_DIRECT
    pub total_nnz: u64,
    pub file_bytes: u64,
}

impl ScatteredDirectReader {
    pub fn open(path: &str) -> IoResult<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        // Read the 8-byte header (total_nnz) via a normal handle first.
        let total_nnz = {
            use std::io::Read;
            let mut f = std::fs::File::open(path)?;
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            u64::from_le_bytes(b)
        };
        let file_bytes = std::fs::metadata(path)?.len();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Ok(Self { file, total_nnz, file_bytes })
    }

    pub fn evict_all(&self) {
        let fd = self.file.as_raw_fd();
        unsafe {
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }

    /// Score a deduped, offset-sorted set of doc ranges with `lookup`, reading the
    /// two FI regions via coalesced page-run O_DIRECT preads. Returns (scores, pages_read, reads_issued).
    /// `scores[i]` corresponds to `ranges[i]`. Mirrors dot_with_lookup math exactly.
    pub fn score_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        lookup: &[f32],
        buf_pool: &mut Vec<AlignedBuf>,
    ) -> (Vec<f32>, usize, usize) {
        let _ = buf_pool;
        if ranges.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let val_off = 8 + self.total_nnz as usize * 2;
        // Build page set for both regions, coalesce into runs, one pread per run.
        let mut pages: Vec<usize> = Vec::with_capacity(ranges.len() * 4);
        for r in ranges {
            for region_base in [8usize, val_off] {
                let b0 = region_base + r.start * 2;
                let b1 = region_base + r.end * 2;
                if b1 <= b0 { continue; }
                let p0 = b0 / INLINE_PAGE;
                let p1 = (b1 - 1) / INLINE_PAGE;
                for p in p0..=p1 { pages.push(p); }
            }
        }
        pages.sort_unstable();
        pages.dedup();
        // coalesce contiguous pages into runs
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &p in &pages {
            match runs.last_mut() {
                Some((s, c)) if *s + *c == p => *c += 1,
                _ => runs.push((p, 1)),
            }
        }
        let file_pages = self.file_bytes as usize / INLINE_PAGE;
        let mut buffers: Vec<(usize, AlignedBuf)> = Vec::with_capacity(runs.len());
        let fd = self.file.as_raw_fd();
        let mut pages_read = 0usize;
        for (pstart, mut pcount) in runs {
            // clamp last run to file end (O_DIRECT rejects reads past EOF unless aligned;
            // file is page-padded so full pages are safe, but guard anyway)
            if pstart + pcount > file_pages { pcount = file_pages - pstart; }
            if pcount == 0 { continue; }
            let nbytes = pcount * INLINE_PAGE;
            let mut buf = AlignedBuf::new(nbytes);
            let n = unsafe {
                libc::pread(fd, buf.as_mut_ptr() as *mut libc::c_void, nbytes, (pstart * INLINE_PAGE) as libc::off_t)
            };
            assert!(n >= 0, "scattered O_DIRECT pread failed off {} len {}: {}",
                pstart * INLINE_PAGE, nbytes, std::io::Error::last_os_error());
            pages_read += pcount;
            buffers.push((pstart, buf));
        }
        let reads_issued = buffers.len();
        // Resolve each doc's bytes from whichever buffer(s) hold its pages, score.
        let find = |byte: usize, cnt: usize, buffers: &[(usize, AlignedBuf)]| -> Vec<u8> {
            // copy `cnt` bytes starting at absolute `byte` out of the covering run(s)
            let mut out = vec![0u8; cnt];
            let mut done = 0usize;
            while done < cnt {
                let cur = byte + done;
                let pg = cur / INLINE_PAGE;
                let (ps, b) = buffers.iter().find(|(ps, b)| *ps <= pg && pg < *ps + b.len / INLINE_PAGE)
                    .expect("byte not covered by any run");
                let local = cur - ps * INLINE_PAGE;
                let avail = b.len - local;
                let take = (cnt - done).min(avail);
                out[done..done + take].copy_from_slice(&b.as_slice()[local..local + take]);
                done += take;
            }
            out
        };
        let mut scores = Vec::with_capacity(ranges.len());
        for r in ranges {
            let nnz = r.end - r.start;
            let comp_bytes = find(8 + r.start * 2, nnz * 2, &buffers);
            let val_bytes = find(val_off + r.start * 2, nnz * 2, &buffers);
            let comps = unsafe { std::slice::from_raw_parts(comp_bytes.as_ptr() as *const u16, nnz) };
            let vals = unsafe { std::slice::from_raw_parts(val_bytes.as_ptr() as *const half::f16, nnz) };
            let mut score = 0.0f32;
            for (&c, &v) in comps.iter().zip(vals.iter()) {
                let qv = unsafe { *lookup.get_unchecked(c as usize) };
                if qv != 0.0 { score += half::f16::to_f32(v) * qv; }
            }
            scores.push(score);
        }
        (scores, pages_read, reads_issued)
    }
}

// ── Fair scattered-FI O_DIRECT baseline, INTERLEAVED V2 layout (Fix-A) ───────
//
// The V1 reader above splits comps/vals into two regions ~2GB apart, so each doc
// touches TWO page regions — that split→interleaved axis is a FREE FI-layout fix
// unrelated to inlining and would confound the inline-vs-scattered comparison.
// This V2 reader stores each doc's bytes CONTIGUOUSLY (4B/nnz: nnz*u16 comps then
// nnz*f16 vals, per doc), matching MmapForwardIndexV2. Headline baseline = this.
// File layout: [u32 magic][u64 n_docs][u64 total_nnz][(n_docs+1)*u64 offsets][data].

pub struct ScatteredDirectReaderV2 {
    file: std::fs::File, // O_DIRECT
    pub data_byte_offset: usize,
    pub file_bytes: u64,
}

impl ScatteredDirectReaderV2 {
    pub fn open(path: &str) -> IoResult<Self> {
        use std::io::Read;
        use std::os::unix::fs::OpenOptionsExt;
        let (n_docs, _total_nnz) = {
            let mut f = std::fs::File::open(path)?;
            let mut hdr = [0u8; 20];
            f.read_exact(&mut hdr)?;
            let n_docs = u64::from_le_bytes(hdr[4..12].try_into().unwrap());
            let total_nnz = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
            (n_docs, total_nnz)
        };
        let data_byte_offset = 20 + (n_docs as usize + 1) * 8;
        let file_bytes = std::fs::metadata(path)?.len();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Ok(Self { file, data_byte_offset, file_bytes })
    }

    pub fn evict_all(&self) {
        let fd = self.file.as_raw_fd();
        unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED); }
    }

    /// Score deduped+offset-sorted ranges via coalesced page-run O_DIRECT preads.
    /// Each doc's bytes are ONE contiguous span [data_off + start*4, + nnz*4).
    pub fn score_ranges(&self, ranges: &[std::ops::Range<usize>], lookup: &[f32]) -> (Vec<f32>, usize, usize) {
        if ranges.is_empty() { return (Vec::new(), 0, 0); }
        let d0 = self.data_byte_offset;
        let mut pages: Vec<usize> = Vec::with_capacity(ranges.len() * 2);
        for r in ranges {
            let b0 = d0 + r.start * 4;
            let b1 = d0 + r.end * 4;
            if b1 <= b0 { continue; }
            let p0 = b0 / INLINE_PAGE;
            let p1 = (b1 - 1) / INLINE_PAGE;
            for p in p0..=p1 { pages.push(p); }
        }
        pages.sort_unstable();
        pages.dedup();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &p in &pages {
            match runs.last_mut() {
                Some((s, c)) if *s + *c == p => *c += 1,
                _ => runs.push((p, 1)),
            }
        }
        let file_pages = self.file_bytes as usize / INLINE_PAGE;
        let fd = self.file.as_raw_fd();
        let mut buffers: Vec<(usize, AlignedBuf)> = Vec::with_capacity(runs.len());
        let mut pages_read = 0usize;
        for (pstart, mut pcount) in runs {
            if pstart + pcount > file_pages { pcount = file_pages - pstart; }
            if pcount == 0 { continue; }
            let nbytes = pcount * INLINE_PAGE;
            let mut buf = AlignedBuf::new(nbytes);
            let n = unsafe {
                libc::pread(fd, buf.as_mut_ptr() as *mut libc::c_void, nbytes, (pstart * INLINE_PAGE) as libc::off_t)
            };
            assert!(n as usize == nbytes || (pstart + pcount) == file_pages,
                "V2 short read: got {} want {} at page {}", n, nbytes, pstart);
            pages_read += pcount;
            buffers.push((pstart, buf));
        }
        let reads_issued = buffers.len();
        // binary-search run lookup (symmetric CPU discipline, no linear scan)
        let starts: Vec<usize> = buffers.iter().map(|(s, _)| *s).collect();
        let mut scores = Vec::with_capacity(ranges.len());
        for r in ranges {
            let nnz = r.end - r.start;
            let byte = d0 + r.start * 4;
            let pg = byte / INLINE_PAGE;
            let bi = match starts.binary_search(&pg) { Ok(i) => i, Err(i) => i - 1 };
            let (ps, buf) = &buffers[bi];
            let local = byte - ps * INLINE_PAGE;
            let sl = &buf.as_slice()[local..local + nnz * 4];
            let comps = unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u16, nnz) };
            let vals = unsafe { std::slice::from_raw_parts(sl[nnz * 2..].as_ptr() as *const half::f16, nnz) };
            let mut score = 0.0f32;
            for (&c, &v) in comps.iter().zip(vals.iter()) {
                let qv = unsafe { *lookup.get_unchecked(c as usize) };
                if qv != 0.0 { score += half::f16::to_f32(v) * qv; }
            }
            scores.push(score);
        }
        (scores, pages_read, reads_issued)
    }
}
