# IVF dynamic pruning + cluster quality — primary-source notes (for SII concentration)

## SOAR (Sun et al., Google, NeurIPS 2023; arXiv 2404.00774)
- Fixes: query q "misses" a point x when x's true score is high but the PRIMARY cluster centroid isn't probed. Decompose: ⟨q,c_π(x)⟩ = ⟨q,x⟩ − ⟨q,r⟩ where r = x − c_π(x) (primary residual). A miss happens precisely when ⟨q,r⟩ large ⇒ q aligned with r.
- Mechanism: assign each point to a SECOND cluster, but secondary loss is orthogonality-amplified residual:  ℒ(r′,r) ∝ ‖r′‖² + λ‖proj_r r′‖²  (r′ = x−c′ secondary residual; penalize r′'s component PARALLEL to r). Forces r′ ⟂ r ⇒ ⟨q,r′⟩ small exactly for the q that missed primary. "compensate for cases where other representations perform poorly."
- 2 assignments/point. Overhead 7.7–17.3% index size. KMR gains 3–4× at 95% recall on billion-scale.

## ScaNN anisotropic VQ (Guo et al., ICML 2020; arXiv 1908.10396)
- Score-aware loss: ℓ = h∥·‖r∥‖² + h⊥·‖r⊥‖² ; r∥ = ⟨(x−x̃),x⟩x/‖x‖² (parallel to DATAPOINT), r⊥ = (x−x̃) − r∥.
- Thm 3.3: for w(t)=0 (t<0), nondecreasing (t≥0): h∥ ≥ h⊥. Threshold weight η/(d−1) → (T/‖x‖)²/(1−(T/‖x‖)²) — parallel weight dominates as d grows.
- ASSIGNMENT CHANGES: x̃ = argmin_c ℓ(x, c) — assigns to centroid minimizing weighted parallel/orthogonal loss, NOT nearest-Euclidean. Reshapes partition to preserve inner-product RANK, not reconstruction.

## SPANN three rules (Chen et al., NeurIPS 2021; DiskANN/spann.pdf p5)
- Closure assignment (eq 2): x→cluster ij iff Dist(x,c_ij) ≤ (1+ε₁)·Dist(x,c_i1). Duplicate ONLY boundary vectors (ε₁≈10 in paper... wait that's expansion). Limits capacity blow-up.
- RNG replica pruning: skip cluster ij for x if Dist(c_ij, x) > Dist(c_{ij-1}, c_ij). Picks replicas in DIVERSE directions, not redundant near-duplicate lists. "better represented by posting lists in different directions."
- Query-aware DYNAMIC pruning (eq 3): search list ij ONLY if Dist(q,c_ij) ≤ (1+ε₂)·Dist(q,c_i1). Relative threshold to the CLOSEST centroid — adapts # lists per query (Fig2: 80% queries need 6 lists, 99% need 114). ε₂ small → fewer lists, low latency at high recall.

## Synthesis vs SII (this session's findings)
- SII cost ∝ K'×block_size; pruning power = summary TIGHTNESS ([[project_cosine_clustering_worse_sii]]).
- SPANN eq(3) = relative-threshold dynamic K' — SII currently uses FIXED K' ([[project_sii_scoring_confound]]). Direct port.
- SOAR/ScaNN are MIPS-on-dense; sparse SPLADE is also dot-product/MIPS, so anisotropic + orthogonal-residual ideas MAY transfer to block-summary construction (summary = the "centroid"; tighten its upper-bound to query-relevant direction).
- SII over-fetches at BLOCK granularity (~600 docs/q, 31% corpus); SOAR's "miss = q∥residual" geometry explains WHY a block summary that's loose in the query direction forces extra block reads.
