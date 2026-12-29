# blood-hnsw (`hnsw`)

Pure-[Blood](https://github.com/anomalyco/blood) (`caps: []`, zero runtime dependencies, zero FFI) SIMD `f32x8` & `i8x16.sdot` vector similarity kernels (cosine, L2, L1, inner product, SQ8) and flat-arena **HNSW** approximate nearest-neighbor graph index with zero-allocation query workspaces, SQ8+rescore search, parallel batch search, and portable Zstd binary persistence.

## Features

- **SIMD `f32x8` & `i8x16.sdot` vector kernels** — 4x-unrolled `f32x8.fma` dot product (`inner_product`, `negative_inner_product`) and squared/Euclidean distance (`l2_sq`, `l2_distance`), 2x-unrolled `f32x8` fused cosine similarity/distance (`cosine_similarity`, `cosine_distance`), Manhattan distance (`l1_distance`), L2 normalization (`normalize_vec`), and SIMD `i8x16.sdot` 8-bit dot product (`sdot_i8`) with scalar tails for arbitrary vector dimensions.
- **Flat contiguous arena HNSW index** — multi-layer navigable small-world graph (`Index`) storing vectors, layer-0 neighbor slots, and upper-layer neighbor slots in flat contiguous `Vec`s (zero nested `Vec<Vec<...>>` pointer chasing), Malkov & Yashunin (2018) Algorithm 4 heuristic neighbor selection with pruned-edge recovery, cached inverse norms for cosine search, and pluggable `.Cosine`, `.L2`, and `.InnerProduct` metrics.
- **Zero-allocation query hot path** — reusable `SearchWorkspace` with generation-stamped `visited` tracking (`O(1)` reset between queries, no `memset`), in-place heapsort, and `Index.search_with` verified at zero heap allocations via `@budget(max_heap_allocs: 0)`. Insertion reuses an embedded generation-stamped workspace and scratch buffers to avoid per-insert `O(n)` allocation/zeroing.
- **Tombstone deletion & filtered search** — `Index.mark_deleted` / `Index.is_deleted` skip deleted vectors in search results (while keeping them traversable as graph routing hops), and `Index.search_filtered` / `search_filtered_with_ef` / `search_filtered_with` restrict results to an external doc-id allowlist.
- **SQ8 (`i8`) scalar quantization & rescoring** — symmetric `Quantizer` (`quantize_sq8`, `quantize_sq8_into`, `sdot_i8`) and `Sq8Index` for 4x smaller cache-friendly `i8` graph traversal with optional exact `f32` rescoring (also zero-allocation via `Sq8Index.search_with`).
- **Parallel batch search** — `Index.search_batch` and `Index.search_batch_with_ef` (`needs { std.tasks.Tasks }`) using `std.tasks.par_map_dynamic` with per-tile `SearchWorkspace` reuse.
- **Portable Zstd persistence** — compact `Index.to_bytes` / `Index.from_bytes` binary serialization (`"HNSZ"` -> `"HNSW"` v2 with tombstone table; legacy v1 payloads decode with all nodes alive) using Blood's standard library `std.compress.zstd`, with strict bounds checking and typed `hnsw.Error` failures on corrupt or truncated payloads.
- **Vector text & packed-blob codecs** — parse/format `"[0.1, 0.2, 0.3]"` float vector literals and roundtrip packed little-endian `f32` byte buffers (`parse_vec_f32`, `format_vec_f32`, `encode_vec_blob`, `parse_vec_blob`).
- **Pure Blood** — `caps: []`, zero runtime dependencies, no `unsafe`, no FFI.

## Installation

Add `hnsw` to your Blood package (targets Blood `v0.0.26`):

```sh
blood pkg add --name hnsw github:adonm/blood-hnsw@v0.2.0
```

Or add the dependency directly in `package.blood`:

```blood
deps: [Dep { name: "hnsw", source: .Git { url: "https://github.com/adonm/blood-hnsw.git", tag: "v0.2.0" } }]
```

## Usage

### SIMD vector similarity & distance kernels

```blood
let a: Vec<f32> = [1.0, 0.0, 2.0, -1.0, 0.5]
let b: Vec<f32> = [0.5, 0.5, 1.5, -0.5, 1.0]

let sim = hnsw.cosine_similarity(a, b)
let cos_d = hnsw.cosine_distance(a, b)
let l2 = hnsw.l2_distance(a, b)
let l2s = hnsw.l2_sq(a, b)
let l1 = hnsw.l1_distance(a, b)
let dot = hnsw.inner_product(a, b)
let unit = hnsw.normalize_vec(a)
```

### Build and query an HNSW index (with zero-allocation workspace)

```blood
let idx = hnsw.Index.new(hnsw.Config {
    dim: 4
    metric: .Cosine
    m: 16
    ef_construction: 64
    ef_search: 32
})

idx.insert(101, [1.0, 0.0, 0.0, 0.0])?
idx.insert(102, [0.9, 0.1, 0.0, 0.0])?
idx.insert(103, [0.0, 1.0, 0.0, 0.0])?

let hits = idx.search([0.95, 0.05, 0.0, 0.0], 2)
// `hits` is sorted closest first: `hits[0].doc_id`, `hits[0].distance`

// Reuse a workspace for zero-allocation steady-state queries
let ws = idx.workspace(64)
let out: Vec<hnsw.Hit> = Vec.with_capacity(2)
idx.search_with([0.95, 0.05, 0.0, 0.0], 2, 64, mut ws, mut out)

// Tombstone deletion and doc-id allowlist filtered search
idx.mark_deleted(102)
let alive_hits = idx.search([0.95, 0.05, 0.0, 0.0], 2)
let allowed: Vec<u64> = [101, 103]
let filtered = idx.search_filtered([0.95, 0.05, 0.0, 0.0], 2, allowed.view_of())
```

### SQ8 (`i8`) quantized search with exact `f32` rescoring

```blood
let sq8 = hnsw.Sq8Index.from_index(move idx)
let sq8_hits = sq8.search([0.95, 0.05, 0.0, 0.0], 2)
let idx = hnsw.Sq8Index.into_index(move sq8)
```

### Parallel batch search

```blood
provide { std.tasks.PoolTasks } {
    let batch = idx.search_batch(queries, 10)
}
```

### Serialize and restore with Zstd binary persistence

```blood
let blob = idx.to_bytes()
let restored = hnsw.Index.from_bytes(blob)?
let hits = restored.search_with_ef([0.95, 0.05, 0.0, 0.0], 2, 64)
```

## Public API (`namespace hnsw`)

| Symbol | Signature | Description |
|---|---|---|
| `Error` | `@derive(Eq, Show) pub enum Error { DimensionMismatch { expected: u64, got: u64 }, InvalidIndex { message: str } }` | Typed dimension mismatch and decode error |
| `Error.message` | `(e: Error) -> str` | Human-readable error message |
| `Metric` | `@derive(Copy, Eq, Show) pub enum Metric { Cosine, L2, InnerProduct }` | Distance metric for HNSW indexing and search |
| `Config` | `@derive(Copy, Eq, Show) pub struct Config { dim, metric, m, ef_construction, ef_search }` | HNSW graph construction and search parameters |
| `Hit` | `@derive(Copy, Show) pub struct Hit { pub doc_id: u64, pub distance: f64 }` | Nearest-neighbor search result |
| `SearchWorkspace` | `pub struct SearchWorkspace` | Reusable O(1)-reset scratch buffers for zero-allocation search |
| `SearchWorkspace.new` | `(num_nodes: u64, ef_search: u64) -> SearchWorkspace` | Pre-size a workspace for `num_nodes` and `ef_search` |
| `Index` | `pub struct Index` | Pure-Blood flat-arena HNSW ANN graph index |
| `Index.new` | `(config: Config) -> Index` | Create an empty index |
| `Index.len` | `(idx: Index) -> u64` | Number of indexed vectors |
| `Index.is_empty` | `(idx: Index) -> bool` | `true` when the index contains no vectors |
| `Index.insert` | `(mut idx: Index, doc_id: u64, vec: [f32]) fails { Error }` | Insert a document vector into the graph |
| `Index.mark_deleted` | `(mut idx: Index, doc_id: u64) -> bool` | Tombstone-delete all nodes with external `doc_id` |
| `Index.is_deleted` | `(idx: Index, doc_id: u64) -> bool` | `true` when any node with external `doc_id` is tombstone-deleted |
| `Index.workspace` | `(idx: Index, ef_search: u64) -> SearchWorkspace` | Create a pre-sized `SearchWorkspace` for `idx` |
| `Index.search` | `(idx: Index, query: [f32], k: u64) -> Vec<Hit>` | Return up to `k` nearest neighbors sorted closest first |
| `Index.search_with_ef` | `(idx: Index, query: [f32], k: u64, ef_search: u64) -> Vec<Hit>` | Search with a per-query `ef_search` beam width |
| `Index.search_with` | `(idx: Index, query: [f32], k: u64, ef_search: u64, mut ws: SearchWorkspace, mut out: Vec<Hit>)` | Zero-allocation steady-state search reusing `ws` and `out` |
| `Index.search_filtered` | `(idx: Index, query: [f32], k: u64, allowed_doc_ids: [u64]) -> Vec<Hit>` | Search restricted to an external doc-id allowlist |
| `Index.search_filtered_with_ef` | `(idx: Index, query: [f32], k: u64, ef_search: u64, allowed_doc_ids: [u64]) -> Vec<Hit>` | Allowlist-filtered search with per-query `ef_search` |
| `Index.search_filtered_with` | `(idx: Index, query: [f32], k: u64, ef_search: u64, allowed_doc_ids: [u64], mut ws: SearchWorkspace, mut out: Vec<Hit>)` | Filtered search reusing `ws` and `out` |
| `Index.search_batch` | `(idx: Index, queries: [Vec<f32>], k: u64) -> Vec<Vec<Hit>> needs { std.tasks.Tasks }` | Parallel batch search via `std.tasks.par_map_dynamic` |
| `Index.search_batch_with_ef` | `(idx: Index, queries: [Vec<f32>], k: u64, ef_search: u64) -> Vec<Vec<Hit>> needs { std.tasks.Tasks }` | Parallel batch search with per-batch `ef_search` |
| `Index.to_bytes` | `(idx: Index) -> Vec<u8>` | Serialize index (v2 incl. tombstones) to a Zstd-compressed `"HNSZ"` payload |
| `Index.from_bytes` | `(bytes: [u8]) -> Index fails { Error }` | Deserialize and validate an `"HNSZ"` v2 or legacy v1 payload |
| `Quantizer` | `@derive(Copy, Show) pub struct Quantizer { pub scale: f32, pub inv_scale: f32 }` | Symmetric SQ8 (`i8`) scalar quantizer |
| `Quantizer.from_max_abs` | `(max_abs: f32) -> Quantizer` | Build a quantizer from max absolute value |
| `Quantizer.from_slice` | `(v: [f32]) -> Quantizer` | Fit a quantizer to `v` using SIMD `f32x8` max-abs |
| `Quantizer.encode` / `encode_into` | `(q: Quantizer, v: [f32]) -> Vec<i8>` / `(q, v, mut out: Vec<i8>)` | Quantize `f32` slice into `[-127, 127]` `i8` codes |
| `Quantizer.decode` | `(q: Quantizer, v: [i8]) -> Vec<f32>` | Dequantize `i8` codes back to `f32` |
| `quantize_sq8` / `quantize_sq8_into` | `(v: [f32]) -> (Quantizer, Vec<i8>)` / `(v, mut out: Vec<i8>) -> Quantizer` | One-shot fit + encode helpers |
| `sdot_i8` | `(a: [i8], b: [i8]) -> i32` | SIMD `i8x16.sdot` signed 8-bit dot product |
| `Sq8Index` | `pub struct Sq8Index` | SQ8-accelerated HNSW index with exact `f32` rescoring |
| `Sq8Index.new` / `from_index` / `into_index` | `(config)` / `(move idx)` / `(move sq8) -> Index` | Construct, wrap, or unwrap an `Sq8Index` |
| `Sq8Index.len` / `is_empty` / `insert` / `workspace` / `mark_deleted` / `is_deleted` | Mirrors `Index` | Size inspection, insertion, tombstones, and pre-sized workspace |
| `Sq8Index.search` / `search_with_rescore` / `search_with` | SQ8 traversal + exact `f32` rescoring (`search_with` is zero-alloc) | Cache-friendly quantized search with exact reranking |
| `distance` | `(metric: Metric, a: [f32], b: [f32]) -> f64` | Dispatch minimization distance for `metric` |
| `cosine_similarity` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x8` cosine similarity in `[-1.0, 1.0]` |
| `cosine_distance` | `(a: [f32], b: [f32]) -> f64` | Cosine distance (`1.0 - cosine_similarity(a, b)`) |
| `l2_sq` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x8` squared Euclidean distance |
| `l2_distance` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x8` Euclidean (L2) distance |
| `l1_distance` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x8` Manhattan (L1) distance |
| `inner_product` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x8` dot product |
| `negative_inner_product` | `(a: [f32], b: [f32]) -> f64` | Negated dot product for minimization |
| `normalize_vec` | `(v: [f32]) -> Vec<f32>` | SIMD `f32x8` unit L2 normalization |
| `parse_vec_f32` | `(s: str) -> Option<Vec<f32>>` | Parse `"[v0, v1, ...]"` float literal |
| `format_vec_f32` | `(v: [f32]) -> str` | Format `f32` slice as `"[v0, v1, ...]"` |
| `encode_vec_blob` | `(v: [f32]) -> Vec<u8>` | Pack `f32` slice as little-endian bytes |
| `parse_vec_blob` | `(b: [u8]) -> Vec<f32>` | Unpack little-endian `f32` byte slice |

## Development

```sh
blood pkg fetch
blood check --all-errors
blood lint hnsw
blood test
blood bench
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
