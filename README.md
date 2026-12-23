# blood-hnsw (`hnsw`)

Pure-[Blood](https://github.com/anomalyco/blood) (`caps: []`, zero runtime dependencies, zero FFI) SIMD `f32x4` vector similarity kernels (cosine, L2, L1, inner product) and **HNSW** approximate nearest-neighbor graph index with portable Zstd binary persistence.

## Features

- **SIMD `f32x4` vector kernels** — 8-wide unrolled FMA dot product (`inner_product`, `negative_inner_product`) and Euclidean distance (`l2_distance`), single-pass fused cosine similarity/distance (`cosine_similarity`, `cosine_distance`), Manhattan distance (`l1_distance`), and SIMD L2 normalization (`normalize_vec`) with scalar tails for arbitrary vector dimensions.
- **HNSW approximate nearest-neighbor index** — multi-layer navigable small-world graph (`Index`) with heuristic neighbor selection (`M`, `ef_construction`, `ef_search`), deterministic level assignment, per-query `ef_search` override (`search_with_ef`), and pluggable `.Cosine`, `.L2`, and `.InnerProduct` metrics.
- **Portable Zstd persistence** — compact `Index.to_bytes` / `Index.from_bytes` binary serialization (`"HNSZ"` -> `"HNSW"` v1) using Blood's standard library `std.compress.zstd`, with strict bounds checking and typed `hnsw.Error` failures on corrupt or truncated payloads.
- **Vector text & packed-blob codecs** — parse/format `"[0.1, 0.2, 0.3]"` float vector literals and roundtrip packed little-endian `f32` byte buffers (`parse_vec_f32`, `format_vec_f32`, `encode_vec_blob`, `parse_vec_blob`).
- **Pure Blood** — `caps: []`, zero runtime dependencies, no `unsafe`, no FFI.

## Installation

Add `hnsw` to your Blood package (targets Blood `v0.0.19`):

```sh
blood pkg add --name hnsw github:adonm/blood-hnsw@v0.1.0
```

Or add the dependency directly in `package.blood`:

```blood
deps: [Dep { name: "hnsw", source: .Git { url: "https://github.com/adonm/blood-hnsw.git", tag: "v0.1.0" } }]
```

## Usage

### SIMD vector similarity & distance kernels

```blood
let a: Vec<f32> = [1.0, 0.0, 2.0, -1.0, 0.5]
let b: Vec<f32> = [0.5, 0.5, 1.5, -0.5, 1.0]

let sim = hnsw.cosine_similarity(a, b)
let cos_d = hnsw.cosine_distance(a, b)
let l2 = hnsw.l2_distance(a, b)
let l1 = hnsw.l1_distance(a, b)
let dot = hnsw.inner_product(a, b)
let unit = hnsw.normalize_vec(a)
```

### Build and query an HNSW index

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
| `Index` | `pub struct Index` | Pure-Blood HNSW ANN graph index |
| `Index.new` | `(config: Config) -> Index` | Create an empty index |
| `Index.len` | `(idx: Index) -> u64` | Number of indexed vectors |
| `Index.is_empty` | `(idx: Index) -> bool` | `true` when the index contains no vectors |
| `Index.insert` | `(mut idx: Index, doc_id: u64, vec: [f32]) fails { Error }` | Insert a document vector into the graph |
| `Index.search` | `(idx: Index, query: [f32], k: u64) -> Vec<Hit>` | Return up to `k` nearest neighbors sorted closest first |
| `Index.search_with_ef` | `(idx: Index, query: [f32], k: u64, ef_search: u64) -> Vec<Hit>` | Search with a per-query `ef_search` beam width |
| `Index.to_bytes` | `(idx: Index) -> Vec<u8>` | Serialize index to a Zstd-compressed `"HNSZ"` payload |
| `Index.from_bytes` | `(bytes: [u8]) -> Index fails { Error }` | Deserialize and validate an `"HNSZ"` payload |
| `distance` | `(metric: Metric, a: [f32], b: [f32]) -> f64` | Dispatch minimization distance for `metric` |
| `cosine_similarity` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x4` cosine similarity in `[-1.0, 1.0]` |
| `cosine_distance` | `(a: [f32], b: [f32]) -> f64` | Cosine distance (`1.0 - cosine_similarity(a, b)`) |
| `l2_distance` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x4` Euclidean (L2) distance |
| `l1_distance` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x4` Manhattan (L1) distance |
| `inner_product` | `(a: [f32], b: [f32]) -> f64` | SIMD `f32x4` dot product |
| `negative_inner_product` | `(a: [f32], b: [f32]) -> f64` | Negated dot product for minimization |
| `normalize_vec` | `(v: [f32]) -> Vec<f32>` | SIMD `f32x4` unit L2 normalization |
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
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
