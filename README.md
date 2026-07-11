# quiver-arrow-example

[Quiver](https://github.com/div0rce/quiver) running beneath [Apache Arrow](https://arrow.apache.org/),
zero-copy: Arrow owns the columnar data, Quiver runs the analytical kernels directly on Arrow's
buffers.

```
Arrow Int64Array values buffer ──(pointer, no copy)──► quiver::BatchView<int64_t>
Arrow validity bitmap          ──(pointer, no copy)──► quiver::BitmapView
        compare ► selection bitmap ► indices ► take ► reduce
```

Arrow validity bitmaps are LSB-first with 1 = valid — exactly Quiver's convention — so the
interop is a pointer handoff. No adapter layer, no copies, no allocation inside the kernels.

## What it does

20 million generated rows (int64, 10% nulls) in an `arrow::Int64Array`, then a
compare → bitmap→indices → take → sum pipeline through Quiver's kernels, **verified two ways
before any timing prints**: against an independent scalar recompute, and against the same
pipeline in `arrow::compute` (`greater` → `filter` → `sum`).

## Build and run

Needs CMake ≥ 3.28, a C++23 compiler, and Arrow (`brew install apache-arrow` /
`apt install libarrow-dev`). Quiver arrives automatically via `FetchContent` from the
released tag.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/arrow_pipeline
```

Actual output (Apple M2, Arrow 25.0.0, one run):

```
rows=20000000  nulls=1999609  (Arrow Int64Array)
correct: matched=4481736  sum=3921649106  (verified vs scalar recompute AND arrow::compute)
quiver pipeline: 66.0 ms  (303.1 M rows/s; compare+selvec+take+sum; 0 allocations inside the kernels)
arrow::compute reference: 86.9 ms  (different semantics: allocates its outputs; shown as context, not as a like-for-like benchmark)
```

One machine, one run, wall-clock: indicative, not a ledger entry. Quiver's committed,
CV-gated performance record lives in [the ledger](https://github.com/div0rce/quiver/tree/main/ledger).

## What this proves — and what it does not

**Proves:** Quiver operates beneath a real columnar representation, not only inside its own test
harness. The views are non-owning; the caller (here, Arrow) owns every buffer; the kernels
allocate nothing.

**Does not prove:** that Quiver "beats Arrow." The `arrow::compute` timing is context — its
kernels allocate their output arrays and carry different generality. No like-for-like claim is
made, matching Quiver's own rule of never claiming unmeasured comparisons.

## License

Apache-2.0, same as Quiver.
