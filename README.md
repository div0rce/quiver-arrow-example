# quiver-arrow-example

**A worked example of [Quiver](https://github.com/div0rce/quiver) SIMD kernels running directly on [Apache Arrow](https://arrow.apache.org/) buffers with zero copies.**

This is the companion integration example for Quiver, a dependency-free C++23 library of columnar
analytics kernels with runtime SIMD dispatch. The question it answers: does Quiver work beneath a
real columnar format, or only inside its own test harness? Here Arrow owns the data and Quiver runs
its kernels on Arrow's buffers through non-owning views.

```
Arrow Int64Array values buffer --(pointer, no copy)--> quiver::BatchView<int64_t>
Arrow validity bitmap          --(pointer, no copy)--> quiver::BitmapView
        compare > selection bitmap > indices > take > reduce
```

## Highlights

- **Zero-copy handoff.** Arrow validity bitmaps are LSB-first with 1 = valid, the same convention
  Quiver uses, so the interop is a pointer handoff with no adapter layer and no copies.
- **20 million rows, verified two ways.** An `arrow::Int64Array` (int64, 10% nulls) goes through a
  compare, bitmap-to-indices, take, sum pipeline. The result is checked against an independent
  scalar recompute and against the same pipeline in `arrow::compute` (`greater`, `filter`, `sum`)
  before any timing prints.
- **The real consumer path.** Quiver is pulled with CMake `FetchContent` from a released tag
  (pinned to v0.8.0), the way a downstream project would use it.
- **No "beats Arrow" claim.** One wall-clock run on one machine is printed as context only.

## Quick start

Needs CMake 3.28 or newer, a C++23 compiler, and Arrow with its compute library
(`brew install apache-arrow` / `apt install libarrow-dev libarrow-compute-dev` from the
[Arrow apt repository](https://arrow.apache.org/install/)). Quiver is fetched automatically.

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
variance-gated performance record lives in
[the ledger](https://github.com/div0rce/quiver/tree/main/ledger).

## Status

Complete as a single-file example (`src/main.cpp`). CI builds it on Ubuntu (GCC 13, Arrow from the
official apt repository) and runs it on every push and pull request; the run fails unless the Quiver
result matches both the scalar recompute and `arrow::compute`. The timings above are from one
machine (Apple M2). It pins Quiver v0.8.0.

## What this proves, and what it does not

**Proves:** Quiver operates beneath a real columnar representation. The views are non-owning, the
caller (here, Arrow) owns every buffer, and the kernels allocate nothing by design.

**Does not prove:** that Quiver "beats Arrow." The `arrow::compute` timing is context. Its kernels
allocate their output arrays and carry different generality. No like-for-like claim is made,
matching Quiver's own rule of never claiming unmeasured comparisons.

## Related

- [Quiver](https://github.com/div0rce/quiver): the library itself
- [Quiver documentation](https://div0rce.github.io/quiver/)

## License

Apache-2.0, same as Quiver.

---

Built by Moustafa Nasr · [github.com/div0rce](https://github.com/div0rce) · [linkedin.com/in/mn801](https://www.linkedin.com/in/mn801)
