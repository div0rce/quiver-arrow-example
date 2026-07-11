// Quiver beneath Apache Arrow, zero-copy: Arrow owns the columnar data, Quiver runs the kernels.
//
//   Arrow Int64Array values buffer  --(pointer, no copy)-->  quiver::BatchView<int64_t>
//   Arrow validity bitmap           --(pointer, no copy)-->  quiver::BitmapView
//   compare -> selection bitmap; bitmap -> indices; take -> compacted; reduce -> aggregate
//
// Arrow validity bitmaps are LSB-first with 1 = valid, which is exactly Quiver's convention,
// so the interop is a pointer handoff. Every Quiver output buffer below is allocated once by
// this program (Quiver itself never allocates); correctness is verified against Arrow compute
// and an independent scalar loop before any timing is printed.
#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <random>
#include <vector>

#include "quiver/quiver.h"

namespace {

constexpr std::int64_t kRows = 20'000'000;
constexpr std::int64_t kThreshold = 750;  // ~25% selectivity over uniform [0, 1000)
constexpr int kNullPercent = 10;

std::shared_ptr<arrow::Int64Array> make_column() {
  arrow::Int64Builder builder;
  (void)builder.Reserve(kRows);
  std::mt19937_64 rng(20260711);
  std::uniform_int_distribution<std::int64_t> value(0, 999);
  std::uniform_int_distribution<int> pct(0, 99);
  for (std::int64_t i = 0; i < kRows; ++i) {
    if (pct(rng) < kNullPercent) {
      builder.UnsafeAppendNull();
    } else {
      builder.UnsafeAppend(value(rng));
    }
  }
  std::shared_ptr<arrow::Int64Array> out;
  (void)builder.Finish(&out);
  return out;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main() {
  if (!arrow::compute::Initialize().ok()) {  // register the compute kernels (Arrow >= 21)
    std::printf("FAIL: arrow::compute::Initialize\n");
    return 1;
  }
  const auto col = make_column();
  std::printf("rows=%" PRId64 "  nulls=%" PRId64 "  (Arrow Int64Array)\n", col->length(),
              col->null_count());

  // --- Zero-copy views over Arrow's buffers (offset 0 for a freshly built array). ------------
  const auto* values = col->raw_values();
  const std::uint8_t* validity = col->null_bitmap_data();
  const quiver::BatchView<std::int64_t> batch{values, col->length()};
  const quiver::BitmapView valid{validity};

  // --- Caller-owned output buffers (Quiver never allocates). ---------------------------------
  const std::size_t bitmap_bytes = static_cast<std::size_t>((kRows + 7) / 8);
  std::vector<std::uint8_t> hits(bitmap_bytes);
  std::vector<std::uint32_t> indices(static_cast<std::size_t>(kRows));
  std::vector<std::int64_t> compacted(static_cast<std::size_t>(kRows));

  // --- The pipeline: compare -> selvec -> take -> sum. ----------------------------------------
  const auto t0 = std::chrono::steady_clock::now();
  const std::int64_t matched = quiver::compare_bitmap(quiver::CompareOp::kGt, batch, kThreshold,
                                                      valid, hits.data());
  const std::int64_t idx_count =
      quiver::bitmap_to_selvec(quiver::BitmapView{hits.data()}, kRows, indices.data());
  quiver::take(batch, quiver::SelVec{indices.data(), idx_count}, compacted.data());
  const std::int64_t sum = quiver::reduce_sum_wrap(
      quiver::BatchView<std::int64_t>{compacted.data(), idx_count}, quiver::BitmapView{nullptr});
  const double quiver_ms = ms_since(t0);

  // --- Correctness 1: independent scalar recompute. -------------------------------------------
  std::int64_t want_matched = 0;
  std::int64_t want_sum = 0;
  for (std::int64_t i = 0; i < kRows; ++i) {
    const bool ok = validity == nullptr || ((validity[i >> 3] >> (i & 7)) & 1u);
    if (ok && values[i] > kThreshold) {
      ++want_matched;
      want_sum += values[i];
    }
  }
  if (matched != want_matched || idx_count != want_matched || sum != want_sum) {
    std::printf("FAIL: scalar recompute disagrees (matched %" PRId64 "/%" PRId64 ", sum %" PRId64
                "/%" PRId64 ")\n",
                matched, want_matched, sum, want_sum);
    return 1;
  }

  // --- Correctness 2: Arrow compute does the same pipeline. -----------------------------------
  const auto t1 = std::chrono::steady_clock::now();
  auto gt = arrow::compute::CallFunction(
      "greater", {col, arrow::Datum(std::make_shared<arrow::Int64Scalar>(kThreshold))});
  auto filtered = arrow::compute::CallFunction("filter", {col, *gt});
  auto arrow_sum = arrow::compute::CallFunction("sum", {*filtered});
  const double arrow_ms = ms_since(t1);
  const auto arrow_sum_value =
      std::static_pointer_cast<arrow::Int64Scalar>(arrow_sum->scalar())->value;
  const std::int64_t arrow_len = filtered->make_array()->length() -
                                 filtered->make_array()->null_count();
  if (arrow_sum_value != want_sum || arrow_len != want_matched) {
    std::printf("FAIL: Arrow compute disagrees (matched %" PRId64 "/%" PRId64 ", sum %" PRId64
                "/%" PRId64 ")\n",
                arrow_len, want_matched, arrow_sum_value, want_sum);
    return 1;
  }

  std::printf("correct: matched=%" PRId64 "  sum=%" PRId64
              "  (verified vs scalar recompute AND arrow::compute)\n",
              matched, sum);
  std::printf("quiver pipeline: %.1f ms  (%.1f M rows/s; compare+selvec+take+sum; "
              "0 allocations inside the kernels)\n",
              quiver_ms, static_cast<double>(kRows) / quiver_ms / 1e3);
  std::printf("arrow::compute reference: %.1f ms  (different semantics: allocates its outputs; "
              "shown as context, not as a like-for-like benchmark)\n",
              arrow_ms);
  return 0;
}
