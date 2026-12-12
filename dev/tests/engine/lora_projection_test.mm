// LoRA updates of projections (ops::ProjectionLora) through ops::Linear, and the adapter that attaches them
// (model/LoraAdapter.hpp).
// - update: every plan of an updated projection writes what the same plan writes without the update, plus B (A x):
//   each output within the two runs' bf16 rounding and the rounding of t = A x of the fp64 sum, and the outputs
//   together on a line of slope one through the fp64 corrections. On the staged decode tile at every K split and
//   epilogue, in one row group and in two, whose tile adds the update to its sums; on the register tile and on the prefill tiles, bf16 and int8,
//   whose sums a kernel after them corrects, a chunk whose last tile of rows is not whole included; a fused
//   projection of three tensors, the middle one without an update; and a view of a tensor's leading rows.
// - zero: an update whose B is zero changes no bit of the staged decode tile's rows, in one row group or two.
// - SwiGLU: Linear::addSwiGlu of a gate and an up with updates writes (up + B t) silu(gate + B t) of the plain plans'
//   sums at a decode tile's rows and at a chunk's, and at a decode step's rows past one tile's, whose gate plan and
//   up plan add the updates in the staged tile's two row groups; its down's rows are the residual projection's of
//   those rows plus down's own update.
// - adapter: a PEFT checkpoint's modules become the projections' updates with the adapter's scale, each product
//   B A within bf16 rounding of the checkpoint's, in F32, F16 and BF16, at a rank padded to whole steps; the
//   weights' fingerprint and allocation count it; and a tensor that is no module's, a module without its B, of
//   another shape or rank, or of a layer that has no such projection is refused by name.
// Every run leaves the guard bands past its buffers as they were.
#include "GgufFormatReference.hpp"
#include "LinearNumerics.hpp"
#include "MoeFixture.hpp"
#include "TestBuffers.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "model/LoraAdapter.hpp"
#include "ops/Linear.hpp"
#include "ops/Lora.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::ops;
using namespace gguf_reference;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::ulpBf16;

namespace {

constexpr uint16_t kNaN = 0x7FC0;       // bf16 quiet NaN: the input of padding rows
constexpr uint16_t kUnwritten = 0xFFFF; // bf16 NaN no kernel writes: the output before a run
constexpr uint8_t kGuardByte = 0xA5;
constexpr uint64_t kGuardBytes = 256;
// Residuals of the projections' own magnitude, so that a sum's rounding stays below its correction.
constexpr float kResidualMagnitude = 4;

std::mt19937 rng(7);
int failures = 0;
int sectionFailures = 0;

void fail(const std::string &what) {
  constexpr int kShown = 8;
  if (sectionFailures++ < kShown) std::cout << "  FAIL " << what << '\n';
  ++failures;
}
void section(const std::string &what) {
  std::cout << what << (sectionFailures ? " FAIL (" + std::to_string(sectionFailures) + " failures)" : " ok") << '\n';
  sectionFailures = 0;
}

// ---------------------------------------------------------------- weights
MetalBuffer upload(MetalBackend &backend, const void *bytes, uint64_t size) {
  MetalBuffer buffer = test::sharedBuffer(backend, size);
  std::memcpy(buffer.contents(), bytes, size);
  return buffer;
}

QuantizedSegment tensor(MetalBackend &backend, Fmt f, uint32_t N, uint32_t K) {
  const std::vector<uint8_t> native = makeNative(f, N, K, rng);
  const Packed planes = repack(f, native, N, K, nullptr);
  return QuantizedSegment::planes(
      f, N, K, upload(backend, planes.w0.data(), planes.w0.size()),
      kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1.data(), planes.w1.size()) : MetalBuffer{},
      upload(backend, planes.meta.data(), planes.meta.size()));
}

Projection projection(std::vector<QuantizedSegment> segments) {
  BlockWeights blocks;
  uint32_t offset = 0;
  for (QuantizedSegment &s : segments) {
    s.columnOffset = offset;
    offset += s.outputSize;
    blocks.segments.push_back(std::move(s));
  }
  const uint32_t inputSize = blocks.segments.front().inputSize;
  return Projection(offset, inputSize, std::move(blocks));
}

// An update's values beside it: a[slot][j][k] and b[segment][n][j], bf16 values.
struct Update final {
  uint32_t rank = 0;
  std::vector<std::vector<float>> a, b;
};

std::vector<float> bf16Values(uint64_t count, float magnitude) {
  std::uniform_real_distribution<float> unit(-magnitude, magnitude);
  std::vector<float> values(count);
  for (float &v : values) v = bf16ToFloat(floatToBf16(unit(rng)));
  return values;
}
MetalBuffer bf16Buffer(MetalBackend &backend, const std::vector<float> &values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) bits[i] = floatToBf16(values[i]);
  return upload(backend, bits.data(), bits.size() * 2);
}

// Attaches an update of `rank` to `p`: a module on each segment `updated` names, of B scaled by `scale`.
Update attach(MetalBackend &backend, Projection &p, uint32_t rank, const std::vector<bool> &updated,
              float scale = 0.5f) {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  Update update{rank, {}, {}};
  ProjectionLora lora;
  lora.rank = rank;
  lora.seed = 3;
  lora.segments.resize(segments.size());
  std::vector<float> stacked;
  for (size_t index = 0; index < segments.size(); ++index) {
    update.b.emplace_back();
    if (!updated[index]) continue;
    // A of a magnitude that leaves t near one at dense inputs of a thousand values.
    update.a.push_back(bf16Values(uint64_t{rank} * p.inputSize, 0.1f));
    stacked.insert(stacked.end(), update.a.back().begin(), update.a.back().end());
    update.b.back() = bf16Values(uint64_t{segments[index].outputSize} * rank, scale);
    lora.segments[index] = {bf16Buffer(backend, update.b.back()), lora.slots++};
  }
  lora.a = QuantizedSegment::rows(GGUF_FMT_BF16, lora.slots * rank, p.inputSize, bf16Buffer(backend, stacked));
  p.lora = std::move(lora);
  return update;
}

// ---------------------------------------------------------------- reference
std::vector<float> activations(uint32_t rows, uint32_t width, float magnitude = 1.0f) {
  return bf16Values(uint64_t{rows} * width, magnitude);
}

// The fp64 correction B (A x) of each output and the bound of what the kernels' t, rounded to bf16 from an fp32 sum,
// moves it by.
struct Corrections final {
  std::vector<double> value, bound;
};
Corrections corrections(const Projection &p, const Update &update, const std::vector<float> &x, uint32_t rows) {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const uint32_t K = p.inputSize, columns = p.outputSize, rank = update.rank;
  Corrections result{std::vector<double>(uint64_t{rows} * columns, 0.0),
                     std::vector<double>(uint64_t{rows} * columns, 0.0)};
  for (size_t index = 0; index < segments.size(); ++index) {
    if (update.b[index].empty()) continue;
    const std::vector<float> &a = update.a[p.lora.segments[index].slot], &b = update.b[index];
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<double> t(rank);
      for (uint32_t j = 0; j < rank; ++j) {
        double sum = 0;
        for (uint32_t k = 0; k < K; ++k) sum += double(a[uint64_t{j} * K + k]) * x[uint64_t{r} * K + k];
        t[j] = bf16ToFloat(floatToBf16(float(sum)));
      }
      for (uint32_t n = 0; n < segments[index].outputSize; ++n) {
        double sum = 0, bound = 0;
        for (uint32_t j = 0; j < rank; ++j) {
          const double weight = b[uint64_t{n} * rank + j];
          sum += weight * t[j];
          bound += std::fabs(weight) * (ulpBf16(float(t[j])) + 1e-3 * std::fabs(t[j]));
        }
        const uint64_t at = uint64_t{r} * columns + segments[index].columnOffset + n;
        result.value[at] = sum;
        result.bound[at] = bound;
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------- running a plan
struct Guarded {
  MetalBuffer backing, view;
  uint64_t bytes = 0;
  Guarded(MetalBackend &backend, uint64_t size, uint8_t fill) : bytes(size) {
    if (!size) return;
    backing = test::sharedBuffer(backend, size + kGuardBytes);
    std::memset(backing.contents(), fill, size);
    std::memset(static_cast<uint8_t *>(backing.contents()) + size, kGuardByte, kGuardBytes);
    view = backend.view(backing, 0, size);
  }
  [[nodiscard]] bool intact() const {
    const auto *guard = static_cast<const uint8_t *>(backing.contents()) + bytes;
    return !bytes || std::all_of(guard, guard + kGuardBytes, [](uint8_t b) { return b == kGuardByte; });
  }
  [[nodiscard]] std::vector<uint16_t> halves() const {
    const auto *v = static_cast<const uint16_t *>(view.contents());
    return bytes ? std::vector<uint16_t>(v, v + bytes / 2) : std::vector<uint16_t>{};
  }
};
Guarded rowsOf(MetalBackend &backend, const std::vector<float> &x, uint32_t width, uint32_t active,
               uint32_t storage) {
  std::vector<uint16_t> rows(uint64_t{storage} * width, kNaN);
  for (uint64_t i = 0; i < uint64_t{active} * width; ++i) rows[i] = floatToBf16(x[i]);
  Guarded g(backend, rows.size() * 2, 0);
  std::memcpy(g.view.contents(), rows.data(), g.bytes);
  return g;
}

struct Scratch {
  Guarded table, sums, partials, counters, rotated, loraDown, loraRows;
  Scratch(MetalBackend &backend, LinearScratchSize size)
      : table(backend, size.input, 0), sums(backend, size.sums, 0), partials(backend, size.partials, 0),
        counters(backend, size.counters, 0), rotated(backend, size.rotated, 0xFF),
        loraDown(backend, size.loraDown, 0), loraRows(backend, size.loraRows, 0xFF) {}
  [[nodiscard]] LinearScratch bindings() const {
    return {table.view, sums.view, partials.view, counters.view, rotated.view, loraDown.view, loraRows.view};
  }
  [[nodiscard]] bool intact() const {
    return table.intact() && sums.intact() && partials.intact() && counters.intact() && rotated.intact() &&
           loraDown.intact() && loraRows.intact();
  }
};
// The scratch of `plan` over `p`: the plan's, and what the projection's shape adds for `rows` rows.
LinearScratchSize scratchSize(const Linear &linear, const LinearPlan &plan, const Projection &p, uint32_t rows) {
  LinearScratchSize size = plan.scratchSize();
  const LinearScratchSize shape = linear.scratchSize(p.shape(), rows);
  size.rotated = shape.rotated;
  size.loraDown = shape.loraDown;
  size.loraRows = shape.loraRows;
  return size;
}

// The rows [0, storage) `plan` writes of `x`, with `residual` under a residual plan.
std::vector<uint16_t> run(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
                          const std::vector<float> &x, const std::vector<float> &residual,
                          const std::string &label) {
  const LinearWorkload w = plan.workload();
  const uint32_t storage = plan.storageRows();
  const Scratch scratch(backend, scratchSize(linear, plan, p, w.rows));
  const Guarded input = rowsOf(backend, x, p.inputSize, w.rows, storage);
  const Guarded aux = rowsOf(backend, residual, p.outputSize, residual.empty() ? 0 : w.rows,
                             residual.empty() ? 0 : storage);
  const Guarded output(backend, uint64_t{storage} * p.outputSize * 2, 0xFF);
  CommandGraph graph;
  static_cast<void>(linear.add(graph,
                               {.input = input.view, .output = output.view, .residual = aux.view,
                                .scratch = scratch.bindings()},
                               p, plan));
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  if (!scratch.intact() || !input.intact() || !aux.intact() || !output.intact())
    fail(label + ": a write past a buffer");
  return output.halves();
}

// Each output of the updated run within its bound of the plain run's plus the correction, and all of them on a line
// of slope one through the corrections.
void checkUpdate(const std::vector<uint16_t> &plain, const std::vector<uint16_t> &updated, const Corrections &want,
                 const std::vector<float> &residual, uint32_t rows, uint32_t columns, const std::string &label) {
  double product = 0, square = 0;
  for (uint64_t i = 0; i < uint64_t{rows} * columns; ++i) {
    const float before = bf16ToFloat(plain[i]), after = bf16ToFloat(updated[i]);
    const double moved = double(after) - before;
    // The two runs' rounding, the sums' own before a residual joined them, and the rounding of t.
    const double bound = ulpBf16(before) + ulpBf16(after) +
                         (residual.empty() ? 0.0 : double(ulpBf16(std::fabs(before) + std::fabs(residual[i])))) +
                         want.bound[i];
    if (!(std::fabs(moved - want.value[i]) <= bound)) {
      fail(label + ": output " + std::to_string(i) + " moved by " + std::to_string(moved) + ", its correction is " +
           std::to_string(want.value[i]) + " within " + std::to_string(bound));
    }
    product += moved * want.value[i];
    square += want.value[i] * want.value[i];
  }
  const double slope = square ? product / square : 1.0;
  if (!(std::fabs(slope - 1.0) <= 0.01)) fail(label + ": the outputs follow the corrections at slope " + std::to_string(slope));
}

// A copy of `p` without its update.
Projection withoutUpdate(Projection p) {
  p.lora = {};
  return p;
}

// One plan of `p` against the same plan of it without its update.
void checkPlan(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
               const Update &update, const std::string &label) {
  const LinearWorkload w = plan.workload();
  const std::vector<float> x = activations(w.rows, p.inputSize);
  std::vector<float> residual;
  if (w.epilogue == LinearEpilogue::Residual) residual = activations(w.rows, p.outputSize, kResidualMagnitude);
  const std::vector<uint16_t> plain = run(backend, linear, plan, withoutUpdate(p), x, residual, label);
  const std::vector<uint16_t> updated = run(backend, linear, plan, p, x, residual, label);
  checkUpdate(plain, updated, corrections(p, update, x, w.rows), residual, w.rows, p.outputSize, label);
}

LinearConfig config(LinearTile tile, uint32_t splits) {
  LinearConfig c;
  c.tile = tile;
  c.splits = splits;
  return c;
}

void updates(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, N = 192;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  for (const Fmt f : {Q4K, affine, IQ2XXS}) {
    Projection p = projection({tensor(backend, f, N, K)});
    const Update update = attach(backend, p, 32, {true});
    for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual}) {
      const std::string kind = std::string(fmtName(f)) + (epilogue == LinearEpilogue::None ? " plain" : " residual");
      for (const uint32_t rows : {8u, 24u, 64u, 80u, 128u})
        for (const uint32_t splits : {1u, 4u})
          checkPlan(backend, linear, Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufStaged, splits),
                                                  FloatOutput::BFloat16),
                    p, update, "staged " + kind + " rows " + std::to_string(rows) + " splits " + std::to_string(splits));
      if (linear.calibration().projection.matrixSplits)
        for (const uint32_t rows : {8u, 24u, 64u, 72u, 128u})
          for (const uint32_t splits : {1u, 4u})
            checkPlan(backend, linear, Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufMatrix, splits),
                                                    FloatOutput::BFloat16),
                      p, update,
                      "matrix " + kind + " rows " + std::to_string(rows) + " splits " + std::to_string(splits));
      if (quant_register_tensor(f, K))
        checkPlan(backend, linear,
                  Linear::plan({{N, K}, 24, epilogue}, config(LinearTile::GgufRegister, 1), FloatOutput::BFloat16), p,
                  update, "register " + kind);
      // A chunk whose last tile of rows, of the prefill tiles and of the correction's, is not whole.
      checkPlan(backend, linear,
                Linear::plan({{N, K}, 200, epilogue}, config(LinearTile::GgufPrefill, 1), FloatOutput::BFloat16), p,
                update, "prefill " + kind);
      // The device's own plans: of a decode step's rows and of a chunk's, the int8 prefill tile where it runs it.
      for (const uint32_t rows : {16u, 200u})
        checkPlan(backend, linear, linear.plan(p, rows, epilogue), p, update,
                  "device plan " + kind + " rows " + std::to_string(rows));
    }
  }
  section("update: one tensor, Q4_K, af4g64 and IQ2_XXS, plain and residual, on the staged and matrix tiles at 8-128 "
          "rows in one and two row groups at 1 and 4 splits, the register tile, the prefill tile at 200 rows and the "
          "device's plans");

  // Three tensors of one input, the middle one without a module, at rank 64: a fused projection, which takes no
  // epilogue.
  {
    Projection p = projection({tensor(backend, Q4K, 128, K), tensor(backend, Q4K, 64, K), tensor(backend, Q4K, 64, K)});
    const Update update = attach(backend, p, 64, {true, false, true});
    for (const LinearTile tile : {LinearTile::GgufStaged, LinearTile::GgufRegister})
      checkPlan(backend, linear,
                Linear::plan({{p.outputSize, K}, 16, LinearEpilogue::None}, config(tile, 1), FloatOutput::BFloat16),
                p, update, std::string(tile == LinearTile::GgufStaged ? "staged" : "register") + " fused");
    if (linear.calibration().projection.matrixSplits)
      for (const uint32_t splits : {1u, 4u})
        checkPlan(backend, linear,
                  Linear::plan({{p.outputSize, K}, 16, LinearEpilogue::None}, config(LinearTile::GgufMatrix, splits),
                               FloatOutput::BFloat16),
                  p, update, "matrix fused splits " + std::to_string(splits));
    checkPlan(backend, linear,
              Linear::plan({{p.outputSize, K}, 150, LinearEpilogue::None}, config(LinearTile::GgufPrefill, 1),
                           FloatOutput::BFloat16),
              p, update, "prefill fused");
  }
  section("update: three tensors fused, the middle one without a module, rank 64, on both decode tiles and the "
          "prefill tile");

  // A view of a tensor's leading rows keeps the update over them.
  {
    Projection p = projection({tensor(backend, affine, 256, K)});
    Update update = attach(backend, p, 32, {true});
    const Projection view = p.rows(backend, {{0, 128}});
    update.b.front().resize(uint64_t{128} * update.rank);
    for (const uint32_t rows : {16u, 200u})
      checkPlan(backend, linear, linear.plan(view, rows, LinearEpilogue::None), view, update,
                "leading rows, rows " + std::to_string(rows));
    if (p.leadingInputs(512).lora) fail("a view of leading inputs keeps an update of all the inputs");
  }
  section("update: a view of a tensor's leading rows keeps the update over them, a view of leading inputs none");
}

void zeroUpdate(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, N = 192;
  for (const Fmt f : {Q4K, IQ2XXS}) {
    Projection p = projection({tensor(backend, f, N, K)});
    static_cast<void>(attach(backend, p, 32, {true}, 0.0f));
    const std::string name = fmtName(f);
    for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual})
      for (const uint32_t rows : {24u, 72u, 96u})
        for (const uint32_t splits : {1u, 4u}) {
          const LinearPlan plan =
              Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufStaged, splits), FloatOutput::BFloat16);
          const std::vector<float> x = activations(rows, K);
          std::vector<float> residual;
          if (epilogue == LinearEpilogue::Residual) residual = activations(rows, N, kResidualMagnitude);
          if (run(backend, linear, plan, p, x, residual, "zero " + name) !=
              run(backend, linear, plan, withoutUpdate(p), x, residual, "zero " + name))
            fail("an update of zeros changes the staged tile's " + name + " rows at " + std::to_string(rows) +
                 " rows and splits " + std::to_string(splits));
          if (linear.calibration().projection.matrixSplits) {
            const LinearPlan mplan =
                Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufMatrix, splits), FloatOutput::BFloat16);
            if (run(backend, linear, mplan, p, x, residual, "zero matrix " + name) !=
                run(backend, linear, mplan, withoutUpdate(p), x, residual, "zero matrix " + name))
              fail("an update of zeros changes the matrix tile's " + name + " rows at " + std::to_string(rows) +
                   " rows and splits " + std::to_string(splits));
          }
        }
  }
  section("zero: an update whose B is zero changes no bit of the staged or matrix decode tile's Q4_K and IQ2_XXS rows, "
          "in one row group and two");
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// `linear`'s plans of a prompt's chunks at a decode tile's rows and a chunk's, or of a decode step's past one tile's
// rows, whose gate plan and up plan run the staged tile's two row groups, which add their updates in their tiles, or
// the matrix tile's on a family that has it (ProjectionCalibration::matrixSplits), which a kernel after them adds.
void swiGlu(MetalBackend &backend, const Linear &linear, StepKind step) {
  constexpr uint32_t hidden = 1024, intermediate = 256;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  Projection gate = projection({tensor(backend, affine, intermediate, hidden)});
  Projection up = projection({tensor(backend, affine, intermediate, hidden)});
  Projection down = projection({tensor(backend, affine, hidden, intermediate)});
  // Updates small enough to leave the gate in the range where silu is far from its floor.
  const Update gateUpdate = attach(backend, gate, 32, {true}, 0.25f), upUpdate = attach(backend, up, 32, {true});
  const Update downUpdate = attach(backend, down, 32, {true});
  const Projection plainGate = withoutUpdate(gate), plainUp = withoutUpdate(up), plainDown = withoutUpdate(down);
  for (const uint32_t rows : step == StepKind::Decode ? std::initializer_list<uint32_t>{80u, 128u}
                                                      : std::initializer_list<uint32_t>{16u, 200u}) {
    const std::string label = "SwiGLU rows " + std::to_string(rows);
    if (step == StepKind::Decode &&
        (!linear.takesLora(linear.plan(gate, rows)) ||
         !linear.takesLora(linear.plan(up, rows, LinearEpilogue::UpWithGate))))
      fail(label + ": a decode step's gate plan or up plan does not add its update in its tile");
    // Storage of whole prefill tiles holds every plan's rows.
    const uint32_t storage = (rows + GGUF_PREFILL_ROWS - 1) / GGUF_PREFILL_ROWS * GGUF_PREFILL_ROWS;
    const std::vector<float> x = activations(rows, hidden), residual = activations(rows, hidden, kResidualMagnitude);
    LinearScratchSize size;
    for (const Projection *p : {&gate, &up, &down}) size.include(linear.scratchSize(p->shape(), rows));
    const Scratch scratch(backend, size);
    const Guarded normalized = rowsOf(backend, x, hidden, rows, storage);
    const Guarded residualRows = rowsOf(backend, residual, hidden, rows, storage);
    const uint64_t wide = uint64_t{storage} * intermediate * 2, narrow = uint64_t{storage} * hidden * 2;
    const Guarded gateScratch(backend, wide, 0xFF), intermediateRows(backend, wide, 0xFF), output(backend, narrow, 0xFF);
    const PrefillFfnBuffers buffers{normalized.view, gateScratch.view, intermediateRows.view, scratch.bindings()};
    CommandGraph graph;
    // A streamed load beside the first layer's LoRA used to race the awake
    // spin and abort both buffers with Impacting Interactivity on M2 Max; the
    // spin now waits for the beside dispatches' fence.
    if (step == StepKind::Decode)
      graph.hostBeside([] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); },
                       metal::HostStepGpu::Awake, {});
    linear.addSwiGlu(graph, {&gate, &up, &down}, buffers, residualRows.view, output.view, rows);
    graph.joinHost();
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    if (!scratch.intact() || !gateScratch.intact() || !intermediateRows.intact() || !output.intact())
      fail(label + ": a write past a buffer");
    const std::vector<uint16_t> h = intermediateRows.halves(), y = output.halves();
    // The plain plans' sums of gate and up.
    const std::vector<uint16_t> g0 = run(backend, linear, linear.plan(plainGate, rows), plainGate, x, {}, label),
                                u0 = run(backend, linear, linear.plan(plainUp, rows), plainUp, x, {}, label);
    const Corrections dg = corrections(gate, gateUpdate, x, rows), du = corrections(up, upUpdate, x, rows);
    std::vector<float> intermediateValues(uint64_t{rows} * intermediate);
    for (uint64_t i = 0; i < uint64_t{rows} * intermediate; ++i) {
      const double g = bf16ToFloat(g0[i]) + dg.value[i], u = bf16ToFloat(u0[i]) + du.value[i];
      // The sums' rounding and t's move gate and up; silu's slope is at most 1.1.
      const double gBound = ulpBf16(bf16ToFloat(g0[i])) + dg.bound[i], uBound = ulpBf16(bf16ToFloat(u0[i])) + du.bound[i];
      const double want = u * silu(g);
      const double bound = std::fabs(silu(g)) * uBound + 1.1 * (std::fabs(u) + uBound) * gBound +
                           ulpBf16(float(want)) + 1e-3 * std::fabs(want);
      const float got = bf16ToFloat(h[i]);
      if (!(std::fabs(got - want) <= bound))
        fail(label + ": intermediate " + std::to_string(i) + " is " + std::to_string(got) + ", not " +
             std::to_string(want) + " within " + std::to_string(bound));
      intermediateValues[i] = got;
    }
    // Down over the rows the pair wrote: the residual projection's without its update, plus the update.
    const std::vector<uint16_t> y0 =
        run(backend, linear, linear.plan(plainDown, rows, LinearEpilogue::Residual), plainDown, intermediateValues,
            residual, label);
    checkUpdate(y0, std::vector<uint16_t>(y.begin(), y.begin() + y0.size()),
                corrections(down, downUpdate, intermediateValues, rows), residual, rows, hidden, label + " down");
    // The bf16 prefill tile (gguf_prefill_tile) stores whole GGUF_PREFILL_SIMDGROUP_ROWS
    // strips within storage, so check unwritten padding past the last strip that owns rows.
    const uint32_t writtenRows =
        (rows + GGUF_PREFILL_SIMDGROUP_ROWS - 1) / GGUF_PREFILL_SIMDGROUP_ROWS * GGUF_PREFILL_SIMDGROUP_ROWS;
    for (uint64_t i = uint64_t{writtenRows} * intermediate; i < h.size(); ++i)
      if (h[i] != kUnwritten && step == StepKind::Prefill && rows > kMaximumDecodeTileRows) {
        fail(label + ": writes intermediate rows past the chunk's simdgroup strip");
        break;
      }
  }
  section(step == StepKind::Decode
              ? "SwiGLU: a gate, up and down with updates at a decode step's 80 and 128 rows, in two row groups"
              : linear.int8Activations() == Int8Activations::Off
                    ? "SwiGLU: a gate, up and down with updates at a decode tile's rows and a bf16 chunk's"
                    : "SwiGLU: a gate, up and down with updates at a decode tile's rows and a chunk's");
}

// ---------------------------------------------------------------- the adapter
std::vector<uint8_t> floats(const std::vector<float> &values, const std::string &dtype) {
  std::vector<uint8_t> bytes;
  for (const float value : values) {
    if (dtype == "F32") {
      const auto *raw = reinterpret_cast<const uint8_t *>(&value);
      bytes.insert(bytes.end(), raw, raw + 4);
    } else {
      const uint16_t bits = dtype == "F16" ? std::bit_cast<uint16_t>(static_cast<_Float16>(value)) : floatToBf16(value);
      const auto *raw = reinterpret_cast<const uint8_t *>(&bits);
      bytes.insert(bytes.end(), raw, raw + 2);
    }
  }
  return bytes;
}

// A projection of float tensors, which an adapter's modules update like any other.
Projection floatProjection(MetalBackend &backend, std::initializer_list<uint32_t> outputs, uint32_t inputSize) {
  std::vector<QuantizedSegment> segments;
  for (const uint32_t outputSize : outputs)
    segments.push_back(QuantizedSegment::floats(outputSize, inputSize,
                                                test::sharedBuffer(backend, uint64_t{outputSize} * inputSize * 4)));
  return projection(std::move(segments));
}

struct Module final {
  std::string name, dtype;
  uint32_t outputSize, inputSize;
  std::vector<float> a, b;
};
Module module(const std::string &name, const std::string &dtype, uint32_t outputSize, uint32_t inputSize,
              uint32_t rank) {
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  Module m{name, dtype, outputSize, inputSize, std::vector<float>(uint64_t{rank} * inputSize),
           std::vector<float>(uint64_t{outputSize} * rank)};
  for (float &v : m.a) v = unit(rng) * 0.05f;
  for (float &v : m.b) v = unit(rng) * 3.0f;
  return m;
}
std::vector<test::SyntheticTensor> tensors(const std::vector<Module> &modules, uint32_t rank) {
  std::vector<test::SyntheticTensor> result;
  for (const Module &m : modules) {
    const std::string stem = "base_model.model.model.language_model.layers." + m.name;
    result.push_back({stem + ".lora_A.weight", m.dtype, {rank, m.inputSize}, floats(m.a, m.dtype)});
    result.push_back({stem + ".lora_B.weight", m.dtype, {m.outputSize, rank}, floats(m.b, m.dtype)});
  }
  return result;
}

// Two layers: an attention with a dense FFN, and a dense FFN whose mixer is no attention.
struct Layers final {
  Projection input, output, gate, up, down, gate1, up1, down1;
  explicit Layers(MetalBackend &backend)
      : input(floatProjection(backend, {128, 64, 64}, 256)), output(floatProjection(backend, {256}, 128)),
        gate(floatProjection(backend, {512}, 256)), up(floatProjection(backend, {512}, 256)),
        down(floatProjection(backend, {256}, 512)), gate1(floatProjection(backend, {512}, 256)),
        up1(floatProjection(backend, {512}, 256)), down1(floatProjection(backend, {256}, 512)) {}
  [[nodiscard]] std::vector<model::LoraLayerTargets> targets() {
    return {{&input, &output, &gate, &up, &down}, {nullptr, nullptr, &gate1, &up1, &down1}};
  }
};

void adapter(MetalBackend &backend) {
  constexpr uint32_t rank = 8;
  const model::LoraAdapterLayout layout{rank, 2.0f};
  const std::vector<Module> modules{module("0.self_attn.q_proj", "F32", 128, 256, rank),
                                    module("0.self_attn.v_proj", "F16", 64, 256, rank),
                                    module("0.self_attn.o_proj", "BF16", 256, 128, rank),
                                    module("0.mlp.down_proj", "F32", 256, 512, rank),
                                    module("1.mlp.gate_proj", "F32", 512, 256, rank)};
  const auto attached = [&](const std::vector<test::SyntheticTensor> &shard, Layers &layers,
                            model::QwenTargetWeightsBase &weights) {
    const test::TemporaryDirectory directory("splash-lora-adapter");
    test::writeSyntheticShard(directory.path() / "adapter_model.safetensors", shard);
    const std::vector<model::LoraLayerTargets> targets = layers.targets();
    model::attachLoraAdapter(backend, targets, directory.path(), layout, weights);
    return model::loraAdapterBytes(directory.path(), layout);
  };
  Layers layers(backend);
  model::QwenTargetWeightsBase weights;
  weights.manifestFingerprintSha256 = "target";
  const uint64_t bytes = attached(tensors(modules, rank), layers, weights);
  test::require(weights.actualAllocatedBytes >= bytes && weights.actualAllocatedBytes < bytes + (1u << 16),
                "the weights do not count the adapter's allocation");
  test::require(weights.manifestFingerprintSha256 != "target", "the weights' fingerprint does not cover the adapter");
  // The modules' updates: at whole steps of rank, q and v in the packed input's slots, k without one.
  const ProjectionLora &input = layers.input.lora;
  if (input.rank != GGUF_STAGED_STEP || input.slots != 2 || input.segments.size() != 3 || !input.segments[0].b ||
      input.segments[1].b || !input.segments[2].b || input.segments[0].slot != 0 || input.segments[2].slot != 1 ||
      input.a.outputSize != 2 * GGUF_STAGED_STEP || input.a.inputSize != 256)
    fail("the packed input's update is not q's and v's in two slots");
  if (layers.up.lora || layers.gate.lora || layers.up1.lora || layers.down1.lora || !layers.gate1.lora)
    fail("a projection without a module has an update, or one with a module none");
  // Each product B A is the checkpoint's times the scale; B's largest value lies in [0.5, 1), and the rows and
  // columns past the adapter's rank are zero.
  const auto check = [&](const Module &m, const Projection &p, size_t segment) {
    const ProjectionLora &update = p.lora;
    if (!update || !update.segments[segment].b) return fail(m.name + ": has no update");
    const auto *a = static_cast<const uint16_t *>(update.a.plane0.contents()) +
                    uint64_t{update.segments[segment].slot} * update.rank * m.inputSize;
    const auto *b = static_cast<const uint16_t *>(update.segments[segment].b.contents());
    // The values the checkpoint holds, as its dtype rounds them.
    const auto stored = [&](float value) {
      return m.dtype == "F32" ? value
                              : m.dtype == "F16" ? float(static_cast<_Float16>(value)) : bf16ToFloat(floatToBf16(value));
    };
    float peak = 0;
    bool padded = true;
    for (uint32_t n = 0; n < m.outputSize; ++n)
      for (uint32_t j = 0; j < update.rank; ++j) {
        const float value = bf16ToFloat(b[uint64_t{n} * update.rank + j]);
        peak = std::max(peak, std::fabs(value));
        padded = padded && (j < rank || value == 0);
      }
    for (uint32_t j = rank; j < update.rank; ++j)
      for (uint32_t k = 0; k < m.inputSize; ++k) padded = padded && a[uint64_t{j} * m.inputSize + k] == 0;
    if (!(peak >= 0.5f && peak < 1.0f)) fail(m.name + ": B's largest value is " + std::to_string(peak));
    if (!padded) fail(m.name + ": the update past the adapter's rank is not zero");
    double worst = 0;
    for (uint32_t n = 0; n < m.outputSize; n += 37)
      for (uint32_t k = 0; k < m.inputSize; k += 11) {
        double got = 0, want = 0, magnitude = 0;
        for (uint32_t j = 0; j < rank; ++j) {
          got += double(bf16ToFloat(b[uint64_t{n} * update.rank + j])) * bf16ToFloat(a[uint64_t{j} * m.inputSize + k]);
          const double term = double(stored(m.b[uint64_t{n} * rank + j])) * stored(m.a[uint64_t{j} * m.inputSize + k]);
          want += layout.scale * term;
          magnitude += layout.scale * std::fabs(term);
        }
        // Each factor rounds to bf16's eight bits.
        worst = std::max(worst, std::fabs(got - want) / (magnitude + 1e-30));
      }
    if (!(worst <= 1.0 / 64)) fail(m.name + ": B A is off the checkpoint's by " + std::to_string(worst));
  };
  check(modules[0], layers.input, 0);
  check(modules[1], layers.input, 2);
  check(modules[2], layers.output, 0);
  check(modules[3], layers.down, 0);
  check(modules[4], layers.gate1, 0);
  // Another value is another fingerprint.
  {
    std::vector<Module> changed = modules;
    changed[0].b[5] += 1.0f;
    Layers other(backend);
    model::QwenTargetWeightsBase otherWeights;
    otherWeights.manifestFingerprintSha256 = "target";
    static_cast<void>(attached(tensors(changed, rank), other, otherWeights));
    test::require(otherWeights.manifestFingerprintSha256 != weights.manifestFingerprintSha256,
                  "adapters of other values share a fingerprint");
  }
  section("adapter: modules in F32, F16 and BF16 become their projections' updates at the adapter's scale");

  const auto refused = [&](std::vector<test::SyntheticTensor> shard, std::string_view error,
                           const std::string &message) {
    Layers fresh(backend);
    model::QwenTargetWeightsBase unused;
    test::rejects([&] { static_cast<void>(attached(shard, fresh, unused)); }, error, message);
  };
  const std::vector<test::SyntheticTensor> good = tensors(modules, rank);
  {
    std::vector<test::SyntheticTensor> shard = good;
    shard.push_back({"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_magnitude_vector", "F32",
                     {128}, {}});
    refused(shard, "is not a module's A or B", "a tensor that is no module's A or B was accepted");
    shard.back().name = "base_model.model.model.embed_tokens.lora_A.weight";
    refused(shard, "names no module Splash applies", "a module of no layer was accepted");
    shard.back().name = "base_model.model.model.language_model.layers.0.linear_attn.in_proj.lora_A.weight";
    refused(shard, "names no module Splash applies", "a module of another projection was accepted");
  }
  {
    std::vector<test::SyntheticTensor> shard = good;
    shard.pop_back();
    refused(shard, "has no B: layer 1 mlp.gate_proj", "a module without its B was accepted");
  }
  refused(tensors({module("1.self_attn.q_proj", "F32", 128, 256, rank)}, rank),
          "updates a projection the target does not have: layer 1 self_attn.q_proj",
          "an attention module of a layer without an attention was accepted");
  refused(tensors({module("2.mlp.up_proj", "F32", 512, 256, rank)}, rank),
          "updates a projection the target does not have: layer 2 mlp.up_proj",
          "a module of a layer the target does not have was accepted");
  refused(tensors({module("0.mlp.up_proj", "F32", 256, 256, rank)}, rank), "does not match its projection of 512 x 256",
          "a module of another shape was accepted");
  refused(tensors({module("0.mlp.up_proj", "F32", 512, 256, 16)}, 16), "not a float matrix of the adapter's rank",
          "a module of another rank than the adapter's was accepted");
  {
    std::vector<test::SyntheticTensor> shard = good;
    shard.front().shape = {shard.front().shape[0] * shard.front().shape[1]};
    refused(shard, "not a float matrix of the adapter's rank", "a module that is no matrix was accepted");
  }
  // Subnormal B with scale >= 2 must stay finite (never 0 * inf = NaN).
  {
    Module sub = module("0.mlp.down_proj", "F32", 256, 512, rank);
    std::fill(sub.b.begin(), sub.b.end(), 0.0f);
    sub.b[0] = 1e-40f;
    Layers fresh(backend);
    model::QwenTargetWeightsBase w;
    static_cast<void>(attached(tensors({sub}, rank), fresh, w));
    const auto *b = static_cast<const uint16_t *>(fresh.down.lora.segments[0].b.contents());
    for (uint64_t i = 0; i < uint64_t{256} * fresh.down.lora.rank; ++i)
      if (!std::isfinite(bf16ToFloat(b[i]))) {
        fail("subnormal LoRA B produced non-finite value");
        break;
      }
  }
  // Invalid layer boundaries and overflowing layer indices are rejected.
  {
    std::vector<test::SyntheticTensor> shard = tensors({module("0.mlp.down_proj", "F32", 256, 512, rank)}, rank);
    shard[0].name = "base_model.mylayers.0.mlp.down_proj.lora_A.weight";
    refused(shard, "names no module Splash applies", "non-boundary layers. prefix was accepted");
    shard[0].name = "base_model.layers.99999999999999999999.mlp.down_proj.lora_A.weight";
    refused(shard, "names no module Splash applies", "overflowing layer index was accepted");
  }
  section("adapter: a tensor that is no module's, a module without its B, of another shape or rank, or of a layer "
          "without its projection is refused by name");
}

// Writes a GGUF adapter file with F16 tensors from row-major fp32 matrices.
struct GgufModule final {
  std::string name; // e.g. "blk.0.attn_qkv_gate"
  uint32_t outputSize, inputSize, rank;
  std::vector<float> a, b; // [rank][inputSize], [outputSize][rank]
};

GgufModule makeGgufModule(std::string name, uint32_t outputSize, uint32_t inputSize, uint32_t rank) {
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  GgufModule m{std::move(name), outputSize, inputSize, rank,
               std::vector<float>(uint64_t{rank} * inputSize),
               std::vector<float>(uint64_t{outputSize} * rank)};
  for (float &v : m.a) v = float(static_cast<_Float16>(unit(rng) * 0.05f));
  for (float &v : m.b) v = float(static_cast<_Float16>(unit(rng) * 1.5f));
  return m;
}

std::vector<uint8_t> ggufAdapterBytes(const std::vector<GgufModule> &modules, float alpha = 32.0f,
                                      std::string_view arch = "qwen4exp") {
  namespace tg = test::gguf;
  std::vector<tg::Key> keys{
      tg::stringKey("general.architecture", arch),
      tg::stringKey("general.type", "adapter"),
      tg::stringKey("adapter.type", "lora"),
      tg::float32Key("adapter.lora.alpha", alpha),
  };
  std::vector<tg::Tensor> ts;
  for (const GgufModule &m : modules) {
    ts.push_back({m.name + ".weight.lora_a", {m.inputSize, m.rank}, 1 /* F16 */, floats(m.a, "F16")});
    ts.push_back({m.name + ".weight.lora_b", {m.rank, m.outputSize}, 1 /* F16 */, floats(m.b, "F16")});
  }
  return tg::file(keys, ts);
}

void ggufAdapterAndGdn(MetalBackend &backend, const Linear &linear) {
  // Synthetic Qwen4-like GDN + MoE layer 0 and full-attention layer 1:
  // GDN: keyHeads=2, valueHeads=4, headDim=32 -> keyRows=128, valueRows=128,
  // convDim=256, zRows=128, abRows=16 (BF16 float segment!).
  // Shared expert: hidden=256, expertWidth=128 (slices=1 and slices=2).
  constexpr uint32_t hidden = 256, keyHeads = 2, valueHeads = 4, headDim = 32;
  constexpr uint32_t valueRows = valueHeads * headDim;   // 128
  constexpr uint32_t keyRows = 2 * keyHeads * headDim;   // 128
  constexpr uint32_t convDim = keyRows + valueRows;      // 256
  constexpr uint32_t abRows = 16;                        // trailing BF16 float segment
  constexpr uint32_t expertWidth = 256;
  constexpr float alpha = 32.0f;

  // Test 1: GGUF adapter attachment with mixed ranks (32 for attn_qkv_gate -> scale 1.0,
  // 16 for ssm_out / attn_* / ffn_*_shexp -> scale 2.0), tiled->grouped V/Z row permutation,
  // and ssm_out head order (both Tiled target and Grouped target).
  const GgufModule qkvGate = makeGgufModule("blk.0.attn_qkv_gate", convDim + valueRows, hidden, 32);
  const GgufModule ssmOut = makeGgufModule("blk.0.ssm_out", hidden, valueRows, 16);
  const GgufModule shGate = makeGgufModule("blk.0.ffn_gate_shexp", expertWidth, hidden, 16);
  const GgufModule shUp = makeGgufModule("blk.0.ffn_up_shexp", expertWidth, hidden, 16);
  const GgufModule shDown = makeGgufModule("blk.0.ffn_down_shexp", hidden, expertWidth, 16);
  const GgufModule attnQ = makeGgufModule("blk.1.attn_q", 128, hidden, 16);
  const GgufModule attnK = makeGgufModule("blk.1.attn_k", 64, hidden, 16);
  const GgufModule attnV = makeGgufModule("blk.1.attn_v", 64, hidden, 16);
  const GgufModule attnO = makeGgufModule("blk.1.attn_output", hidden, 128, 16);
  const std::vector<GgufModule> allMods{qkvGate, ssmOut, shGate, shUp, shDown, attnQ, attnK, attnV, attnO};

  const test::TemporaryDirectory dir("splash-gguf-lora-attach");
  test::writeFile(dir.path() / "adapter.gguf", ggufAdapterBytes(allMods, alpha));
  const model::LoraAdapterLayout layout{32, alpha / 32.0f, model::LoraSource::Gguf, alpha};

  const auto makeGdnInput = [&]() {
    std::vector<float> abVals = bf16Values(uint64_t{abRows} * hidden, 0.5f);
    QuantizedSegment ab = QuantizedSegment::rows(GGUF_FMT_BF16, abRows, hidden, bf16Buffer(backend, abVals));
    // Pad total outputSize to a multiple of 64 (256 + 128 + 16 = 400 -> 448), matching Qwen4 packedGdnWidth.
    BlockWeights bw;
    QuantizedSegment s0 = tensor(backend, Q80, convDim, hidden);
    s0.columnOffset = 0;
    QuantizedSegment s1 = tensor(backend, Q80, valueRows, hidden);
    s1.columnOffset = convDim;
    ab.columnOffset = convDim + valueRows;
    bw.segments = {s0, s1, ab};
    return Projection(448, hidden, std::move(bw));
  };

  for (const GdnHeadOrder order : {GdnHeadOrder::Tiled, GdnHeadOrder::Grouped}) {
    Projection gdnIn = makeGdnInput();
    Projection gdnOut = projection({tensor(backend, Q80, hidden, valueRows)});
    Projection fullIn = projection({tensor(backend, Q80, 128, hidden), tensor(backend, Q80, 64, hidden),
                                    tensor(backend, Q80, 64, hidden)});
    Projection fullOut = projection({tensor(backend, Q80, hidden, 128)});
    const MoeShape shape{.hiddenSize = hidden,
                         .experts = 16,
                         .expertsPerToken = 4,
                         .expertIntermediateSize = expertWidth,
                         .sharedSlices = 1,
                         .sharedGate = true};
    moe_fixture::Model moeModel = moe_fixture::makeModel(backend, shape, Q4K, true, true);
    BlockMoeWeights moeWeights = moeModel.weights;

    model::LoraLayerTargets layer0{};
    layer0.gdnInput = &gdnIn;
    layer0.gdnOutput = &gdnOut;
    layer0.gdnOutputHeadOrder = order;
    layer0.gdnKeyHeads = keyHeads;
    layer0.gdnValueHeads = valueHeads;
    layer0.gdnHeadDimension = headDim;
    layer0.moe = &moeWeights;
    layer0.sharedSlices = 1;

    model::LoraLayerTargets layer1{};
    layer1.attentionInput = &fullIn;
    layer1.attentionOutput = &fullOut;

    std::vector<model::LoraLayerTargets> targets{layer0, layer1};
    model::QwenTargetWeightsBase weightsBase;
    weightsBase.manifestFingerprintSha256 = "base";
    const uint64_t expectedBytes = model::loraAdapterBytes(dir.path(), layout);
    model::attachLoraAdapter(backend, targets, dir.path(), layout, weightsBase);
    test::require(weightsBase.actualAllocatedBytes >= expectedBytes &&
                      weightsBase.actualAllocatedBytes < expectedBytes + (1u << 16),
                  "GGUF adapter allocation mismatch");
    test::require(weightsBase.manifestFingerprintSha256 != "base", "GGUF adapter fingerprint not updated");

    // Verify gdnIn has 1 shared A slot (rank 32), updated seg 0 & seg 1, untouched float seg 2.
    if (!gdnIn.lora || gdnIn.lora.rank != 32 || gdnIn.lora.slots != 1 || gdnIn.lora.segments.size() != 3 ||
        !gdnIn.lora.segments[0].b || !gdnIn.lora.segments[1].b || gdnIn.lora.segments[2].b ||
        gdnIn.lora.segments[0].slot != 0 || gdnIn.lora.segments[1].slot != 0)
      fail("GGUF attn_qkv_gate did not attach 1 shared A slot across gdn-qkv and gdn-z");

    // Check exact B*A for gdnIn segments with tiled->grouped V/Z permutation and scale = alpha/32 = 1.0.
    const auto checkProduct = [&](const std::string &label, const ProjectionLora &lora, size_t seg,
                                  const std::vector<float> &srcA, const std::vector<float> &srcB, uint32_t rawRank,
                                  uint32_t outRows, uint32_t inCols, double scale,
                                  auto srcRowFor, auto srcColFor) {
      const auto *aBuf = static_cast<const uint16_t *>(lora.a.plane0.contents()) +
                         uint64_t{lora.segments[seg].slot} * lora.rank * inCols;
      const auto *bBuf = static_cast<const uint16_t *>(lora.segments[seg].b.contents());
      double worst = 0;
      for (uint32_t r = 0; r < outRows; r += 7)
        for (uint32_t c = 0; c < inCols; c += 13) {
          const uint32_t sr = srcRowFor(r), sc = srcColFor(c);
          double got = 0, want = 0, mag = 0;
          for (uint32_t j = 0; j < lora.rank; ++j)
            got += double(bf16ToFloat(bBuf[uint64_t{r} * lora.rank + j])) * bf16ToFloat(aBuf[uint64_t{j} * inCols + c]);
          for (uint32_t j = 0; j < rawRank; ++j) {
            const double term = double(srcB[uint64_t{sr} * rawRank + j]) * srcA[uint64_t{j} * inCols + sc];
            want += scale * term;
            mag += scale * std::fabs(term);
          }
          worst = std::max(worst, std::fabs(got - want) / (mag + 1e-30));
        }
      if (!(worst <= 1.0 / 64)) fail(label + ": B A off by " + std::to_string(worst));
    };

    const uint32_t perKey = valueHeads / keyHeads;
    const auto t2g = [&](uint32_t head) { return (head % perKey) * keyHeads + (head / perKey); };
    checkProduct("gdn-qkv", gdnIn.lora, 0, qkvGate.a, qkvGate.b, 32, convDim, hidden, alpha / 32.0,
                 [&](uint32_t r) {
                   if (r < keyRows) return r;
                   const uint32_t off = r - keyRows;
                   return keyRows + t2g(off / headDim) * headDim + (off % headDim);
                 },
                 [](uint32_t c) { return c; });
    checkProduct("gdn-z", gdnIn.lora, 1, qkvGate.a, qkvGate.b, 32, valueRows, hidden, alpha / 32.0,
                 [&](uint32_t r) { return convDim + t2g(r / headDim) * headDim + (r % headDim); },
                 [](uint32_t c) { return c; });
    // ssm_out has rank 16 -> scale = alpha / 16 = 2.0; columns permuted iff target is Grouped.
    checkProduct(order == GdnHeadOrder::Tiled ? "ssm_out(Tiled)" : "ssm_out(Grouped)", gdnOut.lora, 0, ssmOut.a,
                 ssmOut.b, 16, hidden, valueRows, alpha / 16.0, [](uint32_t r) { return r; },
                 [&](uint32_t c) {
                   if (order == GdnHeadOrder::Tiled) return c;
                   return t2g(c / headDim) * headDim + (c % headDim);
                 });
    // Shared expert slices populated with rank 16 -> scale 2.0.
    if (!moeWeights.hasSharedLora() || moeWeights.sharedLora.size() != 1)
      fail("shared-expert LoRA did not populate 1 slice on MoE block");
    else {
      checkProduct("shexp.gate", moeWeights.sharedLora[0].gate.lora, 0, shGate.a, shGate.b, 16, expertWidth, hidden,
                   alpha / 16.0, [](uint32_t r) { return r; }, [](uint32_t c) { return c; });
      checkProduct("shexp.up", moeWeights.sharedLora[0].up.lora, 0, shUp.a, shUp.b, 16, expertWidth, hidden,
                   alpha / 16.0, [](uint32_t r) { return r; }, [](uint32_t c) { return c; });
      checkProduct("shexp.down", moeWeights.sharedLora[0].down.lora, 0, shDown.a, shDown.b, 16, hidden, expertWidth,
                   alpha / 16.0, [](uint32_t r) { return r; }, [](uint32_t c) { return c; });
    }

    // Run gdnIn (with trailing BF16 float segment gdn-ab!) through Linear::add at decode (16, 80) and prefill (200)
    // and check that quantized segments take the exact LoRA update while gdn-ab stays bit-identical!
    if (order == GdnHeadOrder::Tiled) {
      // Build FP64 expected correction from attached BF16 A and B of gdnIn.
      Update attachedUpdate{gdnIn.lora.rank, {}, {{}, {}, {}}};
      {
        const auto *aBuf = static_cast<const uint16_t *>(gdnIn.lora.a.plane0.contents());
        attachedUpdate.a.emplace_back(uint64_t{gdnIn.lora.rank} * hidden);
        for (size_t i = 0; i < attachedUpdate.a[0].size(); ++i) attachedUpdate.a[0][i] = bf16ToFloat(aBuf[i]);
        for (size_t s : {0u, 1u}) {
          const uint32_t out = gdnIn.blocks().segments[s].outputSize;
          const auto *bBuf = static_cast<const uint16_t *>(gdnIn.lora.segments[s].b.contents());
          attachedUpdate.b[s].resize(uint64_t{out} * gdnIn.lora.rank);
          for (size_t i = 0; i < attachedUpdate.b[s].size(); ++i) attachedUpdate.b[s][i] = bf16ToFloat(bBuf[i]);
        }
      }
      for (const uint32_t rows : {16u, 80u, 200u}) {
        const LinearPlan p = linear.plan(gdnIn, rows);
        const std::vector<float> x = activations(rows, hidden);
        const std::vector<uint16_t> plain = run(backend, linear, p, withoutUpdate(gdnIn), x, {}, "gdnIn plain");
        const std::vector<uint16_t> updated = run(backend, linear, p, gdnIn, x, {}, "gdnIn lora");
        const Corrections want = corrections(gdnIn, attachedUpdate, x, rows);
        const uint32_t activeCols = convDim + valueRows + abRows;
        // Pack active columns [0, activeCols) for checkUpdate and confirm padding columns [activeCols, outputSize)
        // stay untouched (kUnwritten).
        std::vector<uint16_t> plainAct(uint64_t{rows} * activeCols), updAct(uint64_t{rows} * activeCols);
        Corrections wantAct{std::vector<double>(uint64_t{rows} * activeCols),
                            std::vector<double>(uint64_t{rows} * activeCols)};
        for (uint32_t r = 0; r < rows; ++r) {
          for (uint32_t c = 0; c < activeCols; ++c) {
            const uint64_t src = uint64_t{r} * gdnIn.outputSize + c;
            const uint64_t dst = uint64_t{r} * activeCols + c;
            plainAct[dst] = plain[src];
            updAct[dst] = updated[src];
            wantAct.value[dst] = want.value[src];
            wantAct.bound[dst] = want.bound[src];
          }
          for (uint32_t c = activeCols; c < gdnIn.outputSize; ++c) {
            if (updated[uint64_t{r} * gdnIn.outputSize + c] != kUnwritten) {
              fail("gdnIn LoRA wrote into trailing padding column " + std::to_string(c));
              break;
            }
          }
        }
        checkUpdate(plainAct, updAct, wantAct, {}, rows, activeCols,
                    "gdnIn fused+float rows " + std::to_string(rows));
        // Confirm trailing BF16 segment (cols 384..399) is bit-for-bit unchanged.
        for (uint32_t r = 0; r < rows; ++r)
          for (uint32_t c = convDim + valueRows; c < convDim + valueRows + abRows; ++c)
            if (plain[uint64_t{r} * gdnIn.outputSize + c] != updated[uint64_t{r} * gdnIn.outputSize + c]) {
              fail("gdn-ab float segment changed under GDN LoRA at row " + std::to_string(r));
              break;
            }
      }
    }
  }
  section("gguf adapter: mixed-rank scaling (alpha/r), GDN tiled->grouped permutation, ssm_out head order, "
          "and fused GDN input with trailing BF16 float segment");

  // Rejection cases for GGUF adapters.
  {
    const auto rejectGguf = [&](const std::vector<GgufModule> &mods, std::string_view expected,
                                const std::string &why) {
      const test::TemporaryDirectory badDir("splash-gguf-lora-bad");
      test::writeFile(badDir.path() / "adapter.gguf", ggufAdapterBytes(mods, alpha));
      Projection gdnIn = makeGdnInput();
      model::LoraLayerTargets layer0{};
      layer0.gdnInput = &gdnIn;
      layer0.gdnKeyHeads = keyHeads;
      layer0.gdnValueHeads = valueHeads;
      layer0.gdnHeadDimension = headDim;
      std::vector<model::LoraLayerTargets> targets{layer0};
      model::QwenTargetWeightsBase w;
      test::rejects([&] { model::attachLoraAdapter(backend, targets, badDir.path(), layout, w); }, expected, why);
    };
    rejectGguf({makeGgufModule("blk.0.ssm_in", convDim, hidden, 16)}, "names no module Splash applies",
               "unknown GGUF module was accepted");
    rejectGguf({qkvGate, makeGgufModule("blk.0.attn_qkv", convDim, hidden, 16)},
               "both fused attn_qkv_gate and unfused GDN input", "mixed fused+unfused GDN input was accepted");
    rejectGguf({makeGgufModule("blk.0.attn_qkv_gate", convDim + valueRows + 32, hidden, 16)},
               "does not match its projection", "mismatched GGUF attn_qkv_gate shape was accepted");
  }
  section("gguf adapter: unknown modules, mixed fused+unfused GDN inputs, and shape mismatches are refused");
}

void sharedExpertMoeLora(MetalBackend &backend, const Linear &linear) {
  // End-to-end GPU test of MoE with shared-expert LoRA:
  // 1) Gated 1-slice shared expert (Qwen4/Qwen3.6 routing: Softmax, sharedGate=true, sharedSlices=1)
  // 2) Ungated 2-slice shared expert (Flint routing: SigmoidNormalized, sharedGate=false, sharedSlices=2)
  constexpr uint32_t hidden = 256, expertWidth = 256;
  constexpr float alpha = 32.0f;

  for (const bool gated : {true, false}) {
    const uint32_t slices = gated ? 1u : 2u;
    const MoeShape shape{.hiddenSize = hidden,
                         .experts = 16,
                         .expertsPerToken = gated ? 4u : 6u,
                         .expertIntermediateSize = expertWidth,
                         .router = gated ? MoeRouter::Softmax : MoeRouter::SigmoidNormalized,
                         .sharedSlices = slices,
                         .sharedGate = gated};
    moe_fixture::Model baseModel = moe_fixture::makeModel(backend, shape, Q4K, true, true);
    BlockMoeWeights loraWeights = baseModel.weights;

    const GgufModule shGate = makeGgufModule("blk.0.ffn_gate_shexp", slices * expertWidth, hidden, 16);
    const GgufModule shUp = makeGgufModule("blk.0.ffn_up_shexp", slices * expertWidth, hidden, 16);
    const GgufModule shDown = makeGgufModule("blk.0.ffn_down_shexp", hidden, slices * expertWidth, 16);
    const test::TemporaryDirectory dir("splash-shexp-lora");
    test::writeFile(dir.path() / "adapter.gguf", ggufAdapterBytes({shGate, shUp, shDown}, alpha));
    const model::LoraAdapterLayout layout{16, alpha / 16.0f, model::LoraSource::Gguf, alpha};

    model::LoraLayerTargets t0{};
    t0.moe = &loraWeights;
    t0.sharedSlices = slices;
    std::vector<model::LoraLayerTargets> targets{t0};
    model::QwenTargetWeightsBase wBase;
    model::attachLoraAdapter(backend, targets, dir.path(), layout, wBase);
    test::require(loraWeights.hasSharedLora() && loraWeights.sharedLora.size() == slices,
                  "shared-expert LoRA did not populate expected slices");

    for (const uint32_t rows : {16u, 160u}) {
      const std::string label =
          std::string(gated ? "gated-1slice" : "ungated-2slice") + " rows " + std::to_string(rows);
      const MoePlan plan = MoE::plan(shape, rows, {.expertTile = rows <= 32 ? MoeExpertTile::M8 : MoeExpertTile::M32});
      const uint32_t storage = (rows + GGUF_PREFILL_ROWS - 1) / GGUF_PREFILL_ROWS * GGUF_PREFILL_ROWS;
      const std::vector<float> x = activations(rows, hidden, 0.5f);
      const std::vector<float> res = activations(rows, hidden, 0.5f);

      // Run 1: MoE with shared-expert LoRA (MoE skips shared; Linear::addSwiGlu + MoE::addScaledOutput adds it).
      moe_fixture::Buffers bLora;
      moe_fixture::allocate(backend, bLora, plan);
      const Guarded inputBuf = rowsOf(backend, x, hidden, rows, storage);
      const Guarded resBuf = rowsOf(backend, res, hidden, rows, storage);
      const Guarded outLora(backend, uint64_t{storage} * hidden * 2, 0xFF);
      bLora.moe.input = inputBuf.view;
      bLora.moe.residual = resBuf.view;
      bLora.moe.output = outLora.view;

      LinearScratchSize scratchSz;
      for (const SharedExpertSlice &sl : loraWeights.sharedLora) {
        scratchSz.include(linear.scratchSize(sl.gate.shape(), rows));
        scratchSz.include(linear.scratchSize(sl.up.shape(), rows));
        scratchSz.include(linear.scratchSize(sl.down.shape(), rows));
      }
      const Scratch linScratch(backend, scratchSz);
      const Guarded gateScr(backend, uint64_t{storage} * expertWidth * 2, 0xFF);
      const Guarded interBuf(backend, uint64_t{storage} * expertWidth * 2, 0xFF);
      const Guarded sharedOut(backend, uint64_t{storage} * hidden * 2, 0xFF);
      const PrefillFfnBuffers ffnBufs{inputBuf.view, gateScr.view, interBuf.view, linScratch.bindings()};

      CommandGraph graphLora;
      MoE::addRouting(graphLora, bLora.moe, loraWeights, plan);
      MoE::addRouted(graphLora, bLora.moe, loraWeights, plan);
      for (uint32_t s = 0; s < slices; ++s) {
        const SwiGluProjections projs = loraWeights.sharedLora[s].projections();
        if (gated) {
          linear.addSwiGlu(graphLora, projs, ffnBufs, {}, sharedOut.view, rows);
          MoE::addScaledOutput(graphLora, sharedOut.view, bLora.moe.scratch.routingWeights, bLora.moe.output, rows,
                               hidden, shape.routesPerToken(), shape.expertsPerToken + s);
        } else {
          linear.addSwiGlu(graphLora, projs, ffnBufs, bLora.moe.output, bLora.moe.output, rows);
        }
      }
      static_cast<void>(backend.submitCommandAsync(graphLora.dispatches()).wait());
      if (!linScratch.intact() || !gateScr.intact() || !interBuf.intact() || !sharedOut.intact() || !outLora.intact())
        fail(label + ": write past buffer");

      // Run 2: Plain MoE without LoRA (base routed + base shared).
      moe_fixture::Buffers bBase;
      moe_fixture::allocate(backend, bBase, plan);
      const Guarded outBase(backend, uint64_t{storage} * hidden * 2, 0xFF);
      bBase.moe.input = inputBuf.view;
      bBase.moe.residual = resBuf.view;
      bBase.moe.output = outBase.view;
      CommandGraph graphBase;
      MoE::addRouting(graphBase, bBase.moe, baseModel.weights, plan);
      MoE::addRouted(graphBase, bBase.moe, baseModel.weights, plan);
      static_cast<void>(backend.submitCommandAsync(graphBase.dispatches()).wait());

      // FP64 reference delta between (base shared + LoRA) and (base shared) over all slices,
      // weighted by sigmoid(x · sharedScalarGate) when gated.
      const auto loraOut = outLora.halves(), baseOut = outBase.halves();
      const double scale = double(alpha) / 16.0;
      const uint32_t totalW = slices * expertWidth;
      double prod = 0, sq = 0, errSq = 0, outSq = 0;
      for (uint32_t r = 0; r < rows; ++r) {
        double gateScalar = 1.0;
        if (gated) {
          double dot = 0.0;
          for (uint32_t k = 0; k < hidden; ++k) dot += double(x[uint64_t{r} * hidden + k]) * baseModel.sharedGate.values[k];
          gateScalar = 1.0 / (1.0 + std::exp(-dot));
        }
        // Compute base and LoRA hidden states for all slices.
        std::vector<double> hBase(totalW), hLora(totalW);
        std::vector<double> tGate(16, 0.0), tUp(16, 0.0);
        for (uint32_t j = 0; j < 16; ++j)
          for (uint32_t k = 0; k < hidden; ++k) {
            const double xv = x[uint64_t{r} * hidden + k];
            tGate[j] += double(shGate.a[uint64_t{j} * hidden + k]) * xv;
            tUp[j] += double(shUp.a[uint64_t{j} * hidden + k]) * xv;
          }
        for (uint32_t w = 0; w < totalW; ++w) {
          double g0 = 0, u0 = 0, dg = 0, du = 0;
          for (uint32_t k = 0; k < hidden; ++k) {
            const double xv = x[uint64_t{r} * hidden + k];
            g0 += double(baseModel.shared[0].row(w)[k]) * xv;
            u0 += double(baseModel.shared[1].row(w)[k]) * xv;
          }
          for (uint32_t j = 0; j < 16; ++j) {
            dg += scale * double(shGate.b[uint64_t{w} * 16 + j]) * tGate[j];
            du += scale * double(shUp.b[uint64_t{w} * 16 + j]) * tUp[j];
          }
          hBase[w] = u0 * silu(g0);
          hLora[w] = (u0 + du) * silu(g0 + dg);
        }
        std::vector<double> tDown(16, 0.0);
        for (uint32_t j = 0; j < 16; ++j)
          for (uint32_t w = 0; w < totalW; ++w) tDown[j] += double(shDown.a[uint64_t{j} * totalW + w]) * hLora[w];
        for (uint32_t c = 0; c < hidden; ++c) {
          double yBase = 0, yLora = 0;
          for (uint32_t s = 0; s < slices; ++s) {
            const float *downRow = baseModel.shared[2].row(uint64_t{s} * hidden + c);
            for (uint32_t w = 0; w < expertWidth; ++w) {
              yBase += double(downRow[w]) * hBase[s * expertWidth + w];
              yLora += double(downRow[w]) * hLora[s * expertWidth + w];
            }
          }
          for (uint32_t j = 0; j < 16; ++j) yLora += scale * double(shDown.b[uint64_t{c} * 16 + j]) * tDown[j];
          const double wantDelta = gateScalar * (yLora - yBase);
          const double bVal = bf16ToFloat(baseOut[uint64_t{r} * hidden + c]);
          const double lVal = bf16ToFloat(loraOut[uint64_t{r} * hidden + c]);
          const double gotDelta = lVal - bVal;
          prod += gotDelta * wantDelta;
          sq += wantDelta * wantDelta;
          errSq += (gotDelta - wantDelta) * (gotDelta - wantDelta);
          outSq += std::max(bVal * bVal, lVal * lVal);
        }
      }
      const double slope = sq ? prod / sq : 1.0;
      const double relOutRmse = outSq ? std::sqrt(errSq / outSq) : 0.0;
      if (!(std::fabs(slope - 1.0) <= 0.02) || !(relOutRmse <= 0.015))
        fail(label + ": slope=" + std::to_string(slope) + " relOutRmse=" + std::to_string(relOutRmse));
    }
  }
  section("shared-expert MoE LoRA: gated 1-slice (Qwen4/3.6) and ungated 2-slice (Flint) match fp64 reference");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: lora-projection <production-and-test.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
      updates(backend, linear);
      zeroUpdate(backend, linear);
      swiGlu(backend, linear, StepKind::Prefill);
      swiGlu(backend, Linear(backend.capabilities(), Int8Activations::Off, StepKind::Prefill), StepKind::Prefill);
      swiGlu(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Decode), StepKind::Decode);
      adapter(backend);
      ggufAdapterAndGdn(backend, linear);
      sharedExpertMoeLora(backend, linear);
    } catch (const std::exception &e) {
      std::cerr << "lora-projection: FAIL: " << e.what() << '\n';
      return 1;
    }
    std::cout << "lora-projection: " << (failures ? "FAIL (" + std::to_string(failures) + " failures)" : "PASS")
              << '\n';
    return failures ? 1 : 0;
  }
}
