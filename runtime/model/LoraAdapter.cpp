#include "model/LoraAdapter.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufFile.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

enum class Module : uint32_t {
  Query,
  Key,
  Value,
  AttentionOutput,
  GdnQkvGate,
  GdnQkv,
  GdnGate,
  GdnOutput,
  Gate,
  Up,
  Down,
  SharedGate,
  SharedUp,
  SharedDown,
  Count,
};

struct ModuleEntry final {
  std::string_view name;
  Module module;
};

constexpr std::array<ModuleEntry, 13> kPeftModules{{
    {"self_attn.q_proj", Module::Query},
    {"self_attn.k_proj", Module::Key},
    {"self_attn.v_proj", Module::Value},
    {"self_attn.o_proj", Module::AttentionOutput},
    {"linear_attn.in_proj_qkv", Module::GdnQkv},
    {"linear_attn.in_proj_z", Module::GdnGate},
    {"linear_attn.out_proj", Module::GdnOutput},
    {"mlp.gate_proj", Module::Gate},
    {"mlp.up_proj", Module::Up},
    {"mlp.down_proj", Module::Down},
    {"mlp.shared_expert.gate_proj", Module::SharedGate},
    {"mlp.shared_expert.up_proj", Module::SharedUp},
    {"mlp.shared_expert.down_proj", Module::SharedDown},
}};

constexpr std::array<ModuleEntry, 14> kGgufModules{{
    {"attn_q", Module::Query},
    {"attn_k", Module::Key},
    {"attn_v", Module::Value},
    {"attn_output", Module::AttentionOutput},
    {"attn_qkv_gate", Module::GdnQkvGate},
    {"attn_qkv", Module::GdnQkv},
    {"attn_gate", Module::GdnGate},
    {"ssm_out", Module::GdnOutput},
    {"ffn_gate", Module::Gate},
    {"ffn_up", Module::Up},
    {"ffn_down", Module::Down},
    {"ffn_gate_shexp", Module::SharedGate},
    {"ffn_up_shexp", Module::SharedUp},
    {"ffn_down_shexp", Module::SharedDown},
}};

constexpr std::string_view kPeftA = ".lora_A.weight", kPeftB = ".lora_B.weight";
constexpr std::string_view kGgufA = ".lora_a", kGgufB = ".lora_b";
// Each buffer view starts on a cache line.
constexpr uint64_t kAlignment = 64;

std::string_view moduleLabel(Module module, LoraSource source) {
  if (source == LoraSource::Gguf) {
    for (const ModuleEntry &entry : kGgufModules)
      if (entry.module == module) return entry.name;
  } else {
    for (const ModuleEntry &entry : kPeftModules)
      if (entry.module == module) return entry.name;
  }
  return "unknown";
}

// Modules sharing a projection or a SwiGLU gate/up pair share one padded rank.
uint32_t rankGroup(Module module) noexcept {
  switch (module) {
  case Module::Query:
  case Module::Key:
  case Module::Value: return 0;
  case Module::AttentionOutput: return 1;
  case Module::GdnQkvGate:
  case Module::GdnQkv:
  case Module::GdnGate: return 2;
  case Module::GdnOutput: return 3;
  case Module::Gate:
  case Module::Up: return 4;
  case Module::Down: return 5;
  case Module::SharedGate:
  case Module::SharedUp: return 6;
  case Module::SharedDown: return 7;
  case Module::Count: break;
  }
  return 8;
}

bool isSharedModule(Module module) noexcept {
  return module == Module::SharedGate || module == Module::SharedUp || module == Module::SharedDown;
}

struct AdapterTensor final {
  uint64_t rows = 0; // rank for A, out for B
  uint64_t cols = 0; // in for A, rank for B
  const SourceTensor *safetensors = nullptr;
  const GgufTensor *gguf = nullptr;
  const WeightSource *ggufSource = nullptr;

  [[nodiscard]] explicit operator bool() const noexcept { return safetensors != nullptr || gguf != nullptr; }
};

struct ModuleTensors final {
  AdapterTensor a;
  AdapterTensor b;
  uint32_t rank = 0;
};

// By (layer, Module).
using ModuleKey = std::pair<uint32_t, uint32_t>;
using Modules = std::map<ModuleKey, ModuleTensors>;

// The rank the updates run at: whole steps of the staged tile, the rows
// past the adapter's own of zeros.
uint32_t paddedRank(uint32_t rank) { return (rank + GGUF_STAGED_STEP - 1) / GGUF_STAGED_STEP * GGUF_STAGED_STEP; }
uint64_t aligned(uint64_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

std::filesystem::path findGgufLora(const std::filesystem::path &directory) {
  if (std::filesystem::is_regular_file(directory) && directory.extension() == ".gguf") return directory;
  std::vector<std::filesystem::path> found;
  if (std::filesystem::is_directory(directory)) {
    for (const auto &entry : std::filesystem::directory_iterator(directory))
      if (entry.path().extension() == ".gguf" && std::filesystem::is_regular_file(entry.path()))
        found.push_back(entry.path());
  }
  if (found.size() != 1)
    throw WeightStoreError("LoRA adapter directory must hold exactly one GGUF file: " + directory.string());
  return found.front();
}

void validateModules(const Modules &modules, LoraSource source) {
  for (const auto &[key, tensors] : modules) {
    const auto module = static_cast<Module>(key.second);
    if (!tensors.a || !tensors.b)
      throw WeightStoreError("LoRA adapter module has no " + std::string(tensors.a ? "B" : "A") + ": layer " +
                             std::to_string(key.first) + " " + std::string(moduleLabel(module, source)));
    if (tensors.a.rows != tensors.b.cols)
      throw WeightStoreError("LoRA adapter module A and B ranks do not match: layer " + std::to_string(key.first) +
                             " " + std::string(moduleLabel(module, source)));
  }
  if (modules.empty()) throw WeightStoreError("LoRA adapter holds no modules");
  for (const auto &[key, tensors] : modules) {
    if (static_cast<Module>(key.second) != Module::GdnQkvGate) continue;
    const uint32_t layer = key.first;
    if (modules.contains({layer, static_cast<uint32_t>(Module::GdnQkv)}) ||
        modules.contains({layer, static_cast<uint32_t>(Module::GdnGate)}))
      throw WeightStoreError("LoRA adapter holds both fused attn_qkv_gate and unfused GDN input modules for layer " +
                             std::to_string(layer));
  }
}

// The PEFT checkpoint's modules: every tensor is the A or the B of a module of
// a layer, of the layout's rank, and each module has both.
Modules indexSafetensorsModules(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout) {
  Modules modules;
  for (const std::string &text : checkpoint.names("")) {
    const std::string_view name = text;
    const bool isA = name.ends_with(kPeftA);
    if (!isA && !name.ends_with(kPeftB))
      throw WeightStoreError("LoRA adapter tensor is not a module's A or B: " + std::string(name));
    const std::string_view stem = name.substr(0, name.size() - kPeftA.size());
    const size_t layers = stem.rfind("layers.");
    const bool layerBoundary = layers != std::string_view::npos && (layers == 0 || stem[layers - 1] == '.');
    const size_t dot = layerBoundary ? stem.find('.', layers + 7) : std::string_view::npos;
    uint32_t layer = 0;
    const auto parsed =
        dot == std::string_view::npos
            ? std::from_chars_result{nullptr, std::errc::invalid_argument}
            : std::from_chars(stem.data() + layers + 7, stem.data() + dot, layer);
    const std::string_view suffix = dot == std::string_view::npos ? std::string_view{} : stem.substr(dot + 1);
    const auto found = std::ranges::find(kPeftModules, suffix, &ModuleEntry::name);
    if (found == kPeftModules.end() || parsed.ec != std::errc{} || parsed.ptr != stem.data() + dot)
      throw WeightStoreError("LoRA adapter tensor names no module Splash applies (" +
                             std::string(kPeftModules.front().name) + " ... " + std::string(kPeftModules.back().name) +
                             " of a layer): " + std::string(name));
    const SourceTensor &tensor = checkpoint.require(name);
    if (tensor.shape.size() != 2 || tensor.shape[isA ? 0 : 1] != layout.rank ||
        (tensor.dtype != "F32" && tensor.dtype != "F16" && tensor.dtype != "BF16"))
      throw WeightStoreError("LoRA adapter tensor is not a float matrix of the adapter's rank: " + std::string(name));
    ModuleTensors &tensors = modules[{layer, static_cast<uint32_t>(found->module)}];
    AdapterTensor &slot = isA ? tensors.a : tensors.b;
    if (slot)
      throw WeightStoreError("LoRA adapter holds duplicate " + std::string(isA ? "A" : "B") + " tensor for layer " +
                             std::to_string(layer) + " " + std::string(found->name));
    slot = {.rows = tensor.shape[0], .cols = tensor.shape[1], .safetensors = &tensor};
    tensors.rank = layout.rank;
  }
  validateModules(modules, LoraSource::Safetensors);
  return modules;
}

// The GGUF adapter's modules: every tensor is blk.<layer>.<module>[.weight]
// .lora_{a,b} of F32, F16, or BF16 weights with per-module rank in
// [1, layout.rank].
Modules indexGgufModules(const GgufFile &file, const LoraAdapterLayout &layout) {
  Modules modules;
  for (const GgufTensor &tensor : file.tensors()) {
    const std::string_view name = tensor.name;
    const bool isA = name.ends_with(kGgufA);
    if (!isA && !name.ends_with(kGgufB))
      throw WeightStoreError("LoRA adapter tensor is not a module's A or B: " + std::string(name));
    std::string_view stem = name.substr(0, name.size() - (isA ? kGgufA.size() : kGgufB.size()));
    if (stem.ends_with(".weight")) stem.remove_suffix(7);
    const size_t dot = stem.starts_with("blk.") ? stem.find('.', 4) : std::string_view::npos;
    uint32_t layer = 0;
    const auto parsed =
        dot == std::string_view::npos
            ? std::from_chars_result{nullptr, std::errc::invalid_argument}
            : std::from_chars(stem.data() + 4, stem.data() + dot, layer);
    const std::string_view suffix = dot == std::string_view::npos ? std::string_view{} : stem.substr(dot + 1);
    const auto found = std::ranges::find(kGgufModules, suffix, &ModuleEntry::name);
    if (found == kGgufModules.end() || parsed.ec != std::errc{} || parsed.ptr != stem.data() + dot)
      throw WeightStoreError("LoRA adapter tensor names no module Splash applies (" +
                             std::string(kGgufModules.front().name) + " ... " + std::string(kGgufModules.back().name) +
                             " of a layer): " + std::string(name));
    if (tensor.dims.size() != 2 ||
        (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 && tensor.type != ggml::kBF16))
      throw WeightStoreError("LoRA adapter tensor is not a 2D float matrix (F32/F16/BF16): " + std::string(name));
    // GGUF dims = {ne0, ne1} in row-major [ne1][ne0]: A is {in, rank}, B is {rank, out}.
    const uint64_t rows = tensor.dims[1], cols = tensor.dims[0];
    const uint64_t rank = isA ? rows : cols;
    if (!rank || rank > LoraAdapterLayout::kMaximumRank || (layout.rank && rank > layout.rank))
      throw WeightStoreError("LoRA adapter tensor rank out of bounds: " + std::string(name));
    ModuleTensors &tensors = modules[{layer, static_cast<uint32_t>(found->module)}];
    AdapterTensor &slot = isA ? tensors.a : tensors.b;
    if (slot)
      throw WeightStoreError("LoRA adapter holds duplicate " + std::string(isA ? "A" : "B") + " tensor for layer " +
                             std::to_string(layer) + " " + std::string(found->name));
    slot = {.rows = rows, .cols = cols, .gguf = &tensor, .ggufSource = &file.source(tensor.file)};
    tensors.rank = static_cast<uint32_t>(rank);
  }
  validateModules(modules, LoraSource::Gguf);
  return modules;
}

// Opened adapter source + indexed modules.
struct LoadedAdapter final {
  std::unique_ptr<SafetensorsCheckpoint> safetensors;
  std::unique_ptr<OpenGguf> gguf;
  Modules modules;
};

LoadedAdapter openAdapter(const std::filesystem::path &directory, const LoraAdapterLayout &layout) {
  LoadedAdapter adapter;
  if (layout.source == LoraSource::Gguf) {
    adapter.gguf = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{findGgufLora(directory)});
    adapter.modules = indexGgufModules(adapter.gguf->file(), layout);
  } else {
    adapter.safetensors = std::make_unique<SafetensorsCheckpoint>(directory);
    adapter.modules = indexSafetensorsModules(*adapter.safetensors, layout);
  }
  return adapter;
}

// Each (layer, rankGroup)'s padded rank so fused projections and gate/up pairs
// share a rank even when individual GGUF tensors have different ranks.
std::map<std::pair<uint32_t, uint32_t>, uint32_t> groupPaddedRanks(const Modules &modules) {
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> ranks;
  for (const auto &[key, tensors] : modules) {
    const std::pair<uint32_t, uint32_t> group{key.first, rankGroup(static_cast<Module>(key.second))};
    ranks[group] = std::max(ranks[group], paddedRank(tensors.rank));
  }
  return ranks;
}

uint64_t adapterBytesFor(const Modules &modules, const std::map<std::pair<uint32_t, uint32_t>, uint32_t> &ranks) {
  uint64_t bytes = 0;
  for (const auto &[key, tensors] : modules) {
    const uint64_t rank = ranks.at({key.first, rankGroup(static_cast<Module>(key.second))});
    bytes += aligned(rank * tensors.a.cols * sizeof(uint16_t)) +
             aligned(tensors.b.rows * rank * sizeof(uint16_t));
  }
  return bytes;
}

// The projection a non-shared module updates and its first segment; null where
// the layer has none.
std::pair<ops::Projection *, size_t> target(const LoraLayerTargets &layer, Module module) {
  switch (module) {
  case Module::Query: return {layer.attentionInput, 0};
  case Module::Key: return {layer.attentionInput, 1};
  case Module::Value: return {layer.attentionInput, 2};
  case Module::AttentionOutput: return {layer.attentionOutput, 0};
  case Module::GdnQkvGate:
  case Module::GdnQkv: return {layer.gdnInput, 0};
  case Module::GdnGate: return {layer.gdnInput, 1};
  case Module::GdnOutput: return {layer.gdnOutput, 0};
  case Module::Gate: return {layer.gate, 0};
  case Module::Up: return {layer.up, 0};
  case Module::Down: return {layer.down, 0};
  case Module::SharedGate:
  case Module::SharedUp:
  case Module::SharedDown:
  case Module::Count: break;
  }
  return {nullptr, 0};
}

// The tensor's values as row-major fp32 [rows][cols].
std::vector<float> values(const AdapterTensor &tensor) {
  const uint64_t count = tensor.rows * tensor.cols;
  std::vector<float> result(count);
  if (tensor.safetensors) {
    std::vector<uint8_t> bytes(tensor.safetensors->bytes);
    tensor.safetensors->read(0, bytes);
    if (tensor.safetensors->dtype == "F32") {
      std::memcpy(result.data(), bytes.data(), bytes.size());
    } else {
      const bool half = tensor.safetensors->dtype == "F16";
      for (uint64_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, bytes.data() + 2 * i, 2);
        result[i] =
            half ? static_cast<float>(std::bit_cast<_Float16>(bits)) : std::bit_cast<float>(uint32_t{bits} << 16);
      }
    }
  } else {
    std::vector<uint8_t> bytes(tensor.gguf->bytes);
    readWeightBytes(tensor.ggufSource->descriptor(), tensor.ggufSource->dataOffset() + tensor.gguf->offset, bytes);
    if (tensor.gguf->type == ggml::kF32) {
      std::memcpy(result.data(), bytes.data(), bytes.size());
    } else {
      const bool half = tensor.gguf->type == ggml::kF16;
      for (uint64_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, bytes.data() + 2 * i, 2);
        result[i] =
            half ? static_cast<float>(std::bit_cast<_Float16>(bits)) : std::bit_cast<float>(uint32_t{bits} << 16);
      }
    }
  }
  for (const float value : result)
    if (!std::isfinite(value)) throw WeightStoreError("LoRA adapter tensor holds a value that is not finite");
  return result;
}

// bf16, rounded to nearest even; finite values that round past the largest
// finite bf16 saturate instead of becoming infinities.
uint16_t bf16(float value) {
  if (!std::isfinite(value))
    throw WeightStoreError("LoRA adapter scaled value overflowed float range");
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
  if ((rounded & 0x7FFFu) >= 0x7F80u) return static_cast<uint16_t>((bits >> 16 & 0x8000u) | 0x7F7Fu);
  return static_cast<uint16_t>(rounded);
}

// The effective scale applied to a module of rank `moduleRank`: GGUF adapters
// scale each module by adapter.lora.alpha / module_rank (llama.cpp convention);
// PEFT adapters use layout.scale (covering rsLoRA).
double moduleScale(const LoraAdapterLayout &layout, uint32_t moduleRank) {
  if (layout.source == LoraSource::Gguf) {
    const double alpha =
        layout.alpha > 0.0f ? double(layout.alpha) : double(layout.scale) * double(layout.rank);
    return alpha / double(moduleRank);
  }
  return double(layout.scale);
}

// Splits `scale` between B and A by a power of two so B's largest scaled value
// lies in [0.5, 1), where the half-staged matmul preserves precision.
std::pair<double, double> balanceScales(std::span<const float> b, double scale) {
  double peak = 0.0;
  for (const float value : b) peak = std::max(peak, std::abs(double(value) * scale));
  int exponent = 0;
  if (peak > 0.0) {
    static_cast<void>(std::frexp(peak, &exponent));
    exponent = std::clamp(exponent, -120, 120);
  }
  return {std::ldexp(1.0, exponent), std::ldexp(scale, -exponent)};
}

// Value-head index conversions between llama.cpp's tiled order
// (v * keyHeads + k) and Splash's grouped order (k * perKey + v).
uint32_t tiledToGroupedHead(uint32_t grouped, uint32_t keyHeads, uint32_t perKey) noexcept {
  return (grouped % perKey) * keyHeads + (grouped / perKey);
}
uint32_t groupedToTiledHead(uint32_t tiled, uint32_t keyHeads, uint32_t perKey) noexcept {
  return (tiled % keyHeads) * perKey + (tiled / keyHeads);
}

void requireGdnGeometry(const LoraLayerTargets &layer, const std::string &label) {
  if (!layer.gdnKeyHeads || !layer.gdnValueHeads || !layer.gdnHeadDimension ||
      layer.gdnValueHeads % layer.gdnKeyHeads)
    throw WeightStoreError("LoRA adapter GDN module targets a layer without valid GDN head geometry: " + label);
}

// Writes `rows` rows of `b` (starting at `srcRowBase` in source `b`) into
// bf16 [rows][paddedRank], optionally permuting value heads from tiled to
// grouped order starting at local row `tiledFrom` (UINT32_MAX: no permutation).
void writeB(uint16_t *dst, const std::vector<float> &b, uint32_t rawRank, uint32_t padded, uint32_t srcRowBase,
            uint32_t rows, double bScale, uint32_t tiledFrom, uint32_t keyHeads, uint32_t perKey, uint32_t headDim) {
  for (uint32_t row = 0; row < rows; ++row) {
    uint32_t localSrc = row;
    if (row >= tiledFrom) {
      const uint32_t offset = row - tiledFrom;
      const uint32_t head = offset / headDim, dim = offset % headDim;
      localSrc = tiledFrom + tiledToGroupedHead(head, keyHeads, perKey) * headDim + dim;
    }
    const uint64_t srcRow = uint64_t{srcRowBase + localSrc} * rawRank;
    const uint64_t dstRow = uint64_t{row} * padded;
    for (uint32_t j = 0; j < rawRank; ++j)
      dst[dstRow + j] = bf16(static_cast<float>(double(b[srcRow + j]) * bScale));
  }
}

// Writes `a` ([rawRank][cols]) into bf16 [padded][cols], optionally converting
// value-head column order between Tiled and Grouped.
void writeA(uint16_t *dst, const std::vector<float> &a, uint32_t rawRank, uint32_t cols, double aScale,
            bool permuteCols, bool tiledToGrouped, uint32_t keyHeads, uint32_t perKey, uint32_t headDim) {
  for (uint32_t r = 0; r < rawRank; ++r) {
    const uint64_t rowBase = uint64_t{r} * cols;
    for (uint32_t c = 0; c < cols; ++c) {
      uint32_t srcCol = c;
      if (permuteCols) {
        const uint32_t head = c / headDim, dim = c % headDim;
        const uint32_t srcHead =
            tiledToGrouped ? tiledToGroupedHead(head, keyHeads, perKey) : groupedToTiledHead(head, keyHeads, perKey);
        srcCol = srcHead * headDim + dim;
      }
      dst[rowBase + c] = bf16(static_cast<float>(double(a[rowBase + srcCol]) * aScale));
    }
  }
}

} // namespace

uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout) {
  const LoadedAdapter adapter = openAdapter(directory, layout);
  return adapterBytesFor(adapter.modules, groupPaddedRanks(adapter.modules));
}

void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const LoadedAdapter adapter = openAdapter(directory, layout);
  const Modules &modules = adapter.modules;
  const auto ranks = groupPaddedRanks(modules);
  const uint64_t totalBytes = adapterBytesFor(modules, ranks);

  struct Update final {
    uint32_t layer;
    Module module;
    size_t segment;
    uint32_t seed;
    uint32_t paddedRank;
    ModuleTensors tensors;
  };
  std::map<ops::Projection *, std::vector<Update>> updates;
  struct SharedLayerUpdates final {
    const ModuleTensors *gate = nullptr, *up = nullptr, *down = nullptr;
    uint32_t gateUpRank = 0, downRank = 0;
  };
  std::map<uint32_t, SharedLayerUpdates> sharedUpdates;

  for (const auto &[key, tensors] : modules) {
    const auto [layer, moduleId] = key;
    const auto module = static_cast<Module>(moduleId);
    const std::string label =
        "layer " + std::to_string(layer) + " " + std::string(moduleLabel(module, layout.source));
    if (layer >= layers.size())
      throw WeightStoreError("LoRA adapter module updates a projection the target does not have: " + label);
    const LoraLayerTargets &layerTargets = layers[layer];
    const uint32_t projRank = ranks.at({layer, rankGroup(module)});

    if (isSharedModule(module)) {
      if (!layerTargets.moe || !layerTargets.sharedSlices)
        throw WeightStoreError("LoRA adapter module updates a projection the target does not have: " + label);
      const ops::BlockMoeWeights &moe = *layerTargets.moe;
      const uint32_t slices = layerTargets.sharedSlices;
      if (moe.gate.shared.layout != ops::QuantizedSegment::Layout::Planes ||
          moe.up.shared.layout != ops::QuantizedSegment::Layout::Planes ||
          moe.down.shared.layout != ops::QuantizedSegment::Layout::Planes ||
          !moe.gate.shared.outputSize || moe.gate.shared.outputSize % slices)
        throw WeightStoreError("LoRA adapter shared-expert target has invalid weight layout: " + label);
      const uint32_t hidden = moe.gate.shared.inputSize;
      const uint32_t width = moe.gate.shared.outputSize / slices;
      if (moe.up.shared.outputSize != slices * width || moe.up.shared.inputSize != hidden ||
          moe.down.shared.outputSize != slices * hidden || moe.down.shared.inputSize != width ||
          width % GGUF_STAGED_COLUMNS || hidden % GGUF_STAGED_COLUMNS || width % 32 || hidden % 32 ||
          (slices > 1 && (width % QUANT_TILE_ROWS || hidden % QUANT_TILE_ROWS)))
        throw WeightStoreError("LoRA adapter shared-expert target has unsupported shape: " + label);
      const uint64_t expectedOut = module == Module::SharedDown ? hidden : uint64_t{slices} * width;
      const uint64_t expectedIn = module == Module::SharedDown ? uint64_t{slices} * width : hidden;
      if (tensors.a.cols != expectedIn || tensors.b.rows != expectedOut)
        throw WeightStoreError("LoRA adapter module does not match its projection of " + std::to_string(expectedOut) +
                               " x " + std::to_string(expectedIn) + ": " + label);
      SharedLayerUpdates &shared = sharedUpdates[layer];
      if (module == Module::SharedGate) {
        shared.gate = &tensors;
        shared.gateUpRank = projRank;
      } else if (module == Module::SharedUp) {
        shared.up = &tensors;
        shared.gateUpRank = projRank;
      } else {
        shared.down = &tensors;
        shared.downRank = projRank;
      }
      continue;
    }

    const auto [projection, segment] = target(layerTargets, module);
    if (!projection || segment >= projection->blocks().segments.size())
      throw WeightStoreError("LoRA adapter module updates a projection the target does not have: " + label);

    if (module == Module::GdnQkvGate) {
      requireGdnGeometry(layerTargets, label);
      if (projection->blocks().segments.size() < 2)
        throw WeightStoreError("LoRA adapter module updates a projection the target does not have: " + label);
      const ops::QuantizedSegment &s0 = projection->blocks().segments[0];
      const ops::QuantizedSegment &s1 = projection->blocks().segments[1];
      const uint32_t valueRows = layerTargets.gdnValueHeads * layerTargets.gdnHeadDimension;
      if (s0.outputSize < valueRows || s1.outputSize != valueRows ||
          tensors.a.cols != projection->inputSize || tensors.b.rows != uint64_t{s0.outputSize} + s1.outputSize ||
          s0.outputSize % GGUF_STAGED_COLUMNS || s1.outputSize % GGUF_STAGED_COLUMNS || projection->inputSize % 32)
        throw WeightStoreError("LoRA adapter module does not match its projection of " +
                               std::to_string(uint64_t{s0.outputSize} + s1.outputSize) + " x " +
                               std::to_string(projection->inputSize) + ": " + label);
    } else {
      const ops::QuantizedSegment &s = projection->blocks().segments[segment];
      if (module == Module::GdnQkv || module == Module::GdnGate || module == Module::GdnOutput) {
        requireGdnGeometry(layerTargets, label);
        const uint32_t valueRows = layerTargets.gdnValueHeads * layerTargets.gdnHeadDimension;
        if ((module == Module::GdnQkv && s.outputSize < valueRows) ||
            (module == Module::GdnGate && s.outputSize != valueRows) ||
            (module == Module::GdnOutput && projection->inputSize != valueRows))
          throw WeightStoreError("LoRA adapter GDN module does not match GDN head geometry: " + label);
      }
      if (tensors.a.cols != projection->inputSize || tensors.b.rows != s.outputSize ||
          s.outputSize % GGUF_STAGED_COLUMNS || projection->inputSize % 32)
        throw WeightStoreError("LoRA adapter module does not match its projection of " + std::to_string(s.outputSize) +
                               " x " + std::to_string(projection->inputSize) + ": " + label);
    }
    updates[projection].push_back(
        {layer, module, segment, layer * static_cast<uint32_t>(Module::Count) + moduleId, projRank, tensors});
  }

  // One buffer of every A and B, which the CPU reads too (ops::AneFfn).
  metal::MetalBuffer buffer =
      backend.allocateBuffer(totalBytes, metal::BufferStorage::Shared, "lora adapter");
  auto *base = static_cast<uint8_t *>(buffer.contents());
  std::memset(base, 0, buffer.sizeBytes());
  uint64_t offset = 0;
  const auto take = [&](uint64_t bytes) {
    const metal::MetalBuffer view = backend.view(buffer, offset, bytes);
    offset += aligned(bytes);
    return view;
  };

  for (auto &[projection, modulesOf] : updates) {
    const uint32_t inputSize = projection->inputSize, slots = static_cast<uint32_t>(modulesOf.size());
    const uint32_t rank = modulesOf.front().paddedRank;
    ops::ProjectionLora update;
    update.rank = rank;
    update.slots = slots;
    update.seed = modulesOf.front().seed;
    update.segments.resize(projection->blocks().segments.size());
    // The modules' A one after another; each slot is whole cache lines.
    const uint64_t aBytes = uint64_t{rank} * inputSize * sizeof(uint16_t);
    const uint64_t aOffset = offset;
    offset += aligned(slots * aBytes);
    for (uint32_t slot = 0; slot < slots; ++slot) {
      const Update &entry = modulesOf[slot];
      const LoraLayerTargets &layerTargets = layers[entry.layer];
      const uint32_t rawRank = entry.tensors.rank;
      const double scale = moduleScale(layout, rawRank);
      const std::vector<float> a = values(entry.tensors.a), b = values(entry.tensors.b);
      const auto [aScale, bScale] = balanceScales(b, scale);

      const uint32_t keyHeads = layerTargets.gdnKeyHeads;
      const uint32_t perKey = keyHeads ? layerTargets.gdnValueHeads / keyHeads : 1;
      const uint32_t headDim = layerTargets.gdnHeadDimension;
      const uint32_t valueRows = layerTargets.gdnValueHeads * headDim;
      const ops::GdnHeadOrder adapterOrder =
          layout.source == LoraSource::Gguf ? ops::GdnHeadOrder::Tiled : ops::GdnHeadOrder::Grouped;

      auto *aRows = reinterpret_cast<uint16_t *>(base + aOffset + slot * aBytes);
      const bool permuteA = entry.module == Module::GdnOutput && adapterOrder != layerTargets.gdnOutputHeadOrder;
      writeA(aRows, a, rawRank, inputSize, aScale, permuteA, adapterOrder == ops::GdnHeadOrder::Tiled, keyHeads,
             perKey, headDim);

      if (entry.module == Module::GdnQkvGate) {
        const uint32_t seg0Rows = projection->blocks().segments[0].outputSize;
        const uint32_t seg1Rows = projection->blocks().segments[1].outputSize;
        const uint32_t keyRows = seg0Rows - valueRows;
        const metal::MetalBuffer b0View = take(uint64_t{seg0Rows} * rank * sizeof(uint16_t));
        const metal::MetalBuffer b1View = take(uint64_t{seg1Rows} * rank * sizeof(uint16_t));
        writeB(static_cast<uint16_t *>(b0View.contents()), b, rawRank, rank, 0, seg0Rows, bScale,
               layout.source == LoraSource::Gguf ? keyRows : UINT32_MAX, keyHeads, perKey, headDim);
        writeB(static_cast<uint16_t *>(b1View.contents()), b, rawRank, rank, seg0Rows, seg1Rows, bScale,
               layout.source == LoraSource::Gguf ? 0u : UINT32_MAX, keyHeads, perKey, headDim);
        update.segments[0] = {b0View, slot};
        update.segments[1] = {b1View, slot};
      } else {
        const uint32_t outputSize = static_cast<uint32_t>(entry.tensors.b.rows);
        uint32_t tiledFrom = UINT32_MAX;
        if (layout.source == LoraSource::Gguf) {
          if (entry.module == Module::GdnQkv) tiledFrom = outputSize - valueRows;
          else if (entry.module == Module::GdnGate) tiledFrom = 0;
        }
        const metal::MetalBuffer bView = take(uint64_t{outputSize} * rank * sizeof(uint16_t));
        writeB(static_cast<uint16_t *>(bView.contents()), b, rawRank, rank, 0, outputSize, bScale, tiledFrom,
               keyHeads, perKey, headDim);
        update.segments[entry.segment] = {bView, slot};
      }
    }
    update.a = ops::QuantizedSegment::rows(GGUF_FMT_BF16, slots * rank, inputSize,
                                           backend.view(buffer, aOffset, slots * aBytes));
    projection->lora = std::move(update);
  }

  for (const auto &[layer, shared] : sharedUpdates) {
    const LoraLayerTargets &layerTargets = layers[layer];
    ops::BlockMoeWeights &moe = *layerTargets.moe;
    const uint32_t slices = layerTargets.sharedSlices;
    const uint32_t hidden = moe.gate.shared.inputSize;
    const uint32_t width = moe.gate.shared.outputSize / slices;
    const ops::Projection fullGate(moe.gate.shared.outputSize, hidden, ops::BlockWeights{{moe.gate.shared}});
    const ops::Projection fullUp(moe.up.shared.outputSize, hidden, ops::BlockWeights{{moe.up.shared}});
    const ops::Projection fullDown(moe.down.shared.outputSize, width, ops::BlockWeights{{moe.down.shared}});
    moe.sharedLora.clear();
    moe.sharedLora.reserve(slices);
    for (uint32_t s = 0; s < slices; ++s) {
      if (slices == 1) {
        moe.sharedLora.push_back({fullGate, fullUp, fullDown});
      } else {
        moe.sharedLora.push_back({
            fullGate.rows(backend, {{s * width, width}}),
            fullUp.rows(backend, {{s * width, width}}),
            fullDown.rows(backend, {{s * hidden, hidden}}),
        });
      }
    }
    const auto attachGateOrUp = [&](const ModuleTensors *tensors, Module module, ops::Projection ops::SharedExpertSlice::*field) {
      if (!tensors) return;
      const uint32_t rank = shared.gateUpRank, rawRank = tensors->rank;
      const std::vector<float> a = values(tensors->a), b = values(tensors->b);
      const auto [aScale, bScale] = balanceScales(b, moduleScale(layout, rawRank));
      const metal::MetalBuffer aView = take(uint64_t{rank} * hidden * sizeof(uint16_t));
      writeA(static_cast<uint16_t *>(aView.contents()), a, rawRank, hidden, aScale, false, false, 0, 1, 1);
      const uint32_t baseSeed = layer * static_cast<uint32_t>(Module::Count) + static_cast<uint32_t>(module);
      for (uint32_t s = 0; s < slices; ++s) {
        const metal::MetalBuffer bView = take(uint64_t{width} * rank * sizeof(uint16_t));
        writeB(static_cast<uint16_t *>(bView.contents()), b, rawRank, rank, s * width, width, bScale, UINT32_MAX, 0, 1,
               1);
        ops::ProjectionLora update;
        update.rank = rank;
        update.slots = 1;
        update.seed = baseSeed + s;
        update.a = ops::QuantizedSegment::rows(GGUF_FMT_BF16, rank, hidden, aView);
        update.segments = {{bView, 0}};
        (moe.sharedLora[s].*field).lora = std::move(update);
      }
    };
    attachGateOrUp(shared.gate, Module::SharedGate, &ops::SharedExpertSlice::gate);
    attachGateOrUp(shared.up, Module::SharedUp, &ops::SharedExpertSlice::up);
    if (shared.down) {
      const uint32_t rank = shared.downRank, rawRank = shared.down->rank;
      const std::vector<float> a = values(shared.down->a), b = values(shared.down->b);
      const auto [aScale, bScale] = balanceScales(b, moduleScale(layout, rawRank));
      const metal::MetalBuffer bView = take(uint64_t{hidden} * rank * sizeof(uint16_t));
      writeB(static_cast<uint16_t *>(bView.contents()), b, rawRank, rank, 0, hidden, bScale, UINT32_MAX, 0, 1, 1);
      const uint32_t baseSeed =
          layer * static_cast<uint32_t>(Module::Count) + static_cast<uint32_t>(Module::SharedDown);
      const uint64_t fullCols = uint64_t{slices} * width;
      for (uint32_t s = 0; s < slices; ++s) {
        const metal::MetalBuffer aView = take(uint64_t{rank} * width * sizeof(uint16_t));
        auto *aDst = static_cast<uint16_t *>(aView.contents());
        for (uint32_t r = 0; r < rawRank; ++r) {
          const uint64_t srcRow = uint64_t{r} * fullCols + uint64_t{s} * width;
          const uint64_t dstRow = uint64_t{r} * width;
          for (uint32_t c = 0; c < width; ++c)
            aDst[dstRow + c] = bf16(static_cast<float>(double(a[srcRow + c]) * aScale));
        }
        ops::ProjectionLora update;
        update.rank = rank;
        update.slots = 1;
        update.seed = baseSeed + s;
        update.a = ops::QuantizedSegment::rows(GGUF_FMT_BF16, rank, width, aView);
        update.segments = {{bView, 0}};
        moe.sharedLora[s].down.lora = std::move(update);
      }
    }
  }

  if (offset != totalBytes) throw std::logic_error("LoRA adapter byte layout mismatch");

  weights.manifestFingerprintSha256 =
      weightDigest(weights.manifestFingerprintSha256 + " lora " +
                   weightDigest(std::span(static_cast<const uint8_t *>(base), buffer.sizeBytes())));
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace splash::model
