#pragma once

#include "metal/MetalBackend.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <variant>
#include <vector>

namespace splash::model {

// A LoRA adapter beside a target: a PEFT checkpoint in lora/
// (adapter_config.json + adapter_model.safetensors) or a llama.cpp/Splash GGUF
// adapter (adapter.gguf or a single *.gguf), applied as loaded instead of
// merged into the quantized weights. Each module updates its projection:
// y = W x + scale B (A x) (ops::ProjectionLora), with scale = lora_alpha /
// module_rank for GGUF adapters and layout.scale for PEFT. Supported modules
// are attention (q/k/v/o), GDN (qkv_gate or qkv/gate, and out), dense FFN
// (gate/up/down), and MoE shared-expert FFN (gate/up/down); a tensor of any
// other name is refused, and so is a module of a layer that has no such
// projection.

// A layer's projections a module may update; null where the layer has none.
struct LoraLayerTargets final {
  // The attention's packed q, k and v, and its output.
  ops::Projection *attentionInput = nullptr, *attentionOutput = nullptr;
  ops::Projection *gate = nullptr, *up = nullptr, *down = nullptr;
  // The GDN's packed qkv|z|ab, its output, and its value-head geometry.
  ops::Projection *gdnInput = nullptr, *gdnOutput = nullptr;
  ops::GdnHeadOrder gdnOutputHeadOrder = ops::GdnHeadOrder::Grouped;
  uint32_t gdnKeyHeads = 0, gdnValueHeads = 0, gdnHeadDimension = 0;
  // The MoE block's shared expert, where the layer has one.
  ops::BlockMoeWeights *moe = nullptr;
  uint32_t sharedSlices = 0;
};

// The bytes attachLoraAdapter allocates for the adapter in `directory`.
[[nodiscard]] uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout);

// Attaches the adapter's updates to `layers`' projections and counts them in
// `weights`: its allocation, and its fingerprint, which then covers the
// updates' values.
void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights);

// The projections of a family's layer: its attention or GDN mixer's and its
// dense FFN's or MoE shared expert's, by the members the families name them
// with.
template <class Layer>
[[nodiscard]] LoraLayerTargets loraLayerTargets(Layer &layer, const QwenTargetDimensions &dimensions) {
  LoraLayerTargets targets;
  // A family whose layers are not Qwen's has none (inspectModelRoot refuses
  // its adapter).
  if constexpr (requires { std::get_if<QwenAttentionWeights>(&layer.mixer); }) {
    if (auto *attention = std::get_if<QwenAttentionWeights>(&layer.mixer)) {
      targets.attentionInput = &attention->inputProjection;
      targets.attentionOutput = &attention->outputProjection;
    } else if (auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) {
      targets.gdnInput = &gdn->inputProjection;
      targets.gdnOutput = &gdn->outputProjection;
      targets.gdnOutputHeadOrder = gdn->outputHeadOrder;
      targets.gdnKeyHeads = dimensions.gdnKeyHeads;
      targets.gdnValueHeads = dimensions.gdnValueHeads;
      targets.gdnHeadDimension = dimensions.gdnHeadDimension;
    }
  }
  const auto ffnVisitor = [&](auto &ffn) {
    if constexpr (requires { ffn.gate.outputSize; ffn.up.outputSize; ffn.down.outputSize; }) {
      targets.gate = &ffn.gate;
      targets.up = &ffn.up;
      targets.down = &ffn.down;
    } else if constexpr (std::is_same_v<std::remove_cvref_t<decltype(ffn)>, ops::BlockMoeWeights>) {
      targets.moe = &ffn;
      targets.sharedSlices = dimensions.sharedExpertSlices;
    }
  };
  if constexpr (requires { layer.gateProjection; }) {
    targets.gate = &layer.gateProjection;
    targets.up = &layer.upProjection;
    targets.down = &layer.downProjection;
  } else if constexpr (requires { std::visit(ffnVisitor, layer.ffn); }) {
    std::visit(ffnVisitor, layer.ffn);
  } else if constexpr (requires { layer.ffn.router; }) {
    ffnVisitor(layer.ffn);
  }
  return targets;
}

template <class Weights>
void attachLoraAdapter(metal::MetalBackend &backend, Weights &weights, const std::filesystem::path &directory,
                       const LoraAdapterLayout &layout) {
  std::vector<LoraLayerTargets> layers;
  layers.reserve(weights.layers.size());
  for (auto &layer : weights.layers) layers.push_back(loraLayerTargets(layer, weights.layout));
  attachLoraAdapter(backend, layers, directory, layout, weights);
}

} // namespace splash::model
