// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <limits>
#include <memory>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_cpu {

/// GatherMatmul (optionally compressed) with an epilogue applied to the per-expert matmul result:
/// - SWIGLU_CLAMP: the gate / up halves are interleaved with stride 2 along N (gpt-oss experts);
///   out = (clamp(up, up_min, up_max) + up_add) * swish(min(gate, gate_max), swish_beta), N is halved.
/// - weighted_sum: the results of the activated experts are multiplied by the routing weights
///   [topk, M, 1] and summed, so the output is [M, N] instead of [topk, M, N].
/// Inputs: data, weights, indices, bias, weight scales, weight zero points, routing weights. The absent
/// ones are empty constants (element::dynamic, Shape{0}), like GatherMatmulCompressed without zero points.
class GatherMatmulFused : public ov::op::Op {
public:
    OPENVINO_OP("GatherMatmulFused", "cpu_plugin_opset");

    enum InputId : uint8_t {
        DATA = 0,
        WEIGHTS,
        INDICES,
        BIAS,
        WEIGHT_SCALES,
        WEIGHT_ZERO_POINTS,
        ROUTING_WEIGHTS,
        INPUTS_NUM,
    };

    enum class Activation : uint8_t {
        NONE = 0,
        SWIGLU_CLAMP = 1,
    };

    struct Config {
        Activation activation = Activation::NONE;
        // Lane of the gate in the interleaved gate / up pairs (0 or 1)
        int gate_idx = 0;
        float swish_beta = 1.0F;
        float gate_max = std::numeric_limits<float>::max();
        float up_min = std::numeric_limits<float>::lowest();
        float up_max = std::numeric_limits<float>::max();
        float up_add = 0.0F;
        bool weighted_sum = false;
        // Output element type, dynamic means the data input type
        ov::element::Type out_type = ov::element::dynamic;
    };

    GatherMatmulFused() = default;

    GatherMatmulFused(const OutputVector& args, Config cfg);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;

    void validate_and_infer_types() override;

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    [[nodiscard]] const Config& get_config() const {
        return m_config;
    }

    // Weights are compressed when the scales input is present
    [[nodiscard]] bool is_compressed() const;

private:
    Config m_config{};
};

}  // namespace ov::intel_cpu
