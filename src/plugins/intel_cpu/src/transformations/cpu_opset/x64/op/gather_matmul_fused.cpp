// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gather_matmul_fused.hpp"

#include <memory>
#include <utility>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "transformations/itt.hpp"

namespace ov::intel_cpu {

GatherMatmulFused::GatherMatmulFused(const OutputVector& args, Config cfg) : Op(args), m_config(std::move(cfg)) {
    validate_and_infer_types();
}

bool GatherMatmulFused::is_compressed() const {
    return get_input_element_type(WEIGHT_SCALES) != ov::element::dynamic;
}

void GatherMatmulFused::validate_and_infer_types() {
    INTERNAL_OP_SCOPE(GatherMatmulFused_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this,
                          get_input_size() == INPUTS_NUM,
                          "Number of inputs is incorrect. Current value is: ",
                          get_input_size());

    const auto& a_shape = get_input_partial_shape(DATA);
    const auto& b_shape = get_input_partial_shape(WEIGHTS);
    const auto& indices_shape = get_input_partial_shape(INDICES);
    NODE_VALIDATION_CHECK(this, a_shape.rank().is_static() && a_shape.size() == 3, "Input A must be 3D");
    NODE_VALIDATION_CHECK(this, b_shape.rank().is_static() && b_shape.size() == 3, "Input B must be 3D");
    NODE_VALIDATION_CHECK(this,
                          indices_shape.rank().is_static() && indices_shape.size() == 2,
                          "Input indices must be 2D");
    if (a_shape[2].is_static() && b_shape[2].is_static()) {
        NODE_VALIDATION_CHECK(this, a_shape[2] == b_shape[2], "K dimension mismatch");
    }

    auto n = b_shape[1];
    if (m_config.activation == Activation::SWIGLU_CLAMP) {
        NODE_VALIDATION_CHECK(this,
                              n.is_dynamic() || n.get_length() % 2 == 0,
                              "SwiGLU needs an even number of output channels");
        NODE_VALIDATION_CHECK(this, m_config.gate_idx == 0 || m_config.gate_idx == 1, "gate_idx must be 0 or 1");
        n = n.is_dynamic() ? n : ov::Dimension(n.get_length() / 2);
    }

    if (m_config.weighted_sum) {
        const auto& w_shape = get_input_partial_shape(ROUTING_WEIGHTS);
        NODE_VALIDATION_CHECK(this,
                              w_shape.rank().is_static() && w_shape.size() == 3,
                              "Routing weights must be 3D [topk, M, 1]");
    }

    const auto out_type = m_config.out_type == ov::element::dynamic ? get_input_element_type(DATA) : m_config.out_type;
    const auto out_shape =
        m_config.weighted_sum ? ov::PartialShape{a_shape[1], n} : ov::PartialShape{indices_shape[1], a_shape[1], n};
    set_output_type(0, out_type, out_shape);
}

std::shared_ptr<Node> GatherMatmulFused::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    INTERNAL_OP_SCOPE(GatherMatmulFused_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<GatherMatmulFused>(new_args, m_config);
}

bool GatherMatmulFused::visit_attributes(ov::AttributeVisitor& visitor) {
    INTERNAL_OP_SCOPE(GatherMatmulFused_visit_attributes);
    int activation = static_cast<int>(m_config.activation);
    visitor.start_structure("config");
    visitor.on_attribute("activation", activation);
    visitor.on_attribute("gate_idx", m_config.gate_idx);
    visitor.on_attribute("swish_beta", m_config.swish_beta);
    visitor.on_attribute("gate_max", m_config.gate_max);
    visitor.on_attribute("up_min", m_config.up_min);
    visitor.on_attribute("up_max", m_config.up_max);
    visitor.on_attribute("up_add", m_config.up_add);
    visitor.on_attribute("weighted_sum", m_config.weighted_sum);
    visitor.on_attribute("out_type", m_config.out_type);
    visitor.finish_structure();
    m_config.activation = static_cast<Activation>(activation);
    return true;
}

}  // namespace ov::intel_cpu
