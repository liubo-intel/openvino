// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gather_matmul_fusion.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "transformations/cpu_opset/x64/op/gather_matmul_fused.hpp"

using namespace ov::pass;

namespace ov::intel_cpu {

namespace {

using ov::op::internal::GatherMatmul;
using ov::op::internal::GatherMatmulCompressed;

std::optional<float> scalar_value(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    if (!constant || ov::shape_size(constant->get_shape()) != 1) {
        return std::nullopt;
    }
    return constant->cast_vector<float>()[0];
}

std::optional<int64_t> scalar_int(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    if (!constant || ov::shape_size(constant->get_shape()) != 1) {
        return std::nullopt;
    }
    return constant->cast_vector<int64_t>()[0];
}

// Start of a Slice taking every second element of the last axis of a rank 3 tensor with N elements there
std::optional<int64_t> stride2_last_axis_start(const std::shared_ptr<ov::Node>& slice, int64_t N) {
    const auto start = scalar_int(slice->input_value(1));
    const auto stop = scalar_int(slice->input_value(2));
    const auto step = scalar_int(slice->input_value(3));
    const auto axis = scalar_int(slice->input_value(4));
    if (!start || !stop || !step || !axis) {
        return std::nullopt;
    }
    if (*step != 2 || (*axis != 2 && *axis != -1) || (*start != 0 && *start != 1) || *stop < N) {
        return std::nullopt;
    }
    return start;
}

bool is_plain_gather_matmul(const std::shared_ptr<ov::Node>& node) {
    if (!ov::is_type<GatherMatmul>(node)) {
        return false;
    }
    const auto& wei_shape = node->get_input_partial_shape(1);
    return wei_shape.rank().is_static() && wei_shape.size() == 3 && wei_shape[1].is_static() &&
           node->get_output_element_type(0).is_real();
}

// Inputs of GatherMatmulFused built from a (compressed) GatherMatmul, the routing weights excluded
ov::OutputVector fused_inputs(const std::shared_ptr<ov::Node>& gather_matmul) {
    auto empty = [] {
        return std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0});
    };
    ov::OutputVector inputs{gather_matmul->input_value(0),
                            gather_matmul->input_value(1),
                            gather_matmul->input_value(2),
                            gather_matmul->input_value(3)};
    if (ov::is_type<GatherMatmulCompressed>(gather_matmul)) {
        inputs.push_back(gather_matmul->input_value(4));
        inputs.push_back(gather_matmul->input_value(5));
    } else {
        inputs.push_back(empty());
        inputs.push_back(empty());
    }
    inputs.push_back(empty());
    return inputs;
}

}  // namespace

GatherMatmulSwiGLUFusion::GatherMatmulSwiGLUFusion() {
    MATCHER_SCOPE(GatherMatmulSwiGLUFusion);
    using namespace ov::pass::pattern;

    auto gather_matmul_m = wrap_type<GatherMatmul>(consumers_count(2));

    // Pattern copied from Convert2GatherMatmulMoeBlockToMoeOp: up branch Slice -> Clamp -> Add,
    // gate branch Slice -> Minimum -> Swish
    auto slice_up_m =
        wrap_type<ov::op::v8::Slice>({gather_matmul_m, any_input(), any_input(), any_input(), any_input()},
                                     consumers_count(1));
    auto clamp_m = wrap_type<ov::op::v0::Clamp>({slice_up_m}, consumers_count(1));
    auto up_add_m = wrap_type<ov::op::v1::Add>({clamp_m, wrap_const()}, consumers_count(1));

    auto slice_gate_m =
        wrap_type<ov::op::v8::Slice>({gather_matmul_m, any_input(), any_input(), any_input(), any_input()},
                                     consumers_count(1));
    auto gate_min_m = wrap_type<ov::op::v1::Minimum>({slice_gate_m, wrap_const()}, consumers_count(1));
    auto swish_beta_m = wrap_const();
    auto swish_m = wrap_type<ov::op::v4::Swish>({gate_min_m, swish_beta_m}, consumers_count(1));

    auto multiply_m = wrap_type<ov::op::v1::Multiply>({up_add_m, swish_m});

    matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto gather_matmul = pm.at(gather_matmul_m).get_node_shared_ptr();
        if (!is_plain_gather_matmul(gather_matmul) || transformation_callback(gather_matmul)) {
            return false;
        }
        const int64_t N = gather_matmul->get_input_partial_shape(1)[1].get_length();
        if (N % 2 != 0) {
            return false;
        }

        const auto gate_start = stride2_last_axis_start(pm.at(slice_gate_m).get_node_shared_ptr(), N);
        const auto up_start = stride2_last_axis_start(pm.at(slice_up_m).get_node_shared_ptr(), N);
        if (!gate_start || !up_start || *gate_start == *up_start) {
            return false;
        }

        const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(pm.at(clamp_m).get_node_shared_ptr());
        const auto up_add = scalar_value(pm.at(up_add_m).get_node_shared_ptr()->input_value(1));
        const auto gate_max = scalar_value(pm.at(gate_min_m).get_node_shared_ptr()->input_value(1));
        const auto swish_beta = scalar_value(pm.at(swish_beta_m));
        if (!clamp || !up_add || !gate_max || !swish_beta) {
            return false;
        }

        GatherMatmulFused::Config config;
        config.activation = GatherMatmulFused::Activation::SWIGLU_CLAMP;
        config.gate_idx = static_cast<int>(*gate_start);
        config.swish_beta = *swish_beta;
        config.gate_max = *gate_max;
        config.up_min = static_cast<float>(clamp->get_min());
        config.up_max = static_cast<float>(clamp->get_max());
        config.up_add = *up_add;

        const auto multiply = pm.at(multiply_m).get_node_shared_ptr();
        config.out_type = multiply->get_output_element_type(0);

        auto fused = std::make_shared<GatherMatmulFused>(fused_inputs(gather_matmul), config);
        fused->set_friendly_name(gather_matmul->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), fused);
        ov::replace_node(multiply, fused);
        return true;
    };

    auto matcher = std::make_shared<Matcher>(multiply_m, matcher_name);
    register_matcher(matcher, callback);
}

GatherMatmulWeightedSumFusion::GatherMatmulWeightedSumFusion() {
    MATCHER_SCOPE(GatherMatmulWeightedSumFusion);
    using namespace ov::pass::pattern;

    auto gather_matmul_m = wrap_type<GatherMatmul>(consumers_count(1));
    auto routing_m = any_input();
    auto multiply_m = wrap_type<ov::op::v1::Multiply>({gather_matmul_m, routing_m}, consumers_count(1));
    auto axes_m = wrap_const();
    auto reduce_m = wrap_type<ov::op::v1::ReduceSum>({multiply_m, axes_m});
    auto squeeze_m = optional<ov::op::v0::Squeeze>({reduce_m, wrap_const()});

    matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        const auto gather_matmul = pm.at(gather_matmul_m).get_node_shared_ptr();
        if (!is_plain_gather_matmul(gather_matmul) || transformation_callback(gather_matmul)) {
            return false;
        }

        const auto reduce = ov::as_type_ptr<ov::op::v1::ReduceSum>(pm.at(reduce_m).get_node_shared_ptr());
        const auto axis = scalar_int(pm.at(axes_m));
        if (!reduce || !axis || (*axis != 0 && *axis != -3)) {
            return false;
        }
        const bool has_squeeze = pm.count(squeeze_m) > 0;
        if (has_squeeze) {
            const auto squeeze_axis = scalar_int(pm.at(squeeze_m).get_node_shared_ptr()->input_value(1));
            if (!reduce->get_keep_dims() || !squeeze_axis || *squeeze_axis != 0) {
                return false;
            }
        } else if (reduce->get_keep_dims()) {
            return false;
        }

        // Routing weights [topk, M, 1], topk being the number of indices per row
        const auto routing = pm.at(routing_m);
        const auto& w_shape = routing.get_partial_shape();
        const auto& indices_shape = gather_matmul->get_input_partial_shape(2);
        if (w_shape.rank().is_dynamic() || w_shape.size() != 3 || w_shape[2] != 1 || w_shape[0].is_dynamic() ||
            indices_shape[1].is_dynamic() || w_shape[0] != indices_shape[1] || !routing.get_element_type().is_real()) {
            return false;
        }
        const auto multiply = pm.at(multiply_m).get_node_shared_ptr();
        if (multiply->get_output_partial_shape(0) != gather_matmul->get_output_partial_shape(0)) {
            return false;
        }

        const auto root = has_squeeze ? pm.at(squeeze_m).get_node_shared_ptr() : reduce;
        GatherMatmulFused::Config config;
        config.weighted_sum = true;
        config.out_type = root->get_output_element_type(0);

        auto inputs = fused_inputs(gather_matmul);
        inputs[GatherMatmulFused::ROUTING_WEIGHTS] = routing;
        auto fused = std::make_shared<GatherMatmulFused>(inputs, config);
        if (fused->get_output_partial_shape(0) != root->get_output_partial_shape(0) &&
            !fused->get_output_partial_shape(0).compatible(root->get_output_partial_shape(0))) {
            return false;
        }
        fused->set_friendly_name(gather_matmul->get_friendly_name());
        ov::copy_runtime_info(m.get_matched_nodes(), fused);
        ov::replace_node(root, fused);
        return true;
    };

    auto matcher = std::make_shared<Matcher>(squeeze_m, matcher_name);
    register_matcher(matcher, callback);
}

}  // namespace ov::intel_cpu
