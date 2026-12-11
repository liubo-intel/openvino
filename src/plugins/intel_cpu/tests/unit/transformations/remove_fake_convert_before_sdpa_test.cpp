// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/cpu_opset/common/pass/remove_fake_convert_before_sdpa.hpp"

using namespace ov;

namespace {

std::shared_ptr<Node> fake_convert(const Output<Node>& x) {
    auto scale = op::v0::Constant::create(element::f32, Shape{}, {2.0f});
    auto shift = op::v0::Constant::create(element::f32, Shape{}, {0.0f});
    return std::make_shared<op::v13::FakeConvert>(x, scale, shift, element::f8e4m3);
}

// GQA K / V: [B, 2, L, 16] -> Unsqueeze(2) -> Broadcast [B, 2, 2, L, 16] -> Reshape [B, 4, L, 16]
Output<Node> gqa_expand(const Output<Node>& kv) {
    auto unsq = std::make_shared<op::v0::Unsqueeze>(kv, op::v0::Constant::create(element::i64, Shape{1}, {2}));
    auto bcst = std::make_shared<op::v3::Broadcast>(unsq,
                                                    op::v0::Constant::create(element::i64, Shape{5}, {1, 1, 2, 1, 1}),
                                                    op::BroadcastType::BIDIRECTIONAL);
    return std::make_shared<op::v1::Reshape>(bcst,
                                             op::v0::Constant::create(element::i64, Shape{4}, {0, 4, -1, 16}),
                                             true);
}

// with_fc: FakeConvert on Q, and on K / V between the past-KV Concat and the GQA expansion
std::shared_ptr<Model> make_model(bool with_fc, bool fc_on_mask = false) {
    auto q = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 4, -1, 16});
    auto past_k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 2, -1, 16});
    auto cur_k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 2, -1, 16});
    auto past_v = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 2, -1, 16});
    auto cur_v = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 2, -1, 16});
    auto mask = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 1, -1, -1});

    auto k = std::make_shared<op::v0::Concat>(OutputVector{past_k, cur_k}, 2);
    auto v = std::make_shared<op::v0::Concat>(OutputVector{past_v, cur_v}, 2);
    Output<Node> q_in = with_fc ? fake_convert(q)->output(0) : q->output(0);
    Output<Node> k_in = with_fc ? fake_convert(k)->output(0) : k->output(0);
    Output<Node> v_in = with_fc ? fake_convert(v)->output(0) : v->output(0);
    Output<Node> mask_in = fc_on_mask ? fake_convert(mask)->output(0) : mask->output(0);
    auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(q_in, gqa_expand(k_in), gqa_expand(v_in), mask_in, false);
    return std::make_shared<Model>(OutputVector{sdpa, k, v}, ParameterVector{q, past_k, cur_k, past_v, cur_v, mask});
}

}  // namespace

TEST_F(TransformationTestsF, RemoveFakeConvertBeforeSDPA_QKV) {
    model = make_model(true);
    manager.register_pass<ov::intel_cpu::RemoveFakeConvertBeforeSDPA>();
    model_ref = make_model(false);
}

TEST_F(TransformationTestsF, RemoveFakeConvertBeforeSDPA_NoFakeConvert) {
    model = make_model(false);
    manager.register_pass<ov::intel_cpu::RemoveFakeConvertBeforeSDPA>();
}

// only Q / K / V are touched, a FakeConvert on the attention mask is kept
TEST_F(TransformationTestsF, RemoveFakeConvertBeforeSDPA_MaskKept) {
    model = make_model(true, true);
    manager.register_pass<ov::intel_cpu::RemoveFakeConvertBeforeSDPA>();
    model_ref = make_model(false, true);
}

// a FakeConvert shared with a non-SDPA consumer stays on that consumer
TEST_F(TransformationTestsF, RemoveFakeConvertBeforeSDPA_SharedFakeConvert) {
    auto build = [](bool on_sdpa) {
        auto q = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 4, 8, 16});
        auto k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 4, 8, 16});
        auto v = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, 4, 8, 16});
        auto fc = fake_convert(q);
        auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(on_sdpa ? fc->output(0) : q->output(0),
                                                                         k,
                                                                         v,
                                                                         false);
        auto mm = std::make_shared<op::v0::MatMul>(fc, k, false, true);
        return std::make_shared<Model>(OutputVector{sdpa, mm}, ParameterVector{q, k, v});
    };
    model = build(true);
    manager.register_pass<ov::intel_cpu::RemoveFakeConvertBeforeSDPA>();
    model_ref = build(false);
}
