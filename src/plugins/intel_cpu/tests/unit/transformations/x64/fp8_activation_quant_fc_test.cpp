// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "transformations/cpu_opset/x64/pass/fp8_activation_quant_fc.hpp"

using namespace ov;
using namespace ov::intel_cpu;

namespace {

constexpr size_t IC = 64;
constexpr size_t OC = 32;

std::shared_ptr<op::v0::Constant> scalar(element::Type type, float value) {
    return op::v0::Constant::create(type, Shape{}, {value});
}

std::shared_ptr<Node> noBias() {
    return std::make_shared<op::v0::Constant>(element::dynamic, Shape{0});
}

// The weights are a Parameter: the pass only checks their type, and fp8 constants can't be compared by value
std::shared_ptr<Node> makeFc(const Output<Node>& src,
                             const Output<Node>& bias,
                             element::Type outType,
                             element::Type weiType = element::f8e4m3) {
    auto weights = std::make_shared<op::v0::Parameter>(weiType, Shape{OC, IC});
    auto scales = op::v0::Constant::create(element::f32, Shape{OC, 1}, std::vector<float>(OC, 0.5F));
    return std::make_shared<op::internal::FullyConnectedCompressed>(src, weights, bias, scales, outType);
}

// x -> Multiply(s) -> Clamp -> Convert(f8)
std::shared_ptr<Node> makeQuantize(const Output<Node>& x, float s) {
    auto mul = std::make_shared<op::v1::Multiply>(x, scalar(x.get_element_type(), s));
    auto clamp = std::make_shared<op::v0::Clamp>(mul, -448.0, 448.0);
    return std::make_shared<op::v0::Convert>(clamp, element::f8e4m3);
}

// decomposed FakeConvert (scale s) [-> Multiply(c)]
std::shared_ptr<Node> makeFakeConvert(const Output<Node>& x, float s, float c = 1.0F) {
    const auto type = x.get_element_type();
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, s), type);
    std::shared_ptr<Node> out = std::make_shared<op::v1::Multiply>(back, scalar(type, 1.0F / s));
    if (c != 1.0F) {
        out = std::make_shared<op::v1::Multiply>(out, scalar(type, c));
    }
    return out;
}

// [B, L, IC] -> [B, 1, IC]: the last token, as GenAI slices the lm_head src
std::shared_ptr<Node> makeLastTokenSlice(const Output<Node>& x) {
    auto i64 = [](int64_t v) {
        return op::v0::Constant::create(element::i64, Shape{1}, {v});
    };
    return std::make_shared<op::v8::Slice>(x, i64(-1), i64(-2), i64(-1), i64(1));
}

std::shared_ptr<Node> makeLastTokenStridedSlice(const Output<Node>& x) {
    auto i64 = [](std::vector<int64_t> v) {
        return op::v0::Constant::create(element::i64, Shape{v.size()}, v);
    };
    return std::make_shared<op::v1::StridedSlice>(x,
                                                  i64({0, -1, 0}),
                                                  i64({0, 0, 0}),
                                                  i64({1, 1, 1}),
                                                  std::vector<int64_t>{1, 0, 1},
                                                  std::vector<int64_t>{1, 1, 1});
}

std::shared_ptr<Model> makeModel(const OutputVector& outputs, const std::shared_ptr<op::v0::Parameter>& x) {
    // the src first, then the weights Parameters in topological order
    ParameterVector params{x};
    NodeVector roots;
    for (const auto& output : outputs) {
        roots.push_back(output.get_node_shared_ptr());
    }
    for (const auto& node : ov::topological_sort(roots)) {
        if (auto p = ov::as_type_ptr<op::v0::Parameter>(node); p && p != x) {
            params.push_back(p);
        }
    }
    return std::make_shared<Model>(outputs, params);
}

class Fp8ActivationQuantizationFCTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        // The values of the dequantization scale and of the bias are checked by Fp8ActivationQuantizationFCValues:
        // the comparator can't compare the empty bias constant by value.
        // no reference inference: fp8 inputs can't be generated
        comparator.disable(FunctionsComparator::CmpValues::ACCURACY);
    }
};

}  // namespace

// Static, quantized by the FC: the FC takes x, the scales go to its rt_info (checked by
// Fp8ActivationQuantizationFCValues)
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFC) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(x, noBias(), element::f32);
        // the comparator checks the rt_info values of the reference
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// The scale-down Multiply of ActivationsScaling (f16): x is rescaled by s * d, the bias is unchanged
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCWithScaleDownAndBias) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), bias, element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
        auto scaled = std::make_shared<op::v1::Multiply>(x, scalar(element::f16, 0.125F));
        auto fc = makeFc(scaled, bias, element::f16);
        // q = x' * (1 / d), d = 0.25 * 0.125
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 32.0F, 0.03125F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// One quantized activation shared by several FCs (q / k / v projections): every FC takes x and quantizes it
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCSharedActivation) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fq = makeFakeConvert(x, 2.0F);
        auto fc0 = makeFc(fq, noBias(), element::f32);
        auto fc1 = makeFc(fq, noBias(), element::f32);
        model = makeModel(OutputVector{fc0, fc1}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc0 = makeFc(x, noBias(), element::f32);
        auto fc1 = makeFc(x, noBias(), element::f32);
        setFp8StaticSrcQuantization(fc0, {element::f8e4m3, 2.0F, 0.5F});
        setFp8StaticSrcQuantization(fc1, {element::f8e4m3, 2.0F, 0.5F});
        model_ref = makeModel(OutputVector{fc0, fc1}, x);
    }
}

// A Clamp narrower than the fp8 range is not the fp8 saturation of the FC kernel: the fp8 tensor goes to the FC
TEST_F(Fp8ActivationQuantizationFCTest, StaticNarrowClampFeedsFp8) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto makeNarrowQuantize = [](const Output<Node>& x) {
        auto mul = std::make_shared<op::v1::Multiply>(x, scalar(x.get_element_type(), 4.0F));
        auto clamp = std::make_shared<op::v0::Clamp>(mul, -240.0, 240.0);
        return std::make_shared<op::v0::Convert>(clamp, element::f8e4m3);
    };
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto back = std::make_shared<op::v0::Convert>(makeNarrowQuantize(x), element::f32);
        auto dq = std::make_shared<op::v1::Multiply>(back, scalar(element::f32, 0.25F));
        auto fc = makeFc(dq, noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fc = makeFc(makeNarrowQuantize(x), noBias(), element::f32);
        auto dequantize = std::make_shared<op::v1::Multiply>(fc, scalar(element::f32, 0.25F));
        model_ref = makeModel(OutputVector{dequantize}, x);
    }
}

// Static, quantizeInFC = false: the fp8 tensor goes to the FC, the dequantization moves after it
TEST_F(Fp8ActivationQuantizationFCTest, Static) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true, false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeQuantize(x, 4.0F), noBias(), element::f32);
        auto dequantize = std::make_shared<op::v1::Multiply>(fc, scalar(element::f32, 0.25F));
        model_ref = makeModel(OutputVector{dequantize}, x);
    }
}

// The scale-down Multiply of ActivationsScaling (f16) folds into the dequantization, the bias is divided by it
TEST_F(Fp8ActivationQuantizationFCTest, StaticWithScaleDownAndBias) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true, false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), bias, element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        // d = 0.25 * 0.125
        auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 16.0F));
        auto fc = makeFc(makeQuantize(x, 4.0F), bias, element::f16);
        auto dequantize = std::make_shared<op::v1::Multiply>(fc, scalar(element::f16, 0.03125F));
        model_ref = makeModel(OutputVector{dequantize}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, Dynamic) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(x, noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, DynamicWithScaleDown) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), noBias(), element::f16);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
        auto scaled = std::make_shared<op::v1::Multiply>(x, scalar(element::f16, 0.125F));
        auto fc = makeFc(scaled, noBias(), element::f16);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// One quantized activation shared by several FCs (q / k / v projections): every FC is rewired
TEST_F(Fp8ActivationQuantizationFCTest, StaticSharedActivation) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true, false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto fq = makeFakeConvert(x, 2.0F);
        auto fc0 = makeFc(fq, noBias(), element::f32);
        auto fc1 = makeFc(fq, noBias(), element::f32);
        model = makeModel(OutputVector{fc0, fc1}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
        auto q = makeQuantize(x, 2.0F);
        auto fc0 = std::make_shared<op::v1::Multiply>(makeFc(q, noBias(), element::f32), scalar(element::f32, 0.5F));
        auto fc1 = std::make_shared<op::v1::Multiply>(makeFc(q, noBias(), element::f32), scalar(element::f32, 0.5F));
        model_ref = makeModel(OutputVector{fc0, fc1}, x);
    }
}

// A not shared Slice between the chain and the FC stays on x, the FC quantizes x with the static scale
TEST_F(Fp8ActivationQuantizationFCTest, StaticInFCThroughSlice) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenSlice(makeFakeConvert(x, 4.0F)), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenSlice(x), noBias(), element::f32);
        setFp8StaticSrcQuantization(fc, {element::f8e4m3, 4.0F, 0.25F});
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

TEST_F(Fp8ActivationQuantizationFCTest, DynamicThroughStridedSlice) {
    manager.register_pass<Fp8ActivationQuantizationFC>(false);
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenStridedSlice(makeFakeConvert(x, 4.0F)), noBias(), element::f32);
        model = makeModel(OutputVector{fc}, x);
    }
    {
        auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
        auto fc = makeFc(makeLastTokenStridedSlice(x), noBias(), element::f32);
        model_ref = makeModel(OutputVector{fc}, x);
    }
}

// The Slice output or the chain output is shared: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, SliceSharedUnchanged) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
    auto fq = makeFakeConvert(x, 4.0F);
    // the chain output also goes to the model output
    auto fc0 = makeFc(makeLastTokenSlice(fq), noBias(), element::f32);
    // the Slice output goes to two FCs
    auto slice = makeLastTokenSlice(makeFakeConvert(x, 2.0F));
    auto fc1 = makeFc(slice, noBias(), element::f32);
    auto fc2 = makeFc(slice, noBias(), element::f32);
    model = makeModel(OutputVector{fc0, fq, fc1, fc2}, x);
}

// The old static path would feed the fp8 tensor to the Slice: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, StaticNarrowClampThroughSliceUnchanged) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, -1, IC});
    auto mul = std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 4.0F));
    auto clamp = std::make_shared<op::v0::Clamp>(mul, -240.0, 240.0);
    auto back = std::make_shared<op::v0::Convert>(std::make_shared<op::v0::Convert>(clamp, element::f8e4m3),
                                                  element::f32);
    auto dq = std::make_shared<op::v1::Multiply>(back, scalar(element::f32, 0.25F));
    auto fc = makeFc(makeLastTokenSlice(dq), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// Not fp8 weights: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNonFp8Weights) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(makeFakeConvert(x, 4.0F), noBias(), element::f32, element::u8);
    model = makeModel(OutputVector{fc}, x);
}

// Per-channel dequantization scale: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativePerChannelScale) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto back = std::make_shared<op::v0::Convert>(makeQuantize(x, 4.0F), element::f32);
    auto perChannel = op::v0::Constant::create(element::f32, Shape{1, IC}, std::vector<float>(IC, 0.25F));
    auto fc = makeFc(std::make_shared<op::v1::Multiply>(back, perChannel), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// No static quantization in front of the FC: unchanged
TEST_F(Fp8ActivationQuantizationFCTest, NegativeNoFakeConvert) {
    manager.register_pass<Fp8ActivationQuantizationFC>(true);
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(std::make_shared<op::v1::Multiply>(x, scalar(element::f32, 0.25F)), noBias(), element::f32);
    model = makeModel(OutputVector{fc}, x);
}

// The scalar of the moved dequantization and the rescaled bias
TEST(Fp8ActivationQuantizationFCValues, StaticScaleAndBias) {
    auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
    auto bias = op::v0::Constant::create(element::f16, Shape{1, OC}, std::vector<float>(OC, 0.5F));
    auto fc = makeFc(makeFakeConvert(x, 4.0F, 0.125F), bias, element::f16);
    auto model = makeModel(OutputVector{fc}, x);

    ov::pass::Manager manager;
    manager.register_pass<Fp8ActivationQuantizationFC>(true, false);
    manager.run_passes(model);

    const auto dequantize = ov::as_type_ptr<op::v1::Multiply>(model->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_NE(dequantize, nullptr);
    const auto newFc = ov::as_type_ptr<op::internal::FullyConnectedCompressed>(dequantize->get_input_node_shared_ptr(0));
    ASSERT_NE(newFc, nullptr);
    EXPECT_EQ(newFc->get_input_element_type(0), element::f8e4m3);
    EXPECT_EQ(newFc->get_output_element_type(0), element::f16);

    const auto scale = ov::as_type_ptr<op::v0::Constant>(dequantize->get_input_node_shared_ptr(1));
    ASSERT_NE(scale, nullptr);
    EXPECT_EQ(scale->get_element_type(), element::f16);
    EXPECT_FLOAT_EQ(scale->cast_vector<float>()[0], 0.03125F);  // 0.25 * 0.125

    const auto newBias = ov::as_type_ptr<op::v0::Constant>(newFc->get_input_node_shared_ptr(2));
    ASSERT_NE(newBias, nullptr);
    for (const auto v : newBias->cast_vector<float>()) {
        EXPECT_FLOAT_EQ(v, 16.0F);  // 0.5 / 0.03125
    }
}

// A dequantization scale that does not fit in the f16 output keeps the graph unchanged
TEST(Fp8ActivationQuantizationFCValues, StaticScaleOutOfF16Range) {
    auto x = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{-1, IC});
    // 1 / s = 2^-15 is below the smallest normal f16 (2^-14)
    auto fc = makeFc(makeFakeConvert(x, 32768.0F), noBias(), element::f16);
    auto model = makeModel(OutputVector{fc}, x);

    ov::pass::Manager manager;
    manager.register_pass<Fp8ActivationQuantizationFC>(true, false);
    manager.run_passes(model);

    EXPECT_NE(ov::as_type_ptr<op::internal::FullyConnectedCompressed>(
                  model->get_results()[0]->get_input_node_shared_ptr(0)),
              nullptr);
}

// The static quantization moved into the FC: the multiplier and the dequantization scale in the FC rt_info
TEST(Fp8ActivationQuantizationFCValues, StaticInFCScales) {
    struct Case {
        element::Type type;
        float s;
        float c;
        float expectedScale;
        float expectedDequantScale;
    };
    // no rescale: the multiplier is s; rescaled by s * d = c: the multiplier is 1 / d = s / c
    for (const auto& test : {Case{element::f32, 4.0F, 1.0F, 4.0F, 0.25F}, Case{element::f16, 4.0F, 0.125F, 32.0F, 0.03125F}}) {
        auto x = std::make_shared<op::v0::Parameter>(test.type, PartialShape{-1, IC});
        auto fc = makeFc(makeFakeConvert(x, test.s, test.c), noBias(), test.type);
        auto model = makeModel(OutputVector{fc}, x);

        ov::pass::Manager manager;
        manager.register_pass<Fp8ActivationQuantizationFC>(true);
        manager.run_passes(model);

        const auto newFc = ov::as_type_ptr<op::internal::FullyConnectedCompressed>(
            model->get_results()[0]->get_input_node_shared_ptr(0));
        ASSERT_NE(newFc, nullptr);
        EXPECT_EQ(newFc->get_input_element_type(0), test.type);
        const auto quantization = getFp8StaticSrcQuantization(newFc);
        ASSERT_TRUE(quantization.has_value());
        EXPECT_EQ(quantization->type, element::f8e4m3);
        EXPECT_FLOAT_EQ(quantization->scale, test.expectedScale);
        EXPECT_FLOAT_EQ(quantization->dequantScale, test.expectedDequantScale);
    }
}

// The rt_info value is a string (survives the model cache) and round trips exactly
TEST(Fp8ActivationQuantizationFCValues, RtInfoRoundTrip) {
    auto x = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    auto fc = makeFc(x, noBias(), element::f32);
    EXPECT_FALSE(getFp8StaticSrcQuantization(fc).has_value());

    const Fp8StaticSrcQuantization quantization{element::f8e5m2, 74.6666717529296875F, 0.0133928572F};
    setFp8StaticSrcQuantization(fc, quantization);
    EXPECT_TRUE(fc->get_rt_info().begin()->second.is<std::string>());
    // as read back from a serialized model
    const auto value = fc->get_rt_info().begin()->second.as<std::string>();
    fc->get_rt_info().begin()->second = ov::Any(value);
    const auto restored = getFp8StaticSrcQuantization(fc);
    ASSERT_TRUE(restored.has_value());
    EXPECT_EQ(restored->type, element::f8e5m2);
    EXPECT_EQ(restored->scale, quantization.scale);
    EXPECT_EQ(restored->dequantScale, quantization.dequantScale);

    fc->get_rt_info().begin()->second = std::string("f8e4m3;garbage");
    EXPECT_FALSE(getFp8StaticSrcQuantization(fc).has_value());
}
