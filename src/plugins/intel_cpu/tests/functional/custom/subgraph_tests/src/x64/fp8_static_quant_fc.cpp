// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/precision_support.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {

/*
 * Static fp8 activation quantization (FakeConvert, as in NNCF fp8 W8A8 models) shared by two FCs with fp8 weights:
 *
 *   x -> FakeConvert(s) -> MatMul(fp8 W0) [-> Add(bias)]
 *                       -> MatMul(fp8 W1)
 *
 * On AMX-FP8 the FakeConvert moves into the native f8 x f8 FCs (quantized by the FC with s), or is dropped for the
 * per-token dynamic quantization when DYNAMIC_QUANTIZATION_GROUP_SIZE is set. Covers M == 1 (decode) and M > 1
 * (prefill) on the same compiled model.
 */
using Fp8StaticQuantFCParams = std::tuple<InputShape,
                                          ov::Shape,          // weights [K, N]
                                          ov::element::Type,  // fp8 type (FakeConvert and weights)
                                          ov::AnyMap>;        // config

class Fp8StaticQuantFC : public testing::WithParamInterface<Fp8StaticQuantFCParams>,
                         virtual public SubgraphBaseTest,
                         public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<Fp8StaticQuantFCParams>& obj) {
        const auto& [shape, weightsShape, fp8Type, config] = obj.param;
        std::ostringstream result;
        result << "IS=" << shape << "_W=" << weightsShape << "_" << fp8Type << "_config=(";
        for (const auto& entry : config) {
            result << entry.first << "=" << entry.second.as<std::string>() << "_";
        }
        result << ")";
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [shape, weightsShape, fp8Type, config] = GetParam();
        configuration.insert(config.begin(), config.end());
        init_input_shapes({shape});
        m_fp8Type = fp8Type;

        // activations quantized to fp8 (relative rounding error up to 2^-4 for e4m3, 2^-3 for e5m2)
        const bool isE4M3 = fp8Type == ov::element::f8e4m3;
        abs_threshold = 0.2;
        rel_threshold = isE4M3 ? 0.03 : 0.06;
        const auto dqGroupSize = config.find(ov::hint::dynamic_quantization_group_size.name());
        if (dqGroupSize != config.end() && dqGroupSize->second.as<uint64_t>() != 0) {
            // the dynamic per-token quantization replaces the FakeConvert scale of the reference: the activations
            // are rounded with a different scale, so the deviation from the reference is not only the FC rounding
            abs_threshold = isE4M3 ? 0.4 : 0.6;
        }

        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        // part of the inputs (|x| <= 4) saturate: 4 * s > FP8_MAX
        const float scale = fp8Type == ov::element::f8e4m3 ? 120.0F : 16000.0F;
        auto fakeConvert = std::make_shared<ov::op::v13::FakeConvert>(
            x,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {scale}),
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0F}),
            fp8Type);

        ov::OutputVector outputs;
        for (size_t i = 0; i < 2; i++) {
            const auto weights = ov::test::utils::initMatMulDecompressionSubgraph(weightsShape,
                                                                                  -1,
                                                                                  ov::element::f32,
                                                                                  fp8Type,
                                                                                  ov::element::f32,
                                                                                  ov::element::f32,
                                                                                  false,
                                                                                  ov::test::utils::DecompressionType::full,
                                                                                  ov::test::utils::DecompressionType::empty,
                                                                                  false,
                                                                                  std::nullopt,
                                                                                  i + 1);
            std::shared_ptr<ov::Node> fc = std::make_shared<ov::op::v0::MatMul>(fakeConvert, weights);
            if (i == 0) {
                const auto bias = ov::test::utils::make_constant(ov::element::f32, ov::Shape{weightsShape[1]});
                fc = std::make_shared<ov::op::v1::Add>(fc, bias);
            }
            outputs.push_back(fc);
        }
        function = std::make_shared<ov::Model>(outputs, ov::ParameterVector{x}, "Fp8StaticQuantFC");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto input = function->input(0);
        ov::test::utils::InputGenerateData data(-4, 8, 64, 1);
        auto t = ov::test::utils::create_and_fill_tensor(input.get_element_type(), targetInputStaticShapes[0], data);
        inputs.insert({input.get_node_shared_ptr(), t});
    }

    void check_results() {
        const auto runtimeModel = compiledModel.get_runtime_model();
        size_t fcCount = 0;
        for (const auto& node : runtimeModel->get_ops()) {
            const auto type = node->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
            if (type == "FullyConnected") {
                fcCount++;
                // native: the fp8 weights stay compressed
                EXPECT_EQ(node->get_input_element_type(1), m_fp8Type) << node->get_friendly_name();
                const auto implType = node->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>();
                EXPECT_NE(implType.find("brgemm"), std::string::npos) << implType;
            }
            // the FakeConvert is neither executed (no Convert to fp8) nor turned into a fp8 FC src; only the
            // weights (constant path) stay fp8
            const auto isFp8 = [](const ov::element::Type& precision) {
                return precision == ov::element::f8e4m3 || precision == ov::element::f8e5m2;
            };
            if (type == "FullyConnected") {
                EXPECT_FALSE(isFp8(node->get_input_element_type(0))) << node->get_friendly_name() << " has a fp8 src";
            }
            if (type == "Convert" || type == "Eltwise" || type == "Subgraph") {
                for (const auto& output : node->outputs()) {
                    EXPECT_FALSE(isFp8(output.get_element_type()))
                        << type << " " << node->get_friendly_name() << " has a fp8 output";
                }
            }
        }
        EXPECT_EQ(fcCount, 2U);
    }

private:
    ov::element::Type m_fp8Type;
};

TEST_P(Fp8StaticQuantFC, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    if (!ov::intel_cpu::hasFp8NativeMatmulSupport()) {
        GTEST_SKIP() << "AMX-FP8 is not supported";
    }
    run();
    check_results();
}

namespace {

const std::vector<InputShape> inputShapes = {
    // M == 1 (decode) and M > 1 (prefill) on the same compiled model
    {{-1, 256}, {{1, 256}, {17, 256}, {1, 256}}},
    {{1, -1, 256}, {{1, 1, 256}, {1, 33, 256}}},
};

std::vector<ov::AnyMap> configs() {
    std::vector<ov::AnyMap> result;
    for (const auto& precision : {ov::element::f32, ov::element::bf16, ov::element::f16}) {
        // static (the default): quantized by the FC with the FakeConvert scale
        result.push_back({ov::hint::inference_precision(precision)});
        // dynamic: per-token quantization
        result.push_back({ov::hint::inference_precision(precision), ov::hint::dynamic_quantization_group_size(32)});
    }
    return result;
}

INSTANTIATE_TEST_SUITE_P(smoke_Fp8StaticQuantFC,
                         Fp8StaticQuantFC,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(ov::Shape{256, 128}),
                                            ::testing::Values(ov::element::f8e4m3, ov::element::f8e5m2),
                                            ::testing::ValuesIn(configs())),
                         Fp8StaticQuantFC::getTestCaseName);

}  // namespace

}  // namespace test
}  // namespace ov
