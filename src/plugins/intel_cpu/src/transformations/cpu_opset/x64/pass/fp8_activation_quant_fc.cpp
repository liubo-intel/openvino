// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fp8_activation_quant_fc.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape_util.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

namespace {

bool isFp8(const ov::element::Type& type) {
    return any_of(type, ov::element::f8e4m3, ov::element::f8e5m2);
}

std::optional<double> scalarConstant(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    if (!constant || ov::shape_size(constant->get_shape()) != 1 || !constant->get_element_type().is_real()) {
        return std::nullopt;
    }
    return constant->cast_vector<double>()[0];
}

// For Multiply(data, scalar constant) returns {data, scalar}
std::optional<std::pair<ov::Output<ov::Node>, double>> scalarMultiply(const ov::Output<ov::Node>& output) {
    const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(output.get_node_shared_ptr());
    if (!multiply) {
        return std::nullopt;
    }
    for (size_t i = 0; i < 2; i++) {
        if (const auto value = scalarConstant(multiply->input_value(i))) {
            return std::make_pair(multiply->input_value(1 - i), *value);
        }
    }
    return std::nullopt;
}

constexpr double f16MinNormal = 6.103515625e-05;
constexpr double f16Max = 65504.0;

// The value must survive as a scalar constant of the given precision without losing its range.
bool isRepresentable(double value, const ov::element::Type& type) {
    if (!std::isfinite(value) || value == 0.0) {
        return false;
    }
    if (type == ov::element::f16) {
        // normal f16 range: [2^-14, 65504]
        const double a = std::fabs(value);
        return a >= f16MinNormal && a <= f16Max;
    }
    return std::fabs(value) <= static_cast<double>(std::numeric_limits<float>::max()) &&
           std::fabs(value) >= static_cast<double>(std::numeric_limits<float>::min());
}

// The "user_data" prefix makes the IR serializer keep a custom rt_info entry (as a string): the model cache keeps it
constexpr const char* fp8StaticSrcQuantizationKey = "user_data_fp8_static_src_quantization";

}  // namespace

// "<type>;<scale>;<dequantScale>", the floats as hexadecimal (exact round trip)
void setFp8StaticSrcQuantization(const std::shared_ptr<ov::Node>& fc, const Fp8StaticSrcQuantization& quantization) {
    std::array<char, 64> scale{};
    std::array<char, 64> dequantScale{};
    std::snprintf(scale.data(), scale.size(), "%a", static_cast<double>(quantization.scale));
    std::snprintf(dequantScale.data(), dequantScale.size(), "%a", static_cast<double>(quantization.dequantScale));
    fc->get_rt_info()[fp8StaticSrcQuantizationKey] =
        quantization.type.get_type_name() + ";" + scale.data() + ";" + dequantScale.data();
}

std::optional<Fp8StaticSrcQuantization> getFp8StaticSrcQuantization(const std::shared_ptr<const ov::Node>& fc) {
    const auto& rtInfo = fc->get_rt_info();
    const auto it = rtInfo.find(fp8StaticSrcQuantizationKey);
    if (it == rtInfo.end()) {
        return std::nullopt;
    }
    std::istringstream stream(it->second.as<std::string>());
    std::string type;
    std::string scale;
    std::string dequantScale;
    if (!std::getline(stream, type, ';') || !std::getline(stream, scale, ';') || !std::getline(stream, dequantScale)) {
        return std::nullopt;
    }
    Fp8StaticSrcQuantization quantization{ov::element::dynamic,
                                          std::strtof(scale.c_str(), nullptr),
                                          std::strtof(dequantScale.c_str(), nullptr)};
    try {
        quantization.type = ov::element::Type(type);
    } catch (...) {
        return std::nullopt;
    }
    if (!isFp8(quantization.type) || !std::isfinite(quantization.scale) || quantization.scale == 0.0F ||
        !std::isfinite(quantization.dequantScale) || quantization.dequantScale == 0.0F) {
        return std::nullopt;
    }
    return quantization;
}

Fp8ActivationQuantizationFC::Fp8ActivationQuantizationFC(bool useStaticScale, bool quantizeInFC)
    : m_quantizeInFC(quantizeInFC) {
    MATCHER_SCOPE(Fp8ActivationQuantizationFC);
    auto fc_m = ov::pass::pattern::wrap_type<ov::op::internal::FullyConnectedCompressed>();

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto fc = ov::as_type_ptr<ov::op::internal::FullyConnectedCompressed>(m.get_match_root());
        if (!fc || transformation_callback(fc) || !isFp8(fc->get_input_element_type(1))) {
            return false;
        }

        // A Slice between the chain and the FC (e.g. the last token slice of GenAI before lm_head) is kept on the
        // unquantized src; only when neither the Slice nor the chain output is shared.
        auto slice = fc->get_input_node_shared_ptr(0);
        if (!ov::is_type_any_of<ov::op::v8::Slice, ov::op::v1::StridedSlice>(slice) ||
            slice->get_output_target_inputs(0).size() != 1 || slice->input_value(0).get_target_inputs().size() != 1) {
            slice = nullptr;
        }
        // the input whose source is replaced by the unquantized src
        const auto srcInput = slice ? slice->input(0) : fc->input(0);

        // Walk up from the FC src through the dequantization: scalar Multiplies and float Converts, up to the
        // Convert from fp8 that ends the decomposed FakeConvert.
        ov::Output<ov::Node> current = srcInput.get_source_output();
        double dequantScale = 1.0;
        std::vector<std::shared_ptr<ov::Node>> dequantOps;
        std::optional<ov::Output<ov::Node>> fp8Tensor;
        constexpr size_t maxDepth = 8;
        for (size_t i = 0; i < maxDepth && !fp8Tensor; i++) {
            const auto node = current.get_node_shared_ptr();
            if (const auto mul = scalarMultiply(current)) {
                dequantScale *= mul->second;
                current = mul->first;
            } else if (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
                const auto inType = convert->get_input_element_type(0);
                if (isFp8(inType)) {
                    fp8Tensor = convert->input_value(0);
                } else if (inType.is_real() && convert->get_destination_type().is_real()) {
                    current = convert->input_value(0);
                } else {
                    return false;
                }
            } else {
                return false;
            }
            dequantOps.push_back(node);
        }
        if (!fp8Tensor) {
            return false;
        }

        // x -> Multiply(s) -> Clamp -> Convert(f8): the quantization part of the decomposed FakeConvert
        struct Quantization {
            ov::Output<ov::Node> x;
            double scale;
            ov::element::Type type;
            bool saturating;  // the Clamp bounds are the fp8 range, i.e. the Clamp is the fp8 saturation
        };
        const auto quantization = [&]() -> std::optional<Quantization> {
            const auto toFp8 = ov::as_type_ptr<ov::op::v0::Convert>(fp8Tensor->get_node_shared_ptr());
            if (!toFp8) {
                return std::nullopt;
            }
            const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(toFp8->get_input_node_shared_ptr(0));
            if (!clamp) {
                return std::nullopt;
            }
            const auto quantize = scalarMultiply(clamp->input_value(0));
            if (!quantize) {
                return std::nullopt;
            }
            const auto type = toFp8->get_destination_type();
            const double fp8Max = type == ov::element::f8e4m3 ? 448.0 : 57344.0;
            const bool saturating = std::fabs(clamp->get_min() + fp8Max) <= fp8Max * 1e-6 &&
                                    std::fabs(clamp->get_max() - fp8Max) <= fp8Max * 1e-6;
            return Quantization{quantize->first, quantize->second, type, saturating};
        }();

        // x -> Multiply(s) -> Clamp -> Convert(f8) -> ... -> FC is replaced by x * (s * d) -> FC, the Multiply is
        // skipped when s * d == 1 (the usual case without ActivationsScaling); scaled tells whether it is kept.
        // Returns false if nothing changed.
        const auto rewireToUnquantizedSrc = [&](const Quantization& q, bool& scaled) {
            ov::Output<ov::Node> src = q.x;
            const double scale = q.scale * dequantScale;
            NodeVector newOps;
            scaled = std::fabs(scale - 1.0) > 1e-6;
            if (scaled) {
                if (!src.get_element_type().is_real() || !isRepresentable(scale, src.get_element_type())) {
                    return false;
                }
                src = std::make_shared<ov::op::v1::Multiply>(
                    src,
                    ov::op::v0::Constant::create(src.get_element_type(), ov::Shape{}, {scale}));
                newOps.push_back(src.get_node_shared_ptr());
            }
            if (src.get_element_type() != srcInput.get_element_type()) {
                src = std::make_shared<ov::op::v0::Convert>(src, srcInput.get_element_type());
                newOps.push_back(src.get_node_shared_ptr());
            }
            if (!newOps.empty()) {
                ov::copy_runtime_info(dequantOps, newOps);
            }
            srcInput.replace_source_output(src);
            return true;
        };

        if (useStaticScale && m_quantizeInFC && quantization && quantization->saturating) {
            // Static, quantized by the FC: the FC src is x' (x, or x * (s * d)), the FC quantizes it with the fixed
            // multiplier s (x' * (1 / d) if x was rescaled) and dequantizes the matmul result with d.
            const double quantScale = 1.0 / dequantScale;
            if (isRepresentable(dequantScale, ov::element::f32) && isRepresentable(quantScale, ov::element::f32) &&
                isRepresentable(quantization->scale, ov::element::f32)) {
                bool scaled = false;
                if (rewireToUnquantizedSrc(*quantization, scaled)) {
                    setFp8StaticSrcQuantization(
                        fc,
                        {quantization->type,
                         static_cast<float>(scaled ? quantScale : quantization->scale),
                         static_cast<float>(dequantScale)});
                    return true;
                }
            }
        }

        if (useStaticScale) {
            // not through a Slice: it would get the fp8 tensor
            if (slice) {
                return false;
            }
            // FC(q * d) == FC(q) * d with the bias divided by d
            const auto outType = fc->get_output_element_type(0);
            if (!isRepresentable(dequantScale, outType)) {
                return false;
            }
            auto args = fc->input_values();
            args[0] = *fp8Tensor;
            const auto& bias = fc->input_value(2);
            if (bias.get_element_type() != ov::element::dynamic && ov::shape_size(bias.get_shape()) != 0) {
                const auto biasConst = ov::as_type_ptr<ov::op::v0::Constant>(bias.get_node_shared_ptr());
                if (!biasConst) {
                    return false;
                }
                auto values = biasConst->cast_vector<double>();
                for (auto& v : values) {
                    v /= dequantScale;
                    if (!std::isfinite(v) || (bias.get_element_type() == ov::element::f16 && std::fabs(v) > f16Max)) {
                        return false;
                    }
                }
                args[2] = ov::op::v0::Constant::create(bias.get_element_type(), bias.get_shape(), values);
            }
            const auto newFc = fc->clone_with_new_inputs(args);
            if (newFc->get_output_element_type(0) != outType) {
                return false;
            }
            const auto dequantize = std::make_shared<ov::op::v1::Multiply>(
                newFc,
                ov::op::v0::Constant::create(outType, ov::Shape{}, {dequantScale}));

            newFc->set_friendly_name(fc->get_friendly_name());
            dequantize->set_friendly_name(fc->get_friendly_name() + "/fp8_dequantize");
            dequantOps.push_back(fc);
            ov::copy_runtime_info(dequantOps, {newFc, dequantize});
            ov::replace_node(fc, dequantize);
            return true;
        }

        // Dynamic: x -> Multiply(s) -> Clamp -> Convert(f8) is replaced by x * (s * d), the FC quantizes per token
        if (!quantization) {
            return false;
        }
        bool scaled = false;
        return rewireToUnquantizedSrc(*quantization, scaled);
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(fc_m, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_cpu
