// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <vector>

#include "executor_config.hpp"
#include "openvino/core/type/element_type.hpp"
#include "post_ops.hpp"

namespace ov::intel_cpu {

struct MatMulAttrs {
    bool transposeA = false;
    bool transposeB = false;
    bool withBias = false;
    bool weightsNonTransposed = false;
    bool sparseWeights = false;
    bool constantWeights = false;
    bool fcSemantic = false;

    uint64_t dynamicQuantizationGroupSize = 0;

    // DQ scales for quantization
    std::vector<float> dqScales;

    // Post-operations for fused operations
    PostOps postOps;

    // Native fp8 static quantization: q = fp8(src * fp8StaticSrcScale) of fp8StaticSrcType, dequantized by
    // fp8StaticSrcDequantScale (common src scale). Inactive when fp8StaticSrcType is dynamic.
    ov::element::Type fp8StaticSrcType = ov::element::dynamic;
    float fp8StaticSrcScale = 0.0F;
    float fp8StaticSrcDequantScale = 0.0F;
};

using MatMulConfig = executor::Config<MatMulAttrs>;
}  // namespace ov::intel_cpu
