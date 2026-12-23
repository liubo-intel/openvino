// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "executor_config.hpp"

namespace ov::intel_cpu {

enum class GatherMatmulActivation : uint8_t {
    None,
    // Interleaved (stride 2) gate / up pairs: (clamp(up) + up_add) * swish(min(gate, gate_max))
    SwiGLUClamp,
};

struct GatherMatmulAttrs {
    uint64_t dynamicQuantizationGroupSize = 0;
    // Epilogue fused from GatherMatmulFused
    GatherMatmulActivation activation = GatherMatmulActivation::None;
    size_t gateIdx = 0;
    float swishBeta = 1.0F;
    float gateMax = std::numeric_limits<float>::max();
    float upMin = std::numeric_limits<float>::lowest();
    float upMax = std::numeric_limits<float>::max();
    float upAdd = 0.0F;
    // Sum of the activated experts results weighted by the routing weights (ARG_SRC_5)
    bool weightedSum = false;
};

using GatherMatmulConfig = executor::Config<GatherMatmulAttrs>;

}  // namespace ov::intel_cpu
