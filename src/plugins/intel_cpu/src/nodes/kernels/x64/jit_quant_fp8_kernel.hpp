// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::kernel {

// AVX10.2 JIT implementation of the fp8 activation quantization described in
// nodes/kernels/dynamic_quant/quant_fp8.hpp. It uses the hardware f16 -> fp8 conversions
// (vcvtph2hf8s / vcvtph2bf8s) after a round-to-odd f32 -> f16 step, so the result equals a
// single rounding from f32.
class JitQuantFp8 {
public:
    virtual ~JitQuantFp8() = default;
    // Quantizes numGroups consecutive groups of one dense row from src to dst. Dynamic: also writes one scale
    // per group to scales. Static: reads the multiplier from scales[0], does not write scales.
    virtual void operator()(const void* src, uint8_t* dst, float* scales, size_t numGroups) const = 0;
};

// Returns a cached kernel, or nullptr when the CPU has no AVX10.2 or the precisions are not supported.
std::shared_ptr<const JitQuantFp8> getJitQuantFp8(ov::element::Type srcPrecision,
                                                  ov::element::Type dstPrecision,
                                                  size_t groupSize,
                                                  bool staticScale = false);

}  // namespace ov::intel_cpu::kernel
