// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cpu_parallel.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

namespace kernel {
class JitQuantFp8;
}  // namespace kernel

// Dynamic, symmetric, scale-only quantization of activations to fp8, grouped along the innermost (K) dimension.
// It feeds the native f8 x f8 oneDNN matmul used by the fp8 FullyConnected path. For every row m and group g:
//   amax  = max(|x|) over the group
//   a     = max(amax, fp8QuantMinAmax)
//   scale = a / FP8_MAX               (written to scales[m * K / group_size + g])
//   q     = fp8_rne_satfinite(x * (FP8_MAX / a))
// FP8_MAX is 448 for f8e4m3 and 57344 for f8e5m2. The reference and the JIT implementations are bit exact.
constexpr float fp8QuantMinAmax = 1e-30F;

float fp8MaxValue(ov::element::Type fp8Type);

// f32 -> fp8 with a single round-to-nearest-even, values beyond the finite range saturate to +-FP8_MAX.
uint8_t f32ToFp8SatFinite(float value, ov::element::Type fp8Type);

// Reference quantization of one dense row of K elements (K must be a multiple of groupSize).
void quantizeRowFp8Ref(ov::element::Type srcPrecision,
                       const void* src,
                       uint8_t* dst,
                       float* scales,
                       size_t K,
                       size_t groupSize,
                       ov::element::Type dstPrecision);

class Fp8SrcQuantizer {
public:
    // srcPrecision: f32 / bf16 / f16, dstPrecision: f8e4m3 / f8e5m2.
    // The AVX10.2 JIT kernel is used when allowJit is set and the CPU supports it, the reference one otherwise.
    Fp8SrcQuantizer(ov::element::Type srcPrecision,
                    ov::element::Type dstPrecision,
                    size_t groupSize,
                    bool allowJit = true);

    // src: [M, K] dense, dst: [M, K] dense, scales: [M, K / groupSize] dense.
    void quantize(const void* src, uint8_t* dst, float* scales, size_t M, size_t K, const CpuParallelPtr& cpuParallel)
        const;

    [[nodiscard]] bool usesJit() const {
        return static_cast<bool>(m_jit);
    }

    [[nodiscard]] ov::element::Type srcPrecision() const {
        return m_srcPrecision;
    }

private:
    ov::element::Type m_srcPrecision;
    ov::element::Type m_dstPrecision;
    size_t m_groupSize;
    std::shared_ptr<const kernel::JitQuantFp8> m_jit;
};

}  // namespace ov::intel_cpu
