// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"

#include <cstddef>
#include <cstdint>

#include "cpu_parallel.hpp"
#include "nodes/kernels/x64/jit_quant_fp8_kernel.hpp"  // interface only, the kernel is created on x64 only
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

float fp8MaxValue(ov::element::Type fp8Type) {
    switch (fp8Type) {
    case ov::element::f8e4m3:
        return 448.0F;
    case ov::element::f8e5m2:
        return 57344.0F;
    default:
        OPENVINO_THROW("Unsupported fp8 type: ", fp8Type);
    }
}

Fp8SrcQuantizer::Fp8SrcQuantizer(ov::element::Type srcPrecision,
                                 ov::element::Type dstPrecision,
                                 size_t groupSize,
                                 bool staticScale)
    : m_srcPrecision(srcPrecision),
      m_groupSize(groupSize),
      m_staticScale(staticScale) {
    OPENVINO_ASSERT(any_of(srcPrecision, ov::element::f32, ov::element::bf16, ov::element::f16),
                    "fp8 quantization: unsupported src precision ",
                    srcPrecision);
    OPENVINO_ASSERT(any_of(dstPrecision, ov::element::f8e4m3, ov::element::f8e5m2),
                    "fp8 quantization: unsupported dst precision ",
                    dstPrecision);
    OPENVINO_ASSERT(groupSize != 0, "fp8 quantization: group size must not be zero");
#if defined(OPENVINO_ARCH_X86_64)
    m_jit = kernel::getJitQuantFp8(srcPrecision, dstPrecision, groupSize, staticScale);
#endif
    OPENVINO_ASSERT(m_jit, "fp8 quantization: the JIT kernel requires AVX10.2");
}

void Fp8SrcQuantizer::quantize(const void* src,
                               uint8_t* dst,
                               float* scales,
                               size_t M,
                               size_t K,
                               const CpuParallelPtr& cpuParallel) const {
    OPENVINO_ASSERT(!m_staticScale, "fp8 quantization: the quantizer is created for a static scale");
    // one scale per (row, group), written by the kernel
    run(src, dst, scales, K / m_groupSize, M, K, cpuParallel);
}

void Fp8SrcQuantizer::quantizeStatic(const void* src,
                                     uint8_t* dst,
                                     float scale,
                                     size_t M,
                                     size_t K,
                                     const CpuParallelPtr& cpuParallel) const {
    OPENVINO_ASSERT(m_staticScale, "fp8 quantization: the quantizer is created for dynamic scales");
    // the same multiplier for every row, read only by the kernel
    run(src, dst, &scale, 0, M, K, cpuParallel);
}

void Fp8SrcQuantizer::run(const void* src,
                          uint8_t* dst,
                          float* scales,
                          size_t rowScaleStride,
                          size_t M,
                          size_t K,
                          const CpuParallelPtr& cpuParallel) const {
    OPENVINO_ASSERT(K % m_groupSize == 0, "fp8 quantization: K must be a multiple of the group size");
    const size_t numGroups = K / m_groupSize;
    const size_t srcRowBytes = K * m_srcPrecision.size();
    const auto* srcBytes = static_cast<const uint8_t*>(src);

    cpuParallel->parallel_for(M, [&](size_t m) {
        (*m_jit)(srcBytes + m * srcRowBytes, dst + m * K, scales + m * rowScaleStride, numGroups);
    });
}

}  // namespace ov::intel_cpu
