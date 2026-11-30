// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "cpu_parallel.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "nodes/kernels/x64/jit_quant_fp8_kernel.hpp"
#endif

namespace ov::intel_cpu {

namespace {

struct Fp8Format {
    int mantissaBits;
    int bias;
    float maxValue;
    uint8_t maxCode;
    uint8_t nanCode;
};

Fp8Format fp8Format(ov::element::Type fp8Type) {
    switch (fp8Type) {
    case ov::element::f8e4m3:
        return {3, 7, 448.0F, 0x7e, 0x7f};
    case ov::element::f8e5m2:
        return {2, 15, 57344.0F, 0x7b, 0x7e};
    default:
        OPENVINO_THROW("Unsupported fp8 type: ", fp8Type);
    }
}

uint8_t f32ToFp8SatFinite(float value, const Fp8Format& fmt) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const auto sign = static_cast<uint8_t>((bits >> 24) & 0x80);

    if (std::isnan(value)) {
        return sign | fmt.nanCode;
    }
    const float a = std::fabs(value);
    if (a >= fmt.maxValue) {
        return sign | fmt.maxCode;
    }
    if (a == 0.0F) {
        return sign;
    }

    const int M = fmt.mantissaBits;
    const int minNormalExp = 1 - fmt.bias;
    int e = 0;
    std::frexp(a, &e);
    int exp = e - 1;  // a is in [2^exp, 2^(exp + 1))

    if (exp < minNormalExp) {
        // subnormal: integer multiple of 2^(minNormalExp - M); 2^M rounds up to the smallest normal,
        // which has the same code
        const auto q = static_cast<uint32_t>(std::nearbyint(std::ldexp(a, M - minNormalExp)));
        return sign | static_cast<uint8_t>(q);
    }

    // scaling by a power of two is exact, nearbyint() rounds to nearest even in the default rounding mode
    auto n = static_cast<uint32_t>(std::nearbyint(std::ldexp(a, M - exp)));  // in [2^M, 2^(M + 1)]
    if (n == (1U << (M + 1))) {
        exp++;
        n = 1U << M;
    }
    // a < maxValue, so the rounded value never exceeds maxValue
    return sign | static_cast<uint8_t>(((exp + fmt.bias) << M) | (n - (1U << M)));
}

template <typename T>
inline float toFloat(const T& v) {
    return static_cast<float>(v);
}

template <typename T>
void quantizeRowFp8RefImpl(const T* src,
                           uint8_t* dst,
                           float* scales,
                           size_t K,
                           size_t groupSize,
                           const Fp8Format& fmt) {
    const size_t numGroups = K / groupSize;
    for (size_t g = 0; g < numGroups; g++) {
        const T* s = src + g * groupSize;
        uint8_t* d = dst + g * groupSize;
        float amax = 0.0F;
        for (size_t k = 0; k < groupSize; k++) {
            amax = std::max(amax, std::fabs(toFloat(s[k])));
        }
        const float a = std::max(amax, fp8QuantMinAmax);
        scales[g] = a / fmt.maxValue;
        const float inv = fmt.maxValue / a;
        for (size_t k = 0; k < groupSize; k++) {
            d[k] = f32ToFp8SatFinite(toFloat(s[k]) * inv, fmt);
        }
    }
}

}  // namespace

float fp8MaxValue(ov::element::Type fp8Type) {
    return fp8Format(fp8Type).maxValue;
}

uint8_t f32ToFp8SatFinite(float value, ov::element::Type fp8Type) {
    return f32ToFp8SatFinite(value, fp8Format(fp8Type));
}

void quantizeRowFp8Ref(ov::element::Type srcPrecision,
                       const void* src,
                       uint8_t* dst,
                       float* scales,
                       size_t K,
                       size_t groupSize,
                       ov::element::Type dstPrecision) {
    OPENVINO_ASSERT(groupSize != 0 && K % groupSize == 0, "fp8 quantization: K must be a multiple of the group size");
    const auto fmt = fp8Format(dstPrecision);
    switch (srcPrecision) {
    case ov::element::f32:
        quantizeRowFp8RefImpl(static_cast<const float*>(src), dst, scales, K, groupSize, fmt);
        break;
    case ov::element::bf16:
        quantizeRowFp8RefImpl(static_cast<const ov::bfloat16*>(src), dst, scales, K, groupSize, fmt);
        break;
    case ov::element::f16:
        quantizeRowFp8RefImpl(static_cast<const ov::float16*>(src), dst, scales, K, groupSize, fmt);
        break;
    default:
        OPENVINO_THROW("fp8 quantization: unsupported src precision ", srcPrecision);
    }
}

Fp8SrcQuantizer::Fp8SrcQuantizer(ov::element::Type srcPrecision,
                                 ov::element::Type dstPrecision,
                                 size_t groupSize,
                                 [[maybe_unused]] bool allowJit)
    : m_srcPrecision(srcPrecision),
      m_dstPrecision(dstPrecision),
      m_groupSize(groupSize) {
    OPENVINO_ASSERT(any_of(srcPrecision, ov::element::f32, ov::element::bf16, ov::element::f16),
                    "fp8 quantization: unsupported src precision ",
                    srcPrecision);
    OPENVINO_ASSERT(any_of(dstPrecision, ov::element::f8e4m3, ov::element::f8e5m2),
                    "fp8 quantization: unsupported dst precision ",
                    dstPrecision);
    OPENVINO_ASSERT(groupSize != 0, "fp8 quantization: group size must not be zero");
#if defined(OPENVINO_ARCH_X86_64)
    if (allowJit) {
        m_jit = kernel::getJitQuantFp8(srcPrecision, dstPrecision, groupSize);
    }
#endif
}

void Fp8SrcQuantizer::quantize(const void* src,
                               uint8_t* dst,
                               float* scales,
                               size_t M,
                               size_t K,
                               const CpuParallelPtr& cpuParallel) const {
    OPENVINO_ASSERT(K % m_groupSize == 0, "fp8 quantization: K must be a multiple of the group size");
    const size_t numGroups = K / m_groupSize;
    const size_t srcRowBytes = K * m_srcPrecision.size();
    const auto* srcBytes = static_cast<const uint8_t*>(src);

    auto quantizeRow = [&](size_t m) {
        const auto* srcRow = srcBytes + m * srcRowBytes;
        uint8_t* dstRow = dst + m * K;
        float* scaleRow = scales + m * numGroups;
        if (m_jit) {
            (*m_jit)(srcRow, dstRow, scaleRow, numGroups);
        } else {
            quantizeRowFp8Ref(m_srcPrecision, srcRow, dstRow, scaleRow, K, m_groupSize, m_dstPrecision);
        }
    };

    if (M == 1 || !cpuParallel) {
        for (size_t m = 0; m < M; m++) {
            quantizeRow(m);
        }
        return;
    }
    cpuParallel->parallel_for(M, quantizeRow);
}

}  // namespace ov::intel_cpu
