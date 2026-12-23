// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gathermatmul_epilogue.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "nodes/kernels/scaled_attn/common.hpp"
#include "nodes/kernels/scaled_attn/softmax_kernel.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"

#if defined(HAVE_AVX2) || defined(HAVE_AVX512F)
#    include <immintrin.h>
#endif

namespace ov::Extensions::Cpu::XARCH {

namespace {

struct SwiGLUParams {
    size_t gate_idx;
    float swish_beta;
    float gate_max;
    float up_min;
    float up_max;
    float up_add;
};

template <typename T>
constexpr bool is_bf16 = std::is_same_v<T, ov::bfloat16>;

inline float round_bf16_scalar(float x) {
    return static_cast<float>(ov::bfloat16(x));
}

template <typename DstT>
inline float swiglu_scalar(float gate, float up, const SwiGLUParams& p) {
    gate = std::min(gate, p.gate_max);
    up = std::min(std::max(up, p.up_min), p.up_max) + p.up_add;
    float swish = gate / (1.0F + std::exp(-p.swish_beta * gate));
    if constexpr (is_bf16<DstT>) {
        swish = round_bf16_scalar(swish);
    }
    return up * swish;
}

template <typename SrcT, typename DstT>
void swiglu_tail(const SrcT* src, DstT* dst, size_t start, size_t n, const SwiGLUParams& p) {
    for (size_t j = start; j < n; j++) {
        const auto gate = static_cast<float>(src[2 * j + p.gate_idx]);
        const auto up = static_cast<float>(src[2 * j + 1 - p.gate_idx]);
        dst[j] = static_cast<DstT>(swiglu_scalar<DstT>(gate, up, p));
    }
}

#if defined(HAVE_AVX512F)
inline __m512 round_bf16_avx512(__m512 x) {
    const __m512i xi = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(xi, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(xi, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(static_cast<int>(0xffff0000))));
}

template <typename DstT>
inline __m512 swiglu_avx512(__m512 gate, __m512 up, const SwiGLUParams& p) {
    gate = _mm512_min_ps(gate, _mm512_set1_ps(p.gate_max));
    up = _mm512_min_ps(_mm512_max_ps(up, _mm512_set1_ps(p.up_min)), _mm512_set1_ps(p.up_max));
    up = _mm512_add_ps(up, _mm512_set1_ps(p.up_add));
    __m512 e = _mm512_mul_ps(gate, _mm512_set1_ps(-p.swish_beta));
    exp_ps_avx512(e);
    __m512 swish = _mm512_div_ps(gate, _mm512_add_ps(e, _mm512_set1_ps(1.0F)));
    if constexpr (is_bf16<DstT>) {
        swish = round_bf16_avx512(swish);
    }
    return _mm512_mul_ps(up, swish);
}

template <typename SrcT, typename DstT>
size_t swiglu_body(const SrcT* src, DstT* dst, size_t n, const SwiGLUParams& p) {
    constexpr size_t step = 16;
    size_t j = 0;
    if constexpr (is_bf16<SrcT>) {
        // A dword holds one pair: the element 2j in its low half, 2j + 1 in the high half
        const __m512i hi_mask = _mm512_set1_epi32(static_cast<int>(0xffff0000));
        for (; j + step <= n; j += step) {
            const __m512i v = _mm512_loadu_si512(src + 2 * j);
            const __m512 lo = _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
            const __m512 hi = _mm512_castsi512_ps(_mm512_and_si512(v, hi_mask));
            const __m512 out = p.gate_idx == 0 ? swiglu_avx512<DstT>(lo, hi, p) : swiglu_avx512<DstT>(hi, lo, p);
            mm512_uni_storeu_ps(dst + j, out);
        }
    } else if constexpr (std::is_same_v<SrcT, float>) {
        const __m512i even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (; j + step <= n; j += step) {
            const __m512 a = _mm512_loadu_ps(src + 2 * j);
            const __m512 b = _mm512_loadu_ps(src + 2 * j + step);
            const __m512 even = _mm512_permutex2var_ps(a, even_idx, b);
            const __m512 odd = _mm512_permutex2var_ps(a, odd_idx, b);
            const __m512 out = p.gate_idx == 0 ? swiglu_avx512<DstT>(even, odd, p) : swiglu_avx512<DstT>(odd, even, p);
            mm512_uni_storeu_ps(dst + j, out);
        }
    }
    return j;
}

template <typename SrcT>
size_t weighted_acc_body(float* acc, const SrcT* src, float weight, size_t n) {
    constexpr size_t step = 16;
    const __m512 w = _mm512_set1_ps(weight);
    size_t j = 0;
    for (; j + step <= n; j += step) {
        __m512 prod = _mm512_mul_ps(mm512_uni_loadu_ps(src + j), w);
        if constexpr (is_bf16<SrcT>) {
            prod = round_bf16_avx512(prod);
        }
        _mm512_storeu_ps(acc + j, _mm512_add_ps(_mm512_loadu_ps(acc + j), prod));
    }
    return j;
}

template <typename DstT>
size_t store_body(const float* acc, DstT* dst, size_t n) {
    constexpr size_t step = 16;
    size_t j = 0;
    for (; j + step <= n; j += step) {
        mm512_uni_storeu_ps(dst + j, _mm512_loadu_ps(acc + j));
    }
    return j;
}
#elif defined(HAVE_AVX2)
inline __m256 round_bf16_avx2(__m256 x) {
    const __m256i xi = _mm256_castps_si256(x);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(xi, 16), _mm256_set1_epi32(1));
    const __m256i r = _mm256_add_epi32(xi, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32(static_cast<int>(0xffff0000))));
}

template <typename DstT>
inline __m256 swiglu_avx2(__m256 gate, __m256 up, const SwiGLUParams& p) {
    gate = _mm256_min_ps(gate, _mm256_set1_ps(p.gate_max));
    up = _mm256_min_ps(_mm256_max_ps(up, _mm256_set1_ps(p.up_min)), _mm256_set1_ps(p.up_max));
    up = _mm256_add_ps(up, _mm256_set1_ps(p.up_add));
    __m256 e = _mm256_mul_ps(gate, _mm256_set1_ps(-p.swish_beta));
    exp_ps_avx2(e);
    __m256 swish = _mm256_div_ps(gate, _mm256_add_ps(e, _mm256_set1_ps(1.0F)));
    if constexpr (is_bf16<DstT>) {
        swish = round_bf16_avx2(swish);
    }
    return _mm256_mul_ps(up, swish);
}

template <typename SrcT, typename DstT>
size_t swiglu_body(const SrcT* src, DstT* dst, size_t n, const SwiGLUParams& p) {
    constexpr size_t step = 8;
    size_t j = 0;
    if constexpr (is_bf16<SrcT>) {
        const __m256i hi_mask = _mm256_set1_epi32(static_cast<int>(0xffff0000));
        for (; j + step <= n; j += step) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * j));
            const __m256 lo = _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
            const __m256 hi = _mm256_castsi256_ps(_mm256_and_si256(v, hi_mask));
            const __m256 out = p.gate_idx == 0 ? swiglu_avx2<DstT>(lo, hi, p) : swiglu_avx2<DstT>(hi, lo, p);
            mm256_uni_storeu_ps(dst + j, out);
        }
    } else if constexpr (std::is_same_v<SrcT, float>) {
        for (; j + step <= n; j += step) {
            const __m256 a = _mm256_loadu_ps(src + 2 * j);
            const __m256 b = _mm256_loadu_ps(src + 2 * j + step);
            // Per 128-bit lane: a0 a2 b0 b2 | a4 a6 b4 b6, then reorder the 64-bit chunks
            const __m256 even = _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
            const __m256 odd = _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
            const __m256 out = p.gate_idx == 0 ? swiglu_avx2<DstT>(even, odd, p) : swiglu_avx2<DstT>(odd, even, p);
            mm256_uni_storeu_ps(dst + j, out);
        }
    }
    return j;
}

template <typename SrcT>
size_t weighted_acc_body(float* acc, const SrcT* src, float weight, size_t n) {
    constexpr size_t step = 8;
    const __m256 w = _mm256_set1_ps(weight);
    size_t j = 0;
    for (; j + step <= n; j += step) {
        __m256 prod = _mm256_mul_ps(mm256_uni_loadu_ps(src + j), w);
        if constexpr (is_bf16<SrcT>) {
            prod = round_bf16_avx2(prod);
        }
        _mm256_storeu_ps(acc + j, _mm256_add_ps(_mm256_loadu_ps(acc + j), prod));
    }
    return j;
}

template <typename DstT>
size_t store_body(const float* acc, DstT* dst, size_t n) {
    constexpr size_t step = 8;
    size_t j = 0;
    for (; j + step <= n; j += step) {
        mm256_uni_storeu_ps(dst + j, _mm256_loadu_ps(acc + j));
    }
    return j;
}
#else
template <typename SrcT, typename DstT>
size_t swiglu_body(const SrcT* /*src*/, DstT* /*dst*/, size_t /*n*/, const SwiGLUParams& /*p*/) {
    return 0;
}

template <typename SrcT>
size_t weighted_acc_body(float* /*acc*/, const SrcT* /*src*/, float /*weight*/, size_t /*n*/) {
    return 0;
}

template <typename DstT>
size_t store_body(const float* /*acc*/, DstT* /*dst*/, size_t /*n*/) {
    return 0;
}
#endif

template <typename SrcT, typename DstT>
void swiglu(const void* src, void* dst, size_t n, const SwiGLUParams& p) {
    const auto* s = static_cast<const SrcT*>(src);
    auto* d = static_cast<DstT*>(dst);
    const size_t done = swiglu_body(s, d, n, p);
    swiglu_tail(s, d, done, n, p);
}

template <typename SrcT>
void weighted_acc(float* acc, const void* src, float weight, size_t n) {
    const auto* s = static_cast<const SrcT*>(src);
    for (size_t j = weighted_acc_body(acc, s, weight, n); j < n; j++) {
        float prod = weight * static_cast<float>(s[j]);
        if constexpr (is_bf16<SrcT>) {
            prod = round_bf16_scalar(prod);
        }
        acc[j] += prod;
    }
}

template <typename DstT>
void store(const float* acc, void* dst, size_t n) {
    auto* d = static_cast<DstT*>(dst);
    for (size_t j = store_body(acc, d, n); j < n; j++) {
        d[j] = static_cast<DstT>(acc[j]);
    }
}

}  // namespace

void gathermatmul_swiglu(const void* src,
                         ov::element::Type src_prc,
                         void* dst,
                         ov::element::Type dst_prc,
                         size_t n,
                         size_t gate_idx,
                         float swish_beta,
                         float gate_max,
                         float up_min,
                         float up_max,
                         float up_add) {
    const SwiGLUParams p{gate_idx, swish_beta, gate_max, up_min, up_max, up_add};
    if (src_prc == ov::element::bf16 && dst_prc == ov::element::bf16) {
        swiglu<ov::bfloat16, ov::bfloat16>(src, dst, n, p);
    } else if (src_prc == ov::element::bf16 && dst_prc == ov::element::f32) {
        swiglu<ov::bfloat16, float>(src, dst, n, p);
    } else if (src_prc == ov::element::f32 && dst_prc == ov::element::f32) {
        swiglu<float, float>(src, dst, n, p);
    } else if (src_prc == ov::element::f32 && dst_prc == ov::element::bf16) {
        swiglu<float, ov::bfloat16>(src, dst, n, p);
    } else {
        OPENVINO_THROW("gathermatmul_swiglu: unsupported precisions ", src_prc, " -> ", dst_prc);
    }
}

void gathermatmul_weighted_acc(float* acc, const void* src, ov::element::Type src_prc, float weight, size_t n) {
    switch (src_prc) {
    case ov::element::f32:
        weighted_acc<float>(acc, src, weight, n);
        break;
    case ov::element::bf16:
        weighted_acc<ov::bfloat16>(acc, src, weight, n);
        break;
    default:
        OPENVINO_THROW("gathermatmul_weighted_acc: unsupported precision ", src_prc);
    }
}

void gathermatmul_store(const float* acc, void* dst, ov::element::Type dst_prc, size_t n) {
    switch (dst_prc) {
    case ov::element::f32:
        store<float>(acc, dst, n);
        break;
    case ov::element::bf16:
        store<ov::bfloat16>(acc, dst, n);
        break;
    case ov::element::f16:
        store<ov::float16>(acc, dst, n);
        break;
    default:
        OPENVINO_THROW("gathermatmul_store: unsupported precision ", dst_prc);
    }
}

}  // namespace ov::Extensions::Cpu::XARCH
