// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "openvino/core/type/element_type.hpp"

namespace ov::Extensions::Cpu::XARCH {

/// SwiGLU with clamp over interleaved gate / up pairs: gate_j = src[2j + gate_idx], up_j = src[2j + 1 - gate_idx],
/// dst[j] = (clamp(up_j, up_min, up_max) + up_add) * swish(min(gate_j, gate_max), swish_beta), j < n.
/// With a bf16 dst the swish result is rounded to bf16 before the product, as separate bf16 nodes would do.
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
                         float up_add);

/// acc[j] += weight * src[j], j < n. With a bf16 src the product is rounded to bf16 before the sum.
void gathermatmul_weighted_acc(float* acc, const void* src, ov::element::Type src_prc, float weight, size_t n);

/// dst[j] = acc[j] converted to dst_prc, j < n.
void gathermatmul_store(const float* acc, void* dst, ov::element::Type dst_prc, size_t n);

}  // namespace ov::Extensions::Cpu::XARCH
