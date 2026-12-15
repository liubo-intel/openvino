// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>

#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"

namespace ov::intel_cpu {

// Native fp8 matmul (DnnlMatMulPrimitive only): how the executor quantizes the node src to the fp8 src of the
// primitive before every execution. The modes are exclusive, the fields of the other modes are zero.
struct DnnlFp8SrcQuantization {
    enum class Mode : uint8_t {
        None,     // the executor does not quantize the src (not a native fp8 matmul)
        Dynamic,  // per token: one scale per groupSize elements along K, computed from the amax at runtime
        Static,   // model scale: fp8_rne_satfinite(src * scale), dequantScale is the common src scale
    };

    static DnnlFp8SrcQuantization dynamic(uint64_t groupSize) {
        return {Mode::Dynamic, groupSize, 0.0F, 0.0F};
    }
    static DnnlFp8SrcQuantization staticScale(float scale, float dequantScale) {
        return {Mode::Static, 0, scale, dequantScale};
    }

    [[nodiscard]] bool enabled() const {
        return mode != Mode::None;
    }
    [[nodiscard]] bool isStatic() const {
        return mode == Mode::Static;
    }

    Mode mode = Mode::None;
    uint64_t groupSize = 0;     // Dynamic only
    float scale = 0.0F;         // Static only
    float dequantScale = 0.0F;  // Static only
};

// Shape agnostic data of DnnlMatMulPrimitive: the common data plus the native fp8 matmul specifics.
struct DnnlMatMulShapeAgnosticData : public DnnlShapeAgnosticData {
    using DnnlShapeAgnosticData::DnnlShapeAgnosticData;

    // Native fp8 matmul: how the executor quantizes the src to fp8 (dynamic or static scale).
    // Not quantized (Mode::None) for the other matmuls.
    DnnlFp8SrcQuantization m_fp8SrcQuant;
    // Native fp8 matmul: fp8 data type of the quantized src passed to the primitive.
    // undef if the executor does not quantize the src.
    dnnl::memory::data_type m_qsrcType = dnnl::memory::data_type::undef;
};

using DnnlMatMulShapeAgnosticDataPtr = std::shared_ptr<DnnlMatMulShapeAgnosticData>;

}  // namespace ov::intel_cpu
