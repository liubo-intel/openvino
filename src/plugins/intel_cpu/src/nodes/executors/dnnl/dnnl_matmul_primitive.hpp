// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <vector>

#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_aliases.hpp"
#include "nodes/executors/dnnl/dnnl_matmul_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"
#include "thread_pool_imp.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

class DnnlMatMulPrimitive {
    struct Key {
        DnnlMemoryDescCPtr src;
        DnnlMemoryDescCPtr wei;
        DnnlMemoryDescCPtr bias;
        DnnlMemoryDescCPtr dst;
        dnnl::primitive_attr attr;
        impl_desc_type implType;
        bool transposeA = false;
        bool transposeB = false;
        bool fcSemantic = false;
        // Native fp8 path: the primitive src is fp8 of this type (quantized by the executor), while the key's src
        // desc is the node-level f32/bf16/f16 one, so it must be a part of the key. undef: no quantization.
        dnnl::memory::data_type qsrcType = dnnl::memory::data_type::undef;

        [[nodiscard]] size_t hash() const;
        bool operator==(const Key& rhs) const;
    };

public:
    DnnlMatMulPrimitive(const Key& key,
                        const dnnl::engine& engine,
                        const std::shared_ptr<ThreadPool>& threadPool,
                        const std::vector<impl_desc_type>& implPriorities,
                        impl_desc_type defaultImplType);

    void execute(const dnnl_primitive_args& primArgs) const;

    [[nodiscard]] DnnlMemoryDescPtr srcDesc() const {
        return m_srcDesc;
    }

    [[nodiscard]] DnnlMemoryDescPtr dstDesc() const {
        return m_dstDesc;
    }

    [[nodiscard]] DnnlMemoryDescPtr weightsDesc() const {
        return m_weiDesc;
    }

    [[nodiscard]] DnnlMemoryDescPtr scratchPadDesc() const {
        return m_scratchPadDesc;
    }

    [[nodiscard]] impl_desc_type implType() const {
        return m_implType;
    }

    static bool useWeightsDecompressionImpl(ov::element::Type inputType, ov::element::Type weightsType);

    // FC semantic with a non-zero dynamic quantization group size: native f8 x f8 matmul, the executor quantizes
    // the src to dynQuantSrcPrecision() with one f32 scale per (row, K group).
    static bool useDynamicQuantization(const MatMulAttrs& attrs) {
        return attrs.fcSemantic && attrs.dynamicQuantizationGroupSize != 0;
    }

    static ov::element::Type dynQuantSrcPrecision() {
        return ov::element::f8e4m3;
    }

    // FC semantic with a static fp8 src quantization (the static activation quantization of the model): the executor
    // quantizes the src to attrs.fp8StaticSrcType with the fixed attrs.fp8StaticSrcScale, the primitive has a common
    // src scale attrs.fp8StaticSrcDequantScale.
    static bool useStaticQuantization(const MatMulAttrs& attrs) {
        return attrs.fcSemantic && any_of(attrs.fp8StaticSrcType, ov::element::f8e4m3, ov::element::f8e5m2);
    }

    static DnnlMatMulShapeAgnosticDataPtr createShapeAgnosticData(const MatMulAttrs& attrs,
                                                                  const MemoryArgs& memory,
                                                                  const ExecutorContext::CPtr& context,
                                                                  bool cacheWeights);

    static DnnlMatMulShapeAgnosticDataPtr createShapeAgnosticData(const FCAttrs& fcAttrs,
                                                                  const MemoryArgs& memory,
                                                                  const ExecutorContext::CPtr& context,
                                                                  bool cacheWeights);

    static DnnlMemoryDescPtr makeTransposedWeightDescriptor(const DnnlMemoryDescPtr& srcDesc,
                                                            const DnnlMemoryDescPtr& dstDesc,
                                                            const MatMulAttrs& attrs);

    static std::shared_ptr<DnnlMatMulPrimitive> create(const MemoryArgs& memory,
                                                       const MatMulAttrs& attrs,
                                                       ExecutorContext::CPtr context,
                                                       const DnnlMatMulShapeAgnosticDataPtr& shapeAgnosticData);

private:
    dnnl::stream m_stream;
    dnnl::primitive_desc m_primDesc;
    impl_desc_type m_implType;
    DnnlMemoryDescPtr m_srcDesc;
    DnnlMemoryDescPtr m_weiDesc;
    DnnlMemoryDescPtr m_dstDesc;
    DnnlMemoryDescPtr m_scratchPadDesc;
    dnnl::primitive m_prim;
};

using DnnlMatMulPrimitivePtr = std::shared_ptr<DnnlMatMulPrimitive>;

}  // namespace ov::intel_cpu
