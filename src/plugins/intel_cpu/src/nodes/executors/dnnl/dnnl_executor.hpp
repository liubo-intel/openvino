// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <oneapi/dnnl/dnnl_common_types.h>
#include <oneapi/dnnl/dnnl_types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <optional>
#include <type_traits>
#include <utility>

#include "cpu_memory.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_aliases.hpp"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

template <typename Primitive, typename Attrs, typename ShapeAgnosticData, typename Instantiator>
class DnnlExecutor : public Executor {
public:
    using PrimitivePtr = std::shared_ptr<Primitive>;
    DnnlExecutor(Attrs attrs,
                 const MemoryArgs& memory,
                 ExecutorContext::CPtr context,
                 const bool cacheWeights,
                 const bool fc3Das2D = false)
        : m_attrs(std::move(attrs)),
          m_context(std::move(context)),
          m_shapeAgnosticData(Primitive::createShapeAgnosticData(m_attrs, memory, m_context, cacheWeights)),
          m_primArgs(m_shapeAgnosticData->m_primAttrs.dnnlArgs),
          m_fc3Das2D(fc3Das2D),
          m_dynQuantGroupSize(dynQuantGroupSize(*m_shapeAgnosticData)) {}
    bool update(const MemoryArgs& memory) override {
        const auto primitive = createPrimitive(memory, m_attrs);
        if (!primitive) {
            return false;
        }
        updateMemory(m_primitive, primitive, memory);
        m_primitive = primitive;
        return true;
    }

    void execute(const MemoryArgs& memory) override {
        if (m_dynQuantGroupSize != 0) {
            quantizeSrc(memory);
        } else if (resetSrcMemoryDataHandle) {
            m_primArgs[DNNL_ARG_SRC].set_data_handle(memory.at(ARG_SRC)->getData());
        }
        if (resetDstMemoryDataHandle) {
            m_primArgs[DNNL_ARG_DST].set_data_handle(memory.at(ARG_DST)->getData());
        }

        m_primitive->execute(m_primArgs);
    }

    void execute() override {
        OPENVINO_ASSERT(m_dynQuantGroupSize == 0, "DnnlExecutor: dynamic quantization requires execute(memory)");
        m_primitive->execute(m_primArgs);
    }

    void execute() const override {
        OPENVINO_ASSERT(m_dynQuantGroupSize == 0, "DnnlExecutor: dynamic quantization requires execute(memory)");
        m_primitive->execute(m_primArgs);
    }

    [[nodiscard]] impl_desc_type implType() const override {
        // to satisfy functional tests logic, implementation type should be shape agnostic
        if (m_shapeAgnosticData->m_implType != impl_desc_type::undef) {
            return m_shapeAgnosticData->m_implType;
        }

        return m_primitive ? m_primitive->implType() : impl_desc_type::undef;
    }

    void moveMemToNumaNode(int numaNodeID) override {
        if (curNumaNode == numaNodeID) {
            return;
        }
        if (m_dynQuantGroupSize != 0) {
            // the qsrc / src scales / scratchpad views share one block, so it is re-created as a whole
            updateDynQuantScratch(m_primitive->scratchPadDesc()->getCurrentMemSize());
        } else {
            const auto newPrimMemDesc = m_primitive->scratchPadDesc();
            m_scratchPadMemory = m_context->getScratchPad()->createScratchPadMem(newPrimMemDesc);
            m_primArgs[DNNL_ARG_SCRATCHPAD] = m_scratchPadMemory->getPrimitive();
        }

        if (auto it = m_primArgs.find(DNNL_ARG_WEIGHTS); it != m_primArgs.end()) {
            if (!mbind_move(it->second, numaNodeID)) {
                DEBUG_LOG("[FullyConnected] move DNNL_ARG_WEIGHTS to node ", numaNodeID, " failed");
            }
        }

        if (auto it = m_primArgs.find(DNNL_ARG_BIAS); it != m_primArgs.end()) {
            if (!mbind_move(it->second, numaNodeID)) {
                DEBUG_LOG("[FullyConnected] move DNNL_ARG_BIAS to node ", numaNodeID, " failed");
            }
        }
        curNumaNode = numaNodeID;
    }

private:
    template <typename T, typename = void>
    struct HasDynQuant : std::false_type {};
    template <typename T>
    struct HasDynQuant<T, std::void_t<decltype(std::declval<T>().m_dynQuantGroupSize)>> : std::true_type {};

    static uint64_t dynQuantGroupSize(const ShapeAgnosticData& data) {
        if constexpr (HasDynQuant<ShapeAgnosticData>::value) {
            return data.m_dynQuantGroupSize;
        } else {
            return 0;
        }
    }

    // Native fp8 matmul: the primitive src is fp8 and has src scales. Both, and the primitive scratchpad, are
    // views of one scratch block (qsrc | src scales | scratchpad) owned by the shared scratchpad, re-computed
    // on every update() since the block may be re-allocated.
    void updateDynQuantSrcMemory(const PrimitivePtr& newPrimitive, const MemoryArgs& memory) {
        const auto& srcMemory = memory.at(ARG_SRC);
        const auto& srcDims = srcMemory->getShape().getStaticDims();
        m_dynQuantK = srcDims.back();
        m_dynQuantM = 1;
        for (size_t i = 0; i + 1 < srcDims.size(); i++) {
            m_dynQuantM *= srcDims[i];
        }
        OPENVINO_ASSERT(m_dynQuantK % m_dynQuantGroupSize == 0,
                        "DnnlExecutor: K (",
                        m_dynQuantK,
                        ") is not a multiple of the dynamic quantization group size (",
                        m_dynQuantGroupSize,
                        ")");

        const auto srcPrecision = srcMemory->getPrecision();
        if (!m_fp8Quantizer || m_fp8Quantizer->srcPrecision() != srcPrecision) {
            const auto qsrcPrecision =
                DnnlExtensionUtils::DataTypeToElementType(newPrimitive->srcDesc()->getDnnlDesc().get_data_type());
            m_fp8Quantizer.emplace(srcPrecision, qsrcPrecision, m_dynQuantGroupSize);
        }

        // the src desc of the primitive is already fp8 and normalized to the rank of the problem
        m_qsrcDnnlDesc = newPrimitive->srcDesc()->getDnnlDesc();
        auto scaleDims = m_qsrcDnnlDesc.get_dims();
        scaleDims.back() /= static_cast<dnnl::memory::dim>(m_dynQuantGroupSize);
        m_srcScaleDnnlDesc = dnnl::memory::desc(scaleDims,
                                                dnnl::memory::data_type::f32,
                                                DnnlExtensionUtils::GetPlainFormatByRank(scaleDims.size()));

        updateDynQuantScratch(newPrimitive->scratchPadDesc()->getCurrentMemSize());
    }

    static size_t alignedSize(size_t size) {
        constexpr size_t alignment = 64;
        return (size + alignment - 1) / alignment * alignment;
    }

    void updateDynQuantScratch(size_t mmScratchSize) {
        m_qsrcSize = alignedSize(m_qsrcDnnlDesc.get_size());
        m_srcScaleSize = alignedSize(m_srcScaleDnnlDesc.get_size());
        const size_t total = m_qsrcSize + m_srcScaleSize + alignedSize(mmScratchSize);

        const auto combinedDesc = std::make_shared<DnnlBlockedMemoryDesc>(ov::element::u8, Shape({total}));
        m_scratchPadMemory = m_context->getScratchPad()->createScratchPadMem(combinedDesc);

        const auto& engine = m_context->getEngine();
        m_qsrcMem = dnnl::memory(m_qsrcDnnlDesc, engine, DNNL_MEMORY_NONE);
        m_srcScaleMem = dnnl::memory(m_srcScaleDnnlDesc, engine, DNNL_MEMORY_NONE);
        m_mmScratchMem = dnnl::memory(dnnl::memory::desc({static_cast<dnnl::memory::dim>(mmScratchSize)},
                                                         dnnl::memory::data_type::u8,
                                                         dnnl::memory::format_tag::a),
                                      engine,
                                      DNNL_MEMORY_NONE);
        refreshDynQuantScratchHandles();

        m_primArgs[DNNL_ARG_SRC] = m_qsrcMem;
        m_primArgs[DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC] = m_srcScaleMem;
        m_primArgs[DNNL_ARG_SCRATCHPAD] = m_mmScratchMem;
    }

    // The scratch block is shared by all the nodes of a stream and grows when a node needs more, which may happen
    // between the update() of this node and its execution, so the views are re-pointed right before every use.
    void refreshDynQuantScratchHandles() {
        auto* base = static_cast<uint8_t*>(m_scratchPadMemory->getData());
        m_qsrcMem.set_data_handle(base);
        m_srcScaleMem.set_data_handle(base + m_qsrcSize);
        m_mmScratchMem.set_data_handle(base + m_qsrcSize + m_srcScaleSize);
    }

    void quantizeSrc(const MemoryArgs& memory) {
        refreshDynQuantScratchHandles();
        m_fp8Quantizer->quantize(memory.at(ARG_SRC)->getData(),
                                 static_cast<uint8_t*>(m_qsrcMem.get_data_handle()),
                                 static_cast<float*>(m_srcScaleMem.get_data_handle()),
                                 m_dynQuantM,
                                 m_dynQuantK,
                                 m_context->getCpuParallel());
    }

    void updateSrcMemory(const DnnlMemoryDescPtr& memDesc, const PrimitivePtr primitive, const MemoryPtr& memory) {
        const auto& primMemDesc = primitive->srcDesc();
        if (memDesc->isCompatible(*primMemDesc)) {
            m_primArgs[DNNL_ARG_SRC] = memory->getPrimitive();
        } else {
            resetSrcMemoryDataHandle = true;
            // create 2D memory without underlying buffer and reset to the actual memory in scope of 'execute' call
            m_primArgs[DNNL_ARG_SRC] =
                dnnl::memory(primMemDesc->getDnnlDesc(), m_context->getEngine(), DNNL_MEMORY_NONE);
        }
    }

    void updateDstMemory(const DnnlMemoryDescPtr& memDesc, const PrimitivePtr primitive, const MemoryPtr& memory) {
        const auto& primMemDesc = primitive->dstDesc();
        if (memDesc->isCompatible(*primMemDesc)) {
            m_primArgs[DNNL_ARG_DST] = memory->getPrimitive();
        } else {
            resetDstMemoryDataHandle = true;
            // create 2D memory without underlying buffer and reset to the actual memory in scope of 'execute' call
            m_primArgs[DNNL_ARG_DST] =
                dnnl::memory(primMemDesc->getDnnlDesc(), m_context->getEngine(), DNNL_MEMORY_NONE);
        }
    }

    void updateWeightsMemory(DnnlMemoryDescPtr originalMemDesc,
                             const PrimitivePtr currentPrimitive,
                             const PrimitivePtr newPrimitive,
                             const MemoryPtr& memory) {
        if (!m_attrs.constantWeights) {  // non constant weights are handled by the primitive
            m_primArgs[DNNL_ARG_WEIGHTS] = memory->getPrimitive();
            return;
        }

        const auto newPrimMemDesc = newPrimitive->weightsDesc();

        if (currentPrimitive && currentPrimitive->weightsDesc()->isCompatible(*newPrimMemDesc)) {
            return;
        }

        originalMemDesc = Primitive::makeTransposedWeightDescriptor(originalMemDesc, newPrimMemDesc, m_attrs);

        const auto weiMemory = utils::prepareWeightsMemory(originalMemDesc, newPrimMemDesc, memory, m_context, true);
        m_primArgs[DNNL_ARG_WEIGHTS] = weiMemory->getPrimitive();
    }

    void updateBiasMemory(const MemoryPtr& memory) {
        m_primArgs[DNNL_ARG_BIAS] = memory->getPrimitive();
    }

    void updatePostOpsMemory(const MemoryArgs& memory) {
        auto update = [&memory, this](int cpuMemoryArg, int dnnlMemoryArg) {
            if (const auto arg = memory.find(cpuMemoryArg); arg != memory.end()) {
                const auto& memory = arg->second;
                m_primArgs[dnnlMemoryArg] = memory->getPrimitive();
            }
        };

        update(ARG_ATTR_POST_OP_DW | ARG_WEI, DNNL_ARG_ATTR_POST_OP_DW | DNNL_ARG_WEIGHTS);
        update(ARG_ATTR_POST_OP_DW | ARG_BIAS, DNNL_ARG_ATTR_POST_OP_DW | DNNL_ARG_BIAS);

        if (m_shapeAgnosticData->m_primAttrs.legacyZeroPoints) {
            update(ARG_ATTR_ZERO_POINTS | ARG_SRC, DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC);
            update(ARG_ATTR_ZERO_POINTS | ARG_WEI, DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS);
            update(ARG_ATTR_ZERO_POINTS | ARG_DST, DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST);
        } else {
            update(ARG_ATTR_ZERO_POINTS | ARG_SRC_3, DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC);
        }
    }

    void updateScratchPadMem(const PrimitivePtr currentPrimitive, const PrimitivePtr newPrimitive) {
        const auto newPrimMemDesc = newPrimitive->scratchPadDesc();
        // @todo should we compare dnnl::memory::desc directly to avoid any overhead?
        if (currentPrimitive && currentPrimitive->scratchPadDesc()->isCompatible(*newPrimMemDesc)) {
            return;
        }

        m_scratchPadMemory = m_context->getScratchPad()->createScratchPadMem(newPrimMemDesc);
        m_primArgs[DNNL_ARG_SCRATCHPAD] = m_scratchPadMemory->getPrimitive();
    }

    void updateMemory(const PrimitivePtr currentPrimitive, const PrimitivePtr newPrimitive, const MemoryArgs& memory) {
        const auto& srcDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_SRC)->getDescPtr());
        const auto& weiDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_WEI)->getDescPtr());
        const auto& dstDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_DST)->getDescPtr());

        if (m_dynQuantGroupSize != 0) {
            updateDynQuantSrcMemory(newPrimitive, memory);
            if (m_fc3Das2D) {
                updateDstMemory(dstDesc, newPrimitive, memory.at(ARG_DST));
            } else {
                m_primArgs[DNNL_ARG_DST] = memory.at(ARG_DST)->getPrimitive();
            }
        } else if (m_fc3Das2D) {
            updateSrcMemory(srcDesc, newPrimitive, memory.at(ARG_SRC));
            updateDstMemory(dstDesc, newPrimitive, memory.at(ARG_DST));
        } else {
            m_primArgs[DNNL_ARG_SRC] = memory.at(ARG_SRC)->getPrimitive();
            m_primArgs[DNNL_ARG_DST] = memory.at(ARG_DST)->getPrimitive();
        }

        updateWeightsMemory(weiDesc, currentPrimitive, newPrimitive, memory.at(ARG_WEI));
        updateBiasMemory(memory.at(ARG_BIAS));
        updatePostOpsMemory(memory);
        if (m_dynQuantGroupSize == 0) {
            // with dynamic quantization the scratchpad is a part of the block set by updateDynQuantSrcMemory()
            updateScratchPadMem(currentPrimitive, newPrimitive);
        }
    }

    PrimitivePtr createPrimitive(const MemoryArgs& memory, const Attrs& attrs) {
        return Instantiator{}(memory, attrs, m_context, m_shapeAgnosticData);
    }
    // @todo there is no real reason to store attrs. Better to just pass as api argument
    Attrs m_attrs;
    const ExecutorContext::CPtr m_context;
    std::shared_ptr<ShapeAgnosticData> m_shapeAgnosticData;
    dnnl_primitive_args& m_primArgs;
    bool resetSrcMemoryDataHandle = false;
    bool resetDstMemoryDataHandle = false;
    MemoryPtr m_scratchPadMemory;
    PrimitivePtr m_primitive;
    int curNumaNode = -1;
    bool m_fc3Das2D = false;

    // native fp8 matmul (DnnlMatMulPrimitive with dynamic quantization), inert when m_dynQuantGroupSize == 0
    uint64_t m_dynQuantGroupSize = 0;
    size_t m_dynQuantM = 0;
    size_t m_dynQuantK = 0;
    size_t m_qsrcSize = 0;
    size_t m_srcScaleSize = 0;
    dnnl::memory::desc m_qsrcDnnlDesc;
    dnnl::memory::desc m_srcScaleDnnlDesc;
    dnnl::memory m_qsrcMem;
    dnnl::memory m_srcScaleMem;
    dnnl::memory m_mmScratchMem;
    std::optional<Fp8SrcQuantizer> m_fp8Quantizer;
};

}  // namespace ov::intel_cpu
