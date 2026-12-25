// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <oneapi/dnnl/dnnl.hpp>

#include "cpu_memory.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_inner_product_gemm.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/gathermatmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu {

class GatherMatmulDnnlExecutor : public Executor {
public:
    static bool supports(const GatherMatmulConfig& config);

    GatherMatmulDnnlExecutor(const GatherMatmulAttrs& attrs,
                             const MemoryArgs& memory,
                             const ExecutorContext::CPtr& context);

    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override;

private:
    // The GEMM for an input of the given number of rows, from m_gemmKey through the runtime cache.
    [[nodiscard]] utils::DnnlGemmPtr createGemm(size_t rows) const;
    [[nodiscard]] bool isFused() const {
        return m_attrs.activation != GatherMatmulActivation::None || m_attrs.weightedSum;
    }
    // Applies the fused activation to one GEMM output row (N columns) and writes it to dst_row
    void activateRow(const void* src_row, void* dst_row, ov::element::Type prc) const;
    // dst[token] = sum over the slots of routing[slot, token] * rows[slot * tokens + token], in the slot order
    void reduceWeighted(const std::vector<const uint8_t*>& rows,
                        const MemoryArgs& memory,
                        size_t tokens,
                        size_t topk) const;
    // Row pointers of a [count, N] staging buffer, for reduceWeighted()
    [[nodiscard]] std::vector<const uint8_t*> stageRows(const uint8_t* stage, size_t count) const;
    // M > 1 on the matmul path: gathers all the routed rows into one buffer grouped by expert, runs one
    // GEMM per expert on its block, then applies the epilogue to all rows at once
    void executePacked(const MemoryArgs& memory,
                       const std::vector<std::pair<int32_t, int32_t>>& gather_idx_map,
                       const std::vector<int32_t>& counts,
                       size_t tokens,
                       size_t topk);

    GatherMatmulAttrs m_attrs;
    // Rows of the expert weights, i.e. the GEMM output width (twice the output width with SwiGLU)
    size_t m_N = 0;

    ExecutorContext::CPtr m_context;

    MemoryPtr m_weightsMemory;
    MemoryPtr m_scalesMemory;
    MemoryPtr m_zpMemory;

    utils::DnnlGemmPtr m_gemvImpl;
    // oneDNN matmul over VNNI-2 packed int4 weights instead of inner_product (see prepare_matmul_gemm)
    bool m_useMatmul = false;
    // Row capacity of the packed gather / GEMM output buffers (matmul path)
    size_t m_packedRows = 0;
    std::chrono::steady_clock::time_point m_diagEntry;  // DIAG
    utils::MatMulGemmKey m_matmulKey;
    // Key of the GEMMs run for M > 1 (experts with enough rows), each sized to the rows routed to its gather index
    // instead of the full input length. createGemm() sets the row count.
    std::shared_ptr<const utils::InnerProductKey> m_gemmKey;

    MemoryPtr m_tmpInpBuffer;
    // Byte offsets in m_tmpInpBuffer of the GEMM output rows and of the per-slot results of the weighted sum
    size_t m_tmpOutputOffset = 0;
    size_t m_stageOffset = 0;
    MemoryDescPtr m_tmpInputDesc;
    MemoryDescPtr m_tmpOutputDesc;

    // Selects the row threshold below which an expert runs per-row GEMV instead of a GEMM.
    bool m_bf16AmxMode = false;
    impl_desc_type m_implType = impl_desc_type::unknown;
};

}  // namespace ov::intel_cpu
