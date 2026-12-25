// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_gathermatmul_executor.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu/x64/cpu_isa_traits.hpp"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/executors/common/offset_helper.hpp"
#include "nodes/executors/dnnl/dnnl_inner_product_gemm.hpp"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/gathermatmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/gathermatmul_epilogue.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using utils::InnerProduct;
using utils::InnerProductKey;

bool GatherMatmulDnnlExecutor::supports(const GatherMatmulConfig& config) {
    return utils::supports_inner_product(config.descs);
}

GatherMatmulDnnlExecutor::GatherMatmulDnnlExecutor(const GatherMatmulAttrs& attrs,
                                                   const MemoryArgs& memory,
                                                   const ExecutorContext::CPtr& context)
    : m_attrs(attrs),
      m_context(context) {
    OPENVINO_ASSERT(!(attrs.activation != GatherMatmulActivation::None && attrs.weightedSum),
                    "GatherMatmul: an activation together with the weighted sum is not supported");
    const auto& wei_dims = memory.at(ARG_WEI)->getStaticDims();
    m_N = wei_dims[wei_dims.size() - 2];
    const auto src_precision = memory.at(ARG_SRC)->getDesc().getPrecision();
    m_bf16AmxMode =
        (src_precision == ov::element::bf16 && dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx));

    auto mm = utils::prepare_matmul_gemm(memory, context);
    if (mm.gemv) {
        m_useMatmul = true;
        m_matmulKey = mm.key;
        m_weightsMemory = std::move(mm.weights);
        m_scalesMemory = std::move(mm.scales);
        m_gemvImpl = std::move(mm.gemv);
        m_implType = m_gemvImpl->get_impl_type();
        return;
    }

    auto gemv =
        utils::prepare_gemv_inner_product(memory, context, attrs.dynamicQuantizationGroupSize, {ov::element::u3});
    m_weightsMemory = std::move(gemv.weights);
    m_scalesMemory = std::move(gemv.scales);
    m_zpMemory = std::move(gemv.zp);
    // The M > 1 GEMMs solve the GEMV problem on the weights layout the GEMV selected (the weights are
    // repacked to it); createGemm() sets the row count.
    gemv.key.weights_md = gemv.impl->get_weights_md();
    m_gemvImpl = std::move(gemv.impl);
    m_gemmKey = std::make_shared<const InnerProductKey>(std::move(gemv.key));

    // NOLINTNEXTLINE(cppcoreguidelines-prefer-member-initializer): depends on the GEMV primitive created above
    m_implType = m_gemvImpl->get_impl_type();
}

bool GatherMatmulDnnlExecutor::update(const MemoryArgs& memory) {
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& srcShape = srcMem->getStaticDims();
    const auto& creatorsMap = BlockedDescCreator::getCommonCreators();
    // The GEMM output precision: the fused epilogue reads it and writes dst
    const auto outPrc = memory.at(ARG_DST)->getDesc().getPrecision();
    const auto& indexShape = memory.at(ARG_SRC_1)->getStaticDims();
    const size_t tokens = indexShape[0];
    const size_t topk = indexShape[1];
    // srcShape is [B, M, K]
    if (Dim{1} == srcShape[1]) {
        // If M is 1, we can skip the temporary buffer and execute GEMV in-place on the src buffer
        m_implType = m_gemvImpl->get_impl_type();
        if (isFused()) {
            // The fused epilogue needs the GEMV results of all the slots: one row per slot
            m_tmpOutputDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(outPrc, Shape({topk, m_N}));
            m_tmpOutputOffset = 0;
            auto scratchPadDesc =
                creatorsMap.at(LayoutType::ncsp)
                    ->createSharedDesc(ov::element::u8, Shape({m_tmpOutputDesc->getCurrentMemSize()}));
            m_tmpInpBuffer = m_context->getScratchPad()->createScratchPadMem(scratchPadDesc);
        }
        return true;
    }
    const auto srcPrc = srcMem->getDesc().getPrecision();
    if (m_useMatmul) {
        // All the routed rows are gathered into one buffer, each expert's block padded to its GEMM row
        // count: bound the padding of normalizeRowsBucket (15 per expert, +16 past 512 rows, +224 past 1024)
        const size_t experts = m_weightsMemory->getStaticDims()[0];
        const size_t rows = tokens * topk;
        m_packedRows = rows + 15 * std::min(experts, rows) + 16 * (rows / 512) + 224 * (rows / 1024);
        m_tmpInputDesc =
            creatorsMap.at(LayoutType::ncsp)->createSharedDesc(srcPrc, Shape({m_packedRows, srcShape[2]}));
        m_tmpOutputDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(outPrc, Shape({m_packedRows, m_N}));
        m_tmpOutputOffset = rnd_up(m_tmpInputDesc->getCurrentMemSize(), 64);
        const size_t totalSize = m_tmpOutputOffset + m_tmpOutputDesc->getCurrentMemSize();
        auto scratchPadDesc =
            creatorsMap.at(LayoutType::ncsp)->createSharedDesc(ov::element::u8, Shape({totalSize}));
        m_tmpInpBuffer = m_context->getScratchPad()->createScratchPadMem(scratchPadDesc);
        m_implType = impl_desc_type::unknown;
        return true;
    }
    const Dim M = utils::normalizeRowsBucket(srcShape[1]);

    m_tmpInputDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(srcPrc, Shape({M, srcShape[2]}));
    m_tmpOutputDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(outPrc, Shape({M, m_N}));

    m_tmpOutputOffset = rnd_up(m_tmpInputDesc->getCurrentMemSize(), 64);
    size_t totalSize = m_tmpOutputOffset + m_tmpOutputDesc->getCurrentMemSize();
    if (m_attrs.weightedSum) {
        // The GEMM results are staged as [topk, tokens, N] to be summed in the slot order
        m_stageOffset = rnd_up(totalSize, 64);
        totalSize = m_stageOffset + topk * tokens * m_N * outPrc.size();
    }
    auto scratchPadDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(ov::element::u8, Shape({totalSize}));
    m_tmpInpBuffer = m_context->getScratchPad()->createScratchPadMem(scratchPadDesc);

    // The GEMMs are created in execute(), each sized to the rows its gather index receives, so the oneDNN
    // primitive that will run is not known here. DNNL_VERBOSE reports the implementation.
    m_implType = impl_desc_type::unknown;
    return true;
}

utils::DnnlGemmPtr GatherMatmulDnnlExecutor::createGemm(size_t rows) const {
    if (m_useMatmul) {
        return utils::get_matmul_gemm(m_matmulKey, rows, m_context);
    }
    OPENVINO_ASSERT(m_gemmKey, "GEMM key is not initialized");
    InnerProductKey key = *m_gemmKey;
    key.src_md = dnnl::memory::desc({static_cast<dnnl::memory::dim>(rows), key.src_md.get_dims()[1]},
                                    key.src_md.get_data_type(),
                                    dnnl::memory::format_tag::ab);
    const auto& eng = m_context->getEngine();
    const auto threadPool = m_context->getThreadPool();
    utils::DnnlGemmPtr gemm;
    std::tie(gemm, std::ignore) =
        m_context->getRuntimeCache()->getOrCreate(key, [&eng, &threadPool](const InnerProductKey& k) {
            return std::make_shared<InnerProduct>(eng, threadPool, k);
        });
    return gemm;
}

void GatherMatmulDnnlExecutor::execute(const MemoryArgs& memory) {
    m_diagEntry = std::chrono::steady_clock::now();  // DIAG
    const auto& cpu_parallel = m_context->getCpuParallel();
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& biasMem = memory.at(ARG_BIAS);
    const auto& indexMem = memory.at(ARG_SRC_1);
    const auto& dstMem = memory.at(ARG_DST);

    const auto& indexShape = indexMem->getStaticDims();
    size_t M = indexShape[0];
    size_t indices_size = indexShape[1];

    auto src_offset = OffsetHelper::createOffsetHelper(srcMem);
    auto dst_offset = OffsetHelper::createOffsetHelper(dstMem);
    auto wei_offset = OffsetHelper::createOffsetHelper(m_weightsMemory);
    auto bias_offset = OffsetHelper::createOffsetHelper(biasMem);
    auto scale_offset = OffsetHelper::createOffsetHelper(m_scalesMemory);
    auto zp_offset = OffsetHelper::createOffsetHelper(m_zpMemory);
    auto index_offset = OffsetHelper::createOffsetHelper(indexMem);

    const size_t gather_axis_size = m_weightsMemory->getStaticDims()[0];

    if (M > 1) {
        std::vector<std::pair<int32_t, int32_t>> gather_idx_map(gather_axis_size * M);
        std::vector<int32_t> elements_per_gather_indx(gather_axis_size, 0);
        for (size_t m = 0; m < M; m++) {
            const auto* gather_ids = static_cast<const int32_t*>(index_offset(m));
            for (size_t i = 0; i < indices_size; i++) {
                int32_t gather_axis_index = gather_ids[i];
                OPENVINO_ASSERT(gather_axis_index >= 0 && static_cast<size_t>(gather_axis_index) < gather_axis_size,
                                "Invalid gather_id ",
                                gather_axis_index,
                                " for m ",
                                m);
                auto& index = elements_per_gather_indx[gather_axis_index];
                gather_idx_map[gather_axis_index * M + index] = {m, i};
                index++;
            }
        }

        // DIAG: OV_DIAG_GM_COUNTS=1 prints the rows per expert of each SwiGLU (gate_up) call
        static const bool print_counts = std::getenv("OV_DIAG_GM_COUNTS") != nullptr;
        if (print_counts && m_attrs.activation != GatherMatmulActivation::None) {
            std::string line = "GM_COUNTS M=" + std::to_string(M) + " :";
            for (auto c : elements_per_gather_indx) {
                line += " " + std::to_string(c);
            }
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        OPENVINO_ASSERT(m_tmpInpBuffer, "Temporary input/output memory is not created");
        OPENVINO_ASSERT(m_tmpInputDesc, "Temporary input memory desc is not created");
        if (m_useMatmul) {
            executePacked(memory, gather_idx_map, elements_per_gather_indx, M, indices_size);
            return;
        }
        OPENVINO_ASSERT(m_tmpOutputDesc, "Temporary output memory desc is not created");

        const auto element_size = m_tmpInputDesc->getPrecision().size();
        // The primitive output follows the ARG_DST precision, which may differ from the source (e.g. bf16 -> f32)
        const auto out_prc = m_tmpOutputDesc->getPrecision();
        const auto dst_element_size = out_prc.size();
        const auto K_size = m_tmpInputDesc->getShape().getStaticDims()[1];
        const auto M_size = m_tmpInputDesc->getShape().getStaticDims()[0];
        const auto N_size = m_N;
        const bool fused = isFused();

        auto* input_ptr = m_tmpInpBuffer->getDataAs<uint8_t>();
        auto* output_ptr = input_ptr + m_tmpOutputOffset;
        auto* stage_ptr = input_ptr + m_stageOffset;

        Memory tmpInput(m_context->getEngine(), m_tmpInputDesc, m_tmpInpBuffer->getMemoryBlock());
        Memory tmpOutput(m_context->getEngine(), m_tmpOutputDesc, output_ptr);

        auto tmp_input_offset = OffsetHelper::createOffsetHelper(tmpInput);
        auto tmp_dst_offset = OffsetHelper::createOffsetHelper(tmpOutput);

        // Gather indices with the same rounded row count share one GEMM within this call. The runtime cache
        // keeps the primitives across calls.
        std::unordered_map<size_t, utils::DnnlGemmPtr> gemmBySize;
        // On AMX a GEMM is cheap even for a few rows; elsewhere experts with fewer rows run per-row GEMV.
        const size_t min_rows_for_gemm = m_bf16AmxMode ? 1 : 4;
        for (size_t gather_axis_index = 0; gather_axis_index < gather_axis_size; gather_axis_index++) {
            const size_t num_valid_rows = elements_per_gather_indx[gather_axis_index];
            if (0 == num_valid_rows) {
                continue;
            }
            OPENVINO_ASSERT(num_valid_rows <= M_size,
                            "GatherMatmul: a gather index received more rows than the input has");

            // Few rows: per-row GEMV is cheaper than gathering, padding, and scattering them for a GEMM.
            // A decode step of N requests is M = N, so most experts get one or two rows.
            if (num_valid_rows < min_rows_for_gemm) {
                for (size_t m = 0; m < num_valid_rows; ++m) {
                    const auto row_id = gather_idx_map[gather_axis_index * M + m].first;
                    const auto batch_index = gather_idx_map[gather_axis_index * M + m].second;
                    // Fused: the epilogue below takes the result from the temporary output
                    m_gemvImpl->exec(src_offset(batch_index, row_id),
                                     fused ? tmp_dst_offset(m) : dst_offset(batch_index, row_id),
                                     wei_offset(gather_axis_index),
                                     bias_offset(gather_axis_index),
                                     scale_offset(gather_axis_index),
                                     zp_offset(gather_axis_index));
                }
                if (fused) {
                    for (size_t m = 0; m < num_valid_rows; ++m) {
                        const auto row_id = gather_idx_map[gather_axis_index * M + m].first;
                        const auto batch_index = gather_idx_map[gather_axis_index * M + m].second;
                        // The weighted sum stages the raw GEMV rows; an activation is applied per row
                        if (m_attrs.weightedSum) {
                            std::memcpy(stage_ptr + (batch_index * M + row_id) * N_size * dst_element_size,
                                        tmp_dst_offset(m),
                                        N_size * dst_element_size);
                        } else {
                            activateRow(tmp_dst_offset(m), dst_offset(batch_index, row_id), out_prc);
                        }
                    }
                }
                continue;
            }

            // Size the GEMM to the rows routed to this gather index (rounded up by normalizeRowsBucket), not to
            // the full input length: with top-k routing most rows of a full-length GEMM are zero padding.
            const size_t gemm_rows = utils::normalizeRowsBucket(num_valid_rows);
            auto& gemmImpl = gemmBySize[gemm_rows];
            if (!gemmImpl) {
                gemmImpl = createGemm(gemm_rows);
            }

            cpu_parallel->parallel_for(gemm_rows, [&](size_t m) {
                auto* dst_row = tmp_input_offset(m);
                if (m < num_valid_rows) {
                    const auto row_id = gather_idx_map[gather_axis_index * M + m].first;
                    const auto batch_index = gather_idx_map[gather_axis_index * M + m].second;
                    const auto* src_data = src_offset(batch_index, row_id);
                    std::memcpy(dst_row, src_data, K_size * element_size);
                } else {
                    std::memset(dst_row, 0, K_size * element_size);
                }
            });

            auto* src = tmp_input_offset.get_base();
            auto* dst = tmp_dst_offset.get_base();
            auto* wei = wei_offset(gather_axis_index);
            auto* bias = bias_offset(gather_axis_index);
            auto* scale = scale_offset(gather_axis_index);
            auto* zp = zp_offset(gather_axis_index);
            gemmImpl->exec(src, dst, wei, bias, scale, zp);

            cpu_parallel->parallel_for(num_valid_rows, [&](size_t m) {
                const auto* src_row = tmp_dst_offset(m);
                const auto row_id = gather_idx_map[gather_axis_index * M + m].first;
                const auto batch_index = gather_idx_map[gather_axis_index * M + m].second;
                if (!fused) {
                    std::memcpy(dst_offset(batch_index, row_id), src_row, N_size * dst_element_size);
                } else if (m_attrs.weightedSum) {
                    std::memcpy(stage_ptr + (batch_index * M + row_id) * N_size * dst_element_size,
                                src_row,
                                N_size * dst_element_size);
                } else {
                    activateRow(src_row, dst_offset(batch_index, row_id), out_prc);
                }
            });
        }
        if (m_attrs.weightedSum) {
            reduceWeighted(stageRows(stage_ptr, M * indices_size), memory, M, indices_size);
        }
    } else {
        OPENVINO_ASSERT(m_gemvImpl, "GEMV implementation is not created");

        constexpr size_t m = 0;
        const bool fused = isFused();
        uint8_t* stage_ptr = nullptr;
        size_t row_bytes = 0;
        if (fused) {
            OPENVINO_ASSERT(m_tmpInpBuffer && m_tmpOutputDesc, "Temporary output memory is not created");
            stage_ptr = m_tmpInpBuffer->getDataAs<uint8_t>() + m_tmpOutputOffset;
            row_bytes = m_N * m_tmpOutputDesc->getPrecision().size();
        }
        auto* gather_ids = static_cast<int32_t*>(index_offset(m));
        for (size_t i = 0; i < indices_size; i++) {
            int32_t gather_axis_index = gather_ids[i];
            OPENVINO_ASSERT(gather_axis_index >= 0 && static_cast<size_t>(gather_axis_index) < gather_axis_size,
                            "Invalid gather_id ",
                            gather_axis_index,
                            " for i ",
                            i);
            auto* src = src_offset(i, m);
            auto* dst = fused ? static_cast<void*>(stage_ptr + i * row_bytes) : dst_offset(i, m);
            auto* wei = wei_offset(gather_axis_index);
            auto* bias = bias_offset(gather_axis_index);
            auto* scale = scale_offset(gather_axis_index);
            auto* zp = zp_offset(gather_axis_index);
            m_gemvImpl->exec(src, dst, wei, bias, scale, zp);
        }
        if (m_attrs.weightedSum) {
            reduceWeighted(stageRows(stage_ptr, indices_size), memory, 1, indices_size);
        } else if (fused) {
            for (size_t i = 0; i < indices_size; i++) {
                activateRow(stage_ptr + i * row_bytes, dst_offset(i, m), m_tmpOutputDesc->getPrecision());
            }
        }
    }
}

void GatherMatmulDnnlExecutor::activateRow(const void* src_row, void* dst_row, ov::element::Type prc) const {
    OPENVINO_ASSERT(m_attrs.activation == GatherMatmulActivation::SwiGLUClamp, "GatherMatmul: unexpected activation");
    ov::Extensions::Cpu::XARCH::gathermatmul_swiglu(src_row,
                                                    prc,
                                                    dst_row,
                                                    prc,
                                                    m_N / 2,
                                                    m_attrs.gateIdx,
                                                    m_attrs.swishBeta,
                                                    m_attrs.gateMax,
                                                    m_attrs.upMin,
                                                    m_attrs.upMax,
                                                    m_attrs.upAdd);
}

std::vector<const uint8_t*> GatherMatmulDnnlExecutor::stageRows(const uint8_t* stage, size_t count) const {
    const size_t row_bytes = m_N * m_tmpOutputDesc->getPrecision().size();
    std::vector<const uint8_t*> rows(count);
    for (size_t i = 0; i < count; i++) {
        rows[i] = stage + i * row_bytes;
    }
    return rows;
}

void GatherMatmulDnnlExecutor::executePacked(const MemoryArgs& memory,
                                             const std::vector<std::pair<int32_t, int32_t>>& gather_idx_map,
                                             const std::vector<int32_t>& counts,
                                             size_t tokens,
                                             size_t topk) {
    const auto& cpu_parallel = m_context->getCpuParallel();
    auto src_offset = OffsetHelper::createOffsetHelper(memory.at(ARG_SRC));
    auto dst_offset = OffsetHelper::createOffsetHelper(memory.at(ARG_DST));
    auto wei_offset = OffsetHelper::createOffsetHelper(m_weightsMemory);
    auto bias_offset = OffsetHelper::createOffsetHelper(memory.at(ARG_BIAS));
    auto scale_offset = OffsetHelper::createOffsetHelper(m_scalesMemory);
    auto zp_offset = OffsetHelper::createOffsetHelper(m_zpMemory);

    const size_t experts = counts.size();
    const size_t K = m_tmpInputDesc->getShape().getStaticDims()[1];
    const size_t in_row_bytes = K * m_tmpInputDesc->getPrecision().size();
    const auto out_prc = m_tmpOutputDesc->getPrecision();
    const size_t out_row_bytes = m_N * out_prc.size();
    auto* in_base = m_tmpInpBuffer->getDataAs<uint8_t>();
    auto* out_base = in_base + m_tmpOutputOffset;

    // Expert e owns packed rows [offs[e], offs[e] + gemm_rows[e]); up to 4 rows run unpadded (non-AMX
    // decompressing kernel), more are padded by normalizeRowsBucket. Padding rows are never read back.
    constexpr size_t exact_rows = 4;
    std::vector<size_t> offs(experts + 1, 0);
    std::vector<size_t> gemm_rows(experts, 0);
    for (size_t e = 0; e < experts; e++) {
        const auto c = static_cast<size_t>(counts[e]);
        gemm_rows[e] = (c <= exact_rows) ? c : utils::normalizeRowsBucket(c);
        offs[e + 1] = offs[e] + gemm_rows[e];
    }
    OPENVINO_ASSERT(offs[experts] <= m_packedRows, "GatherMatmul: packed rows exceed the scratch buffer");

    // (slot, token) -> packed row, in the expert order
    struct RowRef {
        size_t packed;
        int32_t token;
        int32_t slot;
    };
    std::vector<RowRef> refs;
    refs.reserve(tokens * topk);
    for (size_t e = 0; e < experts; e++) {
        for (size_t m = 0; m < static_cast<size_t>(counts[e]); m++) {
            const auto& [token, slot] = gather_idx_map[e * tokens + m];
            refs.push_back({offs[e] + m, token, slot});
        }
    }

    // DIAG: OV_DIAG_GM_TIME=1 prints the time split of each call
    static const bool diag_time = std::getenv("OV_DIAG_GM_TIME") != nullptr;
    using diag_clk = std::chrono::steady_clock;
    const auto t0 = diag_clk::now();

    cpu_parallel->parallel_for(refs.size(), [&](size_t i) {
        const auto& r = refs[i];
        std::memcpy(in_base + r.packed * in_row_bytes, src_offset(r.slot, r.token), in_row_bytes);
    });
    const auto t1 = diag_clk::now();

    std::unordered_map<size_t, utils::DnnlGemmPtr> gemmBySize;
    for (size_t e = 0; e < experts; e++) {
        if (gemm_rows[e] == 0) {
            continue;
        }
        auto& gemm = gemmBySize[gemm_rows[e]];
        if (!gemm) {
            gemm = createGemm(gemm_rows[e]);
        }
        gemm->exec(in_base + offs[e] * in_row_bytes,
                   out_base + offs[e] * out_row_bytes,
                   wei_offset(e),
                   bias_offset(e),
                   scale_offset(e),
                   zp_offset(e));
    }
    const auto t2 = diag_clk::now();

    if (m_attrs.weightedSum) {
        std::vector<const uint8_t*> rows(tokens * topk);
        for (const auto& r : refs) {
            rows[r.slot * tokens + r.token] = out_base + r.packed * out_row_bytes;
        }
        reduceWeighted(rows, memory, tokens, topk);
    } else {
        const bool activate = isFused();
        cpu_parallel->parallel_for(refs.size(), [&](size_t i) {
            const auto& r = refs[i];
            const auto* row = out_base + r.packed * out_row_bytes;
            if (activate) {
                activateRow(row, dst_offset(r.slot, r.token), out_prc);
            } else {
                std::memcpy(dst_offset(r.slot, r.token), row, out_row_bytes);
            }
        });
    }
    if (diag_time) {
        const auto t3 = diag_clk::now();
        auto us = [](auto a, auto b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        std::fprintf(stderr,
                     "GM_TIME N=%zu pre=%.1f gather=%.1f gemm=%.1f epilogue=%.1f us\n",
                     m_N,
                     us(m_diagEntry, t0),
                     us(t0, t1),
                     us(t1, t2),
                     us(t2, t3));
    }
}

void GatherMatmulDnnlExecutor::reduceWeighted(const std::vector<const uint8_t*>& rows,
                                              const MemoryArgs& memory,
                                              size_t tokens,
                                              size_t topk) const {
    const auto& dstMem = memory.at(ARG_DST);
    const auto& routingMem = memory.at(ARG_SRC_5);
    const auto prc = m_tmpOutputDesc->getPrecision();
    const auto dst_prc = dstMem->getDesc().getPrecision();
    const auto routing_prc = routingMem->getDesc().getPrecision();
    OPENVINO_ASSERT(any_of(routing_prc, ov::element::f32, ov::element::bf16),
                    "GatherMatmul: unsupported routing weights precision ",
                    routing_prc);
    const auto* routing = routingMem->getDataAs<const uint8_t>();
    auto* dst = dstMem->getDataAs<uint8_t>();
    const size_t N = m_N;

    // Routing weights are [topk, tokens, 1], dst is [tokens, N]
    auto weight = [&](size_t slot, size_t token) -> float {
        const size_t idx = slot * tokens + token;
        return routing_prc == ov::element::f32
                   ? reinterpret_cast<const float*>(routing)[idx]
                   : static_cast<float>(reinterpret_cast<const ov::bfloat16*>(routing)[idx]);
    };

    constexpr size_t block = 512;
    const size_t blocks = div_up(N, block);
    m_context->getCpuParallel()->parallel_for(tokens * blocks, [&](size_t job) {
        const size_t token = job / blocks;
        const size_t j0 = (job % blocks) * block;
        const size_t len = std::min(block, N - j0);
        float acc[block] = {};
        for (size_t slot = 0; slot < topk; slot++) {
            const auto* row = rows[slot * tokens + token] + j0 * prc.size();
            ov::Extensions::Cpu::XARCH::gathermatmul_weighted_acc(acc, row, prc, weight(slot, token), len);
        }
        ov::Extensions::Cpu::XARCH::gathermatmul_store(acc, dst + (token * N + j0) * dst_prc.size(), dst_prc, len);
    });
}

impl_desc_type GatherMatmulDnnlExecutor::implType() const {
    return m_implType;
}

}  // namespace ov::intel_cpu
