// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_inner_product_gemm.hpp"

#include <oneapi/dnnl/dnnl_common_types.h>
#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <common/primitive_hashing.hpp>
#include <common/primitive_hashing_utils.hpp>
#include <common/utils.hpp>
#include <cpu/x64/cpu_isa_traits.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/multi_cache.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "thread_pool_imp.hpp"
#include "utils/general_utils.h"
#include "weights_cache.hpp"

namespace ov::intel_cpu::utils {

size_t InnerProductKey::hash() const {
    using namespace dnnl::impl;
    using namespace dnnl::impl::primitive_hashing;

    size_t seed = 0;
    seed = hash_combine(seed, get_md_hash(*src_md.get()));
    seed = hash_combine(seed, get_md_hash(*weights_md.get()));
    seed = hash_combine(seed, get_md_hash(*bias_md.get()));
    seed = hash_combine(seed, static_cast<size_t>(dst_data_type));
    seed = get_vector_hash(seed, scale_shape);
    seed = get_vector_hash(seed, zp_shape);
    seed = hash_combine(seed, static_cast<size_t>(zp_dt));
    seed = hash_combine(seed, src_dyn_quant_group_size);

    return seed;
}

bool InnerProductKey::operator==(const InnerProductKey& rhs) const {
    return src_md == rhs.src_md && weights_md == rhs.weights_md && bias_md == rhs.bias_md &&
           dst_data_type == rhs.dst_data_type && scale_shape == rhs.scale_shape && zp_shape == rhs.zp_shape &&
           zp_dt == rhs.zp_dt && src_dyn_quant_group_size == rhs.src_dyn_quant_group_size;
}

InnerProduct::InnerProduct(const dnnl::engine& eng,
                           const std::shared_ptr<ThreadPool>& thread_pool,
                           const InnerProductKey& key)
    : m_stream(make_stream(eng, thread_pool)) {
    const auto& src_md = key.src_md;
    const auto& weights_md = key.weights_md;
    auto scale_shape = key.scale_shape;
    auto zp_shape = key.zp_shape;

    const auto weiDims = weights_md.get_dims();
    const auto K = weiDims[1];
    const auto N = weiDims[0];
    const auto M = src_md.get_dims()[0];

    if (!scale_shape.empty()) {
        if (all_of(1U, scale_shape.size(), scale_shape[0])) {
            scale_shape.push_back(1);
        }
        OPENVINO_ASSERT(scale_shape.size() == 2, "Unsupported scale shape ", vec2str(scale_shape));
        const auto K_groups = scale_shape.back();
        OPENVINO_ASSERT((K % K_groups) == 0, "Incompatible number of groups ", K_groups, " for K ", K);
        init_w_scales(scale_shape);
        if (!zp_shape.empty()) {
            if (all_of(1U, zp_shape.size(), zp_shape[0])) {
                zp_shape.push_back(1);
            }
            OPENVINO_ASSERT(zp_shape.size() == 2, "Unsupported zero points shape ", vec2str(zp_shape));
            init_w_zp(zp_shape, key.src_dyn_quant_group_size > 0 ? key.zp_dt : dnnl::memory::data_type::f32);
        }
    }

    if (key.src_dyn_quant_group_size > 0) {
        m_attr.set_src_dyn_quant_params(key.src_dyn_quant_group_size);
    }

    m_input_md = src_md;
    m_output_md = dnnl::memory::desc(dnnl::memory::dims({M, N}), key.dst_data_type, dnnl::memory::format_tag::ab);

    const auto& bias_md = key.bias_md;

    auto ip_prim_desc = dnnl::inner_product_forward::primitive_desc(eng,
                                                                    dnnl::prop_kind::forward_inference,
                                                                    m_input_md,
                                                                    weights_md,
                                                                    bias_md,
                                                                    m_output_md,
                                                                    m_attr);

    m_impl_type = parse_impl_name(ip_prim_desc.impl_info_str());
    m_wei_md = ip_prim_desc.weights_desc();
    m_prim = dnnl::inner_product_forward(ip_prim_desc);

    dnnl::memory inp_memory(m_input_md, eng, DNNL_MEMORY_NONE);
    dnnl::memory out_memory(m_output_md, eng, DNNL_MEMORY_NONE);
    dnnl::memory wei_memory(m_wei_md, eng, DNNL_MEMORY_NONE);
    dnnl::memory bias_memory;
    if (!bias_md.is_zero()) {
        bias_memory = dnnl::memory(bias_md, eng, DNNL_MEMORY_NONE);
    }
    dnnl::memory scale_memory;
    if (!scale_shape.empty()) {
        scale_memory = dnnl::memory(m_scale_md, eng, DNNL_MEMORY_NONE);
    }
    dnnl::memory zp_memory;
    if (!zp_shape.empty()) {
        zp_memory = dnnl::memory(m_zp_md, eng, DNNL_MEMORY_NONE);
    }
    m_args = make_args(inp_memory, out_memory, wei_memory, bias_memory, scale_memory, zp_memory);
}

void InnerProduct::exec(void* src, void* dst, void* weight, void* bias, void* scale, void* zp) {
    m_args[DNNL_ARG_SRC].set_data_handle(src);
    m_args[DNNL_ARG_DST].set_data_handle(dst);
    m_args[DNNL_ARG_WEIGHTS].set_data_handle(weight);
    if (bias) {
        m_args[DNNL_ARG_BIAS].set_data_handle(bias);
    }
    if (scale) {
        m_args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS].set_data_handle(scale);
    }
    if (zp) {
        m_args[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS].set_data_handle(zp);
    }
    m_prim.execute(m_stream, m_args);
}

void InnerProduct::init_w_scales(const VectorDims& scale_shape) {
    constexpr auto data_type = dnnl::memory::data_type::f32;
    const auto scale_dims = DnnlExtensionUtils::convertToDnnlDims(scale_shape);
    m_attr.set_scales_dims(DNNL_ARG_WEIGHTS, scale_dims, data_type);
    m_scale_md = dnnl::memory::desc(scale_dims, data_type, dnnl::memory::format_tag::ba);
}

void InnerProduct::init_w_zp(const VectorDims& zp_shape, dnnl::memory::data_type data_type) {
    const auto zp_dims = DnnlExtensionUtils::convertToDnnlDims(zp_shape);
    m_attr.set_zero_points_dims(DNNL_ARG_WEIGHTS, zp_dims, data_type);
    m_zp_md = dnnl::memory::desc(zp_dims, data_type, dnnl::memory::format_tag::ba);
}

std::unordered_map<int, dnnl::memory> InnerProduct::make_args(dnnl::memory& src,
                                                              dnnl::memory& dst,
                                                              dnnl::memory& weight,
                                                              dnnl::memory& bias,
                                                              dnnl::memory& scale,
                                                              dnnl::memory& zp) {
    std::unordered_map<int, dnnl::memory> args;
    args.insert({DNNL_ARG_SRC, src});
    args.insert({DNNL_ARG_WEIGHTS, weight});
    args.insert({DNNL_ARG_DST, dst});
    if (bias) {
        args.insert({DNNL_ARG_BIAS, bias});
    }
    if (scale) {
        args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale});
    }
    if (zp) {
        args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, zp});
    }
    return args;
}

dnnl::memory::desc make_bias_md(dnnl::memory::dim N, const MemoryPtr& bias_mem) {
    if (!bias_mem || bias_mem->getDesc().empty()) {
        return {};
    }
    const auto bias_precision = bias_mem->getDesc().getPrecision();
    return dnnl::memory::desc(dnnl::memory::dims({N}),
                              DnnlExtensionUtils::ElementTypeToDataType(bias_precision),
                              dnnl::memory::format_tag::a);
}

DnnlMemoryDescPtr add_batch_dim(const BlockedMemoryDescPtr& desc, size_t batch_dim) {
    const auto& weights_dims = desc->getShape().getStaticDims();
    const auto& weights_block_dims = desc->getBlockDims();
    const auto& weights_order = desc->getOrder();
    VectorDims new_dims = {batch_dim};
    new_dims.insert(new_dims.end(), weights_dims.begin(), weights_dims.end());
    VectorDims new_block_dims = {batch_dim};
    new_block_dims.insert(new_block_dims.end(), weights_block_dims.begin(), weights_block_dims.end());
    VectorDims new_order(weights_order.size() + 1);
    new_order[0] = 0;
    for (size_t i = 0; i < weights_order.size(); i++) {
        new_order[i + 1] = weights_order[i] + 1;
    }
    auto target_desc =
        std::make_shared<CpuBlockedMemoryDesc>(desc->getPrecision(), Shape(new_dims), new_block_dims, new_order);
    return MemoryDescUtils::convertToDnnlMemoryDesc(target_desc);
}

bool is_supported_compressed_inner_product(size_t IC,
                                           size_t OC,
                                           size_t group_size,
                                           const ov::element::Type& inference_precision) {
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
        return false;
    }

    if (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx) &&
        inference_precision == ov::element::bf16) {
        // OneDNN AMX IP implementation has limited shapes support due to performance considerations. As a
        // current solution conditions below are copied from OneDNN to make sure correct IP impl will be
        // used since fallback one doesn't support weights decompression feature.
        constexpr size_t simd_width = 16;
        constexpr size_t vnni_factor = 2;
        constexpr size_t max_size = 512;
        constexpr size_t amx_row = vnni_factor * simd_width;

        if ((IC <= amx_row && OC <= amx_row) || (IC <= max_size && OC <= max_size && IC % amx_row != 0)) {
            return false;
        }
    }

    if (group_size == 0 || IC % group_size != 0) {
        return false;  // sanity check IC must be evenly divided by the group size
    }

    if (group_size < 4) {
        return false;  // minimal group size should be 4
    }

    return OC != 1;
}

bool supports_inner_product(const MemoryDescArgs& descs) {
    // Allow empty (dynamic) src descriptor — actual type is resolved at createPrimitive time
    if (descs.contains(ARG_SRC) && !descs.at(ARG_SRC)->empty()) {
        const auto src_prc = descs.at(ARG_SRC)->getPrecision();
        if (!any_of(src_prc, ov::element::f32, ov::element::bf16)) {
            return false;
        }
    }
    // For compressed (int) weights, require AVX2
    if (descs.contains(ARG_WEI) && !descs.at(ARG_WEI)->empty()) {
        const auto wei_prc = descs.at(ARG_WEI)->getPrecision();
        const auto compressed_types = supported_compressed_weights_types();
        if (std::find(compressed_types.begin(), compressed_types.end(), wei_prc) != compressed_types.end()) {
            if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
                return false;
            }
        }
    }
    return true;
}

VectorDims per_group_shape(const MemoryPtr& mem) {
    VectorDims shape{};
    if (!mem || mem->getDesc().empty()) {
        return shape;
    }
    const auto& full_shape = mem->getShape().getStaticDims();
    if (full_shape.size() == 1LU) {
        OPENVINO_ASSERT(full_shape[0] == 1, "Expect broadcastable per-group shape, got ", vec2str(full_shape));
        shape.push_back(full_shape[0]);
    } else {
        shape.assign(full_shape.begin() + 1, full_shape.end());
    }
    return shape;
}

MemoryPtr prepare_decompression_memory(const MemoryPtr& mem,
                                       const dnnl::memory::desc& prim_md,
                                       const dnnl::engine& eng) {
    if (!mem || mem->getDesc().empty()) {
        return {};
    }
    const auto group_count = mem->getShape().getStaticDims()[0];
    auto expected_desc =
        add_batch_dim(MemoryDescUtils::convertToBlockedMemoryDesc(
                          MemoryDescUtils::convertToDnnlMemoryDesc(DnnlExtensionUtils::makeDescriptor(prim_md))),
                      group_count);

    MemoryPtr src = mem;
    if (mem->getShape().getRank() == 1LU) {
        auto desc = std::make_shared<CpuBlockedMemoryDesc>(mem->getDesc().getPrecision(),
                                                           Shape(VectorDims(expected_desc->getShape().getRank(), 1LU)));
        src = std::make_shared<Memory>(eng, desc);
        std::memcpy(src->getData(), mem->getData(), mem->getSize());
    }

    if (expected_desc->isCompatible(src->getDesc())) {
        return src;
    }
    auto result = std::make_shared<Memory>(eng, expected_desc);
    result->load(*src, false, false);
    return result;
}

std::pair<size_t, dnnl::memory::data_type> dyn_quant_params(uint64_t dq_group_size,
                                                            ov::element::Type wei_precision,
                                                            ov::element::Type src_precision,
                                                            ov::element::Type zp_precision,
                                                            bool zp_non_negative_i8,
                                                            size_t K,
                                                            const VectorDims& scale_shape,
                                                            const VectorDims& zp_shape,
                                                            const std::vector<ov::element::Type>& eligible_weights) {
    const auto disabled = std::make_pair(size_t{0}, dnnl::memory::data_type::f32);
    if (dq_group_size == 0 || dq_group_size == std::numeric_limits<uint64_t>::max() || dq_group_size % 32 != 0) {
        return disabled;
    }
    // u3 weights come with i8 zero points. Dynamic quantization converts the zero points to u8, which is
    // lossless only when none of them is negative.
    const bool zp_ok = any_of(zp_precision,
                              ov::element::u8,
                              ov::element::u2,
                              ov::element::u3,
                              ov::element::u4,
                              ov::element::dynamic) ||
                       (zp_precision == ov::element::i8 && zp_non_negative_i8);
    const bool is_supported_weights =
        std::find(eligible_weights.begin(), eligible_weights.end(), wei_precision) != eligible_weights.end();
    // @todo Symmetric i8/i4 weights (no zero point) are not handled here. FullyConnected enables dynamic
    // quantization for them by switching the weights to u8/u4 and adding a zero point of 128/8
    // (see createPrimitiveAttrs and createDescriptorInternal in dnnl_fullyconnected_primitive.cpp).
    // Reuse that approach to cover i8/i4 in GroupedMatMul and GatherMatmul.
    if (!is_supported_weights || !zp_ok) {
        return disabled;
    }
    if (K < dq_group_size) {
        return disabled;
    }
    for (const auto* shape : {&scale_shape, &zp_shape}) {
        if (shape->size() >= 2 && (*shape)[1] > 1 && (K / (*shape)[1]) % dq_group_size) {
            return disabled;
        }
    }
    if (src_precision == ov::element::bf16) {
        if (!ov::with_cpu_x86_bfloat16() || ov::with_cpu_x86_avx512_core_amx()) {
            return disabled;
        }
    } else if (!ov::with_cpu_x86_avx2_vnni() && !ov::with_cpu_x86_avx512_core_vnni()) {
        return disabled;
    }
    const auto zp_dt =
        zp_precision == ov::element::dynamic ? dnnl::memory::data_type::f32 : dnnl::memory::data_type::u8;
    return {static_cast<size_t>(dq_group_size), zp_dt};
}

GemvInnerProduct prepare_gemv_inner_product(const MemoryArgs& memory,
                                            const ExecutorContext::CPtr& context,
                                            uint64_t dq_group_size,
                                            const std::vector<ov::element::Type>& eligible_weights) {
    const auto& weights_memory = memory.at(ARG_WEI);
    const auto& src_memory = memory.at(ARG_SRC);

    const auto src_precision = src_memory->getDesc().getPrecision();
    const auto weights_precision = weights_memory->getDesc().getPrecision();
    // The output follows the ARG_DST precision, which can differ from the source (e.g. bf16 -> f32): the
    // temporary output buffer and the copy back to dst use it too.
    const auto dst_precision = memory.at(ARG_DST)->getDesc().getPrecision();

    const auto& wei_dims = weights_memory->getShape().getStaticDims();
    const dnnl::memory::dim N = wei_dims[wei_dims.size() - 2];
    const dnnl::memory::dim K = wei_dims[wei_dims.size() - 1];

    // Per-group scale / zero point shapes (the leading group dim is removed)
    const auto& scales_mem = memory.at(ARG_SRC_3);
    const auto& zp_mem = memory.at(ARG_SRC_4);
    const VectorDims scale_shape = per_group_shape(scales_mem);
    const VectorDims zp_shape = scale_shape.empty() ? VectorDims{} : per_group_shape(zp_mem);

    ov::element::Type zp_precision = ov::element::dynamic;
    bool zp_non_negative_i8 = false;
    if (zp_mem && !zp_mem->getDesc().empty()) {
        zp_precision = zp_mem->getDesc().getPrecision();
        zp_non_negative_i8 = zp_precision == ov::element::i8 && isNonNegativeI8(*zp_mem);
    }

    dnnl::memory::desc src_md({1, K},
                              DnnlExtensionUtils::ElementTypeToDataType(src_precision),
                              dnnl::memory::format_tag::ab);
    dnnl::memory::desc weights_md({N, K},
                                  DnnlExtensionUtils::ElementTypeToDataType(weights_precision),
                                  dnnl::memory::format_tag::any);

    const auto [src_dyn_quant_group_size, zp_dt] = dyn_quant_params(dq_group_size,
                                                                    weights_precision,
                                                                    src_precision,
                                                                    zp_precision,
                                                                    zp_non_negative_i8,
                                                                    static_cast<size_t>(K),
                                                                    scale_shape,
                                                                    zp_shape,
                                                                    eligible_weights);

    GemvInnerProduct result;
    result.key = InnerProductKey{src_md,
                                 weights_md,
                                 make_bias_md(N, memory.at(ARG_BIAS)),
                                 DnnlExtensionUtils::ElementTypeToDataType(dst_precision),
                                 scale_shape,
                                 zp_shape,
                                 zp_dt,
                                 src_dyn_quant_group_size};

    const auto& eng = context->getEngine();
    const auto thread_pool = context->getThreadPool();
    auto cache = context->getRuntimeCache();
    // Created with format_tag::any so oneDNN picks the weights layout. The weights are packed into it
    // once below; every other row count is then created against that concrete descriptor.
    std::tie(result.impl, std::ignore) = cache->getOrCreate(result.key, [&eng, &thread_pool](const InnerProductKey& k) {
        return std::make_shared<InnerProduct>(eng, thread_pool, k);
    });

    // Repack weights: convert from [G, N, K] to [G, (packed_N, K)] format expected by oneDNN
    auto gemv_weights_desc =
        MemoryDescUtils::convertToBlockedMemoryDesc(DnnlExtensionUtils::makeDescriptor(result.impl->get_weights_md()));
    auto target_weights_desc = add_batch_dim(gemv_weights_desc, wei_dims[0]);
    auto src_weights_desc = MemoryDescUtils::convertToDnnlMemoryDesc(weights_memory->getDescPtr());

    result.weights = prepareWeightsMemory(src_weights_desc,
                                          target_weights_desc,
                                          weights_memory,
                                          eng,
                                          cache,
                                          context->getWeightsCache(),
                                          context->getPrivateWeightCache(),
                                          thread_pool);

    if (!scale_shape.empty()) {
        result.scales = prepare_decompression_memory(scales_mem, result.impl->get_scale_md(), eng);
    }
    if (!zp_shape.empty()) {
        result.zp = prepare_decompression_memory(zp_mem, result.impl->get_zp_md(), eng);
    }
    return result;
}

size_t MatMulGemmKey::hash() const {
    using namespace dnnl::impl;
    size_t seed = 0;
    for (auto v : {M, K, N}) {
        seed = hash_combine(seed, static_cast<size_t>(v));
    }
    for (auto dt : {src_dt, wei_dt, dst_dt, bias_dt}) {
        seed = hash_combine(seed, static_cast<size_t>(dt));
    }
    return primitive_hashing::get_vector_hash(seed, scale_shape);
}

bool MatMulGemmKey::operator==(const MatMulGemmKey& rhs) const {
    return M == rhs.M && K == rhs.K && N == rhs.N && src_dt == rhs.src_dt && wei_dt == rhs.wei_dt &&
           dst_dt == rhs.dst_dt && bias_dt == rhs.bias_dt && scale_shape == rhs.scale_shape;
}

MatMulGemm::MatMulGemm(const dnnl::engine& eng,
                       const std::shared_ptr<ThreadPool>& thread_pool,
                       const MatMulGemmKey& key)
    : m_stream(make_stream(eng, thread_pool)) {
    using tag = dnnl::memory::format_tag;
    const auto M = key.M;
    const auto K = key.K;
    const auto N = key.N;
    dnnl::memory::desc src_md({M, K}, key.src_dt, tag::ab);
    m_wei_md = dnnl::memory::desc({K, N}, key.wei_dt, tag::BA16a64b2a);
    dnnl::memory::desc dst_md({M, N}, key.dst_dt, tag::ab);
    dnnl::memory::desc bias_md;
    if (key.bias_dt != dnnl::memory::data_type::undef) {
        bias_md = dnnl::memory::desc({1, N}, key.bias_dt, tag::ab);
    }

    dnnl::primitive_attr attr;
    // Decompress the integer weights to the bf16 compute type
    attr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
    const bool with_scales = !key.scale_shape.empty();
    if (with_scales) {
        VectorDims shape = key.scale_shape;
        if (shape.size() == 1) {
            shape.push_back(1);
        }
        OPENVINO_ASSERT(shape.size() == 2, "Unsupported scale shape ", vec2str(shape));
        const auto scale_n = static_cast<dnnl::memory::dim>(shape[0]);
        const auto k_groups = static_cast<dnnl::memory::dim>(shape[1]);
        constexpr auto f32 = dnnl::memory::data_type::f32;
        if (k_groups > 1) {
            OPENVINO_ASSERT(scale_n == N, "Per-K-group scales must be per N as well");
            attr.set_scales(DNNL_ARG_WEIGHTS, 3, {K / k_groups, 1}, f32);
        } else {
            attr.set_scales(DNNL_ARG_WEIGHTS, scale_n > 1 ? 2 : 0, {}, f32);
        }
        // {N, K groups} 'ba' is the [K groups, N] row-major tensor matmul expects
        m_scale_md = dnnl::memory::desc({scale_n, k_groups}, f32, tag::ba);
    }

    auto pd = dnnl::matmul::primitive_desc(eng, src_md, m_wei_md, bias_md, dst_md, attr);
    m_impl_name = pd.impl_info_str();
    m_impl_type = parse_impl_name(m_impl_name);
    m_prim = dnnl::matmul(pd);

    m_args[DNNL_ARG_SRC] = dnnl::memory(src_md, eng, DNNL_MEMORY_NONE);
    m_args[DNNL_ARG_WEIGHTS] = dnnl::memory(m_wei_md, eng, DNNL_MEMORY_NONE);
    m_args[DNNL_ARG_DST] = dnnl::memory(dst_md, eng, DNNL_MEMORY_NONE);
    if (!bias_md.is_zero()) {
        m_args[DNNL_ARG_BIAS] = dnnl::memory(bias_md, eng, DNNL_MEMORY_NONE);
    }
    if (with_scales) {
        m_args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = dnnl::memory(m_scale_md, eng, DNNL_MEMORY_NONE);
    }
}

void MatMulGemm::exec(void* src, void* dst, void* weight, void* bias, void* scale, [[maybe_unused]] void* zp) {
    m_args[DNNL_ARG_SRC].set_data_handle(src);
    m_args[DNNL_ARG_DST].set_data_handle(dst);
    m_args[DNNL_ARG_WEIGHTS].set_data_handle(weight);
    if (bias) {
        m_args[DNNL_ARG_BIAS].set_data_handle(bias);
    }
    if (scale) {
        m_args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS].set_data_handle(scale);
    }
    m_prim.execute(m_stream, m_args);
}

DnnlGemmPtr get_matmul_gemm(const MatMulGemmKey& key, size_t rows, const ExecutorContext::CPtr& context) {
    MatMulGemmKey k = key;
    k.M = static_cast<dnnl::memory::dim>(rows);
    const auto& eng = context->getEngine();
    const auto thread_pool = context->getThreadPool();
    auto [gemm, _] = context->getRuntimeCache()->getOrCreate(k, [&eng, &thread_pool](const MatMulGemmKey& kk) {
        return std::make_shared<MatMulGemm>(eng, thread_pool, kk);
    });
    return gemm;
}

namespace {

// [G, N, K] int4 (LSB-first pairs along K) -> per group BA16a64b2a: [N/64][K/32][16][64] bytes, where each
// byte keeps the (k, k + 1) pair of one column, so the repack is a byte transpose of 16 x 64 tiles.
MemoryPtr repack_int4_ba16a64b2a(const MemoryPtr& wei, size_t group_bytes, const ExecutorContext::CPtr& context) {
    const auto& dims = wei->getStaticDims();
    const size_t G = dims[0];
    const size_t N = dims[1];
    const size_t K = dims[2];
    const size_t row_bytes = K / 2;
    const size_t NB = div_up(N, 64);
    const size_t KB = K / 32;
    OPENVINO_ASSERT(group_bytes == NB * KB * 16 * 64, "Unexpected BA16a64b2a size");

    auto create = [&]() {
        auto desc = std::make_shared<CpuBlockedMemoryDesc>(ov::element::u8, Shape(VectorDims{G, group_bytes}));
        auto out = std::make_shared<Memory>(context->getEngine(), desc);
        const auto* src = wei->getDataAs<const uint8_t>();
        auto* dst = out->getDataAs<uint8_t>();
        context->getCpuParallel()->parallel_for(G * NB, [&](size_t job) {
            const size_t g = job / NB;
            const size_t nb = job % NB;
            const uint8_t* s = src + g * N * row_bytes;
            uint8_t* d = dst + g * group_bytes + nb * KB * 16 * 64;
            const size_t n_valid = std::min<size_t>(64, N - nb * 64);
            for (size_t kb = 0; kb < KB; kb++) {
                uint8_t* tile = d + kb * 16 * 64;
                for (size_t nn = 0; nn < 64; nn++) {
                    if (nn >= n_valid) {
                        for (size_t kp = 0; kp < 16; kp++) {
                            tile[kp * 64 + nn] = 0;
                        }
                        continue;
                    }
                    const uint8_t* srow = s + (nb * 64 + nn) * row_bytes + kb * 16;
                    for (size_t kp = 0; kp < 16; kp++) {
                        tile[kp * 64 + nn] = srow[kp];
                    }
                }
            }
        });
        return MemoryPtr(out);
    };

    const auto cache = context->getWeightsCache();
    if (!cache) {
        return create();
    }
    const auto key = std::string("moe_mm_ba16a64b2a_") + std::to_string(reinterpret_cast<uint64_t>(wei->getData())) +
                     "_" + std::to_string(G) + "_" + std::to_string(N) + "_" + std::to_string(K);
    return MemoryPtr(*cache->findOrCreate(key, create));
}

}  // namespace

PreparedMatMulGemm prepare_matmul_gemm(const MemoryArgs& memory, const ExecutorContext::CPtr& context) {
    PreparedMatMulGemm result;
    static const bool enabled = [] {
        const char* env = std::getenv("OV_CPU_MOE_MATMUL");
        return env == nullptr || std::string(env) != "0";
    }();
    if (!enabled || !dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_bf16)) {
        return result;
    }
    const auto& wei_mem = memory.at(ARG_WEI);
    const auto src_prc = memory.at(ARG_SRC)->getDesc().getPrecision();
    const auto wei_prc = wei_mem->getDesc().getPrecision();
    const auto dst_prc = memory.at(ARG_DST)->getDesc().getPrecision();
    if (src_prc != ov::element::bf16 || !any_of(wei_prc, ov::element::i4, ov::element::u4) ||
        !any_of(dst_prc, ov::element::bf16, ov::element::f32)) {
        return result;
    }
    if (memory.count(ARG_SRC_4) && memory.at(ARG_SRC_4) && !memory.at(ARG_SRC_4)->getDesc().empty()) {
        return result;  // zero points are not handled
    }
    const auto& wei_dims = wei_mem->getShape().getStaticDims();
    const auto wei_desc = wei_mem->getDescWithType<BlockedMemoryDesc>();
    if (wei_dims.size() != 3 || !wei_desc->hasLayoutType(LayoutType::ncsp)) {
        return result;
    }
    const auto N = static_cast<dnnl::memory::dim>(wei_dims[1]);
    const auto K = static_cast<dnnl::memory::dim>(wei_dims[2]);
    if (K % 32 != 0) {
        return result;
    }
    const auto& scales_mem = memory.count(ARG_SRC_3) ? memory.at(ARG_SRC_3) : MemoryPtr{};
    VectorDims scale_shape = per_group_shape(scales_mem);
    if (scale_shape.size() == 2 && scale_shape[1] > 1) {
        const auto group = static_cast<size_t>(K) / scale_shape[1];
        if (scale_shape[0] != static_cast<size_t>(N) || group % 2 != 0) {
            return result;
        }
    } else if (scale_shape.size() > 2) {
        return result;
    }

    const auto bias_md = make_bias_md(N, memory.count(ARG_BIAS) ? memory.at(ARG_BIAS) : MemoryPtr{});
    result.key = MatMulGemmKey{1,
                               K,
                               N,
                               DnnlExtensionUtils::ElementTypeToDataType(src_prc),
                               DnnlExtensionUtils::ElementTypeToDataType(wei_prc),
                               DnnlExtensionUtils::ElementTypeToDataType(dst_prc),
                               bias_md.is_zero() ? dnnl::memory::data_type::undef : bias_md.get_data_type(),
                               scale_shape};
    std::shared_ptr<MatMulGemm> probe;
    try {
        // A reference (non brgemm) implementation means the blocked int4 layout is not supported
        for (size_t rows : {size_t{1}, size_t{16}}) {
            auto key = result.key;
            key.M = static_cast<dnnl::memory::dim>(rows);
            probe = std::make_shared<MatMulGemm>(context->getEngine(), context->getThreadPool(), key);
            if (probe->get_impl_name().find("brg") == std::string::npos) {
                return {};
            }
        }
    } catch (const dnnl::error&) {
        return {};
    }
    result.gemv = get_matmul_gemm(result.key, 1, context);
    if (std::getenv("OV_DIAG_GM_TIME")) {  // DIAG
        std::fprintf(stderr, "MOE_MATMUL on N=%ld K=%ld\n", static_cast<long>(N), static_cast<long>(K));
    }
    const auto group_bytes = std::static_pointer_cast<MatMulGemm>(result.gemv)->get_weights_md().get_size();
    result.weights = repack_int4_ba16a64b2a(wei_mem, group_bytes, context);
    if (!scale_shape.empty()) {
        result.scales = prepare_decompression_memory(scales_mem,
                                                     std::static_pointer_cast<MatMulGemm>(result.gemv)->get_scale_md(),
                                                     context->getEngine());
    }
    return result;
}

}  // namespace ov::intel_cpu::utils
