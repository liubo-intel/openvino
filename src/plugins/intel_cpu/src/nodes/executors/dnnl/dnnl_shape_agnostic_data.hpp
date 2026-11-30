// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <utility>

#include "nodes/executors/dnnl/dnnl_post_op_data.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu {

struct DnnlShapeAgnosticData {
    explicit DnnlShapeAgnosticData(DnnlPrimitiveAttrs primAttrs,
                                   impl_desc_type implType = impl_desc_type::undef,
                                   uint64_t dynQuantGroupSize = 0)
        : m_primAttrs(std::move(primAttrs)),
          m_implType(implType),
          m_dynQuantGroupSize(dynQuantGroupSize) {}

    DnnlPrimitiveAttrs m_primAttrs;
    // implementation type is a part of shape agnostic data to allow using
    // the same implementation for different shapes to avoid dealing with
    // multiple packed weights based on different implementations even it
    // may be not optimal from a performance perspective
    impl_desc_type m_implType;
    // Native fp8 matmul (DnnlMatMulPrimitive only): when non-zero, the primitive src is fp8 and the executor
    // quantizes the node src with this K group size before every execution. Zero for every other primitive.
    uint64_t m_dynQuantGroupSize;
};

using DnnlShapeAgnosticDataPtr = std::shared_ptr<DnnlShapeAgnosticData>;

}  // namespace ov::intel_cpu
