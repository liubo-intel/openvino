// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

#include "cpu_memory.h"
#include "openvino/core/node.hpp"
#include "shape_inference/shape_inference_cpu.hpp"

namespace ov::intel_cpu::node {

using Result = IShapeInfer::Result;

class GatherMatmulShapeInfer : public ShapeInferEmptyPads {
public:
    GatherMatmulShapeInfer(bool transpose_a, bool transpose_b, bool halve_n = false, bool weighted_sum = false)
        : m_transpose_a(transpose_a),
          m_transpose_b(transpose_b),
          m_halve_n(halve_n),
          m_weighted_sum(weighted_sum) {}

    Result infer(const std::vector<std::reference_wrapper<const VectorDims>>& input_shapes,
                 const std::unordered_map<size_t, MemoryPtr>& data_dependency) override;

    [[nodiscard]] port_mask_t get_port_mask() const override {
        return EMPTY_PORT_MASK;
    }

private:
    bool m_transpose_a;
    bool m_transpose_b;
    // GatherMatmulFused epilogue: SwiGLU halves N, the weighted sum drops the experts dimension
    bool m_halve_n;
    bool m_weighted_sum;
};

class GatherMatmulShapeInferFactory : public ShapeInferFactory {
public:
    explicit GatherMatmulShapeInferFactory(const std::shared_ptr<ov::Node>& op) : m_op(op) {}

    [[nodiscard]] ShapeInferPtr makeShapeInfer() const override;

private:
    std::shared_ptr<const ov::Node> m_op;
};

}  // namespace ov::intel_cpu::node
