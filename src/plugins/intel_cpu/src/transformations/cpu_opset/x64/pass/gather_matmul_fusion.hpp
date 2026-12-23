// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/// Fuses the interleaved SwiGLU with clamp that follows the gate_up GatherMatmul of the gpt-oss experts
/// (Slice(::2) -> Minimum -> Swish, Slice(1::2) -> Clamp -> Add, Multiply) into GatherMatmulFused.
class GatherMatmulSwiGLUFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("GatherMatmulSwiGLUFusion");
    GatherMatmulSwiGLUFusion();
};

/// Fuses the routing weights Multiply and the ReduceSum over the activated experts that follow the down
/// GatherMatmul of a MoE block into GatherMatmulFused.
class GatherMatmulWeightedSumFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("GatherMatmulWeightedSumFusion");
    GatherMatmulWeightedSumFusion();
};

class GatherMatmulFusion : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("GatherMatmulFusion");
    GatherMatmulFusion() {
        add_matcher<GatherMatmulSwiGLUFusion>();
        add_matcher<GatherMatmulWeightedSumFusion>();
    }
};

}  // namespace ov::intel_cpu
