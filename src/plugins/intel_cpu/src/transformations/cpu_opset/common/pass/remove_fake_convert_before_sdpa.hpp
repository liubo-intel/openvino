// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Bypasses FakeConvert (fp8 activation quantization) on the Q / K / V inputs of ScaledDotProductAttention.
 *
 * NNCF fp8 models insert FakeConvert on the SDPA inputs too. On the K / V path it sits between Concat(past KV) and the
 * GQA Unsqueeze -> Broadcast -> Reshape, which breaks the ReadValue -> Concat -> SDPA pattern of StatefulSDPAFusion:
 * the KV cache becomes a plain Concat, Broadcast materializes the K / V heads and attention runs as unfused
 * MatMul + Softmax. The CPU SDPA has no fp8 inputs, so the FakeConvert is only an fp8 rounding emulation; it is removed
 * and SDPA runs in the inference precision (the KV cache keeps its own compression precision).
 *
 *    Concat(past, cur)                          Concat(past, cur)
 *          |                                          |
 *     FakeConvert             ------>             Unsqueeze
 *          |                                          |
 *     Unsqueeze -> Broadcast -> Reshape         Broadcast -> Reshape
 *                                  |                         |
 *                                 SDPA                      SDPA
 *
 * NOTE: this drops the fp8 quantization parameters (scale / shift) that NNCF calibrated for Q / K / V.
 * TODO: once the CPU SDPA supports fp8 Q / K / V (or an fp8 KV cache), pass the FakeConvert scale / shift and
 * destination type to the fused SDPA (e.g. as KV cache quantization parameters) instead of removing it.
 */
class RemoveFakeConvertBeforeSDPA : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RemoveFakeConvertBeforeSDPA");
    RemoveFakeConvertBeforeSDPA();
};

}  // namespace ov::intel_cpu
