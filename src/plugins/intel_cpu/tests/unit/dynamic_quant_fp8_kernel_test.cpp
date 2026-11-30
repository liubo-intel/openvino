// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "cpu_parallel.hpp"
#include "nodes/kernels/dynamic_quant/quant_fp8.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/type/float8_e4m3.hpp"
#include "openvino/core/type/float8_e5m2.hpp"

#if defined(OPENVINO_ARCH_X86_64)
#    include <cpu/x64/cpu_isa_traits.hpp>

#    include "nodes/kernels/x64/jit_quant_fp8_kernel.hpp"
#endif

using namespace ov::intel_cpu;

namespace {

float fp8ToFloat(uint8_t bits, ov::element::Type type) {
    return type == ov::element::f8e4m3 ? static_cast<float>(ov::float8_e4m3::from_bits(bits))
                                       : static_cast<float>(ov::float8_e5m2::from_bits(bits));
}

// Independent oracle: nearest finite fp8 value by exhaustive search, ties to the even code, saturating.
uint8_t oracleFp8(float value, ov::element::Type type) {
    const uint8_t sign = std::signbit(value) ? 0x80 : 0x00;
    const double a = std::fabs(static_cast<double>(value));
    uint8_t best = 0;
    double bestDiff = std::numeric_limits<double>::infinity();
    for (uint32_t code = 0; code < 0x80; code++) {
        const float v = fp8ToFloat(static_cast<uint8_t>(code), type);
        if (!std::isfinite(v)) {
            continue;
        }
        const double diff = std::fabs(static_cast<double>(v) - a);
        if (diff < bestDiff || (diff == bestDiff && (code & 1U) == 0)) {
            best = static_cast<uint8_t>(code);
            bestDiff = diff;
        }
    }
    return sign | best;
}

std::vector<float> finitePositiveFp8Values(ov::element::Type type) {
    std::vector<float> values;
    for (uint32_t code = 0; code < 0x80; code++) {
        const float v = fp8ToFloat(static_cast<uint8_t>(code), type);
        if (std::isfinite(v)) {
            values.push_back(v);
        }
    }
    return values;
}

// fp8 values, the midpoints between neighbors and the floats right next to the midpoints
std::vector<float> roundingProbeValues(ov::element::Type type) {
    const auto values = finitePositiveFp8Values(type);
    std::vector<float> probes;
    for (size_t i = 0; i < values.size(); i++) {
        probes.push_back(values[i]);
        if (i + 1 < values.size()) {
            const float mid = (values[i] + values[i + 1]) / 2;
            probes.push_back(mid);
            probes.push_back(std::nextafter(mid, 0.0F));
            probes.push_back(std::nextafter(mid, std::numeric_limits<float>::infinity()));
        }
    }
    const float maxValue = values.back();
    probes.push_back(std::nextafter(maxValue, std::numeric_limits<float>::infinity()));
    probes.push_back(maxValue * 1.03F);
    probes.push_back(maxValue * 2.0F);
    probes.push_back(1e-20F);
    probes.push_back(0.0F);
    return probes;
}

class Fp8ConversionTest : public ::testing::TestWithParam<ov::element::Type> {};

TEST_P(Fp8ConversionTest, MatchesOracle) {
    const auto type = GetParam();
    std::vector<float> probes = roundingProbeValues(type);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-2.0F * fp8MaxValue(type), 2.0F * fp8MaxValue(type));
    for (int i = 0; i < 20000; i++) {
        probes.push_back(dist(gen));
    }
    std::uniform_real_distribution<float> small(-0.05F, 0.05F);
    for (int i = 0; i < 20000; i++) {
        probes.push_back(small(gen));
    }
    for (const float p : probes) {
        for (const float v : {p, -p}) {
            ASSERT_EQ(static_cast<int>(f32ToFp8SatFinite(v, type)), static_cast<int>(oracleFp8(v, type)))
                << "value " << v << " (" << type << ")";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8,
                         Fp8ConversionTest,
                         ::testing::Values(ov::element::f8e4m3, ov::element::f8e5m2),
                         [](const ::testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

enum class DataPattern { Uniform, Zeros, Outlier, Ties };

std::string patternName(DataPattern p) {
    switch (p) {
    case DataPattern::Uniform:
        return "uniform";
    case DataPattern::Zeros:
        return "zeros";
    case DataPattern::Outlier:
        return "outlier";
    case DataPattern::Ties:
        return "ties";
    }
    return "unknown";
}

// Values exactly representable in the src precision.
std::vector<float> makeData(size_t M,
                            size_t K,
                            size_t groupSize,
                            DataPattern pattern,
                            ov::element::Type srcPrecision,
                            ov::element::Type dstPrecision,
                            uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<float> data(M * K, 0.0F);
    switch (pattern) {
    case DataPattern::Uniform: {
        std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
        for (auto& v : data) {
            v = dist(gen);
        }
        break;
    }
    case DataPattern::Zeros:
        break;
    case DataPattern::Outlier: {
        std::uniform_real_distribution<float> dist(-0.01F, 0.01F);
        for (auto& v : data) {
            v = dist(gen);
        }
        for (size_t i = 0; i < data.size(); i += groupSize) {
            data[i + (i / groupSize * 7) % groupSize] = (i / groupSize) % 2 ? 1000.0F : -1000.0F;
        }
        break;
    }
    case DataPattern::Ties: {
        // one FP8_MAX per group makes the quantization multiplier exactly 1, so the rounding probes hit the
        // midpoints of the fp8 grid exactly
        const auto probes = roundingProbeValues(dstPrecision);
        std::uniform_int_distribution<size_t> pick(0, probes.size() - 1);
        for (size_t i = 0; i < data.size(); i++) {
            const float v = std::fmin(probes[pick(gen)], fp8MaxValue(dstPrecision));
            data[i] = (i % 3) ? v : -v;
        }
        for (size_t i = 0; i < data.size(); i += groupSize) {
            data[i] = fp8MaxValue(dstPrecision);
        }
        break;
    }
    }
    for (auto& v : data) {
        if (srcPrecision == ov::element::bf16) {
            v = static_cast<float>(ov::bfloat16(v));
        } else if (srcPrecision == ov::element::f16) {
            v = static_cast<float>(ov::float16(v));
        }
    }
    return data;
}

std::vector<uint8_t> toSrcBuffer(const std::vector<float>& data, ov::element::Type srcPrecision) {
    std::vector<uint8_t> buffer(data.size() * srcPrecision.size());
    for (size_t i = 0; i < data.size(); i++) {
        if (srcPrecision == ov::element::f32) {
            std::memcpy(buffer.data() + i * 4, &data[i], 4);
        } else if (srcPrecision == ov::element::bf16) {
            const ov::bfloat16 v(data[i]);
            std::memcpy(buffer.data() + i * 2, &v, 2);
        } else {
            const ov::float16 v(data[i]);
            std::memcpy(buffer.data() + i * 2, &v, 2);
        }
    }
    return buffer;
}

using QuantParams = std::tuple<ov::element::Type,  // src precision
                               ov::element::Type,  // dst precision
                               size_t,             // group size
                               size_t,             // groups per row
                               size_t,             // rows
                               DataPattern>;

class Fp8QuantizeTest : public ::testing::TestWithParam<QuantParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<QuantParams>& info) {
        const auto& [src, dst, group, groups, rows, pattern] = info.param;
        std::ostringstream name;
        name << "src_" << src << "_dst_" << dst << "_G" << group << "_groups" << groups << "_M" << rows << "_"
             << patternName(pattern);
        return name.str();
    }

protected:
    void SetUp() override {
        const auto& [src, dst, group, groups, rows, pattern] = GetParam();
        srcPrecision = src;
        dstPrecision = dst;
        groupSize = group;
        K = group * groups;
        M = rows;
        data = makeData(M, K, groupSize, pattern, srcPrecision, dstPrecision, static_cast<uint32_t>(K * 31 + M));
        srcBuffer = toSrcBuffer(data, srcPrecision);
    }

    ov::element::Type srcPrecision;
    ov::element::Type dstPrecision;
    size_t groupSize = 0;
    size_t K = 0;
    size_t M = 0;
    std::vector<float> data;
    std::vector<uint8_t> srcBuffer;
};

// The reference implementation against the formula and the oracle conversion.
TEST_P(Fp8QuantizeTest, RefMatchesFormula) {
    std::vector<uint8_t> q(M * K, 0xff);
    std::vector<float> scales(M * K / groupSize, -1.0F);
    const Fp8SrcQuantizer quantizer(srcPrecision, dstPrecision, groupSize, false);
    ASSERT_FALSE(quantizer.usesJit());
    quantizer.quantize(srcBuffer.data(),
                       q.data(),
                       scales.data(),
                       M,
                       K,
                       std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC));

    const float fp8Max = fp8MaxValue(dstPrecision);
    for (size_t g = 0; g < M * K / groupSize; g++) {
        float amax = 0.0F;
        for (size_t k = 0; k < groupSize; k++) {
            amax = std::fmax(amax, std::fabs(data[g * groupSize + k]));
        }
        const float a = std::fmax(amax, fp8QuantMinAmax);
        ASSERT_EQ(scales[g], a / fp8Max) << "group " << g;
        const float inv = fp8Max / a;
        for (size_t k = 0; k < groupSize; k++) {
            const size_t i = g * groupSize + k;
            ASSERT_EQ(static_cast<int>(q[i]), static_cast<int>(oracleFp8(data[i] * inv, dstPrecision)))
                << "element " << i << " value " << data[i];
        }
        // the dequantization error is bounded by half of the fp8 grid step at the largest magnitude
        const float halfStep = dstPrecision == ov::element::f8e4m3 ? 0.0625F : 0.125F;
        for (size_t k = 0; k < groupSize; k++) {
            const size_t i = g * groupSize + k;
            const float deq = fp8ToFloat(q[i], dstPrecision) * scales[g];
            ASSERT_LE(std::fabs(deq - data[i]), amax * halfStep + 1e-30F) << "element " << i;
        }
    }
}

#if defined(OPENVINO_ARCH_X86_64)
// The AVX10.2 JIT kernel must be bit exact with the reference.
TEST_P(Fp8QuantizeTest, JitMatchesRef) {
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx10_2)) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    const Fp8SrcQuantizer refQuantizer(srcPrecision, dstPrecision, groupSize, false);
    const Fp8SrcQuantizer jitQuantizer(srcPrecision, dstPrecision, groupSize, true);
    ASSERT_TRUE(jitQuantizer.usesJit());

    // guard bytes after the outputs catch tail overruns
    constexpr size_t guard = 64;
    std::vector<uint8_t> qRef(M * K, 0);
    std::vector<uint8_t> qJit(M * K + guard, 0xa5);
    std::vector<float> scalesRef(M * K / groupSize, 0.0F);
    std::vector<float> scalesJit(M * K / groupSize + guard, -7.0F);
    const auto cpuParallel = std::make_shared<CpuParallel>(ov::intel_cpu::TbbPartitioner::STATIC);
    refQuantizer.quantize(srcBuffer.data(), qRef.data(), scalesRef.data(), M, K, cpuParallel);
    jitQuantizer.quantize(srcBuffer.data(), qJit.data(), scalesJit.data(), M, K, cpuParallel);

    for (size_t i = 0; i < scalesRef.size(); i++) {
        uint32_t refBits = 0;
        uint32_t jitBits = 0;
        std::memcpy(&refBits, &scalesRef[i], 4);
        std::memcpy(&jitBits, &scalesJit[i], 4);
        ASSERT_EQ(refBits, jitBits) << "scale " << i << ": ref " << scalesRef[i] << " jit " << scalesJit[i];
    }
    for (size_t i = 0; i < qRef.size(); i++) {
        ASSERT_EQ(static_cast<int>(qRef[i]), static_cast<int>(qJit[i]))
            << "element " << i << " value " << data[i] << " scale " << scalesRef[i / groupSize];
    }
    for (size_t i = 0; i < guard; i++) {
        ASSERT_EQ(qJit[M * K + i], 0xa5) << "write past the end of the quantized data";
        ASSERT_EQ(scalesJit[scalesRef.size() + i], -7.0F) << "write past the end of the scales";
    }
}

// Throughput of the quantization kernels, single thread: run with --gtest_also_run_disabled_tests.
TEST(DynamicQuantFp8Perf, DISABLED_Throughput) {
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx10_2)) {
        GTEST_SKIP() << "AVX10.2 is not supported";
    }
    for (const auto src : {ov::element::f32, ov::element::bf16, ov::element::f16}) {
        for (const size_t K : {size_t{3072}, size_t{8192}}) {
            const size_t M = 64;
            const auto data = makeData(M, K, K, DataPattern::Uniform, src, ov::element::f8e4m3, 1);
            const auto buffer = toSrcBuffer(data, src);
            std::vector<uint8_t> q(M * K);
            std::vector<float> scales(M);
            for (const bool jit : {false, true}) {
                const Fp8SrcQuantizer quantizer(src, ov::element::f8e4m3, K, jit);
                const int iters = jit ? 200 : 5;
                quantizer.quantize(buffer.data(), q.data(), scales.data(), M, K, nullptr);
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; i++) {
                    quantizer.quantize(buffer.data(), q.data(), scales.data(), M, K, nullptr);
                }
                const double ns =
                    std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() /
                    (static_cast<double>(iters) * static_cast<double>(M * K));
                std::cout << "src " << src << " K " << K << (jit ? " jit " : " ref ") << ns << " ns/element\n";
            }
        }
    }
}
#endif

const std::vector<ov::element::Type> srcPrecisions = {ov::element::f32, ov::element::bf16, ov::element::f16};
const std::vector<ov::element::Type> dstPrecisions = {ov::element::f8e4m3, ov::element::f8e5m2};

INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8_Shapes,
                         Fp8QuantizeTest,
                         ::testing::Combine(::testing::ValuesIn(srcPrecisions),
                                            ::testing::ValuesIn(dstPrecisions),
                                            ::testing::Values(1, 7, 16, 17, 31, 32, 63, 64, 100, 112, 256, 3072),
                                            ::testing::Values(1, 3),
                                            ::testing::Values(1, 5),
                                            ::testing::Values(DataPattern::Uniform)),
                         Fp8QuantizeTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_DynamicQuantFp8_Patterns,
    Fp8QuantizeTest,
    ::testing::Combine(::testing::ValuesIn(srcPrecisions),
                       ::testing::ValuesIn(dstPrecisions),
                       ::testing::Values(48, 129),
                       ::testing::Values(2),
                       ::testing::Values(3),
                       ::testing::Values(DataPattern::Zeros, DataPattern::Outlier, DataPattern::Ties)),
    Fp8QuantizeTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_DynamicQuantFp8_LargeRows,
                         Fp8QuantizeTest,
                         ::testing::Combine(::testing::Values(ov::element::bf16),
                                            ::testing::Values(ov::element::f8e4m3),
                                            ::testing::Values(8192),
                                            ::testing::Values(1),
                                            ::testing::Values(64),
                                            ::testing::Values(DataPattern::Uniform, DataPattern::Ties)),
                         Fp8QuantizeTest::getTestCaseName);

}  // namespace
