// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "remove_fake_convert_before_sdpa.hpp"

#include <cstddef>
#include <memory>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_input.hpp"
#include "openvino/core/type.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_cpu {

RemoveFakeConvertBeforeSDPA::RemoveFakeConvertBeforeSDPA() {
    MATCHER_SCOPE(RemoveFakeConvertBeforeSDPA);
    using namespace ov::pass::pattern;

    auto sdpa = wrap_type<ov::op::v13::ScaledDotProductAttention>();

    ov::matcher_pass_callback callback = [](Matcher& m) {
        const auto sdpa_node = m.get_match_root();
        bool changed = false;
        // Q, K, V only: attention mask / scale / sink are not activations quantized by NNCF
        for (size_t i = 0; i < 3 && i < sdpa_node->get_input_size(); ++i) {
            // walk up through the layout / GQA broadcast ops between the KV cache Concat (or Q) and SDPA
            std::shared_ptr<ov::Node> consumer = sdpa_node;
            size_t consumer_port = i;
            auto node = sdpa_node->get_input_node_shared_ptr(i);
            while (ov::is_type_any_of<ov::op::v1::Reshape,
                                      ov::op::v0::Unsqueeze,
                                      ov::op::v1::Broadcast,
                                      ov::op::v3::Broadcast,
                                      ov::op::v1::Transpose>(node)) {
                consumer = node;
                consumer_port = 0;
                node = node->get_input_node_shared_ptr(0);
            }
            const auto fake_convert = ov::as_type_ptr<ov::op::v13::FakeConvert>(node);
            if (!fake_convert) {
                continue;
            }
            // only the edge towards SDPA: other consumers of the FakeConvert (if any) keep it
            consumer->input(consumer_port).replace_source_output(fake_convert->input_value(0));
            changed = true;
        }
        return changed;
    };

    auto m = std::make_shared<Matcher>(sdpa, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::intel_cpu
