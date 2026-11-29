// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstring>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/renderer/effect/biquad_filter.h"
#include "audio_core/renderer/effect/delay.h"

namespace AudioCore::Renderer {

TEST_CASE("Biquad updates copy exactly the parameter layout requested by the renderer", "[audio_core]") {
    const PoolMapper pools{nullptr, false};
    BiquadFilterInfo effect;
    BehaviorInfo::ErrorInfo result{};
    auto check = [&]<typename Input, typename Parameter>() {
        Input input{};
        input.specific.fill(0x35);
        input.mix_id = 7;
        input.process_order = 4;
        input.enabled = true;
        std::fill_n(effect.GetParameter(), input.specific.size(), u8{0x6b});
        effect.Update(result, input, pools);

        CHECK(result.error_code == ResultSuccess);
        CHECK(effect.GetMixId() == 7);
        CHECK(effect.GetProcessingOrder() == 4);
        CHECK(effect.IsEnabled());
        CHECK(std::memcmp(effect.GetParameter(), input.specific.data(), sizeof(Parameter)) == 0);
        CHECK(effect.GetParameter()[sizeof(Parameter)] == 0x6b);
    };
    check.operator()<EffectInfoBase::InParameterVersion1, BiquadFilterInfo::ParameterVersion1>();
    check.operator()<EffectInfoBase::InParameterVersion2, BiquadFilterInfo::ParameterVersion2>();
}

TEST_CASE("Delay updates handle invalid channel counts and unmapped buffers in both revisions", "[audio_core]") {
    const PoolMapper pools{nullptr, false};
    auto check = [&]<typename Input>() {
        DelayInfo effect;
        Input input{};
        input.mix_id = 9;
        input.workbuffer = 0x1000;
        input.workbuffer_size = 0x40;
        BehaviorInfo::ErrorInfo result{};
        effect.Update(result, input, pools);
        CHECK(result.error_code == ResultSuccess);
        CHECK(effect.GetMixId() != 9);

        DelayInfo::ParameterVersion1 payload{};
        payload.channel_count_max = 2;
        payload.channel_count = 3;
        std::memcpy(input.specific.data(), &payload, sizeof(payload));
        effect.Update(result, input, pools);
        std::memcpy(&payload, effect.GetParameter(), sizeof(payload));
        CHECK(payload.channel_count == 2);
        CHECK(effect.GetMixId() == 9);
        CHECK(result.error_code == ResultSuccess);

        input.is_new = true;
        effect.Update(result, input, pools);
        CHECK(result.error_code != ResultSuccess);
        CHECK(result.address == input.workbuffer);
        CHECK(effect.ShouldSkip());
        CHECK(effect.GetUsage() == EffectInfoBase::UsageState::New);
    };
    check.operator()<EffectInfoBase::InParameterVersion1>();
    check.operator()<EffectInfoBase::InParameterVersion2>();
}

} // namespace AudioCore::Renderer
