// SPDX-License-Identifier: GPL-2.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "audio_core/renderer/command/command_processing_time_estimator.h"

namespace AudioCore::Renderer {

TEST_CASE("Audio timing revisions change only the costs introduced in that revision", "[audio_core]") {
    const CommandProcessingTimeEstimatorVersion3 v3{160, 6};
    const CommandProcessingTimeEstimatorVersion4 v4{160, 6};
    const CommandProcessingTimeEstimatorVersion5 v5{160, 6};

    // The V3 coefficient still applies to ordinary mix commands.
    const MixCommand mix{};
    CHECK(v4.Estimate(mix) == v3.Estimate(mix));
    CHECK(v5.Estimate(mix) == v3.Estimate(mix));

    const MultiTapBiquadFilterCommand filter{};
    CHECK(v3.Estimate(filter) == 0);
    CHECK(v4.Estimate(filter) == 7424);
    CHECK(v5.Estimate(filter) == 7424);

    CaptureCommand capture{};
    capture.enabled = true;
    CHECK(v3.Estimate(capture) == 0);
    CHECK(v4.Estimate(capture) == 426);
    CHECK(v5.Estimate(capture) == 426);
    capture.enabled = false;
    CHECK(v4.Estimate(capture) == 4261);
    CHECK(v5.Estimate(capture) == 4261);

    CompressorCommand compressor{};
    compressor.enabled = true;
    compressor.parameter.channel_count = 1;
    CHECK(v4.Estimate(compressor) == 0);
    CHECK(v5.Estimate(compressor) == 34430);
}

TEST_CASE("Limiter timing preserves the 160-sample fallback with statistics off", "[audio_core]") {
    const CommandProcessingTimeEstimatorVersion5 estimator{160, 6};
    LightLimiterVersion2Command limiter{};
    limiter.enabled = true;
    limiter.parameter.channel_count = 2;
    for (const auto mode : {LightLimiterInfo::ProcessingMode::Mode0,
                            LightLimiterInfo::ProcessingMode::Mode1}) {
        limiter.parameter.processing_mode = mode;
        limiter.parameter.statistics_enabled = false;
        CHECK(estimator.Estimate(limiter) == 931);

        limiter.parameter.statistics_enabled = true;
        const u32 expected = mode == LightLimiterInfo::ProcessingMode::Mode0 ? 24666 : 29954;
        CHECK(estimator.Estimate(limiter) == expected);
    }
}

} // namespace AudioCore::Renderer
