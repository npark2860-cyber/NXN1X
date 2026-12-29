// SPDX-License-Identifier: GPL-2.0-or-later

#include "audio_core/renderer/effect/buffer_mixer.h"

namespace AudioCore::Renderer {

void BufferMixerInfo::Update(BehaviorInfo::ErrorInfo& error_info,
                             const InParameterVersion1& in_params, const PoolMapper&) {
    UpdateUnbufferedEffect<ParameterVersion1>(error_info, in_params);
}

void BufferMixerInfo::Update(BehaviorInfo::ErrorInfo& error_info,
                             const InParameterVersion2& in_params, const PoolMapper&) {
    UpdateUnbufferedEffect<ParameterVersion2>(error_info, in_params);
}

void BufferMixerInfo::UpdateForCommandGeneration() {
    UpdateUsageAfterCommand();
}

void BufferMixerInfo::InitializeResultState(EffectResultState& result_state) {}

void BufferMixerInfo::UpdateResultState(EffectResultState& cpu_state,
                                        EffectResultState& dsp_state) {}

} // namespace AudioCore::Renderer
