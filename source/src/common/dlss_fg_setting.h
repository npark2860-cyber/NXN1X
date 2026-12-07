#pragma once
#include "common/settings_setting.h"
namespace Settings {
extern SwitchableSetting<u32, true> dlss_target_fps;
extern SwitchableSetting<bool> dlss_frame_generation;
extern SwitchableSetting<bool> dlss_upscale;   // dlsstoggle (11-21): NVIDIA DLSS Super Resolution in place of a game's own upscale (Ocarina of Time), live
extern SwitchableSetting<u32, true> dlss_fg_source;   // fgsource (11-21, NPARK): 0 Auto (DLSS-G, optical interpolation where it does not generate), 1 DLSS-G only, 2 optical only; live

// DLSS 5 (3D-Guided Neural Rendering, NGX Feature 18): live per-game switchable settings
extern SwitchableSetting<bool> dlss_nr;
extern SwitchableSetting<u32, true> dlss_nr_input_mode;         // 0 Auto (3D Depth/MV + Synthetic Feeder), 1 3D Depth/MV only, 2 Synthetic Feeder only
extern SwitchableSetting<u32, true> dlss_nr_model;              // 0 Model A, 1 Model B, 2 Model C (DLSSNR.Style)
extern SwitchableSetting<u32, true> dlss_nr_preset;             // 0 Default, 1..7 Preset A..G (default 2 = Preset B)
extern SwitchableSetting<u32, true> dlss_nr_working_scale;      // 50..100 % working resolution scale
extern SwitchableSetting<u32, true> dlss_nr_intensity;          // 0..100 %
extern SwitchableSetting<u32, true> dlss_nr_structure_strength; // 0..100 %
extern SwitchableSetting<u32, true> dlss_nr_tone_strength;      // 0..100 %
extern SwitchableSetting<bool> dlss_nr_auto_mask;               // character/skin auto-mask
extern SwitchableSetting<u32, true> dlss_nr_skin_strength;      // 0..100 %
}
