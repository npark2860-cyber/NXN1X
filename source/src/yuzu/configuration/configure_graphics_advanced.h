// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#include <vector>
#include <QWidget>
#include "yuzu/configuration/configuration_shared.h"

class QCheckBox;
class QComboBox;
class QGroupBox;
class QLabel;
class QPushButton;
class QSlider;
class FrameTargetWidget;

namespace Core {
class System;
}

namespace Ui {
class ConfigureGraphicsAdvanced;
}

namespace ConfigurationShared {
class Builder;
}

class ConfigureGraphicsAdvanced : public ConfigurationShared::Tab {
    Q_OBJECT

public:
    explicit ConfigureGraphicsAdvanced(
        const Core::System& system_, std::shared_ptr<std::vector<ConfigurationShared::Tab*>> group,
        const ConfigurationShared::Builder& builder, QWidget* parent = nullptr);
    ~ConfigureGraphicsAdvanced() override;

    void ApplyConfiguration() override;
    void SetConfiguration() override;
    QSize sizeHint() const override;

    void ExposeComputeOption();
    void SetNvnPath(bool nvn);
    void SetSwitch2(bool switch2);
    QWidget* FrameTargetPanel() const;
    QWidget* DlssPanel() const;
    bool CanApply() const;

signals:
    void FrameTargetValidityChanged(bool valid);
    void OpenGraphicsRequested();

private:
    void Setup(const ConfigurationShared::Builder& builder);
    void UpdateFrameControls();
    void LoadDlssNrWidgets(bool use_global);
    void ResetDlssNrDefaults();
    void UpdateDlssNrControlsState();
    void EnsureDialogFitsContent();
    void showEvent(QShowEvent* event) override;
    void changeEvent(QEvent* event) override;
    void RetranslateUI();

    std::unique_ptr<Ui::ConfigureGraphicsAdvanced> ui;

    const Core::System& system;

    std::vector<std::function<void(bool)>> apply_funcs;

    QCheckBox* dlss_upscale_box{};   // dlsstoggle
    QComboBox* dlss_fg_source_box{};   // fgsource
    FrameTargetWidget* frame_target{};
    QWidget* dlss_panel{};
    QWidget* source_row{};
    QLabel* source_warning{};
    int initial_target{};
    bool initial_inherit{};

    QGroupBox* dlss_nr_group{};
    QCheckBox* dlss_nr_inherit{};
    QCheckBox* dlss_nr_box{};
    QPushButton* dlss_nr_reset_btn{};
    QLabel* dlss_nr_runtime_label{};
    QWidget* dlss_nr_options{};
    QComboBox* dlss_nr_input_mode_box{};
    QComboBox* dlss_nr_model_box{};
    QComboBox* dlss_nr_preset_box{};
    QComboBox* dlss_nr_scale_box{};
    QSlider* dlss_nr_intensity_slider{};
    QLabel* dlss_nr_intensity_val{};
    QSlider* dlss_nr_structure_slider{};
    QLabel* dlss_nr_structure_val{};
    QSlider* dlss_nr_tone_slider{};
    QLabel* dlss_nr_tone_val{};
    QCheckBox* dlss_nr_auto_mask_box{};
    QSlider* dlss_nr_skin_slider{};
    QLabel* dlss_nr_skin_val{};
    bool dlss_nr_has_dll{};
    bool dlss_nr_changed{};

    bool nvn_path{};
    QWidget* checkbox_enable_compute_pipelines{};
};
