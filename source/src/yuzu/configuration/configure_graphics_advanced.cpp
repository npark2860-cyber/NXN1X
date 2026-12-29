// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <vector>
#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QFont>
#include <QGridLayout>
#include <QGroupBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QLabel>
#include <QLocale>
#include <QPushButton>
#include <QScreen>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSlider>
#include <QStyle>
#include <QTimer>
#include <QVBoxLayout>
#include <qnamespace.h>
#include "common/dlss_fg_setting.h"
#include "common/settings.h"
#include "core/core.h"
#include "qt_common/config/shared_translation.h"
#if defined(_WIN32) && defined(ARCHITECTURE_arm64)
#include "video_core/renderer_vulkan/nvn_dlss_nr.h"
#endif
#include "ui_configure_graphics_advanced.h"
#include "yuzu/configuration/configuration_shared.h"
#include "yuzu/configuration/configure_graphics_advanced.h"
#include "yuzu/configuration/frame_target_widget.h"
#include "yuzu/configuration/shared_widget.h"

ConfigureGraphicsAdvanced::ConfigureGraphicsAdvanced(
    const Core::System& system_, std::shared_ptr<std::vector<ConfigurationShared::Tab*>> group_,
    const ConfigurationShared::Builder& builder, QWidget* parent)
    : Tab(group_, parent), ui{std::make_unique<Ui::ConfigureGraphicsAdvanced>()}, system{system_} {

    ui->setupUi(this);
    ui->scrollArea->viewport()->setAutoFillBackground(false);
    ui->scrollAreaWidgetContents->setAutoFillBackground(false);

    Setup(builder);

    SetConfiguration();

    checkbox_enable_compute_pipelines->setVisible(false);
}

ConfigureGraphicsAdvanced::~ConfigureGraphicsAdvanced() = default;

void ConfigureGraphicsAdvanced::SetConfiguration() {
    const bool global = Settings::IsConfiguringGlobal();
    const auto read_target = [](bool read_global) {
        return Settings::dlss_frame_generation.GetValue(read_global)
                   ? static_cast<int>(Settings::dlss_target_fps.GetValue(read_global))
                   : -1;
    };
    initial_target = read_target(global);
    initial_inherit = !global && Settings::dlss_frame_generation.UsingGlobal() &&
                      Settings::dlss_target_fps.UsingGlobal();
    frame_target->Load(initial_target, read_target(true), initial_inherit);
    {
        const QSignalBlocker block_source(dlss_fg_source_box);
        dlss_fg_source_box->setCurrentIndex(dlss_fg_source_box->findData(
            static_cast<int>(Settings::dlss_fg_source.GetValue(global))));
    }
    dlss_upscale_box->setChecked(Settings::dlss_upscale.GetValue(global));
    UpdateFrameControls();

    if (dlss_nr_inherit) {
        const bool nr_using_global =
            !global && Settings::dlss_nr.UsingGlobal() &&
            Settings::dlss_nr_input_mode.UsingGlobal() && Settings::dlss_nr_model.UsingGlobal() &&
            Settings::dlss_nr_preset.UsingGlobal() &&
            Settings::dlss_nr_working_scale.UsingGlobal() &&
            Settings::dlss_nr_intensity.UsingGlobal() &&
            Settings::dlss_nr_structure_strength.UsingGlobal() &&
            Settings::dlss_nr_tone_strength.UsingGlobal() &&
            Settings::dlss_nr_auto_mask.UsingGlobal() &&
            Settings::dlss_nr_skin_strength.UsingGlobal();
        dlss_nr_inherit->blockSignals(true);
        dlss_nr_inherit->setChecked(nr_using_global);
        dlss_nr_inherit->blockSignals(false);
        LoadDlssNrWidgets(global || nr_using_global);
        dlss_nr_changed = false;
        UpdateDlssNrControlsState();
    }
}

void ConfigureGraphicsAdvanced::LoadDlssNrWidgets(bool use_global) {
    if (!dlss_nr_box) {
        return;
    }
    dlss_nr_box->setChecked(Settings::dlss_nr.GetValue(use_global));

    const auto select_data = [](QComboBox* box, int val, int fallback_idx = 0) {
        const int idx = box->findData(val);
        box->setCurrentIndex(idx >= 0 ? idx : fallback_idx);
    };
    select_data(dlss_nr_input_mode_box, static_cast<int>(Settings::dlss_nr_input_mode.GetValue(use_global)));
    select_data(dlss_nr_model_box, static_cast<int>(Settings::dlss_nr_model.GetValue(use_global)));
    select_data(dlss_nr_preset_box, static_cast<int>(Settings::dlss_nr_preset.GetValue(use_global)));
    const int scale = static_cast<int>(Settings::dlss_nr_working_scale.GetValue(use_global));
    if (dlss_nr_scale_box->findData(scale) < 0) {
        dlss_nr_scale_box->addItem(QStringLiteral("%1%").arg(scale), scale);
    }
    select_data(dlss_nr_scale_box, scale);

    dlss_nr_intensity_slider->setValue(
        std::clamp(static_cast<int>(Settings::dlss_nr_intensity.GetValue(use_global)), 0, 100));
    dlss_nr_structure_slider->setValue(std::clamp(
        static_cast<int>(Settings::dlss_nr_structure_strength.GetValue(use_global)), 0, 100));
    dlss_nr_tone_slider->setValue(
        std::clamp(static_cast<int>(Settings::dlss_nr_tone_strength.GetValue(use_global)), 0, 100));
    dlss_nr_auto_mask_box->setChecked(Settings::dlss_nr_auto_mask.GetValue(use_global));
    dlss_nr_skin_slider->setValue(
        std::clamp(static_cast<int>(Settings::dlss_nr_skin_strength.GetValue(use_global)), 0, 100));
}

void ConfigureGraphicsAdvanced::ResetDlssNrDefaults() {
    if (!dlss_nr_box) {
        return;
    }
    const auto select_data = [](QComboBox* box, int val) {
        const int idx = box->findData(val);
        box->setCurrentIndex(idx >= 0 ? idx : 0);
    };
    select_data(dlss_nr_input_mode_box, static_cast<int>(Settings::dlss_nr_input_mode.GetDefault()));
    select_data(dlss_nr_scale_box, static_cast<int>(Settings::dlss_nr_working_scale.GetDefault()));
    select_data(dlss_nr_model_box, static_cast<int>(Settings::dlss_nr_model.GetDefault()));
    select_data(dlss_nr_preset_box, static_cast<int>(Settings::dlss_nr_preset.GetDefault()));
    dlss_nr_intensity_slider->setValue(static_cast<int>(Settings::dlss_nr_intensity.GetDefault()));
    dlss_nr_structure_slider->setValue(
        static_cast<int>(Settings::dlss_nr_structure_strength.GetDefault()));
    dlss_nr_tone_slider->setValue(static_cast<int>(Settings::dlss_nr_tone_strength.GetDefault()));
    dlss_nr_auto_mask_box->setChecked(Settings::dlss_nr_auto_mask.GetDefault());
    dlss_nr_skin_slider->setValue(static_cast<int>(Settings::dlss_nr_skin_strength.GetDefault()));
    UpdateDlssNrControlsState();
}

void ConfigureGraphicsAdvanced::UpdateDlssNrControlsState() {
    if (!dlss_nr_box) {
        return;
    }
#if defined(_WIN32) && defined(ARCHITECTURE_arm64)
    dlss_nr_has_dll = Vulkan::NvnDlssNr::RefreshRuntimeDllCache();
#else
    dlss_nr_has_dll = false;
#endif
    if (dlss_nr_runtime_label) {
        dlss_nr_runtime_label->setVisible(!dlss_nr_has_dll);
    }
    const bool editable = nvn_path && (!dlss_nr_inherit || !dlss_nr_inherit->isChecked());
    dlss_nr_box->setEnabled(editable && (dlss_nr_has_dll || dlss_nr_box->isChecked()));
    dlss_nr_box->setToolTip(
        !nvn_path ? tr("Select NCE, NVN and Vulkan to use DLSS 5 Neural Rendering.")
        : !dlss_nr_has_dll
            ? tr("Place native ARM64 nvngx_dlssnr.dll inside the streamline/ folder to enable DLSS 5 Neural Rendering.")
            : tr("Applies NVIDIA DLSS 5 Neural Rendering (NGX Feature 18) to the NVN output frame. Live toggleable via Shift+F7."));
    const bool opts_on = editable && dlss_nr_box->isChecked();
    if (dlss_nr_reset_btn) {
        dlss_nr_reset_btn->setVisible(dlss_nr_box->isChecked());
        dlss_nr_reset_btn->setEnabled(opts_on);
    }
    dlss_nr_options->setVisible(dlss_nr_box->isChecked());
    dlss_nr_options->setEnabled(opts_on);
    dlss_nr_skin_slider->setVisible(dlss_nr_auto_mask_box->isChecked());
    dlss_nr_skin_val->setVisible(dlss_nr_auto_mask_box->isChecked());
    dlss_panel->updateGeometry();
}

QSize ConfigureGraphicsAdvanced::sizeHint() const {
    if (!ui || !ui->scrollAreaWidgetContents) {
        return QWidget::sizeHint();
    }
    QSize content = ui->scrollAreaWidgetContents->sizeHint();
    if (dlss_nr_options && isAncestorOf(dlss_nr_options) && !dlss_nr_options->isVisible()) {
        const QSize opt_hint = dlss_nr_options->sizeHint();
        content.rheight() += opt_hint.height() + 8;
        content.rwidth() = std::max(content.width(), opt_hint.width() + 36);
    }
    const int sb_w = style()->pixelMetric(QStyle::PM_ScrollBarExtent, nullptr, this);
    int max_tab_h = 820;
    if (const QScreen* scr = screen() ? screen() : QGuiApplication::primaryScreen()) {
        max_tab_h = std::max(520, scr->availableGeometry().height() - 150);
    }
    return QSize(std::max(content.width() + sb_w + 8, 560),
                 std::clamp(content.height() + 8, 560, max_tab_h));
}

void ConfigureGraphicsAdvanced::EnsureDialogFitsContent() {
    if (!ui || !ui->scrollArea || !ui->scrollAreaWidgetContents || !isAncestorOf(dlss_panel)) {
        return;
    }
    if (QLayout* lay = ui->scrollAreaWidgetContents->layout()) {
        lay->activate();
    }
    updateGeometry();

    if (auto* dlg = qobject_cast<QDialog*>(window())) {
        const QScreen* scr = dlg->screen() ? dlg->screen() : QGuiApplication::primaryScreen();
        const QRect avail = scr ? scr->availableGeometry() : QRect(0, 0, 1920, 1080);
        const int max_w = std::max(dlg->width(), avail.width() - 48);
        const int max_h = std::max(dlg->height(), avail.height() - 48);

        const QSize content = ui->scrollAreaWidgetContents->sizeHint();
        const int vp_h = ui->scrollArea->viewport()->height();
        const int vp_w = ui->scrollArea->viewport()->width();
        const int sb_w = style()->pixelMetric(QStyle::PM_ScrollBarExtent, nullptr, this);

        const int need_extra_h = std::max(0, content.height() + 8 - vp_h);
        const int need_extra_w = std::max(0, content.width() + sb_w + 8 - vp_w);

        const int target_w = std::min(dlg->width() + need_extra_w, max_w);
        const int target_h = std::min(dlg->height() + need_extra_h, max_h);

        if (target_w > dlg->width() || target_h > dlg->height()) {
            dlg->resize(target_w, target_h);
            const QRect fg = dlg->frameGeometry();
            int new_x = dlg->x();
            int new_y = dlg->y();
            if (fg.bottom() > avail.bottom()) {
                new_y = std::max(avail.top() + 8, new_y - (fg.bottom() - avail.bottom()));
            }
            if (fg.right() > avail.right()) {
                new_x = std::max(avail.left() + 8, new_x - (fg.right() - avail.right()));
            }
            if (new_x != dlg->x() || new_y != dlg->y()) {
                dlg->move(new_x, new_y);
            }
        }
    }

    if (dlss_nr_group) {
        QTimer::singleShot(0, this, [this] {
            if (ui && ui->scrollArea && dlss_nr_group) {
                ui->scrollArea->ensureWidgetVisible(dlss_nr_group, 0, 16);
            }
        });
    }
}

void ConfigureGraphicsAdvanced::Setup(const ConfigurationShared::Builder& builder) {
    auto& normal_layout = *ui->normal_target->layout();

    const bool global = Settings::IsConfiguringGlobal();
    const bool ko = QLocale::system().language() == QLocale::Korean;
    frame_target = new FrameTargetWidget(global, system.IsPoweredOn(), this);
    normal_layout.addWidget(frame_target);
    dlss_panel = new QWidget(this);
    dlss_panel->setObjectName(QStringLiteral("dlssPanel"));
    auto* dlss_layout = new QVBoxLayout(dlss_panel);
    dlss_layout->setContentsMargins(0, 0, 0, 0);
    normal_layout.addWidget(dlss_panel);
    auto* fg_row = new QHBoxLayout;
    source_row = new QWidget(dlss_panel);
    auto* source_layout = new QVBoxLayout(source_row);
    source_layout->setContentsMargins(0, 0, 0, 0);
    source_layout->addLayout(fg_row);
    fg_row->addWidget(
        new QLabel(ko ? QStringLiteral("보간 방식 · 공통") : tr("Frame generation source · Global"),
                   source_row));
    fg_row->addStretch();
    dlss_fg_source_box = new QComboBox(source_row);
    dlss_fg_source_box->setObjectName(QStringLiteral("dlssFgSource"));
    dlss_fg_source_box->addItem(ko ? QStringLiteral("자동 선택") : tr("Auto"), 0);
    dlss_fg_source_box->addItem(ko ? QStringLiteral("DLSS-G 전용") : tr("DLSS-G only"), 1);
    dlss_fg_source_box->addItem(ko ? QStringLiteral("광학 전용") : tr("Optical only"), 2);
    dlss_fg_source_box->setEnabled(global);
    dlss_fg_source_box->setToolTip(
        ko ? QStringLiteral("자동은 DLSS-G를 우선하고, 조건이 맞으면 광학 보간을 사용합니다.")
           : tr("Auto prefers DLSS-G and uses optical interpolation where available."));
    fg_row->addWidget(dlss_fg_source_box);
    source_warning = new QLabel(source_row);
    source_warning->setWordWrap(true);
    source_layout->addWidget(source_warning);
    dlss_layout->addWidget(source_row);
    connect(frame_target, &FrameTargetWidget::SourceClicked, this,
            &ConfigureGraphicsAdvanced::OpenGraphicsRequested);
    connect(frame_target, &FrameTargetWidget::TargetChanged, this,
            &ConfigureGraphicsAdvanced::UpdateFrameControls);
    connect(dlss_fg_source_box, &QComboBox::currentIndexChanged, this,
            &ConfigureGraphicsAdvanced::UpdateFrameControls);

    dlss_upscale_box =
        new QCheckBox(ko ? QStringLiteral("DLSS SR · 지원 게임에서 업스케일링 · 공통")
                         : tr("DLSS SR · Upscale supported games · Global"),
                      dlss_panel);
    dlss_upscale_box->setObjectName(QStringLiteral("dlssUpscale"));
    dlss_upscale_box->setEnabled(global);
    dlss_layout->addWidget(dlss_upscale_box);

    apply_funcs.push_back([this, global](bool powered_on) {
        if (!CanApply()) {
            return;
        }
        // Keep the active game's override intact while editing a global value.
        const auto apply_global = [](auto& setting, const auto value) {
            if (setting.GetValue(true) == value) {
                return;
            }
            const bool was_global = setting.UsingGlobal();
            setting.SetGlobal(true);
            setting.SetValue(value);
            setting.SetGlobal(was_global);
        };
        if (global) {
            apply_global(Settings::dlss_fg_source,
                         static_cast<u32>(dlss_fg_source_box->currentData().toInt()));
            apply_global(Settings::dlss_upscale, dlss_upscale_box->isChecked());
        }
        // Only the source and SR controls can be changed while a game is running.
        const int target = frame_target->Target();
        const bool inherit = frame_target->Inherited();
        if (powered_on || (initial_target == target && initial_inherit == inherit)) {
            return;
        }
        if (global) {
            apply_global(Settings::dlss_frame_generation, target >= 0);
            if (target >= 0) {
                apply_global(Settings::dlss_target_fps, static_cast<u32>(target));
            }
        } else {
            const u32 previous_rate = Settings::dlss_target_fps.GetValue();
            Settings::dlss_frame_generation.SetGlobal(inherit);
            Settings::dlss_target_fps.SetGlobal(inherit);
            if (!inherit) {
                Settings::dlss_frame_generation.SetValue(target >= 0);
                Settings::dlss_target_fps.SetValue(target >= 0 ? static_cast<u32>(target)
                                                               : previous_rate);
            }
        }
        initial_target = target;
        initial_inherit = inherit;
    });

    // DLSS 5 Neural Rendering (NVSDK_NGX_Feature_DLSSNR / Feature 18): checkbox + live tuning
    // options
    auto* nr_group = new QGroupBox(
        ko ? QStringLiteral("DLSS 5 뉴럴 렌더링") : tr("DLSS 5 Neural Rendering"), dlss_panel);
    nr_group->setProperty("settingsSection", true);
    dlss_nr_group = nr_group;
#ifndef NXN1X_DLSS_UI
    nr_group->hide();
#endif
    auto* nr_layout = new QVBoxLayout(nr_group);

    dlss_nr_inherit = new QCheckBox(ko ? QStringLiteral("세부값과 함께 전체 설정 상속")
                                       : tr("Inherit global settings and tuning"),
                                    nr_group);
    dlss_nr_inherit->setObjectName(QStringLiteral("dlssNrInherit"));
    dlss_nr_inherit->setVisible(!Settings::IsConfiguringGlobal());
    nr_layout->addWidget(dlss_nr_inherit);

    dlss_nr_runtime_label =
        new QLabel(ko ? QStringLiteral("streamline/ 폴더에 ARM64 nvngx_dlssnr.dll이 필요합니다.")
                      : tr("Requires ARM64 nvngx_dlssnr.dll in the streamline/ folder."),
                   nr_group);
    dlss_nr_runtime_label->setObjectName(QStringLiteral("dlssNrRuntimeNotice"));
    dlss_nr_runtime_label->setWordWrap(true);
    nr_layout->addWidget(dlss_nr_runtime_label);

    auto* nr_header_row = new QHBoxLayout();
    nr_header_row->setContentsMargins(0, 0, 0, 0);
    dlss_nr_box = new QCheckBox(
        ko ? QStringLiteral("뉴럴 렌더링 사용") : tr("Enable neural rendering"), nr_group);
    dlss_nr_box->setObjectName(QStringLiteral("dlssNrEnable"));
    nr_header_row->addWidget(dlss_nr_box, 1);

    dlss_nr_reset_btn =
        new QPushButton(ko ? QStringLiteral("세부값 초기화") : tr("Reset tuning"), nr_group);
    dlss_nr_reset_btn->setAutoDefault(false);
    dlss_nr_reset_btn->setObjectName(QStringLiteral("dlssNrResetDefaults"));
    dlss_nr_reset_btn->setToolTip(
        tr("Reset all DLSS 5 options to defaults (Input: Auto, Scale: 100%, Model: 0/A, Preset: "
           "2/B, Intensity: 100%, Structure: 70%, Tone: 30%, Skin: On 50%)."));
    connect(dlss_nr_reset_btn, &QPushButton::clicked, this,
            &ConfigureGraphicsAdvanced::ResetDlssNrDefaults);
    nr_header_row->addWidget(dlss_nr_reset_btn);
    nr_layout->addLayout(nr_header_row);

    dlss_nr_options = new QWidget(nr_group);
    dlss_nr_options->setObjectName(QStringLiteral("dlssNrOptions"));
    auto* nr_grid = new QGridLayout(dlss_nr_options);
    nr_grid->setContentsMargins(0, 2, 0, 0);
    nr_grid->setHorizontalSpacing(6);
    nr_grid->setVerticalSpacing(4);
    nr_grid->setColumnStretch(1, 1);
    nr_grid->setColumnMinimumWidth(3, 12);
    nr_grid->setColumnStretch(5, 1);

    // Row 0: Input Source (left) | Working Scale (right)
    nr_grid->addWidget(new QLabel(ko ? QStringLiteral("입력") : tr("Input"), dlss_nr_options), 0,
                       0);
    dlss_nr_input_mode_box = new QComboBox(dlss_nr_options);
    dlss_nr_input_mode_box->setObjectName(QStringLiteral("dlssNrInputMode"));
    dlss_nr_input_mode_box->addItem(ko ? QStringLiteral("자동") : tr("Auto"), 0);
    dlss_nr_input_mode_box->addItem(ko ? QStringLiteral("3D 깊이·모션") : tr("3D depth/MV"), 1);
    dlss_nr_input_mode_box->addItem(ko ? QStringLiteral("합성 입력") : tr("Synthetic"), 2);
    dlss_nr_input_mode_box->setToolTip(
        tr("Input source (Range: 0–2, Default: 0 Auto). Auto uses guest 3D Depth & Motion Vectors "
           "when available and falls back to a synthetic feeder in menus or titles without motion "
           "vectors."));
    nr_grid->addWidget(dlss_nr_input_mode_box, 0, 1, 1, 2);

    nr_grid->addWidget(new QLabel(ko ? QStringLiteral("처리 배율") : tr("Scale"), dlss_nr_options),
                       0, 4);
    dlss_nr_scale_box = new QComboBox(dlss_nr_options);
    dlss_nr_scale_box->setObjectName(QStringLiteral("dlssNrWorkingScale"));
    for (const int rate : {100, 85, 75, 67, 50}) {
        dlss_nr_scale_box->addItem(QStringLiteral("%1%").arg(rate), rate);
    }
    dlss_nr_scale_box->setToolTip(
        tr("Internal neural evaluation resolution scale (Range: 50%–100%, Default: 100%). Lower "
           "values reduce GPU cost at high output resolutions."));
    nr_grid->addWidget(dlss_nr_scale_box, 0, 5, 1, 2);

    // Row 1: Neural Model (left) | Network Preset (right)
    nr_grid->addWidget(new QLabel(ko ? QStringLiteral("모델") : tr("Model"), dlss_nr_options), 1,
                       0);
    dlss_nr_model_box = new QComboBox(dlss_nr_options);
    dlss_nr_model_box->setObjectName(QStringLiteral("dlssNrModel"));
    dlss_nr_model_box->addItem(QStringLiteral("A"), 0);
    dlss_nr_model_box->addItem(QStringLiteral("B"), 1);
    dlss_nr_model_box->addItem(QStringLiteral("C"), 2);
    dlss_nr_model_box->setToolTip(tr("DLSSNR.Style variant (Range: 0–2, Default: 0 Model A)."));
    nr_grid->addWidget(dlss_nr_model_box, 1, 1, 1, 2);

    nr_grid->addWidget(new QLabel(ko ? QStringLiteral("프리셋") : tr("Preset"), dlss_nr_options), 1,
                       4);
    dlss_nr_preset_box = new QComboBox(dlss_nr_options);
    dlss_nr_preset_box->setObjectName(QStringLiteral("dlssNrPreset"));
    dlss_nr_preset_box->addItem(ko ? QStringLiteral("SDK 기본값") : tr("SDK default"), 0);
    dlss_nr_preset_box->addItem(ko ? QStringLiteral("A · 품질") : tr("A · Quality"), 1);
    dlss_nr_preset_box->addItem(QStringLiteral("B · FP8"), 2);
    for (int preset = 3; preset <= 7; ++preset) {
        dlss_nr_preset_box->addItem(QString(QChar::fromLatin1(static_cast<char>('A' + preset - 1))),
                                    preset);
    }
    dlss_nr_preset_box->setToolTip(
        tr("DLSSNR.Hint.Render.Preset (Range: 0–7, Default: 2 Preset B). Preset A = Quality "
           "network, Preset B / SDK Default = Fast FP8 network; C–G fall back to Default unless "
           "provided by a newer DLL."));
    nr_grid->addWidget(dlss_nr_preset_box, 1, 5, 1, 2);

    const auto tune_combo = [](QComboBox* box) {
        box->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        box->setMinimumContentsLength(10);
        if (box->view()) {
            box->view()->setTextElideMode(Qt::ElideNone);
        }
    };
    tune_combo(dlss_nr_input_mode_box);
    tune_combo(dlss_nr_scale_box);
    tune_combo(dlss_nr_model_box);
    tune_combo(dlss_nr_preset_box);

    const auto make_pct_cell = [&](int row, int base_col, QWidget* label_widget,
                                   const QString& obj_name, const QString& tip,
                                   QSlider*& out_slider, QLabel*& out_val, int default_pct) {
        label_widget->setToolTip(tip);
        nr_grid->addWidget(label_widget, row, base_col);
        out_slider = new QSlider(Qt::Horizontal, dlss_nr_options);
        out_slider->setObjectName(obj_name);
        out_slider->setRange(0, 100);
        out_slider->setSingleStep(1);
        out_slider->setPageStep(5);
        out_slider->setValue(default_pct);
        out_slider->setToolTip(tip);
        out_val = new QLabel(QStringLiteral("%1%").arg(default_pct), dlss_nr_options);
        out_val->setMinimumWidth(36);
        out_val->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        out_val->setToolTip(tip);
        connect(out_slider, &QSlider::valueChanged, this, [out_val, default_pct](int v) {
            out_val->setText(QStringLiteral("%1%").arg(v));
            QFont f = out_val->font();
            f.setBold(v != default_pct);
            out_val->setFont(f);
        });
        nr_grid->addWidget(out_slider, row, base_col + 1);
        nr_grid->addWidget(out_val, row, base_col + 2);
    };

    const int def_intensity = static_cast<int>(Settings::dlss_nr_intensity.GetDefault());
    const int def_structure = static_cast<int>(Settings::dlss_nr_structure_strength.GetDefault());
    const int def_tone = static_cast<int>(Settings::dlss_nr_tone_strength.GetDefault());
    const int def_skin = static_cast<int>(Settings::dlss_nr_skin_strength.GetDefault());

    // Row 2: Overall Intensity (left) | Structure Strength (right)
    make_pct_cell(
        2, 0,
        new QLabel(ko ? QStringLiteral("강도") : tr("Intensity"), dlss_nr_options),
        QStringLiteral("dlssNrIntensity"),
        tr("Blend strength of the DLSS 5 Neural Rendering output (Range: 0%–100%, Default: %1%).")
            .arg(def_intensity),
        dlss_nr_intensity_slider, dlss_nr_intensity_val, def_intensity);
    make_pct_cell(
        2, 4,
        new QLabel(ko ? QStringLiteral("구조") : tr("Structure"), dlss_nr_options),
        QStringLiteral("dlssNrStructure"),
        tr("Local geometric and surface detail enhancement strength (Range: 0%–100%, Default: %1%).")
            .arg(def_structure),
        dlss_nr_structure_slider, dlss_nr_structure_val, def_structure);

    // Row 3: Tone Strength (left) | [x] Skin Mask + Skin Strength (right)
    make_pct_cell(
        3, 0, new QLabel(ko ? QStringLiteral("색조") : tr("Tone"), dlss_nr_options),
        QStringLiteral("dlssNrTone"),
        tr("Local tone and lighting refinement strength (Range: 0%–100%, Default: %1%).")
            .arg(def_tone),
        dlss_nr_tone_slider, dlss_nr_tone_val, def_tone);

    dlss_nr_auto_mask_box =
        new QCheckBox(ko ? QStringLiteral("피부 마스크") : tr("Skin mask"), dlss_nr_options);
    dlss_nr_auto_mask_box->setObjectName(QStringLiteral("dlssNrAutoMask"));
    dlss_nr_auto_mask_box->setChecked(Settings::dlss_nr_auto_mask.GetDefault());
    make_pct_cell(
        3, 4, dlss_nr_auto_mask_box, QStringLiteral("dlssNrSkinStrength"),
        tr("Auto character/skin mask (Default: On) and structure strength inside skin regions (Range: 0%–100%, Default: %1%).")
            .arg(def_skin),
        dlss_nr_skin_slider, dlss_nr_skin_val, def_skin);

    nr_layout->addWidget(dlss_nr_options);

    connect(dlss_nr_inherit, &QCheckBox::toggled, this, [this](bool inherit) {
        if (inherit) {
            LoadDlssNrWidgets(true);
        }
        UpdateDlssNrControlsState();
    });
    connect(dlss_nr_box, &QCheckBox::toggled, this, [this](bool checked) {
        UpdateDlssNrControlsState();
        if (checked && isVisible()) {
            EnsureDialogFitsContent();
        }
    });
    connect(dlss_nr_auto_mask_box, &QCheckBox::toggled, this,
            [this](bool) { UpdateDlssNrControlsState(); });

    // Older profiles can have mixed inheritance across the ten values. Only
    // consolidate them after an explicit edit of the group.
    const auto mark_nr_changed = [this] { dlss_nr_changed = true; };
    for (auto* box : {dlss_nr_inherit, dlss_nr_box, dlss_nr_auto_mask_box}) {
        connect(box, &QCheckBox::toggled, this, mark_nr_changed);
    }
    for (auto* box :
         {dlss_nr_input_mode_box, dlss_nr_scale_box, dlss_nr_model_box, dlss_nr_preset_box}) {
        connect(box, &QComboBox::currentIndexChanged, this, mark_nr_changed);
    }
    for (auto* slider : {dlss_nr_intensity_slider, dlss_nr_structure_slider, dlss_nr_tone_slider,
                         dlss_nr_skin_slider}) {
        connect(slider, &QSlider::valueChanged, this, mark_nr_changed);
    }
    apply_funcs.push_back([this, global](bool /*powered_on*/) {
        if (!dlss_nr_changed) {
            return;
        }
        const bool use_global = global || (dlss_nr_inherit && dlss_nr_inherit->isChecked());
        const auto apply_switchable = [global, use_global](auto& setting, const auto& val) {
            if (global) {
                // Preserve an active game's per-game override when editing Global settings live.
                const bool was_global = setting.UsingGlobal();
                setting.SetGlobal(true);
                setting.SetValue(val);
                setting.SetGlobal(was_global);
            } else {
                setting.SetGlobal(use_global);
                if (!use_global) {
                    setting.SetValue(val);
                }
            }
        };

        apply_switchable(Settings::dlss_nr, dlss_nr_box->isChecked());
        apply_switchable(Settings::dlss_nr_input_mode,
                         static_cast<u32>(dlss_nr_input_mode_box->currentData().toInt()));
        apply_switchable(Settings::dlss_nr_model,
                         static_cast<u32>(dlss_nr_model_box->currentData().toInt()));
        apply_switchable(Settings::dlss_nr_preset,
                         static_cast<u32>(dlss_nr_preset_box->currentData().toInt()));
        apply_switchable(Settings::dlss_nr_working_scale,
                         static_cast<u32>(dlss_nr_scale_box->currentData().toInt()));
        apply_switchable(Settings::dlss_nr_intensity,
                         static_cast<u32>(dlss_nr_intensity_slider->value()));
        apply_switchable(Settings::dlss_nr_structure_strength,
                         static_cast<u32>(dlss_nr_structure_slider->value()));
        apply_switchable(Settings::dlss_nr_tone_strength,
                         static_cast<u32>(dlss_nr_tone_slider->value()));
        apply_switchable(Settings::dlss_nr_auto_mask, dlss_nr_auto_mask_box->isChecked());
        apply_switchable(Settings::dlss_nr_skin_strength,
                         static_cast<u32>(dlss_nr_skin_slider->value()));
        dlss_nr_changed = false;
    });
    dlss_layout->addWidget(nr_group);

    // A map will sort the data for us
    std::map<u32, QWidget*> normal_hold{};

    for (auto setting :
         Settings::values.linkage.by_category[Settings::Category::RendererAdvanced]) {
        const auto& key = setting->GetLabel();
        if (key == "mkw_30fps" || key == "mkw_dynamic_fps" || key == "hyrule_30fps" ||
            key == "hyrule_dynamic_fps" || key == "frame_pacing_mode" ||
            key == "native_async_draws" || key == "native_pipeline_wait_ms" ||
            key == "npu_processing_resolution" || key.starts_with("npu_fg_")) {
            continue;
        }
        ConfigurationShared::Widget* widget = builder.BuildWidget(setting, apply_funcs);

        if (widget == nullptr) {
            continue;
        }
        if (!widget->Valid()) {
            widget->deleteLater();
            continue;
        }

        const auto id = setting->Id();

        normal_hold.emplace(id, widget);

        // Keep track of enable_compute_pipelines so we can display it when needed
        if (setting->Id() == Settings::values.enable_compute_pipelines.Id()) {
            checkbox_enable_compute_pipelines = widget;
        }
    }

    for (const auto& [id, widget] : normal_hold) {
        normal_layout.addWidget(widget);
    }
}

void ConfigureGraphicsAdvanced::ApplyConfiguration() {
    const bool is_powered_on = system.IsPoweredOn();
    for (const auto& func : apply_funcs) {
        func(is_powered_on);
    }
}

void ConfigureGraphicsAdvanced::showEvent(QShowEvent* event) {
    ConfigurationShared::Tab::showEvent(event);
    if (dlss_nr_box && dlss_nr_box->isChecked()) {
        QTimer::singleShot(0, this, [this] { EnsureDialogFitsContent(); });
    }
}

void ConfigureGraphicsAdvanced::changeEvent(QEvent* event) {
    if (event->type() == QEvent::LanguageChange) {
        RetranslateUI();
    }

    QWidget::changeEvent(event);
}

void ConfigureGraphicsAdvanced::RetranslateUI() {
    ui->retranslateUi(this);
}

void ConfigureGraphicsAdvanced::ExposeComputeOption() {
    checkbox_enable_compute_pipelines->setVisible(true);
}

void ConfigureGraphicsAdvanced::SetNvnPath(bool nvn) {
    nvn_path = nvn;
    frame_target->SetNvnPath(nvn);
    UpdateFrameControls();
    UpdateDlssNrControlsState();
}

void ConfigureGraphicsAdvanced::SetSwitch2(bool switch2) {
    frame_target->SetSwitch2(switch2);
    UpdateFrameControls();
}

QWidget* ConfigureGraphicsAdvanced::FrameTargetPanel() const {
    return frame_target;
}

QWidget* ConfigureGraphicsAdvanced::DlssPanel() const {
    return dlss_panel;
}

bool ConfigureGraphicsAdvanced::CanApply() const {
#ifdef NXN1X_DLSS_UI
    // An old, incompatible combination must not block unrelated changes or
    // prevent a per-game profile from returning to the inherited value.
    if (frame_target->HasConflict() && !frame_target->Inherited()) {
        return initial_target == frame_target->Target() &&
               initial_inherit == frame_target->Inherited() &&
               Settings::dlss_fg_source.GetValue(Settings::IsConfiguringGlobal()) ==
                   dlss_fg_source_box->currentData().toUInt();
    }
#endif
    return true;
}

void ConfigureGraphicsAdvanced::UpdateFrameControls() {
#ifdef NXN1X_DLSS_UI
    frame_target->SetSource(dlss_fg_source_box->currentData().toInt(),
                            dlss_fg_source_box->currentText());
    source_row->setVisible(frame_target->Target() >= 0);
    source_warning->setVisible(frame_target->HasConflict());
    source_warning->setText(
        QLocale::system().language() == QLocale::Korean
            ? QStringLiteral("Switch 1 광학 전용은 고정 목표 120 FPS가 필요합니다. 화면 · 성능에서 "
                             "목표를 바꿀 수 있습니다.")
            : tr("Switch 1 optical mode needs a 120 FPS fixed target. Change the target in Display "
                 "and performance."));
#else
    frame_target->hide();
    source_row->hide();
#endif
    dlss_panel->setVisible(nvn_path);
    emit FrameTargetValidityChanged(CanApply());
}
