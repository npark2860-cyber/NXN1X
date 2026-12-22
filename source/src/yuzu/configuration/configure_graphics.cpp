// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2016 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <functional>
#include <vector>
#include <QBoxLayout>
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QSignalBlocker>
#include <QTimer>
#include <QIcon>
#include <QLabel>
#include <QLineEdit>
#include <QPixmap>
#include <QPushButton>
#include <QSlider>
#include <QStringLiteral>
#include <QtCore/qobjectdefs.h>
#include <qabstractbutton.h>
#include <qboxlayout.h>
#include <qcombobox.h>
#include <qcoreevent.h>
#include <qglobal.h>
#include <qgridlayout.h>
#include <vulkan/vulkan_core.h>

#include "common/common_types.h"
#include "common/nx2_graphics_scale.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/dlss_nr_status.h"
#include "common/settings_enums.h"
#include "core/core.h"
#include "core/nvn/nvn_layer.h"
#include "yuzu/configuration/configure_cpu.h"
#include "yuzu/configuration/configure_graphics_advanced.h"
#include "qt_common/config/uisettings.h"
#include "qt_common/util/vk.h"
#ifdef _WIN32
#include "video_core/vulkan_common/vulkan_library.h"
#endif
#include "ui_configure_graphics.h"
#include "yuzu/configuration/configuration_shared.h"
#include "yuzu/configuration/configure_graphics.h"
#include "yuzu/configuration/shared_widget.h"

ConfigureGraphics::ConfigureGraphics(
    const Core::System& system_, std::vector<VkDeviceInfo::Record>& records_,
    const std::function<void()>& expose_compute_option_,
    const std::function<void(Settings::AspectRatio, Settings::ResolutionSetup)>&
        update_aspect_ratio_,
    std::shared_ptr<std::vector<ConfigurationShared::Tab*>> group_,
    const ConfigurationShared::Builder& builder, QWidget* parent)
    : ConfigurationShared::Tab(group_, parent), ui{std::make_unique<Ui::ConfigureGraphics>()},
      records{records_}, expose_compute_option{expose_compute_option_},
      update_aspect_ratio{update_aspect_ratio_}, system{system_},
      combobox_translations{builder.ComboboxTranslations()} {
    vulkan_device = Settings::values.vulkan_device.GetValue();
    RetrieveVulkanDevices();

    ui->setupUi(this);

    Setup(builder);

    for (const auto& device : vulkan_devices) {
        vulkan_device_combobox->addItem(device);
    }

    UpdateBackgroundColorButton(QColor::fromRgb(Settings::values.bg_red.GetValue(),
                                                Settings::values.bg_green.GetValue(),
                                                Settings::values.bg_blue.GetValue()));
    UpdateAPILayout();
    if (vulkan_devices.size() == 1 && vulkan_devices.front().contains(QStringLiteral("N1X"), Qt::CaseInsensitive) &&
        GetCurrentGraphicsBackend() == Settings::RendererBackend::Vulkan &&
        Settings::values.vulkan_backend_mode.GetValue(Settings::IsConfiguringGlobal()) == Settings::VulkanBackendMode::Standard) {
        ui->api_widget->hide();
        ui->groupBox_2->setTitle(tr("Graphics device"));
        auto* device = new QLabel(vulkan_devices.front() + QStringLiteral(" · Vulkan"), ui->groupBox_2);
        device->setObjectName("fixedGraphicsDevice");
        ui->groupBox_2->layout()->addWidget(device);
    }
    PopulateVSyncModeSelection(false); //< must happen after UpdateAPILayout

    // VSync setting needs to be determined after populating the VSync combobox
    const auto vsync_mode_setting = Settings::values.vsync_mode.GetValue();
    const auto vsync_mode = VSyncSettingToMode(vsync_mode_setting);
    int index{};
    for (const auto mode : vsync_mode_combobox_enum_map) {
        if (mode == vsync_mode) {
            break;
        }
        index++;
    }
    if (static_cast<unsigned long>(index) < vsync_mode_combobox_enum_map.size()) {
        vsync_mode_combobox->setCurrentIndex(index);
    }

    connect(api_combobox, qOverload<int>(&QComboBox::activated), this, [this] {
        UpdateAPILayout();
        PopulateVSyncModeSelection(false);
    });
    connect(vulkan_device_combobox, qOverload<int>(&QComboBox::activated), this,
            [this](int device) {
                UpdateDeviceSelection(device);
                PopulateVSyncModeSelection(false);
            });
    connect(ui->bg_button, &QPushButton::clicked, this, [this] {
        const QColor new_bg_color = QColorDialog::getColor(bg_color);
        if (!new_bg_color.isValid()) {
            return;
        }
        UpdateBackgroundColorButton(new_bg_color);
    });

    const auto& update_screenshot_info = [this, &builder]() {
        const auto& combobox_enumerations = builder.ComboboxTranslations().at(
            Settings::EnumMetadata<Settings::AspectRatio>::Index());
        const auto ratio_index = aspect_ratio_combobox->currentIndex();
        const auto ratio =
            static_cast<Settings::AspectRatio>(combobox_enumerations[ratio_index].first);

        const auto& combobox_enumerations_resolution = builder.ComboboxTranslations().at(
            Settings::EnumMetadata<Settings::ResolutionSetup>::Index());
        const auto res_index = resolution_combobox->currentIndex();
        const auto setup = static_cast<Settings::ResolutionSetup>(
            combobox_enumerations_resolution[res_index].first);

        update_aspect_ratio(ratio, setup);
    };

    connect(aspect_ratio_combobox, QOverload<int>::of(&QComboBox::currentIndexChanged),
            update_screenshot_info);
    connect(resolution_combobox, QOverload<int>::of(&QComboBox::currentIndexChanged),
            update_screenshot_info);

    api_combobox->setEnabled(!UISettings::values.has_broken_vulkan && api_combobox->isEnabled());
    ui->api_widget->setEnabled(
        (!UISettings::values.has_broken_vulkan || Settings::IsConfiguringGlobal()) &&
        ui->api_widget->isEnabled());

    if (Settings::IsConfiguringGlobal()) {
        ui->bg_widget->setEnabled(Settings::values.bg_red.UsingGlobal());
    }
}

void ConfigureGraphics::BindGraphicsPath(ConfigureCpu& cpu, ConfigureGraphicsAdvanced& advanced, QWidget& extensions) {
    QList<QWidget*> emulated_options;
    for (QWidget* tab : {static_cast<QWidget*>(this), static_cast<QWidget*>(&advanced), &extensions}) {
        for (auto* option : tab->findChildren<ConfigurationShared::Widget*>()) {
            if (option->IsEmulatedGraphicsOption()) emulated_options.push_back(option);
        }
    }
    const auto refresh = [this, &cpu, &advanced, emulated_options] {
        const bool nvn = system.IsPoweredOn() ? Core::NvnLayer::Wanted() :
            Core::NvnLayer::Available() && cpu.NvnSelected() &&
            GetCurrentGraphicsBackend() == Settings::RendererBackend::Vulkan;
        for (auto* option : emulated_options) option->setVisible(!nvn);
        advanced.SetNvnPath(nvn);
    };
    connect(&cpu, &ConfigureCpu::GraphicsPathChanged, this, refresh);
    connect(api_combobox, &QComboBox::currentIndexChanged, this, refresh);
    refresh();
}

void ConfigureGraphics::PopulateVSyncModeSelection(bool use_setting) {
    const Settings::RendererBackend backend{GetCurrentGraphicsBackend()};
    if (backend == Settings::RendererBackend::Null) {
        vsync_mode_combobox->setEnabled(false);
        return;
    }
    vsync_mode_combobox->setEnabled(true);

    const int current_index = //< current selected vsync mode from combobox
        vsync_mode_combobox->currentIndex();
    const auto current_mode = //< current selected vsync mode as a VkPresentModeKHR
        current_index == -1 || use_setting
            ? VSyncSettingToMode(Settings::values.vsync_mode.GetValue())
            : vsync_mode_combobox_enum_map[current_index];
    int index{};
    const int device{vulkan_device_combobox->currentIndex()}; //< current selected Vulkan device

    const auto& present_modes = //< relevant vector of present modes for the selected device or API
        backend == Settings::RendererBackend::Vulkan && device > -1 ? device_present_modes[device]
                                                                    : default_present_modes;

    vsync_mode_combobox->clear();
    vsync_mode_combobox_enum_map.clear();
    vsync_mode_combobox_enum_map.reserve(present_modes.size());
    for (const auto present_mode : present_modes) {
        const auto mode_name = TranslateVSyncMode(present_mode, backend);
        if (mode_name.isEmpty()) {
            continue;
        }

        vsync_mode_combobox->insertItem(index, mode_name);
        vsync_mode_combobox_enum_map.push_back(present_mode);
        if (present_mode == current_mode) {
            vsync_mode_combobox->setCurrentIndex(index);
        }
        index++;
    }

    if (!Settings::IsConfiguringGlobal()) {
        vsync_restore_global_button->setVisible(!Settings::values.vsync_mode.UsingGlobal());

        const Settings::VSyncMode global_vsync_mode = Settings::values.vsync_mode.GetValue(true);
        vsync_restore_global_button->setEnabled(
            ((backend == Settings::RendererBackend::OpenGL_GLSL ||
              backend == Settings::RendererBackend::OpenGL_GLASM ||
              backend == Settings::RendererBackend::OpenGL_SPIRV) &&
             (global_vsync_mode == Settings::VSyncMode::Immediate ||
              global_vsync_mode == Settings::VSyncMode::Fifo)) ||
            backend == Settings::RendererBackend::Vulkan);
    }
}

void ConfigureGraphics::UpdateVsyncSetting() const {
    const Settings::RendererBackend backend{GetCurrentGraphicsBackend()};
    if (backend == Settings::RendererBackend::Null) {
        return;
    }

    const auto mode = vsync_mode_combobox_enum_map[vsync_mode_combobox->currentIndex()];
    const auto vsync_mode = PresentModeToSetting(mode);
    Settings::values.vsync_mode.SetValue(vsync_mode);
}

void ConfigureGraphics::UpdateDeviceSelection(int device) {
    if (device == -1) {
        return;
    }
    if (GetCurrentGraphicsBackend() == Settings::RendererBackend::Vulkan) {
        vulkan_device = device;
    }
}

ConfigureGraphics::~ConfigureGraphics() = default;

void ConfigureGraphics::SetConfiguration() {}

void ConfigureGraphics::AddSwitch2DockedScale() {
    const bool global = Settings::IsConfiguringGlobal();
    const auto& scale = Settings::nx2_docked_graphics_scale;
    auto* row = new QWidget(ui->graphics_widget);
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(0, 0, 0, 0);
    auto* label = new QLabel(tr("Switch 2 docked graphics scale"), row);
    auto* choice = new QComboBox(row);
    label->setBuddy(choice);
    choice->setObjectName(QStringLiteral("nx2DockedGraphicsScale"));
    choice->addItem(tr("100% (default)"), 0);
    choice->addItem(tr("80%"), 1);
    choice->addItem(tr("Approx. 67%"), 2);
    if (!global) {
        const auto inherited = choice->itemText(static_cast<int>(scale.GetValue(true)));
        choice->insertItem(0, tr("Use global setting (%1)").arg(inherited), -1);
    }
    const int value = !global && scale.UsingGlobal() ? -1 : static_cast<int>(scale.GetValue(global));
    choice->setCurrentIndex(choice->findData(value));
    row->setToolTip(tr("Applies at launch to Switch 2 games that query the graphics scale in "
                       "docked mode. The game determines the output resolution."));
    row->setEnabled(!system.IsPoweredOn());
    layout->addWidget(label);
    layout->addStretch();
    layout->addWidget(choice);
    ui->graphics_widget->layout()->addWidget(row);

    apply_funcs.push_back([choice, global](bool powered_on) {
        if (powered_on || choice->currentIndex() < 0) {
            return;
        }
        auto& setting = Settings::nx2_docked_graphics_scale;
        const int selected = choice->currentData().toInt();
        const bool was_global = setting.UsingGlobal();
        setting.SetGlobal(global || selected < 0);
        if (selected >= 0) {
            setting.SetValue(static_cast<u32>(selected));
        }
        if (global) {
            setting.SetGlobal(was_global);
        }
    });
}

void ConfigureGraphics::Setup(const ConfigurationShared::Builder& builder) {
    QLayout* api_layout = ui->api_widget->layout();
    QWidget* api_grid_widget = new QWidget(this);
    QVBoxLayout* api_grid_layout = new QVBoxLayout(api_grid_widget);
    api_grid_layout->setContentsMargins(0, 0, 0, 0);
    api_layout->addWidget(api_grid_widget);

    QLayout& graphics_layout = *ui->graphics_widget->layout();
    auto* hdr = new QCheckBox(QStringLiteral("HDR"), ui->graphics_widget);
    hdr->setObjectName("hdrEnabled");
    hdr->setToolTip(tr("Enable HDR10 output on HDR-capable displays.\n"
                       "Switch 1 & SDR titles: RTX HDR inverse tone-mapped highlight expansion.\n"
                       "Switch 2 HDR titles: Native 10-bit Rec.2020 PQ output."));
    const bool global = Settings::IsConfiguringGlobal();
    hdr->setTristate(!global);
    const auto initial = !global && Settings::values.hdr_mode.UsingGlobal() ? Qt::PartiallyChecked :
        Settings::values.hdr_mode.GetValue(global) == Settings::HdrMode::Off ? Qt::Unchecked : Qt::Checked;
    hdr->setCheckState(initial);
    graphics_layout.addWidget(hdr);

    // Longshot-style HDR calibration sliders: HDR Paper White (80..400 nits) & HDR Peak Brightness (400..4000 nits)
    auto* hdr_sliders_widget = new QWidget(ui->graphics_widget);
    hdr_sliders_widget->setObjectName("hdrSlidersContainer");
    auto* hdr_grid = new QGridLayout(hdr_sliders_widget);
    hdr_grid->setContentsMargins(20, 2, 0, 6);
    hdr_grid->setHorizontalSpacing(10);
    hdr_grid->setVerticalSpacing(6);

    const auto clamp_white_step = [](u16 v) -> int {
        return v == 0 ? 20 : std::clamp<int>((static_cast<int>(v) + 5) / 10, 8, 40);
    };
    const auto clamp_peak_step = [](u16 v) -> int {
        return v == 0 ? 20 : std::clamp<int>((static_cast<int>(v) + 25) / 50, 8, 80);
    };

    auto* white_label = new QLabel(tr("HDR Paper White:"), hdr_sliders_widget);
    auto* white_slider = new QSlider(Qt::Horizontal, hdr_sliders_widget);
    white_slider->setObjectName("hdrPaperWhiteSlider");
    white_slider->setRange(8, 40); // 80..400 nits in 10-nit steps
    white_slider->setSingleStep(1);
    white_slider->setPageStep(2);
    white_slider->setValue(clamp_white_step(Settings::values.hdr_reference_white.GetValue(global)));
    white_slider->setToolTip(tr("How bright SDR / UI white is with HDR on (80–400 nits, default 200 nits)."));
    auto* white_val_label = new QLabel(QStringLiteral("%1 nits").arg(white_slider->value() * 10), hdr_sliders_widget);
    white_val_label->setMinimumWidth(75);
    white_val_label->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    hdr_grid->addWidget(white_label, 0, 0);
    hdr_grid->addWidget(white_slider, 0, 1);
    hdr_grid->addWidget(white_val_label, 0, 2);

    auto* peak_label = new QLabel(tr("HDR Peak Brightness:"), hdr_sliders_widget);
    auto* peak_slider = new QSlider(Qt::Horizontal, hdr_sliders_widget);
    peak_slider->setObjectName("hdrPeakBrightnessSlider");
    peak_slider->setRange(8, 80); // 400..4000 nits in 50-nit steps
    peak_slider->setSingleStep(1);
    peak_slider->setPageStep(2);
    peak_slider->setValue(clamp_peak_step(Settings::values.hdr_peak_luminance.GetValue(global)));
    peak_slider->setToolTip(tr("Peak highlight brightness with HDR on (400–4000 nits, default 1000 nits)."));
    auto* peak_val_label = new QLabel(QStringLiteral("%1 nits").arg(peak_slider->value() * 50), hdr_sliders_widget);
    peak_val_label->setMinimumWidth(75);
    peak_val_label->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    hdr_grid->addWidget(peak_label, 1, 0);
    hdr_grid->addWidget(peak_slider, 1, 1);
    hdr_grid->addWidget(peak_val_label, 1, 2);

    QPushButton* white_restore_btn = nullptr;
    QPushButton* peak_restore_btn = nullptr;
    if (!global) {
        white_restore_btn = ConfigurationShared::Widget::CreateRestoreGlobalButton(
            Settings::values.hdr_reference_white.UsingGlobal(), hdr_sliders_widget);
        peak_restore_btn = ConfigurationShared::Widget::CreateRestoreGlobalButton(
            Settings::values.hdr_peak_luminance.UsingGlobal(), hdr_sliders_widget);
        hdr_grid->addWidget(white_restore_btn, 0, 3);
        hdr_grid->addWidget(peak_restore_btn, 1, 3);
        connect(white_restore_btn, &QAbstractButton::clicked, this, [white_slider, white_restore_btn, clamp_white_step] {
            white_slider->blockSignals(true);
            white_slider->setValue(clamp_white_step(Settings::values.hdr_reference_white.GetValue(true)));
            white_slider->blockSignals(false);
            white_restore_btn->setVisible(false);
            white_restore_btn->setEnabled(false);
        });
        connect(peak_restore_btn, &QAbstractButton::clicked, this, [peak_slider, peak_restore_btn, clamp_peak_step] {
            peak_slider->blockSignals(true);
            peak_slider->setValue(clamp_peak_step(Settings::values.hdr_peak_luminance.GetValue(true)));
            peak_slider->blockSignals(false);
            peak_restore_btn->setVisible(false);
            peak_restore_btn->setEnabled(false);
        });
    }

    connect(white_slider, &QSlider::valueChanged, this, [white_val_label, white_restore_btn](int v) {
        white_val_label->setText(QStringLiteral("%1 nits").arg(v * 10));
        if (white_restore_btn) {
            white_restore_btn->setVisible(true);
            white_restore_btn->setEnabled(true);
        }
    });
    connect(peak_slider, &QSlider::valueChanged, this, [peak_val_label, peak_restore_btn](int v) {
        peak_val_label->setText(QStringLiteral("%1 nits").arg(v * 50));
        if (peak_restore_btn) {
            peak_restore_btn->setVisible(true);
            peak_restore_btn->setEnabled(true);
        }
    });

    const auto update_hdr_sliders_visibility = [hdr, hdr_sliders_widget] {
        const auto st = hdr->checkState();
        const bool effective_on = st == Qt::Checked ||
            (st == Qt::PartiallyChecked && Settings::values.hdr_mode.GetValue(true) != Settings::HdrMode::Off);
        hdr_sliders_widget->setVisible(effective_on);
    };
    connect(hdr, &QCheckBox::stateChanged, this, update_hdr_sliders_visibility);
    update_hdr_sliders_visibility();
    graphics_layout.addWidget(hdr_sliders_widget);

    const int initial_white = white_slider->value();
    const int initial_peak = peak_slider->value();
    apply_funcs.push_back([hdr, white_slider, peak_slider, white_restore_btn, peak_restore_btn,
                           previous = initial, prev_white = initial_white, prev_peak = initial_peak,
                           global](bool /*powered_on*/) mutable {
        const auto state = hdr->checkState();
        if (state != previous) {
            Settings::values.hdr_mode.SetGlobal(global || state == Qt::PartiallyChecked);
            if (state != Qt::PartiallyChecked) {
                Settings::values.hdr_mode.SetValue(state == Qt::Checked ? Settings::HdrMode::On
                                                                        : Settings::HdrMode::Off);
            }
            previous = state;
        }
        const int cur_white = white_slider->value();
        const int cur_peak = peak_slider->value();
        if (global) {
            if (cur_white != prev_white || Settings::values.hdr_reference_white.GetValue(true) == 0) {
                Settings::values.hdr_reference_white.SetValue(static_cast<u16>(cur_white * 10));
                prev_white = cur_white;
            }
            if (cur_peak != prev_peak || Settings::values.hdr_peak_luminance.GetValue(true) == 0) {
                Settings::values.hdr_peak_luminance.SetValue(static_cast<u16>(cur_peak * 50));
                prev_peak = cur_peak;
            }
        } else {
            const bool white_global = white_restore_btn && !white_restore_btn->isEnabled();
            Settings::values.hdr_reference_white.SetGlobal(white_global);
            if (!white_global) {
                Settings::values.hdr_reference_white.SetValue(static_cast<u16>(cur_white * 10));
            }
            const bool peak_global = peak_restore_btn && !peak_restore_btn->isEnabled();
            Settings::values.hdr_peak_luminance.SetGlobal(peak_global);
            if (!peak_global) {
                Settings::values.hdr_peak_luminance.SetValue(static_cast<u16>(cur_peak * 50));
            }
        }
    });

    std::map<u32, QWidget*> hold_graphics;
    std::vector<QWidget*> hold_api;
    QComboBox* filter_choice{};
    QWidget* filter_row{};
    QWidget* sharpness{};

    for (const auto setting : Settings::values.linkage.by_category[Settings::Category::Renderer]) {
        const auto& key = setting->GetLabel();
        if (key == "nx2_docked_graphics_scale" || key == "nx2_frame_rate_limit" ||
            key == "fps_limit" || key.starts_with("hdr_") ||
            key == "dlss_upscale" || key == "dlss_neural_rendering" ||
            key.starts_with("dlss_nr_")) continue;
#ifdef _WIN32
        if (setting->Id() == Settings::values.vulkan_driver.Id() && !Vulkan::SupportsBundledTurnip()) {
            continue;
        }
#endif
        ConfigurationShared::Widget* widget = [&]() {
            if (setting->Id() == Settings::values.fsr_sharpening_slider.Id()) {
                // FSR needs a reversed slider and a 0.5 multiplier
                return builder.BuildWidget(
                    setting, apply_funcs, ConfigurationShared::RequestType::ReverseSlider, true,
                    0.5f, nullptr, tr("%", "FSR/SGSR sharpening percentage (e.g. 50%)"));
            } else {
                return builder.BuildWidget(setting, apply_funcs);
            }
        }();

        if (widget == nullptr) {
            continue;
        }
        if (!widget->Valid()) {
            widget->deleteLater();
            continue;
        }
        if (setting == &Settings::values.scaling_filter) {
            filter_choice = widget->combobox;
            filter_row = widget;
        }
        if (setting == &Settings::values.fsr_sharpening_slider) sharpness = widget;

        if (setting->Id() == Settings::values.renderer_backend.Id()) {
            // Add the renderer combobox now so it's at the top
            api_grid_layout->addWidget(widget);
            api_combobox = widget->combobox;
            api_restore_global_button = widget->restore_button;
            if (!Settings::IsConfiguringGlobal()) {
                api_restore_global_button->connect(api_restore_global_button,
                                                   &QAbstractButton::clicked,
                                                   [this](bool) { UpdateAPILayout(); });
            }
        } else if (setting->Id() == Settings::values.vulkan_backend_mode.Id()) {
            hold_api.push_back(widget);
            vulkan_backend_widget = widget;
#ifdef _WIN32
        } else if (setting->Id() == Settings::values.vulkan_driver.Id()) {
            // Driver choice sits with the API rows, just above the device it decides
            hold_api.insert(std::find(hold_api.begin(), hold_api.end(), vulkan_device_widget),
                            widget);
            vulkan_driver_widget = widget;
#endif
        } else if (setting->Id() == Settings::values.vulkan_device.Id()) {
            // Keep track of vulkan_device's combobox so we can populate it
            hold_api.push_back(widget);
            vulkan_device_combobox = widget->combobox;
            vulkan_device_widget = widget;
            if (!Settings::IsConfiguringGlobal()) {
                // The device follows the API's restore button and has none of its own; a hidden
                // one keeps the same width so the device combobox lines up with the rows above
                widget->layout()->addWidget(
                    ConfigurationShared::Widget::CreateRestoreGlobalButton(true, widget));
            }
        } else if (setting->Id() == Settings::values.vsync_mode.Id()) {
            // Keep track of vsync_mode's combobox so we can populate it
            vsync_mode_combobox = widget->combobox;

            // Since vsync is populated at runtime, we have to manually set up the button for
            // restoring the global setting.
            if (!Settings::IsConfiguringGlobal()) {
                QPushButton* restore_button =
                    ConfigurationShared::Widget::CreateRestoreGlobalButton(
                        Settings::values.vsync_mode.UsingGlobal(), widget);
                restore_button->setEnabled(true);
                widget->layout()->addWidget(restore_button);

                restore_button->connect(restore_button, &QAbstractButton::clicked,
                                        [restore_button, this](bool) {
                                            Settings::values.vsync_mode.SetGlobal(true);
                                            PopulateVSyncModeSelection(true);

                                            restore_button->setVisible(false);
                                        });

                std::function<void()> set_non_global = [restore_button, this]() {
                    Settings::values.vsync_mode.SetGlobal(false);
                    UpdateVsyncSetting();
                    restore_button->setVisible(true);
                };
                widget->combobox->connect(widget->combobox,
                                          QOverload<int>::of(&QComboBox::activated),
                                          [set_non_global]() { set_non_global(); });
                vsync_restore_global_button = restore_button;
            }
            hold_graphics.emplace(setting->Id(), widget);
        } else if (setting->Id() == Settings::values.aspect_ratio.Id()) {
            // Keep track of the aspect ratio combobox to update other UI tabs that need it
            aspect_ratio_combobox = widget->combobox;
            hold_graphics.emplace(setting->Id(), widget);
        } else if (setting->Id() == Settings::values.resolution_setup.Id()) {
            // Keep track of the resolution combobox to update other UI tabs that need it
            resolution_combobox = widget->combobox;
            hold_graphics.emplace(setting->Id(), widget);
        } else {
            hold_graphics.emplace(setting->Id(), widget);
        }
    }

    for (const auto& [id, widget] : hold_graphics) {
        graphics_layout.addWidget(widget);
    }
    if (global) {
        AddSwitch2DockedScale();
    }

    for (auto widget : hold_api) {
        api_grid_layout->addWidget(widget);
    }
    if (filter_choice && sharpness) {
        const auto update = [this, filter_choice, sharpness] {
            if (VideoCommon::DlssDisplay::Active()) {
                sharpness->hide();
                return;
            }
            const auto& modes = combobox_translations.at(Settings::EnumMetadata<Settings::ScalingFilter>::Index());
            const int index = filter_choice->currentIndex();
            if (index < 0 || static_cast<size_t>(index) >= modes.size()) { sharpness->hide(); return; }
            const auto mode = static_cast<Settings::ScalingFilter>(modes[index].first);
            sharpness->setVisible(mode == Settings::ScalingFilter::Fsr || mode == Settings::ScalingFilter::Sgsr ||
                                  mode == Settings::ScalingFilter::SgsrEdge);
        };
        connect(filter_choice, &QComboBox::currentIndexChanged, this, update);
        update();
        if (Settings::CurrentProgramIsSwitch2()) {
            // Keep the stored index and per-game override intact while the display owns scaling.
            auto* timer = new QTimer(filter_row);
            auto refresh = [filter_row, filter_choice, update, locked = false,
                            enabled = false, text = QString{}, index = -1]() mutable {
                const bool active = VideoCommon::DlssDisplay::Active();
                if (active == locked) return;
                const QSignalBlocker block{filter_choice};
                if (active) {
                    enabled = !filter_row->testAttribute(Qt::WA_ForceDisabled);
                    index = filter_choice->currentIndex();
                    text = filter_choice->currentText();
                    filter_choice->setItemText(index, QStringLiteral("DLSS"));
                    filter_row->setEnabled(false);
                } else {
                    filter_choice->setItemText(index, text);
                    filter_row->setEnabled(enabled);
                }
                locked = active;
                update();
            };
            refresh();
            connect(timer, &QTimer::timeout, filter_row, refresh);
            timer->start(250);
        }
    }

    // Background color is too specific to build into the new system, so we manage it here
    // (3 settings, all collected into a single widget with a QColor to manage on top)
    if (Settings::IsConfiguringGlobal()) {
        apply_funcs.push_back([this](bool powered_on) {
            Settings::values.bg_red.SetValue(static_cast<u8>(bg_color.red()));
            Settings::values.bg_green.SetValue(static_cast<u8>(bg_color.green()));
            Settings::values.bg_blue.SetValue(static_cast<u8>(bg_color.blue()));
        });
    } else {
        QPushButton* bg_restore_button = ConfigurationShared::Widget::CreateRestoreGlobalButton(
            Settings::values.bg_red.UsingGlobal(), ui->bg_widget);
        ui->bg_widget->layout()->addWidget(bg_restore_button);

        bg_restore_button->connect(bg_restore_button, &QAbstractButton::clicked,
                                   [bg_restore_button, this](bool) {
                                       const int r = Settings::values.bg_red.GetValue(true);
                                       const int g = Settings::values.bg_green.GetValue(true);
                                       const int b = Settings::values.bg_blue.GetValue(true);
                                       UpdateBackgroundColorButton(QColor::fromRgb(r, g, b));

                                       bg_restore_button->setVisible(false);
                                       bg_restore_button->setEnabled(false);
                                   });

        ui->bg_button->connect(ui->bg_button, &QAbstractButton::clicked, [bg_restore_button](bool) {
            bg_restore_button->setVisible(true);
            bg_restore_button->setEnabled(true);
        });

        apply_funcs.push_back([bg_restore_button, this](bool powered_on) {
            const bool using_global = !bg_restore_button->isEnabled();
            Settings::values.bg_red.SetGlobal(using_global);
            Settings::values.bg_green.SetGlobal(using_global);
            Settings::values.bg_blue.SetGlobal(using_global);
            if (!using_global) {
                Settings::values.bg_red.SetValue(static_cast<u8>(bg_color.red()));
                Settings::values.bg_green.SetValue(static_cast<u8>(bg_color.green()));
                Settings::values.bg_blue.SetValue(static_cast<u8>(bg_color.blue()));
            }
        });
    }
}

const QString ConfigureGraphics::TranslateVSyncMode(VkPresentModeKHR mode,
                                                    Settings::RendererBackend backend) const {
    switch (mode) {
    case VK_PRESENT_MODE_IMMEDIATE_KHR:
        return (backend == Settings::RendererBackend::OpenGL_GLSL ||
                backend == Settings::RendererBackend::OpenGL_GLASM ||
                backend == Settings::RendererBackend::OpenGL_SPIRV)
                   ? tr("Off")
                   : QStringLiteral("Immediate (%1)").arg(tr("VSync Off"));
    case VK_PRESENT_MODE_MAILBOX_KHR:
        return QStringLiteral("Mailbox (%1)").arg(tr("Recommended"));
    case VK_PRESENT_MODE_FIFO_KHR:
        return (backend == Settings::RendererBackend::OpenGL_GLSL ||
                backend == Settings::RendererBackend::OpenGL_GLASM ||
                backend == Settings::RendererBackend::OpenGL_SPIRV)
                   ? tr("On")
                   : QStringLiteral("FIFO (%1)").arg(tr("VSync On"));
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
        return QStringLiteral("FIFO Relaxed");
    default:
        return {};
    }
}

int ConfigureGraphics::FindIndex(u32 enumeration, int value) const {
    for (u32 i = 0; enumeration < combobox_translations.size() &&
                    i < combobox_translations.at(enumeration).size();
         i++)
        if (combobox_translations.at(enumeration)[i].first == u32(value))
            return i;
    return -1;
}

void ConfigureGraphics::ApplyConfiguration() {
    const bool powered_on = system.IsPoweredOn();
    for (const auto& func : apply_funcs) {
        func(powered_on);
    }

    UpdateVsyncSetting();

    Settings::values.vulkan_device.SetGlobal(true);
    auto const index = Settings::EnumMetadata<Settings::RendererBackend>::Index();
    if (Settings::IsConfiguringGlobal() ||
        (!Settings::IsConfiguringGlobal() && api_restore_global_button->isEnabled())) {
        auto backend =
            index >= combobox_translations.size() ||
                    size_t(api_combobox->currentIndex()) >= combobox_translations.at(index).size()
                ? Settings::values.renderer_backend.GetValue()
                : Settings::RendererBackend(
                      combobox_translations.at(index)[api_combobox->currentIndex()].first);
        switch (backend) {
        case Settings::RendererBackend::Vulkan:
            Settings::values.vulkan_device.SetGlobal(Settings::IsConfiguringGlobal());
            Settings::values.vulkan_device.SetValue(vulkan_device_combobox->currentIndex());
            break;
        case Settings::RendererBackend::OpenGL_GLSL:
        case Settings::RendererBackend::OpenGL_SPIRV:
        case Settings::RendererBackend::OpenGL_GLASM:
        case Settings::RendererBackend::Null:
            break;
        }
    }
}

void ConfigureGraphics::changeEvent(QEvent* event) {
    if (event->type() == QEvent::LanguageChange) {
        RetranslateUI();
    }

    QWidget::changeEvent(event);
}

void ConfigureGraphics::RetranslateUI() {
    ui->retranslateUi(this);
}

void ConfigureGraphics::UpdateBackgroundColorButton(QColor color) {
    bg_color = color;

    QPixmap pixmap(ui->bg_button->size());
    pixmap.fill(bg_color);

    const QIcon color_icon(pixmap);
    ui->bg_button->setIcon(color_icon);
}

void ConfigureGraphics::UpdateAPILayout() {
    bool runtime_lock = !system.IsPoweredOn();
    bool need_global = !(Settings::IsConfiguringGlobal() || api_restore_global_button->isEnabled());
    vulkan_device = Settings::values.vulkan_device.GetValue(need_global);
    vulkan_device_widget->setEnabled(!need_global && runtime_lock);

    const auto current_backend = GetCurrentGraphicsBackend();
    const bool is_vulkan = current_backend == Settings::RendererBackend::Vulkan;
    vulkan_backend_widget->setVisible(is_vulkan);
    // Hiding the row must preserve the restore button's explicit enabled state:
    // shared Widget apply uses it to save pending edits and global inheritance.
    vulkan_backend_widget->setEnabled(
        runtime_lock &&
        (!Settings::IsConfiguringGlobal() || Settings::values.vulkan_backend_mode.UsingGlobal()));
    vulkan_device_widget->setVisible(is_vulkan);
    if (vulkan_driver_widget != nullptr) {
        vulkan_driver_widget->setVisible(is_vulkan);
    }
    if (is_vulkan && int(vulkan_device) < vulkan_device_combobox->count()) {
        vulkan_device_combobox->setCurrentIndex(vulkan_device);
    }
}

void ConfigureGraphics::RetrieveVulkanDevices() {
    vulkan_devices.clear();
    vulkan_devices.reserve(records.size());
    device_present_modes.clear();
    device_present_modes.reserve(records.size());
    for (const auto& record : records) {
        vulkan_devices.push_back(QString::fromStdString(record.name));
        device_present_modes.push_back(record.vsync_support);

        if (record.has_broken_compute) {
            expose_compute_option();
        }
    }
}

Settings::RendererBackend ConfigureGraphics::GetCurrentGraphicsBackend() const {
    const auto selected_backend = [&]() {
        auto const index = Settings::EnumMetadata<Settings::RendererBackend>::Index();
        if (!Settings::IsConfiguringGlobal() && !api_restore_global_button->isEnabled())
            return Settings::values.renderer_backend.GetValue(true);
        return index >= combobox_translations.size() || size_t(api_combobox->currentIndex()) >=
                                                            combobox_translations.at(index).size()
                   ? Settings::values.renderer_backend.GetValue()
                   : Settings::RendererBackend(
                         combobox_translations.at(index).at(api_combobox->currentIndex()).first);
    }();

    if (selected_backend == Settings::RendererBackend::Vulkan &&
        UISettings::values.has_broken_vulkan)
        return Settings::RendererBackend::OpenGL_GLSL;
    return selected_backend;
}
