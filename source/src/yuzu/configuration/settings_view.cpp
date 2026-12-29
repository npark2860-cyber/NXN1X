// SPDX-License-Identifier: GPL-3.0-or-later

#include "yuzu/configuration/settings_view.h"

#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QRadioButton>
#include <QScreen>
#include <QScrollArea>
#include <QStackedWidget>
#include <QVBoxLayout>

#include "common/settings.h"
#include "qt_common/config/uisettings.h"
#include "yuzu/configuration/configure_cpu.h"
#include "yuzu/configuration/configure_graphics.h"
#include "yuzu/configuration/configure_graphics_advanced.h"
#include "yuzu/configuration/configure_hotkeys.h"
#include "yuzu/configuration/configure_input.h"
#include "yuzu/configuration/configure_pointer.h"
#include "yuzu/configuration/shared_widget.h"

namespace {
using Row = ConfigurationShared::Widget;

QLabel* Note(const QString& text) {
    auto* label = new QLabel(text);
    label->setProperty("settingsNote", true);
    label->setWordWrap(true);
    return label;
}

QPushButton* Button(const QString& label, const QString& name) {
    auto* button = new QPushButton(label);
    button->setObjectName(name);
    button->setAutoDefault(false);
    return button;
}

// Keep each editor, its restore control, and its existing connections together.
// Some controls are explicitly hidden by their source tab until their prerequisite changes.
void Place(QBoxLayout* target, QWidget* widget, int stretch = 0) {
    if (!widget) {
        return;
    }
    const bool hidden = widget->isHidden() && widget->testAttribute(Qt::WA_WState_ExplicitShowHide);
    target->addWidget(widget, stretch);
    widget->setVisible(!hidden);
}

Row* Find(QWidget& tab, const char* key) {
    return tab.findChild<Row*>(QStringLiteral("option_") + QString::fromLatin1(key));
}

void Caption(QWidget* row, const QString& text) {
    if (!row) {
        return;
    }
    if (auto* check = row->findChild<QCheckBox*>(QString(), Qt::FindDirectChildrenOnly)) {
        check->setText(text);
    } else if (auto* label = row->findChild<QLabel*>(QString(), Qt::FindDirectChildrenOnly)) {
        label->setText(text);
    }
    row->setAccessibleName(text);
    for (auto* combo : row->findChildren<QComboBox*>()) {
        combo->setAccessibleName(text);
    }
    if (auto* editor = qobject_cast<Row*>(row); editor && editor->restore_button) {
        const auto restore = QCoreApplication::translate("SettingsView", "Restore global value");
        editor->restore_button->setToolTip(restore);
        editor->restore_button->setAccessibleName(text + QStringLiteral(" · ") + restore);
    }
}

Row* Move(QBoxLayout* target, QWidget& tab, const char* key, const QString& text) {
    auto* editor = Find(tab, key);
    Caption(editor, text);
    Place(target, editor);
    return editor;
}

QVBoxLayout* Section(QVBoxLayout* page, const QString& label) {
    auto* group = new QGroupBox(label);
    group->setProperty("settingsSection", true);
    auto* layout = new QVBoxLayout(group);
    layout->setContentsMargins(14, 13, 14, 12);
    layout->setSpacing(8);
    page->addWidget(group);
    return layout;
}

// A selector mirrors a real combobox. Never remove or reorder source entries:
// the serializer and per-game inheritance use the original enum indices.
QWidget* Choices(QComboBox* combo, const QList<QPair<int, QString>>& items,
                 QPushButton* restore = nullptr, int inherited_index = -1) {
    auto* bar = new QWidget(combo->parentWidget());
    auto* layout = new QHBoxLayout(bar);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(4);
    auto* choices = new QButtonGroup(bar);
    for (const auto& [index, name] : items) {
        auto* button = Button(name, combo->objectName() + QStringLiteral("_%1").arg(index));
        button->setCheckable(true);
        button->setProperty("settingsChoice", true);
        button->setAccessibleName(combo->accessibleName() + QStringLiteral(" ") + name);
        choices->addButton(button, index);
        layout->addWidget(button, 1);
    }
    const auto update = [combo, choices, restore, inherited_index] {
        const int index = restore && !restore->testAttribute(Qt::WA_ForceDisabled)
                              ? combo->currentIndex()
                              : inherited_index >= 0 ? inherited_index : combo->currentIndex();
        choices->setExclusive(false);
        for (auto* button : choices->buttons()) {
            button->setChecked(choices->id(button) == index);
        }
        choices->setExclusive(true);
    };
    QObject::connect(choices, &QButtonGroup::idClicked, bar, [combo, update](int index) {
        combo->setCurrentIndex(index);
        emit combo->activated(index);
        update();
    });
    QObject::connect(combo, &QComboBox::currentIndexChanged, bar, update);
    if (restore) {
        QObject::connect(restore, &QPushButton::clicked, bar, update);
    }
    update();
    return bar;
}

void SetUpDisplay(QVBoxLayout* basic, QVBoxLayout* detail, QVBoxLayout* compat,
                  const SettingsPages& pages, QAbstractButton* second, QLabel* backend) {
    auto& graphics = pages.graphics;
    auto& advanced = pages.advanced;
    const bool global = pages.input != nullptr;
    auto* console = Section(basic, QCoreApplication::translate("SettingsView", "Console and resolution"));
    QRadioButton* docked{};
    if (global) {
        auto* group = pages.input->TakeConsoleMode();
        if (auto* box = qobject_cast<QGroupBox*>(group)) {
            box->setTitle({});
            box->setFlat(true);
        }
        docked = group->findChild<QRadioButton*>(QStringLiteral("radioDocked"));
        if (docked) {
            docked->setText(QCoreApplication::translate("SettingsView", "Docked"));
        }
        if (auto* handheld = group->findChild<QRadioButton*>(QStringLiteral("radioUndocked"))) {
            handheld->setText(QCoreApplication::translate("SettingsView", "Handheld"));
        }
        Place(console, group);
    } else if (auto* mode = Move(console, pages.system, "use_docked_mode",
                                 QCoreApplication::translate("SettingsView", "Console mode"))) {
        for (auto [id, button] : mode->radio_buttons) {
            if (id == static_cast<u32>(Settings::ConsoleMode::Docked)) {
                docked = button;
                button->setText(QCoreApplication::translate("SettingsView", "Docked"));
            } else {
                button->setText(QCoreApplication::translate("SettingsView", "Handheld"));
            }
        }
    }
    auto* scale = graphics.findChild<QWidget*>(QStringLiteral("dockScaleRow"));
    if (scale) {
        Caption(scale, QCoreApplication::translate("SettingsView", "Docked graphics scale"));
        Place(console, scale);
        if (global) {
            auto* combo = scale->findChild<QComboBox*>();
            combo->hide();
            scale->layout()->addWidget(Choices(combo, {{0, QStringLiteral("100%")},
                {1, QStringLiteral("80%")}, {2, QCoreApplication::translate("SettingsView", "~67%")}}));
        }
    }
    // When a Switch 2 title inherits resolution, the launch policy requests 1x even
    // if the shared global selection happens to be 2x. Keep its real override intact.
    auto* resolution = Find(graphics, "resolution_setup");
    const bool game_scale = !global && pages.switch2;
    auto* res_layout = game_scale ? detail : console;
    Caption(resolution, QCoreApplication::translate("SettingsView", "Internal resolution"));
    Place(res_layout, resolution);
    auto* selector = resolution->combobox;
    selector->setObjectName(QStringLiteral("internalResolution"));
    const int one = static_cast<int>(Settings::ResolutionSetup::Res1X);
    const int two = static_cast<int>(Settings::ResolutionSetup::Res2X);
    auto* multiples = Choices(selector, {{one, QStringLiteral("1×")}, {two, QStringLiteral("2×")}},
                              resolution->restore_button, game_scale ? one : -1);
    auto* res_row = qobject_cast<QBoxLayout*>(resolution->layout());
    res_row->insertWidget(res_row->indexOf(selector), multiples, 1);
    auto* scale_note = Note({});
    console->addWidget(scale_note);
    auto* sw2_resolution = Note(global
        ? QCoreApplication::translate("SettingsView", "Internal resolution defaults to 1×. Override it in the game's properties.")
        : QCoreApplication::translate("SettingsView", "Inherited resolution defaults to 1×, independently of docked graphics scale."));
    detail->addWidget(sw2_resolution);

    Place(basic, advanced.FrameTargetPanel());
    auto* output = Section(basic, QCoreApplication::translate("SettingsView", "Image quality"));
    auto* aa = Move(output, graphics, "anti_aliasing", QCoreApplication::translate("SettingsView", "Anti-aliasing"));
    if (aa && aa->combobox) {
        auto* combo = aa->combobox;
        combo->setObjectName(QStringLiteral("outputAA"));
        combo->hide();
        auto* layout = qobject_cast<QBoxLayout*>(aa->layout());
        layout->insertWidget(layout->indexOf(combo), Choices(combo, {
            {0, QCoreApplication::translate("SettingsView", "Off")}, {1, QStringLiteral("FXAA")}, {2, QStringLiteral("SMAA")}}), 1);
    }
    auto* hdr = graphics.findChild<QCheckBox*>(QStringLiteral("hdrEnabled"));
    Place(output, hdr);
    Place(detail, advanced.DlssPanel());
    auto* display = Section(detail, QCoreApplication::translate("SettingsView", "Display"));
    Move(display, graphics, "use_vsync", QCoreApplication::translate("SettingsView", "VSync"));
    Move(display, graphics, "aspect_ratio", QCoreApplication::translate("SettingsView", "Aspect ratio"));
    Move(display, graphics, "fullscreen_mode", QCoreApplication::translate("SettingsView", "Fullscreen mode"));
    Move(display, graphics, "scaling_filter", QCoreApplication::translate("SettingsView", "Window scaling filter"));
    Move(display, graphics, "fsr_sharpening_slider", QCoreApplication::translate("SettingsView", "Sharpness"));
    Place(display, graphics.findChild<QWidget*>(QStringLiteral("hdrSlidersContainer")));

    auto* gpu = Section(compat, QCoreApplication::translate("SettingsView", "Graphics path"));
    auto* path = Move(gpu, pages.cpu, "nce_gpu_path", QCoreApplication::translate("SettingsView", "NCE graphics path"));
    auto* direct = Move(gpu, advanced, "nx2_direct_shaders",
                        QCoreApplication::translate("SettingsView", "Direct shader translation"));
    auto* memory = Note(QCoreApplication::translate("SettingsView", "Switch 2 memory  ·  12 GiB at launch"));
    gpu->addWidget(memory);
    auto* accuracy = Move(gpu, advanced, "gpu_accuracy", QCoreApplication::translate("SettingsView", "GPU accuracy"));
    Move(gpu, graphics, "use_asynchronous_gpu_emulation",
         QCoreApplication::translate("SettingsView", "Asynchronous GPU emulation"));
    Move(gpu, advanced, "accelerate_astc", QCoreApplication::translate("SettingsView", "ASTC decoding"));
    auto* disk = Move(gpu, advanced, "use_disk_shader_cache",
                      QCoreApplication::translate("SettingsView", "Pipeline cache file"));
    Move(gpu, advanced, "use_vulkan_driver_pipeline_cache",
         QCoreApplication::translate("SettingsView", "Vulkan driver cache"));
    Move(gpu, advanced, "nvdec_emulation", QCoreApplication::translate("SettingsView", "Video decoding"));
    auto* time = Section(compat, QCoreApplication::translate("SettingsView", "Game speed"));
    Move(time, pages.system, "speed_limit", QCoreApplication::translate("SettingsView", "Limit game speed"));
    time->addWidget(Note(QCoreApplication::translate("SettingsView", "100% is normal speed. Set frame generation under Display & performance.")));

    const auto refresh = [=, &graphics, &advanced] {
        const bool sw2 = second->isChecked();
        const bool nvn = graphics.UsesNvn(pages.cpu);
        const bool dock = docked ? docked->isChecked() : Settings::IsDockedMode();
        backend->setText(nvn ? sw2 ? QStringLiteral("NVN2 · Vulkan") : QStringLiteral("NVN1 · Vulkan")
                             : QCoreApplication::translate("SettingsView", "Emulation"));
        if (scale) {
            scale->setVisible(sw2 && dock);
        }
        resolution->setVisible(!sw2 || game_scale);
        multiples->setVisible(nvn);
        selector->setVisible(!nvn);
        sw2_resolution->setVisible(sw2);
        if (sw2) {
            scale_note->setText(dock
                ? QCoreApplication::translate("SettingsView", "Only games that query the scale at launch use it. The game chooses its resolution.")
                : QCoreApplication::translate("SettingsView", "The game sets its resolution in handheld mode."));
        } else {
            scale_note->setText(nvn ? QCoreApplication::translate("SettingsView", "NVN1 scales supported rendering passes only.")
                                    : QCoreApplication::translate("SettingsView", "Available scaling depends on the game."));
        }
        hdr->setText(sw2 ? QCoreApplication::translate("SettingsView", "HDR  ·  Game HDR or RTX HDR")
                         : QCoreApplication::translate("SettingsView", "HDR  ·  RTX HDR"));
        if (path) {
            for (auto [id, button] : path->radio_buttons) {
                button->setText(id == static_cast<u32>(Settings::NceGpuPath::Nvn)
                    ? (sw2 ? QStringLiteral("NVN2") : QStringLiteral("NVN1"))
                    : QCoreApplication::translate("SettingsView", "Maxwell emulation"));
            }
        }
        if (direct) direct->setVisible(sw2 && nvn);
        if (accuracy) accuracy->setVisible(!nvn);
        if (disk) disk->setVisible(!nvn);
        memory->setVisible(sw2);
        advanced.SetSwitch2(sw2);
        if (pages.pointer) pages.pointer->SetSwitch2(sw2);
        if (pages.hotkeys) pages.hotkeys->SetContext(sw2, nvn);
    };
    QObject::connect(second, &QAbstractButton::toggled, second, refresh);
    QObject::connect(&graphics, &ConfigureGraphics::GraphicsPathChanged, second, refresh);
    if (docked) {
        QObject::connect(docked, &QRadioButton::toggled, second, refresh);
    }
    refresh();
}
} // namespace

QWidget* BuildSettingsView(QDialog& dialog, const SettingsPages& pages) {
    const bool global = pages.input != nullptr;
    auto* root = new QWidget(&dialog);
    root->setObjectName(QStringLiteral("settingsView"));
    auto* body = new QVBoxLayout(root);
    body->setContentsMargins(0, 0, 0, 0);
    body->setSpacing(10);
    auto* header = new QHBoxLayout;
    header->setSpacing(8);
    body->addLayout(header);
    auto* brand = new QLabel(QStringLiteral("NXN1X"));
    brand->setObjectName(QStringLiteral("settingsBrand"));
    header->addWidget(brand);
    auto* scope = new QLabel(global ? QCoreApplication::translate("SettingsView", "Global settings")
                                    : QCoreApplication::translate("SettingsView", "Game properties"));
    scope->setObjectName(QStringLiteral("settingsScope"));
    header->addWidget(scope);
    header->addStretch();
    auto* backend = new QLabel;
    backend->setObjectName(QStringLiteral("graphicsPath"));
    header->addWidget(backend);
    auto* devices = new QButtonGroup(root);
    auto* first = Button(QStringLiteral("Switch 1"), QStringLiteral("viewSwitch1"));
    auto* second = Button(QStringLiteral("Switch 2"), QStringLiteral("viewSwitch2"));
    for (auto* button : {first, second}) {
        devices->addButton(button);
        button->setCheckable(true);
        button->setProperty("settingsChoice", true);
        header->addWidget(button);
        if (!global || pages.running) {
            button->setVisible((button == second) == pages.switch2);
        }
    }
    (pages.switch2 ? second : first)->setChecked(true);
    auto* content = new QHBoxLayout;
    content->setSpacing(12);
    body->addLayout(content, 1);
    auto* sidebar = new QWidget;
    sidebar->setObjectName(QStringLiteral("settingsSidebar"));
    sidebar->setAttribute(Qt::WA_StyledBackground);
    auto* left = new QVBoxLayout(sidebar);
    left->setContentsMargins(8, 12, 8, 10);
    left->setSpacing(5);
    content->addWidget(sidebar);
    auto* stack = new QStackedWidget;
    stack->setObjectName(QStringLiteral("settingsPages"));
    content->addWidget(stack, 1);
    auto* navigation = new QButtonGroup(root);

    const auto heading = [left](const QString& text) {
        auto* label = new QLabel(text);
        label->setProperty("settingsHeading", true);
        left->addWidget(label);
    };
    const auto page = [=](const QString& title, const char* key) {
        auto* scroll = new QScrollArea;
        scroll->setWidgetResizable(true);
        scroll->setFrameShape(QFrame::NoFrame);
        auto* panel = new QWidget;
        auto* layout = new QVBoxLayout(panel);
        layout->setContentsMargins(6, 6, 10, 8);
        layout->setSpacing(12);
        auto* caption = new QLabel(title);
        caption->setProperty("settingsTitle", true);
        layout->addWidget(caption);
        scroll->setWidget(panel);
        auto* button = Button(title, QString::fromLatin1(key));
        button->setProperty("settingsNav", true);
        button->setCheckable(true);
        left->addWidget(button);
        navigation->addButton(button, stack->addWidget(scroll));
        return layout;
    };
    heading(QCoreApplication::translate("SettingsView", "Basic settings"));
    auto* basic = page(QCoreApplication::translate("SettingsView", "Display & performance"), "navDisplay");
    auto* input = page(global ? QCoreApplication::translate("SettingsView", "Keys & controllers")
                              : QCoreApplication::translate("SettingsView", "Input profiles"), "navControls");
    Place(input, &pages.players, 1);
    if (pages.pointer) {
        auto* mouse = page(QCoreApplication::translate("SettingsView", "Mouse"), "navMouse");
        Place(mouse, pages.pointer);
        mouse->addStretch();
    }
    auto* system = page(QCoreApplication::translate("SettingsView", "System & audio"), "navSystem");
    left->addSpacing(14);
    heading(QCoreApplication::translate("SettingsView", "Advanced settings"));
    auto* detail = page(QCoreApplication::translate("SettingsView", "Graphics & generation"), "navGraphics");
    auto* graphics_button = navigation->button(stack->count() - 1);
    if (global) {
        auto* keys = page(QCoreApplication::translate("SettingsView", "Input & shortcuts"), "navShortcuts");
        Place(keys, pages.input->TakeAdvancedControls());
        Place(keys, pages.pointer->AdvancedControls());
        Place(keys, pages.hotkeys, 1);
    }
    auto* compat = page(QCoreApplication::translate("SettingsView", "Compatibility"), "navCompatibility");
    left->addStretch();
    left->addWidget(Note(global ? QCoreApplication::translate("SettingsView", "Global values are shared")
                                : QCoreApplication::translate("SettingsView", "Only overridden values apply")));
    auto* tools = Button(QCoreApplication::translate("SettingsView", "Manage  ···"), QStringLiteral("settingsTools"));
    tools->setCheckable(true);
    left->addWidget(tools);
    auto* menu = new QMenu(tools);
    tools->setMenu(menu);
    auto* tool_pages = new QStackedWidget;
    const int tool_index = stack->addWidget(tool_pages);
    const auto show_tool = [=](QWidget* widget) {
        for (auto* b : navigation->buttons()) {
            if (b->isChecked()) {
                navigation->setExclusive(false);
                b->setChecked(false);
                navigation->setExclusive(true);
            }
        }
        tools->setChecked(true);
        stack->setCurrentIndex(tool_index);
        tool_pages->setCurrentWidget(widget);
    };
    for (const auto& [title, widget] : pages.tools) {
        tool_pages->addWidget(widget);
        QObject::connect(menu->addAction(title), &QAction::triggered, root,
                         [show_tool, widget] { show_tool(widget); });
    }
    QObject::connect(navigation, &QButtonGroup::idClicked, stack, [stack, tools](int page_id) {
        tools->setChecked(false);
        stack->setCurrentIndex(page_id);
    });
    navigation->button(0)->setChecked(true);

    auto* language = Section(system, QCoreApplication::translate("SettingsView", "System"));
    if (pages.users) {
        auto* user = Button(QCoreApplication::translate("SettingsView", "Select save data user  ›"),
                            QStringLiteral("selectProfile"));
        language->addWidget(user);
        QObject::connect(user, &QPushButton::clicked, root, [show_tool, users = pages.users] {
            show_tool(users);
        });
    }
    Move(language, pages.system, "language_index", QCoreApplication::translate("SettingsView", "Game language"));
    Move(language, pages.system, "region_index", QCoreApplication::translate("SettingsView", "Game region"));
    Place(language, pages.system.findChild<QLabel*>(QStringLiteral("label_warn_invalid_locale")));
    auto* audio = Section(system, QCoreApplication::translate("SettingsView", "Audio"));
    Move(audio, pages.audio, "output_device", QCoreApplication::translate("SettingsView", "Output device"));
    Move(audio, pages.audio, "volume", QCoreApplication::translate("SettingsView", "Volume"));
    Move(audio, pages.audio, "audio_muted", QCoreApplication::translate("SettingsView", "Mute"));
    if (pages.general) {
        auto* window = Section(system, QCoreApplication::translate("SettingsView", "Application"));
        Move(window, *pages.general, "pauseWhenInBackground",
             QCoreApplication::translate("SettingsView", "Pause in background"));
        Move(window, pages.audio, "muteWhenInBackground",
             QCoreApplication::translate("SettingsView", "Mute in background"));
        Move(window, *pages.general, "confirmStop", QCoreApplication::translate("SettingsView", "Confirm before stopping"));
    }
    system->addStretch();

    SetUpDisplay(basic, detail, compat, pages, second, backend);
    auto* more = Button(QCoreApplication::translate("SettingsView", "Advanced graphics  ›"),
                        QStringLiteral("openGraphics"));
    basic->addWidget(more, 0, Qt::AlignRight);
    QObject::connect(more, &QPushButton::clicked, graphics_button, &QAbstractButton::click);
    QObject::connect(&pages.advanced, &ConfigureGraphicsAdvanced::OpenGraphicsRequested,
                     graphics_button, &QAbstractButton::click);
    basic->addStretch();
    detail->addStretch();
    compat->addStretch();
    auto* buttons = &pages.buttons;
    const auto validate = [buttons](bool valid) {
        for (auto type : {QDialogButtonBox::Ok, QDialogButtonBox::Apply}) {
            if (auto* button = buttons->button(type)) {
                button->setEnabled(valid);
            }
        }
    };
    QObject::connect(&pages.advanced, &ConfigureGraphicsAdvanced::FrameTargetValidityChanged,
                     root, validate);
    validate(pages.advanced.CanApply());
    buttons->button(QDialogButtonBox::Ok)->setText(QCoreApplication::translate("SettingsView", "OK"));
    buttons->button(QDialogButtonBox::Cancel)->setText(QCoreApplication::translate("SettingsView", "Cancel"));
    if (auto* apply = buttons->button(QDialogButtonBox::Apply)) {
        apply->setText(QCoreApplication::translate("SettingsView", "Apply"));
    }
    // The app stylesheet takes effect at polish time, after this view is constructed.
    const bool dark = UISettings::IsDarkTheme();
    root->setStyleSheet(QStringLiteral(R"(
        QLabel#settingsBrand { font-size: 18px; font-weight: 800; letter-spacing: 1px; padding: 5px; }
        QLabel#settingsScope, QLabel#graphicsPath { color: %1; padding: 4px; font-weight: 600; }
        QWidget#settingsSidebar { background: %2; border-radius: 10px; }
        QLabel[settingsHeading=true] { padding: 4px 9px; font-weight: 600; color: %1; }
        QLabel[settingsTitle=true] { font-size: 19px; font-weight: 700; margin-bottom: 2px; }
        QLabel[settingsNote=true] { color: %1; padding: 3px 6px; }
        QPushButton[settingsNav=true] { text-align: left; min-width: 140px; min-height: 26px; color: %6;
            padding: 6px 12px; background: transparent; border: 1px solid transparent; border-radius: 6px; }
        QPushButton[settingsNav=true]:hover { background: %4; }
        QPushButton[settingsNav=true]:checked, QPushButton[settingsChoice=true]:checked,
        QPushButton#settingsTools:checked { color: %3; background: %4; font-weight: 650; }
        QPushButton[settingsChoice=true] { min-height: 23px; padding: 4px 12px; border: 1px solid %5;
            border-radius: 6px; }
        QPushButton[settingsNav=true]:focus, QPushButton[settingsChoice=true]:focus { border: 1px solid %3; }
        QGroupBox[settingsSection=true] { border: 1px solid %5; border-radius: 9px;
            padding: 7px 1px 1px; margin-top: 8px; }
        QGroupBox[settingsSection=true]::title { subcontrol-origin: margin; left: 12px;
            padding: 0 5px; font-weight: 600; }
    )").arg(dark ? "#b5c4d9" : "#526075", dark ? "#222934" : "#edf1f7",
            dark ? "#96c1ff" : "#194fa4", dark ? "#2d405a" : "#dbe8ff",
            dark ? "#4c5866" : "#ced7e3", dark ? "#e3edf9" : "#203348"));
    const auto available = dialog.screen()->availableGeometry().size() - QSize(38, 62);
    dialog.setMinimumSize(QSize(760, 490).boundedTo(available));
    dialog.resize(QSize(1020, 798).boundedTo(available));
    return root;
}
