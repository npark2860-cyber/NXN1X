// SPDX-License-Identifier: GPL-3.0-or-later

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMouseEvent>
#include <QPushButton>
#include <QSlider>
#include <QVBoxLayout>

#include "common/settings.h"
#include "core/core.h"
#include "hid_core/hid_core.h"
#include "qt_common/config/uisettings.h"
#include "yuzu/configuration/configure_pointer.h"

namespace {
QString Shortcut(const char* action) {
    for (const auto& binding : UISettings::values.shortcuts) {
        if (binding.name == action && !binding.shortcut.keyseq.empty()) {
            return QString::fromStdString(binding.shortcut.keyseq);
        }
    }
    return QCoreApplication::translate("ConfigurePointer", "Unassigned");
}

QSlider* AddSlider(QFormLayout* layout, const QString& name,
                   const Settings::Setting<u8, true>& setting) {
    auto* row = new QHBoxLayout;
    auto* slider = new QSlider(Qt::Horizontal);
    slider->setObjectName(QString::fromStdString(setting.GetLabel()));
    slider->setAccessibleName(name);
    slider->setRange(QString::fromStdString(setting.MinVal()).toInt(),
                     QString::fromStdString(setting.MaxVal()).toInt());
    slider->setValue(setting.GetValue());
    auto* number = new QLabel(QString::number(slider->value()));
    number->setMinimumWidth(number->fontMetrics().horizontalAdvance(QStringLiteral("100")));
    number->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    QObject::connect(slider, &QSlider::valueChanged, number, qOverload<int>(&QLabel::setNum));
    row->addWidget(slider, 1);
    row->addWidget(number);
    layout->addRow(name, row);
    return slider;
}

QLabel* Note(const QString& text) {
    auto* label = new QLabel(text);
    label->setWordWrap(true);
    return label;
}
} // namespace

ConfigurePointer::ConfigurePointer(Core::System& system, QWidget* parent)
    : QWidget(parent), modes(new QButtonGroup(this)), pointer_controls(new QGroupBox(this)),
      panning_controls(new QGroupBox(this)), joycon_controls(new QGroupBox(this)),
      advanced(new QGroupBox(QCoreApplication::translate("ConfigurePointer", "Right stick panning"), this)),
      click_mode(new QComboBox(this)), hide_idle(new QCheckBox(this)), test_area(new QLabel(this)) {
    setObjectName(QStringLiteral("configurePointer"));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(14);

    auto* selector = new QHBoxLayout;
    const auto add_mode = [&](Mode id, const QString& name, const QString& label) {
        auto* button = new QPushButton(label, this);
        button->setCheckable(true);
        button->setAutoDefault(false);
        button->setObjectName(name);
        modes->addButton(button, id);
        selector->addWidget(button, 1);
    };
    add_mode(Pointer, QStringLiteral("pointerMode"), QCoreApplication::translate("ConfigurePointer", "Pointer"));
    add_mode(Panning, QStringLiteral("panningMode"), QCoreApplication::translate("ConfigurePointer", "Right stick"));
    add_mode(JoyCon, QStringLiteral("joyCon2Mode"), QStringLiteral("Joy-Con 2"));
    layout->addLayout(selector);

    auto* pointer = new QFormLayout(pointer_controls);
    click_mode->setObjectName(QStringLiteral("mouse_enabled"));
    click_mode->addItem(QCoreApplication::translate("ConfigurePointer", "Touch screen"));
    click_mode->addItem(QCoreApplication::translate("ConfigurePointer", "Native mouse"));
    click_mode->setCurrentIndex(Settings::values.mouse_enabled.GetValue() ? 1 : 0);
    connect(click_mode, &QComboBox::activated, this, [this](int index) {
        // Native mouse delivery is shared and mutually exclusive with Joy-Con 2.
        if (index == 1) {
            mode = Pointer;
        }
    });
    pointer->addRow(QCoreApplication::translate("ConfigurePointer", "Send left click to"), click_mode);
    hide_idle->setObjectName(QStringLiteral("hideInactiveMouse"));
    hide_idle->setText(QCoreApplication::translate("ConfigurePointer", "Hide the cursor after 2.5 seconds of inactivity"));
    hide_idle->setChecked(UISettings::values.hide_mouse.GetValue());
    pointer->addRow(hide_idle);
    pointer->addRow(
        Note(QCoreApplication::translate("ConfigurePointer", "Connecting a native mouse disables touch emulation from left clicks.")));
    layout->addWidget(pointer_controls);

    auto* panning = new QFormLayout(panning_controls);
    panning->addRow(QCoreApplication::translate("ConfigurePointer", "Toggle for this session"),
                    new QLabel(Shortcut("Toggle Mouse Panning")));
    sensitivity_x = AddSlider(panning, QCoreApplication::translate("ConfigurePointer", "Horizontal sensitivity"),
                              Settings::values.mouse_panning_x_sensitivity);
    sensitivity_y = AddSlider(panning, QCoreApplication::translate("ConfigurePointer", "Vertical sensitivity"),
                              Settings::values.mouse_panning_y_sensitivity);
    panning->addRow(Note(QCoreApplication::translate("ConfigurePointer", "Panning turns off when the game stops. Adjust deadzone and return "
        "strength under Input & Shortcuts.")));
    layout->addWidget(panning_controls);

    auto* details = new QFormLayout(advanced);
    deadzone = AddSlider(details, QCoreApplication::translate("ConfigurePointer", "Deadzone compensation"),
                         Settings::values.mouse_panning_deadzone_counterweight);
    decay = AddSlider(details, QCoreApplication::translate("ConfigurePointer", "Return strength"),
                      Settings::values.mouse_panning_decay_strength);
    minimum_decay = AddSlider(details, QCoreApplication::translate("ConfigurePointer", "Minimum return"),
                              Settings::values.mouse_panning_min_decay);

    auto* joycon = new QFormLayout(joycon_controls);
    joycon->addRow(QCoreApplication::translate("ConfigurePointer", "Capture / release"),
                   new QLabel(Shortcut("Toggle Joy-Con 2 Mouse Capture")));
    joycon->addRow(QCoreApplication::translate("ConfigurePointer", "Left click"), new QLabel(QStringLiteral("1P  ·  ZR")));
    joycon->addRow(QCoreApplication::translate("ConfigurePointer", "Right click"), new QLabel(QStringLiteral("1P  ·  R")));
    joycon->addRow(QCoreApplication::translate("ConfigurePointer", "Game input"),
                   Note(system.IsPoweredOn() && system.HIDCore().IsNmouseInUse()
                            ? QCoreApplication::translate("ConfigurePointer", "Ready for manual capture")
                            : QCoreApplication::translate("ConfigurePointer", "Waiting for game initialization")));
    joycon->addRow(Note(QCoreApplication::translate("ConfigurePointer", "After applying, use the shortcut in the game window to capture the "
        "pointer. Changing windows or pausing releases it.")));
    layout->addWidget(joycon_controls);

    auto* test =
        new QGroupBox(QCoreApplication::translate("ConfigurePointer", "Test input without capture"), this);
    auto* test_layout = new QVBoxLayout(test);
    test_area->setObjectName(QStringLiteral("mouseInputTest"));
    test_area->setMouseTracking(true);
    test_area->setAlignment(Qt::AlignCenter);
    test_area->setMinimumHeight(96);
    test_area->setBackgroundRole(QPalette::Base);
    test_area->setAutoFillBackground(true);
    test_area->installEventFilter(this);
    test_layout->addWidget(test_area);
    layout->addWidget(test);
    layout->addStretch();

    mode = Settings::values.mouse_enabled    ? Pointer
           : Settings::values.mouse_panning  ? Panning
           : UISettings::values.joycon_mouse ? JoyCon
                                             : Pointer;
    connect(modes, &QButtonGroup::idClicked, this, [this](int id) {
        mode = static_cast<Mode>(id);
        UpdateMode();
    });
    SetSwitch2(Settings::CurrentProgramIsSwitch2());
}

void ConfigurePointer::SetSwitch2(bool switch2) {
    switch2_view = switch2;
    modes->button(JoyCon)->setVisible(switch2);
    UpdateMode();
}

void ConfigurePointer::UpdateMode() {
    // Merely previewing the Switch 1 options must preserve the Switch 2 preference.
    const Mode visible = !switch2_view && mode == JoyCon ? Pointer : mode;
    modes->button(visible)->setChecked(true);
    pointer_controls->setVisible(visible == Pointer);
    panning_controls->setVisible(visible == Panning);
    joycon_controls->setVisible(visible == JoyCon);
    advanced->setVisible(visible == Panning);
    test_area->setText(QCoreApplication::translate("ConfigurePointer", "Move the mouse or click here"));
}

QWidget* ConfigurePointer::AdvancedControls() const {
    return advanced;
}

void ConfigurePointer::ApplyConfiguration() {
    Settings::values.mouse_enabled = mode == Pointer && click_mode->currentIndex() == 1;
    Settings::values.mouse_panning = mode == Panning;
    if (mode != Panning) {
        UISettings::values.joycon_mouse = mode == JoyCon;
    }
    UISettings::values.hide_mouse = hide_idle->isChecked();
    Settings::values.mouse_panning_x_sensitivity = static_cast<u8>(sensitivity_x->value());
    Settings::values.mouse_panning_y_sensitivity = static_cast<u8>(sensitivity_y->value());
    Settings::values.mouse_panning_deadzone_counterweight = static_cast<u8>(deadzone->value());
    Settings::values.mouse_panning_decay_strength = static_cast<u8>(decay->value());
    Settings::values.mouse_panning_min_decay = static_cast<u8>(minimum_decay->value());
}

bool ConfigurePointer::eventFilter(QObject* watched, QEvent* event) {
    if (watched == test_area &&
        (event->type() == QEvent::MouseMove || event->type() == QEvent::MouseButtonPress)) {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->buttons() & Qt::LeftButton) {
            test_area->setText(modes->checkedId() == JoyCon ? QStringLiteral("1P  ·  ZR")
                                                            : QCoreApplication::translate("ConfigurePointer", "Left click"));
        } else if (mouse->buttons() & Qt::RightButton) {
            test_area->setText(modes->checkedId() == JoyCon ? QStringLiteral("1P  ·  R")
                                                            : QCoreApplication::translate("ConfigurePointer", "Right click"));
        } else {
            test_area->setText(QStringLiteral("X  %1       Y  %2")
                                   .arg(qRound(mouse->position().x()))
                                   .arg(qRound(mouse->position().y())));
        }
        return true;
    }
    return QWidget::eventFilter(watched, event);
}
