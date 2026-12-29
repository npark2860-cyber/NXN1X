// SPDX-License-Identifier: GPL-3.0-or-later

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLocale>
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
QString Label(const char* english, const char* korean) {
    return QLocale::system().language() == QLocale::Korean
               ? QString::fromUtf8(korean)
               : QCoreApplication::translate("ConfigurePointer", english);
}

QString Shortcut(const char* action) {
    for (const auto& binding : UISettings::values.shortcuts) {
        if (binding.name == action && !binding.shortcut.keyseq.empty()) {
            return QString::fromStdString(binding.shortcut.keyseq);
        }
    }
    return Label("Unassigned", "미지정");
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
      advanced(new QGroupBox(Label("Right stick panning", "우스틱 패닝"), this)),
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
    add_mode(Pointer, QStringLiteral("pointerMode"), Label("Pointer", "일반 포인터"));
    add_mode(Panning, QStringLiteral("panningMode"), Label("Right stick", "우스틱 패닝"));
    add_mode(JoyCon, QStringLiteral("joyCon2Mode"), QStringLiteral("Joy-Con 2"));
    layout->addLayout(selector);

    auto* pointer = new QFormLayout(pointer_controls);
    click_mode->setObjectName(QStringLiteral("mouse_enabled"));
    click_mode->addItem(Label("Touch screen", "터치로 사용"));
    click_mode->addItem(Label("Native mouse", "일반 마우스 연결"));
    click_mode->setCurrentIndex(Settings::values.mouse_enabled.GetValue() ? 1 : 0);
    connect(click_mode, &QComboBox::activated, this, [this](int index) {
        // Native mouse delivery is shared and mutually exclusive with Joy-Con 2.
        if (index == 1) {
            mode = Pointer;
        }
    });
    pointer->addRow(Label("Send left click to", "클릭 전달"), click_mode);
    hide_idle->setObjectName(QStringLiteral("hideInactiveMouse"));
    hide_idle->setText(Label("Hide the cursor after 2.5 seconds of inactivity",
                             "2.5초 동안 움직이지 않으면 커서 숨김"));
    hide_idle->setChecked(UISettings::values.hide_mouse.GetValue());
    pointer->addRow(hide_idle);
    pointer->addRow(
        Note(Label("Connecting a native mouse disables touch emulation from left clicks.",
                   "일반 마우스를 연결하면 왼쪽 클릭의 터치 전달이 꺼집니다.")));
    layout->addWidget(pointer_controls);

    auto* panning = new QFormLayout(panning_controls);
    panning->addRow(Label("Toggle for this session", "현재 세션에서 전환"),
                    new QLabel(Shortcut("Toggle Mouse Panning")));
    sensitivity_x = AddSlider(panning, Label("Horizontal sensitivity", "가로 감도"),
                              Settings::values.mouse_panning_x_sensitivity);
    sensitivity_y = AddSlider(panning, Label("Vertical sensitivity", "세로 감도"),
                              Settings::values.mouse_panning_y_sensitivity);
    panning->addRow(Note(Label("Panning turns off when the game stops. Adjust deadzone and return "
                               "strength under Input & Shortcuts.",
                               "게임 종료 시 패닝은 꺼집니다. 데드존과 복귀 강도는 고급 설정의 "
                               "입력 · 단축키에서 조절합니다.")));
    layout->addWidget(panning_controls);

    auto* details = new QFormLayout(advanced);
    deadzone = AddSlider(details, Label("Deadzone compensation", "데드존 보정"),
                         Settings::values.mouse_panning_deadzone_counterweight);
    decay = AddSlider(details, Label("Return strength", "스틱 복귀 강도"),
                      Settings::values.mouse_panning_decay_strength);
    minimum_decay = AddSlider(details, Label("Minimum return", "최소 복귀량"),
                              Settings::values.mouse_panning_min_decay);

    auto* joycon = new QFormLayout(joycon_controls);
    joycon->addRow(Label("Capture / release", "고정 · 해제"),
                   new QLabel(Shortcut("Toggle Joy-Con 2 Mouse Capture")));
    joycon->addRow(Label("Left click", "왼쪽 클릭"), new QLabel(QStringLiteral("1P  ·  ZR")));
    joycon->addRow(Label("Right click", "오른쪽 클릭"), new QLabel(QStringLiteral("1P  ·  R")));
    joycon->addRow(Label("Game input", "게임 입력"),
                   Note(system.IsPoweredOn() && system.HIDCore().IsNmouseInUse()
                            ? Label("Ready for manual capture", "수동 고정 대기")
                            : Label("Waiting for game initialization", "게임 초기화 대기 중")));
    joycon->addRow(Note(Label("After applying, use the shortcut in the game window to capture the "
                              "pointer. Changing windows or pausing releases it.",
                              "적용 후 게임 창에서 단축키를 눌러 직접 고정하세요. 창을 전환하거나 "
                              "일시정지하면 고정이 풀립니다.")));
    layout->addWidget(joycon_controls);

    auto* test =
        new QGroupBox(Label("Test input without capture", "입력 테스트 · 실제 고정 없음"), this);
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
    test_area->setText(Label("Move the mouse or click here", "여기에서 움직이거나 클릭하세요"));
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
                                                            : Label("Left click", "왼쪽 클릭"));
        } else if (mouse->buttons() & Qt::RightButton) {
            test_area->setText(modes->checkedId() == JoyCon ? QStringLiteral("1P  ·  R")
                                                            : Label("Right click", "오른쪽 클릭"));
        } else {
            test_area->setText(QStringLiteral("X  %1       Y  %2")
                                   .arg(qRound(mouse->position().x()))
                                   .arg(qRound(mouse->position().y())));
        }
        return true;
    }
    return QWidget::eventFilter(watched, event);
}
