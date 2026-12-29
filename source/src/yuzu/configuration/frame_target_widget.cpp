// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

#include <QButtonGroup>
#include <QCheckBox>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLocale>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSlider>
#include <QVBoxLayout>
#include <QVariant>
#include <QWheelEvent>

#include "yuzu/configuration/frame_target_widget.h"

namespace {
constexpr std::array OutputRates{30, 60, 90, 120};
constexpr int OpticalOnly = 2;
constexpr int Off = 0;
constexpr int Auto = 1;
constexpr int Fixed = 2;

QColor RateColor(const QWidget& widget, bool original) {
    const auto& palette = widget.palette();
    if (!widget.isEnabled()) {
        return palette.color(QPalette::Disabled, QPalette::WindowText);
    }
    const bool dark = palette.color(QPalette::Window).lightness() < 128;
    if (original) {
        return dark ? QColor{0x85, 0xb5, 0xff} : QColor{0x25, 0x5d, 0xcc};
    }
    return dark ? QColor{0x51, 0xd9, 0xbf} : QColor{0x00, 0x74, 0x67};
}

// Real sliders give each thumb its own tab stop, arrow keys and accessible FPS
// range. The rail handles pointer input so a drag never switches thumbs.
class RateHandle final : public QSlider {
public:
    explicit RateHandle(bool original_, QWidget* parent)
        : QSlider(Qt::Horizontal, parent), original{original_} {
        const int step = original ? 15 : 30;
        setRange(step, step * 4);
        setSingleStep(step);
        setPageStep(step);
        setFocusPolicy(Qt::StrongFocus);
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setFixedSize(32, 32);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.translate(width() / 2, height() / 2);
        const auto color = RateColor(*this, original);
        if (hasFocus()) {
            p.setPen(QPen(color, 2));
            p.drawEllipse(QPoint{}, 14, 14);
        }
        p.setBrush(color);
        p.setPen(QPen(palette().color(QPalette::Window), 2));
        if (original) {
            p.drawEllipse(QPoint{}, 10, 10);
        } else {
            p.rotate(45);
            p.drawRoundedRect(QRect{-8, -8, 16, 16}, 3, 3);
        }
    }

    void wheelEvent(QWheelEvent* event) override {
        event->ignore();
    }

private:
    const bool original;
};
} // namespace

class FrameRateRail final : public QWidget {
public:
    explicit FrameRateRail(QWidget* parent, const std::function<void(int)>& select)
        : QWidget(parent), original{new RateHandle(true, this)},
          output{new RateHandle(false, this)} {
        setMinimumWidth(250);
        setFixedHeight(36 + fontMetrics().height());
        original->setObjectName(QStringLiteral("dlssConditionalOriginal"));
        output->setObjectName(QStringLiteral("dlssOutputTarget"));
        connect(original, &QSlider::valueChanged, this, [select](int fps) { select(fps * 2); });
        connect(output, &QSlider::valueChanged, this, select);
    }

    void SetRates(int fps, bool paired) {
        const QSignalBlocker block_original(original);
        const QSignalBlocker block_output(output);
        original->setVisible(paired);
        original->setValue(fps / 2);
        output->setValue(fps);
        PositionHandles();
        update();
    }

    QSlider* Original() const {
        return original;
    }

    QSlider* Output() const {
        return output;
    }

protected:
    void resizeEvent(QResizeEvent*) override {
        PositionHandles();
    }

    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.setPen(QPen(palette().color(QPalette::Mid), 5, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(X(15), 16, X(120), 16);
        if (!original->isHidden()) {
            const int a = X(original->value()), b = X(output->value());
            QLinearGradient gradient(a, 0, b, 0);
            gradient.setColorAt(0, RateColor(*this, true));
            gradient.setColorAt(1, RateColor(*this, false));
            p.setPen(QPen(QBrush(gradient), 5));
            p.drawLine(a, 16, b, 16);
        }
        for (int fps : {15, 30, 45, 60, 90, 120}) {
            const bool selected =
                fps == output->value() || (!original->isHidden() && fps == original->value());
            auto f = font();
            f.setBold(selected);
            p.setFont(f);
            p.setPen(palette().color(QPalette::WindowText));
            p.drawText(QRect(X(fps) - 18, 32, 36, fontMetrics().height()), Qt::AlignCenter,
                       QString::number(fps));
        }
    }

    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() != Qt::LeftButton) {
            return;
        }
        const int x = event->position().toPoint().x();
        const bool use_original = !original->isHidden() && std::abs(x - X(original->value())) <
                                                               std::abs(x - X(output->value()));
        drag = use_original ? original : output;
        drag->setFocus(Qt::MouseFocusReason);
        MoveTo(x);
    }

    void mouseMoveEvent(QMouseEvent* event) override {
        if (drag && event->buttons().testFlag(Qt::LeftButton)) {
            MoveTo(event->position().toPoint().x());
        }
    }

    void mouseReleaseEvent(QMouseEvent*) override {
        drag = nullptr;
    }

private:
    static constexpr int Margin = 20;
    int X(int fps) const {
        return Margin + (fps - 15) * (width() - Margin * 2) / 105;
    }

    void PositionHandles() {
        for (auto* handle : {original, output}) {
            handle->move(X(handle->value()) - handle->width() / 2, 0);
        }
    }

    void MoveTo(int x) {
        const int step = drag->singleStep();
        const double value = 15.0 + 105.0 * (x - Margin) / (width() - Margin * 2);
        drag->setValue(step * qRound(value / step));
    }

    RateHandle* original;
    RateHandle* output;
    RateHandle* drag{};
};

FrameTargetWidget::FrameTargetWidget(bool global_, bool running_, QWidget* parent)
    : QWidget(parent), global{global_}, running{running_} {
    const bool ko = QLocale::system().language() == QLocale::Korean;
    setObjectName(QStringLiteral("frameTargetPanel"));
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    controls = new QGroupBox(this);
    controls->setProperty("settingsSection", true);
    auto* layout = new QVBoxLayout(controls);
    layout->setContentsMargins(14, 9, 14, 12);
    root->addWidget(controls);

    auto* header = new QHBoxLayout;
    auto* title = new QLabel(ko ? QStringLiteral("프레임 보간") : tr("Frame generation"), controls);
    auto bold = font();
    bold.setBold(true);
    title->setFont(bold);
    header->addWidget(title);
    source_link = new QPushButton(controls);
    source_link->setObjectName(QStringLiteral("dlssSourceLink"));
    source_link->setFlat(true);
    source_link->setAutoDefault(false);
    connect(source_link, &QPushButton::clicked, this, &FrameTargetWidget::SourceClicked);
    header->addWidget(source_link);
    header->addStretch();
    const auto add_button = [this](QHBoxLayout* row, QButtonGroup* group, int id,
                                   const QString& text) {
        auto* button = new QPushButton(text, controls);
        button->setAutoDefault(false);
        button->setCheckable(true);
        button->setProperty("settingsChoice", true);
        group->addButton(button, id);
        row->addWidget(button, group == presets ? 1 : 0);
    };
    modes = new QButtonGroup(this);
    add_button(header, modes, Off, ko ? QStringLiteral("끔") : tr("Off"));
    add_button(header, modes, Auto, ko ? QStringLiteral("자동") : tr("Auto"));
    add_button(header, modes, Fixed, ko ? QStringLiteral("고정 목표") : tr("Fixed target"));
    layout->addLayout(header);
    inherit =
        new QCheckBox(ko ? QStringLiteral("전체 설정 상속") : tr("Use global settings"), controls);
    inherit->setObjectName(QStringLiteral("dlssInherit"));
    inherit->setVisible(!global);
    inherit->setEnabled(!running);
    layout->addWidget(inherit);

    auto* values = new QGridLayout;
    values->setColumnStretch(0, 1);
    values->setColumnStretch(2, 1);
    values->setVerticalSpacing(2);
    const auto make_label = [&](int row, int column) {
        auto* label = new QLabel(controls);
        label->setAlignment(Qt::AlignCenter);
        auto f = bold;
        if (row == 1) {
            f.setPointSizeF(std::max(15.0, f.pointSizeF() * 1.6));
        }
        label->setFont(f);
        auto colors = label->palette();
        colors.setColor(QPalette::WindowText, RateColor(*this, column == 0));
        label->setPalette(colors);
        values->addWidget(label, row, column);
        return label;
    };
    original_title = make_label(0, 0);
    original_rate = make_label(1, 0);
    auto* output_title = make_label(0, 2);
    output_title->setText(ko ? QStringLiteral("◆  출력 목표") : tr("◆  Output target"));
    output_rate = make_label(1, 2);
    multiplier = new QLabel(controls);
    multiplier->setAlignment(Qt::AlignCenter);
    values->addWidget(multiplier, 0, 1, 2, 1);
    layout->addLayout(values);
    rail = new FrameRateRail(controls, [this](int fps) { SelectTarget(fps); });
    rail->Original()->setAccessibleName(ko ? QStringLiteral("조건부 원본 상한 FPS")
                                           : tr("Conditional original FPS cap"));
    rail->Output()->setAccessibleName(ko ? QStringLiteral("보간 출력 목표 FPS")
                                         : tr("Frame generation target FPS"));
    layout->addWidget(rail);
    auto* rates = new QHBoxLayout;
    presets = new QButtonGroup(this);
    for (const auto fps : OutputRates) {
        add_button(rates, presets, fps, {});
    }
    layout->addLayout(rates);
    note = new QLabel(this);
    note->setProperty("settingsNote", true);
    note->setObjectName(QStringLiteral("dlssTargetNote"));
    note->setWordWrap(true);
    root->addWidget(note);

    connect(presets, &QButtonGroup::idClicked, this, &FrameTargetWidget::SelectTarget);
    connect(modes, &QButtonGroup::idClicked, this, [this](int mode) {
        if (mode == Fixed) {
            SelectTarget(source == OpticalOnly && !switch2 ? 120 : last_fixed);
        } else {
            SelectTarget(mode == Off ? -1 : 0);
        }
    });
    connect(inherit, &QCheckBox::clicked, this,
            [this](bool checked) { SelectTarget(checked ? global_target : target); });
}

void FrameTargetWidget::Load(int value, int global_value, bool inherited) {
    global_target = global_value;
    inherit->setChecked(inherited);
    target = value;
    if (value > 0) {
        last_fixed = value;
    }
    Refresh();
}

void FrameTargetWidget::SelectTarget(int rate) {
    target = rate;
    if (rate > 0) {
        last_fixed = rate;
    }
    Refresh();
    emit TargetChanged();
}

void FrameTargetWidget::SetSource(int value, const QString& name) {
    const auto text = name + QStringLiteral(" ›");
    if (source == value && source_link->text() == text) {
        return;
    }
    source = value;
    source_link->setText(text);
    Refresh();
}

void FrameTargetWidget::SetSwitch2(bool value) {
    switch2 = value;
    Refresh();
}

void FrameTargetWidget::SetNvnPath(bool value) {
    nvn = value;
    Refresh();
}

int FrameTargetWidget::Target() const {
    return target;
}

bool FrameTargetWidget::Inherited() const {
    return inherit->isChecked();
}

bool FrameTargetWidget::HasConflict() const {
    return nvn && (global || !switch2) && source == OpticalOnly && target > 0 && target < 120;
}

void FrameTargetWidget::Refresh() {
    const bool ko = QLocale::system().language() == QLocale::Korean;
    controls->setVisible(nvn);
    if (!nvn) {
        note->setText(
            ko ? QStringLiteral(
                     "보간은 NCE · NVN · Vulkan에서 사용할 수 있습니다. 기존 설정은 유지됩니다.")
               : tr("Frame generation needs NCE, NVN and Vulkan. Your settings are kept."));
        return;
    }
    const bool optical = source == OpticalOnly;
    const bool paired = !optical && target > 0;
    const bool editable = !running && !Inherited();
    const bool fixed_target = target > 0;
    const bool limited = optical && !switch2;
    for (auto* button : modes->buttons()) {
        button->setEnabled(editable);
    }
    modes->button(target < 0 ? Off : fixed_target ? Fixed : Auto)->setChecked(true);
    source_link->setVisible(target >= 0);
    original_title->setText(
        paired ? (ko ? QStringLiteral("●  조건부 원본 상한") : tr("●  Conditional original cap"))
               : (ko ? QStringLiteral("원본 프레임") : tr("Original rate")));
    original_rate->setText(paired ? QStringLiteral("%1 FPS").arg(target / 2.0)
                                  : (ko ? QStringLiteral("게임 기준") : tr("Game rate")));
    multiplier->setText(paired ? (ko ? QStringLiteral("→  2배 연동") : tr("→  Linked 2×"))
                               : QStringLiteral("→"));
    output_rate->setText(fixed_target ? QStringLiteral("%1 FPS").arg(target)
                         : target < 0 ? (ko ? QStringLiteral("원본") : tr("Original"))
                                      : (ko ? QStringLiteral("주사율") : tr("Refresh rate")));
    // Preserve non-preset values read from older configurations until the user
    // explicitly selects a mode or preset. Do not silently round them to Auto.
    const bool regular = std::ranges::find(OutputRates, target) != OutputRates.end();
    rail->setVisible(regular);
    rail->setEnabled(editable && !limited);
    if (regular) {
        rail->SetRates(target, paired);
    }
    presets->setExclusive(false);
    for (const int fps : OutputRates) {
        auto* button = presets->button(fps);
        button->setVisible(fixed_target);
        button->setEnabled(editable && (!limited || fps == 120));
        button->setText(optical ? QStringLiteral("%1 FPS").arg(fps)
                                : QStringLiteral("%1 → %2").arg(fps / 2).arg(fps));
        button->setChecked(fps == target);
    }
    presets->setExclusive(true);

    QString help;
    if (target < 0) {
        help =
            ko ? QStringLiteral("앱의 프레임 생성을 끕니다. 게임 자체 보간은 유지될 수 있습니다.")
               : tr("App frame generation is off. The game may still generate its own frames.");
    } else if (HasConflict()) {
        help = ko ? QStringLiteral("Switch 1 광학 전용은 고정 목표 120 FPS와 원본 50 FPS 이상이 "
                                   "필요합니다. 보간 방식 또는 목표를 변경하세요.")
                  : tr("Switch 1 optical mode needs a fixed target of 120 FPS and at least 50 "
                       "original FPS. Change the source or target.");
    } else if (target == 0) {
        help = ko ? QStringLiteral("원본을 제한하지 않고 디스플레이 주사율을 목표로 합니다.")
                  : tr("Target the display refresh rate without capping original frames.");
    } else if (optical) {
        help = ko ? QStringLiteral("광학 보간은 원본 FPS를 제한하지 않습니다.")
                  : tr("Optical interpolation does not cap the original rate.");
    } else if (target == 30) {
        help = ko ? QStringLiteral("출력 30은 DLSS-G 준비 시 원본 상한이 15 FPS입니다. 원본 30을 "
                                   "원하면 30 → 60을 선택하세요.")
                  : tr("At 30 FPS output, DLSS-G may cap original frames at 15 FPS. Choose 30 → 60 "
                       "for a 30 FPS cap.");
    } else {
        help = ko ? QStringLiteral("DLSS-G 입력이 준비될 때만 원본 상한이 연동됩니다. 실제 출력은 "
                                   "게임과 주사율에 따라 달라집니다.")
                  : tr("The linked cap applies only with ready DLSS-G inputs. Actual FPS depends "
                       "on the game and refresh rate.");
    }
    if (limited && target >= 0 && !HasConflict()) {
        help += ko ? QStringLiteral(" Switch 1은 목표 120 FPS와 원본 50 FPS 이상이 필요합니다.")
                   : tr(" Switch 1 needs a 120 FPS target and at least 50 original FPS.");
    }
    if (running) {
        help += ko ? QStringLiteral(" 목표는 게임 실행 전에 변경할 수 있습니다.")
                   : tr(" Set the target before starting a game.");
    }
    note->setText(help);
}
