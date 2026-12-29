// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QWidget>

namespace Core {
class System;
}

class QButtonGroup;
class QCheckBox;
class QComboBox;
class QLabel;
class QSlider;

class ConfigurePointer final : public QWidget {
public:
    explicit ConfigurePointer(Core::System& system, QWidget* parent);
    void SetSwitch2(bool switch2);
    void ApplyConfiguration();
    QWidget* AdvancedControls() const;

private:
    enum Mode { Pointer, Panning, JoyCon };
    void UpdateMode();

    QButtonGroup* modes;
    QWidget* pointer_controls;
    QWidget* panning_controls;
    QWidget* joycon_controls;
    QWidget* advanced;
    QComboBox* click_mode;
    QCheckBox* hide_idle;
    QSlider* sensitivity_x;
    QSlider* sensitivity_y;
    QSlider* deadzone;
    QSlider* decay;
    QSlider* minimum_decay;
    QLabel* test_area;
    Mode mode;
    bool switch2_view{};

    bool eventFilter(QObject* watched, QEvent* event) override;
};
