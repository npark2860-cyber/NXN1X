// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <QWidget>

class QButtonGroup;
class QCheckBox;
class QLabel;
class QPushButton;
class FrameRateRail;

// Both handles edit the same output target. A second, independent input rate
// would be misleading: the NVN producer only requests half the DLSS-G target.
class FrameTargetWidget final : public QWidget {
    Q_OBJECT

public:
    explicit FrameTargetWidget(bool global, bool running, QWidget* parent);

    void Load(int target, int global_target, bool inherited);
    void SetSource(int source, const QString& name);
    void SetSwitch2(bool value);
    void SetNvnPath(bool value);
    int Target() const;
    bool Inherited() const;
    bool HasConflict() const;

signals:
    void TargetChanged();
    void SourceClicked();

private:
    void SelectTarget(int rate);
    void Refresh();

    const bool global;
    const bool running;
    bool switch2{};
    bool nvn{};
    int source{};
    int target{-1};
    int global_target{-1};
    int last_fixed{60};
    QWidget* controls{};
    QButtonGroup* modes{};
    QButtonGroup* presets{};
    QCheckBox* inherit{};
    QPushButton* source_link{};
    QLabel* original_title{};
    QLabel* original_rate{};
    QLabel* output_rate{};
    QLabel* multiplier{};
    QLabel* note{};
    FrameRateRail* rail{};
};
