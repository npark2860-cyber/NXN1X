// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <QDialog>
#include <QString>
#include <QTimer>

class QCheckBox;
class QComboBox;
class QLabel;
class QPushButton;
class Nxn1xGoQrWidget;
namespace Nxn1xGoUi {
// Reads only the independent Go UI settings; an unconfigured install stays OFF.
void Initialize();
QString SettingsPath();
void SetGamePaused(bool paused);
}

class Nxn1xGoDialog final : public QDialog {
public:
    explicit Nxn1xGoDialog(QWidget* parent);
    ~Nxn1xGoDialog() override;
private:
    void RefreshAddresses();
    void RefreshStatus();
    bool ApplyEnabled(bool enabled);
    void ShowFailure(const QString& fallback);
    void SavePreferences();
    void ClearQr();
    QCheckBox* enabled{};
    QCheckBox* compact{};
    QComboBox* address{};
    QPushButton* pair{};
    QLabel* status{};
    QLabel* qr_hint{};
    Nxn1xGoQrWidget* qr{};
    QTimer status_timer;
    QTimer qr_timer;
};
