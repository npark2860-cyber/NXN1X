// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <QList>
#include <QString>
#include <QPair>

class ConfigureCpu;
class ConfigureGraphics;
class ConfigureGraphicsAdvanced;
class ConfigureHotkeys;
class ConfigureInput;
class ConfigurePointer;
class QDialog;
class QDialogButtonBox;
class QWidget;

// Existing configuration tabs keep ownership of their apply callbacks and state.
// The view moves their editors, never copies their values into a second settings store.
struct SettingsPages {
    ConfigureCpu& cpu;
    ConfigureGraphics& graphics;
    ConfigureGraphicsAdvanced& advanced;
    QWidget& system;
    QWidget& audio;
    QWidget& players;
    QDialogButtonBox& buttons;
    bool switch2;
    bool running;
    ConfigureInput* input{};
    ConfigureHotkeys* hotkeys{};
    ConfigurePointer* pointer{};
    QWidget* general{};
    QWidget* users{};
    QList<QPair<QString, QWidget*>> tools;
};

QWidget* BuildSettingsView(QDialog& dialog, const SettingsPages& pages);
