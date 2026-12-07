// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <QWidget>

class QLabel;

enum class Nxn1xGoModePresentation { Hidden, Playing };

constexpr Nxn1xGoModePresentation SelectNxn1xGoModePresentation(bool enabled, bool game_running,
                                                             bool compact, bool suspended,
                                                             bool fault) {
    if (!enabled || !game_running || suspended || fault) return Nxn1xGoModePresentation::Hidden;
    return compact ? Nxn1xGoModePresentation::Playing : Nxn1xGoModePresentation::Hidden;
}

// Static Qt raster widgets only. This view does not own a timer or a game surface.
class Nxn1xGoModeView final : public QWidget {
public:
    enum class Style { PlayingScreen, PairingIdle };
    explicit Nxn1xGoModeView(Style style, QWidget* parent = nullptr);
    void SetWaitingConnected(bool connected);

private:
    QLabel* status{};
};
