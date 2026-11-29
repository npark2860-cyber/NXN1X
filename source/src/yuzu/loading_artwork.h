// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QPixmap>
#include <QVariantAnimation>
#include <QWidget>

class LoadingArtwork final : public QWidget {
public:
    explicit LoadingArtwork(QWidget* parent = nullptr);
    void Begin(bool animate);
    static int WordmarkBottom(QSize viewport);

protected:
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void paintEvent(QPaintEvent* event) override;

private:
    static QRectF MarkRect(QSize viewport);

    const QPixmap logo;
    QPixmap scaled_logo;
    QVariantAnimation reveal;
};
