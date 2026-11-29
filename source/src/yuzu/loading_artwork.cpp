// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <QPainter>
#include <QPainterPath>
#include "yuzu/loading_artwork.h"

namespace {

constexpr qreal EdgeX = 381.051177665153;
constexpr qreal Slope = 220.0 / EdgeX;
constexpr int RevealDuration = 1850;
constexpr qreal WordmarkTop = 1000;
constexpr qreal WordmarkHeight = 96;

qreal Phase(qreal time, qreal start, qreal finish) {
    const qreal t = std::clamp((time - start) / (finish - start), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

struct Contour {
    QPainterPath path;
    QColor color;
    qreal start;
    qreal finish;
};

// Unprojected letterforms from dist/nxn1x.svg, shared by the cube and its wordmark.
struct FaceLetters {
    QPolygonF n{{1000, 0}, {1000, 1000}, {720, 1000}, {280, 380}, {280, 1000},
                {0, 1000}, {0, 0},       {280, 0},    {720, 620}, {720, 0}};
    QPolygonF x{{0, 0},       {305, 0},    {500, 310}, {695, 0},    {1000, 0}, {660, 500},
                {1000, 1000}, {695, 1000}, {500, 690}, {305, 1000}, {0, 1000}, {340, 500}};
    QPolygonF one{{178.72941, 270}, {418.72941, 30},  {698.72941, 30}, {698.72941, 970},
                  {418.72941, 970}, {418.72941, 350}, {178.72941, 590}};
};

const FaceLetters& Letters() {
    static const FaceLetters letters;
    return letters;
}

QPainterPath Project(QTransform face, const QPolygonF& vertices) {
    face.translate(14, 14);
    face.scale(0.972, 0.972);
    QPainterPath path;
    path.addPolygon(face.map(vertices));
    path.closeSubpath();
    return path;
}

// The face coordinates and projection come from dist/nxn1x.svg. Start all three
// outer strokes at the shared front corner. The finished fill is the shipped CI.
const std::array<Contour, 4>& Contours() {
    static const QTransform top(EdgeX / 1000, 0.22, -EdgeX / 1000, 0.22, 512, 48);
    static const QTransform left(EdgeX / 1000, 0.22, 0, 0.44, 512 - EdgeX, 268);
    static const QTransform right(EdgeX / 1000, -0.22, 0, 0.44, 512, 488);
    static const std::array<Contour, 4> contours{{
        {Project(top, {{1000, 1000}, {0, 1000}, {0, 0}, {1000, 0}}), QColor(223, 232, 231), 0.0,
         0.48},
        {Project(left, Letters().n), QColor(181, 204, 217), 0.035, 0.61},
        {Project(right, Letters().x), QColor(166, 232, 84), 0.085, 0.69},
        {Project(top, Letters().one), QColor(237, 241, 237), 0.15, 0.52},
    }};
    return contours;
}

void DrawGuides(QPainter& painter, qreal time, qreal unit) {
    QRadialGradient grid(512, 450, 880);
    grid.setColorAt(0, QColor(165, 197, 169, 40));
    grid.setColorAt(0.66, QColor(165, 197, 169, 16));
    grid.setColorAt(1, Qt::transparent);
    painter.save();
    painter.setOpacity(1.0 - 0.65 * Phase(time, 0.48, 0.98));
    painter.setPen(QPen(QBrush(grid), 0.75 * unit));
    for (int i = -3; i <= 3; ++i) {
        const qreal y = 488 + i * 220;
        painter.drawLine(QPointF(512 - 900, y - 900 * Slope), QPointF(512 + 900, y + 900 * Slope));
        painter.drawLine(QPointF(512 - 900, y + 900 * Slope), QPointF(512 + 900, y - 900 * Slope));
    }
    painter.restore();
}

void DrawTrace(QPainter& painter, const Contour& contour, qreal time, qreal unit) {
    if (time < contour.start) {
        return;
    }
    const qreal fraction = Phase(time, contour.start, contour.finish);
    QPen pen(contour.color, 1.4 * unit, Qt::SolidLine, Qt::FlatCap, Qt::RoundJoin);
    if (fraction > 0.0) {
        if (fraction < 1.0) {
            const qreal length = contour.path.length() / pen.widthF();
            pen.setDashPattern({fraction * length, length + 1});
        }
        painter.strokePath(contour.path, pen);
    }
    if (fraction < 1.0) {
        const QPointF tip = contour.path.pointAtPercent(fraction);
        QColor glow = contour.color;
        glow.setAlpha(48);
        painter.setPen(Qt::NoPen);
        painter.setBrush(glow);
        painter.drawEllipse(tip, 4.0 * unit, 4.0 * unit);
        painter.setBrush(contour.color.lighter(115));
        painter.drawEllipse(tip, 1.65 * unit, 1.65 * unit);
    }
}

void DrawFill(QPainter& painter, const QPixmap& logo, qreal amount) {
    const QRectF view(0, 0, 1024, 1024);
    if (amount == 1.0) {
        painter.drawPixmap(view, logo, logo.rect());
        return;
    }

    // The sweep runs parallel to the cube edge. Clip its highlight to the ink,
    // including the transparent numeral on the top face.
    const qreal y = 40 + 900 * amount;
    const QLineF edge({0, y + 512 * Slope}, {1024, y - 512 * Slope});
    QPainterPath wipe;
    wipe.addPolygon({{0, -1024}, {1024, -1024}, edge.p2(), edge.p1()});
    painter.save();
    painter.setClipPath(wipe, Qt::IntersectClip);
    painter.drawPixmap(view, logo, logo.rect());
    static const QPainterPath ink = [] {
        QPainterPath result;
        for (const auto& contour : Contours()) {
            result.addPath(contour.path);
        }
        return result;
    }();
    painter.setClipPath(ink, Qt::IntersectClip);
    painter.setPen(QPen(QColor(225, 255, 201, 40), 26));
    painter.drawLine(edge);
    painter.setPen(QPen(QColor(235, 255, 221, 190), 5));
    painter.drawLine(edge);
    painter.restore();
}

void DrawWordmark(QPainter& painter) {
    struct Glyph {
        QPolygonF outline;
        QBrush brush;
    };
    static const auto wordmark = [] {
        const auto& letters = Letters();
        const QBrush green{QColor::fromRgb(0x86d600)};
        const QBrush gray{QColor::fromRgb(0x9c9c9c)};
        std::array<Glyph, 5> glyphs{{
            {letters.n, Qt::white},
            {letters.x, green},
            {letters.n, Qt::white},
            {letters.one, gray},
            {letters.x, green},
        }};

        constexpr qreal tracking = 130;
        qreal advance = 0;
        for (auto& glyph : glyphs) {
            const QRectF bounds = glyph.outline.boundingRect();
            glyph.outline.translate(advance - bounds.left(), 0);
            advance += bounds.width() + tracking;
        }
        const qreal center = (advance - tracking) / 2;
        for (auto& glyph : glyphs) {
            glyph.outline.translate(-center, 0);
        }
        return glyphs;
    }();

    painter.translate(512, WordmarkTop);
    painter.scale(WordmarkHeight / 1000, WordmarkHeight / 1000);
    painter.setPen(Qt::NoPen);
    for (const auto& glyph : wordmark) {
        painter.setBrush(glyph.brush);
        painter.drawPolygon(glyph.outline);
    }
}

} // namespace

LoadingArtwork::LoadingArtwork(QWidget* parent)
    : QWidget(parent), logo(QStringLiteral(":/img/nxn1x.png")), reveal(this) {
    setAccessibleName(QStringLiteral("NXN1X"));
    setAttribute(Qt::WA_OpaquePaintEvent);
    reveal.setDuration(RevealDuration);
    reveal.setStartValue(0.0);
    reveal.setEndValue(1.0);
    reveal.setCurrentTime(RevealDuration);
    connect(&reveal, &QVariantAnimation::valueChanged, this, [this] {
        const QRectF mark = MarkRect(size());
        const qreal side = mark.width();
        update(mark.adjusted(-side / 2, -side / 2, side / 2, side / 2).toAlignedRect());
    });
}

void LoadingArtwork::Begin(bool animate) {
    reveal.stop();
    reveal.setCurrentTime(animate ? 0 : RevealDuration);
    if (animate && isVisible()) {
        reveal.start();
    }
}

void LoadingArtwork::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    if (reveal.state() == QAbstractAnimation::Paused) {
        reveal.resume();
    } else if (reveal.currentTime() < RevealDuration) {
        reveal.start();
    }
}

void LoadingArtwork::hideEvent(QHideEvent* event) {
    if (reveal.state() == QAbstractAnimation::Running) {
        reveal.pause();
    }
    QWidget::hideEvent(event);
}

QRectF LoadingArtwork::MarkRect(QSize viewport) {
    const qreal side = std::min({viewport.height() * 0.46, viewport.width() * 0.50, 480.0});
    return {viewport.width() * 0.5 - side / 2, viewport.height() * 0.42 - side / 2, side, side};
}

int LoadingArtwork::WordmarkBottom(QSize viewport) {
    const QRectF mark = MarkRect(viewport);
    return qRound(mark.top() + mark.height() * (WordmarkTop + WordmarkHeight) / 1024.0);
}

void LoadingArtwork::paintEvent(QPaintEvent*) {
    const QRectF mark = MarkRect(size());
    if (mark.isEmpty()) {
        return;
    }
    const qreal time = reveal.currentValue().toReal();
    QPainter painter(this);
    painter.setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform);
    QRadialGradient field(mark.center(), std::max(width() * 0.55, height() * 0.85));
    field.setColorAt(0, QColor(25, 33, 33));
    field.setColorAt(0.60, QColor(15, 20, 22));
    field.setColorAt(1, QColor(9, 12, 14));
    painter.fillRect(rect(), field);

    painter.save();
    const qreal scale = mark.width() / 1024.0;
    painter.translate(mark.topLeft());
    painter.scale(scale, scale);
    DrawGuides(painter, time, 1.0 / scale);
    const qreal outline = 1.0 - Phase(time, 0.68, 0.95);
    if (outline > 0.0) {
        painter.setOpacity(outline);
        for (const auto& contour : Contours()) {
            DrawTrace(painter, contour, time, 1.0 / scale);
        }
    }
    painter.setOpacity(1);
    const qreal fill = Phase(time, 0.54, 0.96);
    if (fill > 0.0) {
        const int pixels = std::max(1, qRound(mark.width() * devicePixelRatioF()));
        if (scaled_logo.width() != pixels) {
            scaled_logo =
                logo.scaled(pixels, pixels, Qt::KeepAspectRatio, Qt::SmoothTransformation);
        }
        DrawFill(painter, scaled_logo, fill);
    }
    painter.setOpacity(Phase(time, 0.34, 0.76));
    DrawWordmark(painter);
    painter.restore();
}
