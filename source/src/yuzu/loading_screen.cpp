// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <limits>
#include <QBuffer>
#include <QFontDatabase>
#include <QGraphicsOpacityEffect>
#include <QImage>
#include <QPropertyAnimation>
#include <QResizeEvent>
#include <QStyle>
#include <QTime>
#include "core/frontend/framebuffer_layout.h"
#include "core/loader/loader.h"
#include "ui_loading_screen.h"
#include "video_core/rasterizer_interface.h"
#include "yuzu/loading_screen.h"
#include "yuzu/util/util.h"

#ifndef YUZU_QT_MOVIE_MISSING
#include <QMovie>
#endif
#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

bool MotionEnabled(const QWidget* widget) {
#ifdef Q_OS_WIN
    BOOL enabled = TRUE;
    if (SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &enabled, 0) && !enabled) {
        return false;
    }
#endif
    return widget->style()->styleHint(QStyle::SH_Widget_Animate, nullptr, widget) &&
           widget->style()->styleHint(QStyle::SH_Widget_Animation_Duration, nullptr, widget) > 0;
}

QSize CornerArtSize(QSize size) {
    constexpr QSize bounds{120, 42};
    return size.width() > bounds.width() || size.height() > bounds.height()
               ? size.scaled(bounds, Qt::KeepAspectRatio)
               : size;
}

void SetCornerArt(QLabel* label, const std::vector<u8>& buffer) {
    const QPixmap pixmap = QPixmap::fromImage(QImage::fromData(QByteArrayView(buffer)));
    if (!pixmap.isNull()) {
        label->setPixmap(pixmap.scaled(CornerArtSize(pixmap.size()), Qt::KeepAspectRatio,
                                       Qt::SmoothTransformation));
        label->show();
    }
}

} // namespace

LoadingScreen::LoadingScreen(QWidget* parent)
    : QWidget(parent), ui(std::make_unique<Ui::LoadingScreen>()),
      previous_stage(VideoCore::LoadCallbackStage::Complete) {
    ui->setupUi(this);
    setAttribute(Qt::WA_StyledBackground);
    setMinimumSize(Layout::MinimumSize::Width, Layout::MinimumSize::Height);
    auto policy = ui->progress_bar->sizePolicy();
    policy.setRetainSizeWhenHidden(true);
    ui->progress_bar->setSizePolicy(policy);

    // Composite the scene only during the short handoff to the first game frame.
    opacity_effect = new QGraphicsOpacityEffect(this);
    opacity_effect->setOpacity(1);
    opacity_effect->setEnabled(false);
    ui->fade_parent->setGraphicsEffect(opacity_effect);
    fadeout_animation = std::make_unique<QPropertyAnimation>(opacity_effect, "opacity");
    fadeout_animation->setStartValue(1.0);
    fadeout_animation->setEndValue(0.0);
    fadeout_animation->setEasingCurve(QEasingCurve::InQuad);
    connect(fadeout_animation.get(), &QPropertyAnimation::finished, this, [this] {
        hide();
        emit Hidden();
    });
    connect(this, &LoadingScreen::LoadProgress, this, &LoadingScreen::OnLoadProgress,
            Qt::QueuedConnection);
    qRegisterMetaType<VideoCore::LoadCallbackStage>();
}

LoadingScreen::~LoadingScreen() = default;

void LoadingScreen::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    constexpr int status_gap = 16;
    const int top = LoadingArtwork::WordmarkBottom(event->size()) + status_gap;
    ui->scene_layout->setRowStretch(0, top);
    ui->scene_layout->setRowStretch(1, std::max(1, event->size().height() - top));
}

void LoadingScreen::Prepare(Loader::AppLoader& loader) {
    Clear();
    static const QStringList status_families = [] {
        // The Std family covers Latin and numbers. Supply the matching Korean glyphs locally.
        QStringList families{GetPretendardFamily()};
        const int id =
            QFontDatabase::addApplicationFont(QStringLiteral(":/fonts/LoadingHangul-Medium.otf"));
        if (id >= 0) {
            families.append(QFontDatabase::applicationFontFamilies(id));
        }
        return families;
    }();
    QFont status_font{status_families};
    status_font.setWeight(QFont::Medium);
    status_font.setPixelSize(14);
    ui->stage->setFont(status_font);
    status_font.setPixelSize(12);
    ui->value->setFont(status_font);
    animate = MotionEnabled(this);
    ui->artwork->Begin(animate);
    std::vector<u8> buffer;
    if (loader.ReadBanner(buffer) == Loader::ResultStatus::Success && !buffer.empty()) {
#ifndef YUZU_QT_MOVIE_MISSING
        if (animate) {
            backing_buf = std::make_unique<QBuffer>();
            backing_buf->setData(reinterpret_cast<const char*>(buffer.data()),
                                 static_cast<qsizetype>(buffer.size()));
            backing_buf->open(QIODevice::ReadOnly);
            animation = std::make_unique<QMovie>(backing_buf.get());
            if (animation->jumpToFrame(0)) {
                animation->setScaledSize(CornerArtSize(animation->currentPixmap().size()));
                ui->banner->setMovie(animation.get());
                ui->banner->show();
                animation->start();
            }
        }
#endif
        if (ui->banner->isHidden()) {
            SetCornerArt(ui->banner, buffer);
        }
    }
    buffer.clear();
    if (loader.ReadLogo(buffer) == Loader::ResultStatus::Success && !buffer.empty()) {
        SetCornerArt(ui->logo, buffer);
    }

    slow_shader_compile_start = false;
    OnLoadProgress(VideoCore::LoadCallbackStage::Prepare, 0, 0);
}

void LoadingScreen::OnLoadComplete() {
    opacity_effect->setEnabled(animate);
    fadeout_animation->setDuration(animate ? 180 : 0);
    fadeout_animation->start();
}

void LoadingScreen::OnLoadProgress(VideoCore::LoadCallbackStage stage, std::size_t value,
                                   std::size_t total) {
    using Stage = VideoCore::LoadCallbackStage;
    using namespace std::chrono;
    const auto now = steady_clock::now();
    if (stage != previous_stage) {
        slow_shader_compile_start = false;
        previous_time = now;
        previous_stage = stage;
    }

    const bool has_count = (stage == Stage::Build || stage == Stage::Warm) && total > 0;
    QString estimate;
    if (has_count) {
        value = std::min(value, total);
        ui->stage->setText(tr("Loading Shaders %1 / %2").arg(value).arg(total));
        const int maximum =
            static_cast<int>(std::min<std::size_t>(total, std::numeric_limits<int>::max()));
        ui->progress_bar->setRange(0, maximum);
        ui->progress_bar->setValue(
            total == static_cast<std::size_t>(maximum)
                ? static_cast<int>(value)
                : static_cast<int>(static_cast<double>(value) / total * maximum));

        if (now - previous_time > milliseconds{50} || slow_shader_compile_start) {
            if (!slow_shader_compile_start || value < slow_shader_first_value) {
                slow_shader_start = now;
                slow_shader_first_value = value;
                slow_shader_compile_start = true;
            }
            const auto elapsed = now - slow_shader_start;
            if (elapsed > seconds{1} && value > slow_shader_first_value && value < total) {
                const double remaining = duration<double>(elapsed).count() * (total - value) /
                                         (value - slow_shader_first_value);
                const int seconds_left = static_cast<int>(std::min(remaining + 1, 86399.0));
                estimate = tr("Estimated Time %1")
                               .arg(QTime(0, 0)
                                        .addSecs(seconds_left)
                                        .toString(seconds_left >= 3600 ? QStringLiteral("hh:mm:ss")
                                                                       : QStringLiteral("mm:ss")));
            }
        }
    } else {
        ui->stage->setText(stage == Stage::Complete ? tr("Launching...") : tr("Loading..."));
        ui->progress_bar->setRange(0, 0);
    }
    ui->progress_bar->setVisible(has_count || animate);
    ui->value->setText(estimate);
    previous_time = now;
}

void LoadingScreen::Clear() {
    fadeout_animation->stop();
    opacity_effect->setEnabled(false);
    opacity_effect->setOpacity(1);
    ui->logo->clear();
    ui->logo->hide();
    ui->banner->clear();
    ui->banner->hide();
#ifndef YUZU_QT_MOVIE_MISSING
    animation.reset();
    backing_buf.reset();
#endif
}
