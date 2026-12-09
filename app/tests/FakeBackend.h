#pragma once

// Поддельный конвейер для тестов окна: без Python, мгновенно и с заранее
// известным итогом. Сценарий задаётся полями: ошибка, отмена, файлы.

#include "Backend.h"

#include <QMutex>
#include <QThread>

#include <atomic>

namespace mir {

class FakeBackend : public Backend {
public:
    enum class Mode { Ok, Error, WaitForCancel };

    Mode mode = Mode::Ok;
    QString pdf;  // путь к настоящему PDF для предпросмотра
    QString folder = QStringLiteral("/tmp");
    std::atomic<int> runs{0};
    std::atomic<int> rebuilds{0};

    PipelineOptions lastOptions() const {
        QMutexLocker lock(&mutex_);
        return last_;
    }
    QString lastSource() const {
        QMutexLocker lock(&mutex_);
        return source_;
    }

    static QVariantMap summary(const QString& key, const QString& meter, const QString& pdf,
                               const QString& folder) {
        QVariantMap files;
        if (!pdf.isEmpty()) files.insert(QStringLiteral("pdf"), pdf);
        files.insert(QStringLiteral("midi"), folder + QStringLiteral("/Лунная соната.mid"));
        files.insert(QStringLiteral("musicxml"), folder + QStringLiteral("/Лунная соната.musicxml"));
        return {
            {QStringLiteral("title"), QStringLiteral("Лунная соната")},
            {QStringLiteral("key"), key},
            {QStringLiteral("key_ru"), QStringLiteral("до-диез минор")},
            {QStringLiteral("meter"), meter},
            {QStringLiteral("meter_alternatives"), QStringList{QStringLiteral("12/8")}},
            {QStringLiteral("compound"), false},
            {QStringLiteral("bpm"), 54.0},
            {QStringLiteral("measures"), 69},
            {QStringLiteral("notes"), 1144},
            {QStringLiteral("agreement"), 0.988},
            {QStringLiteral("notes_confirmed"), 1130},
            {QStringLiteral("notes_video_only"), 11},
            {QStringLiteral("notes_audio_only"), 3},
            {QStringLiteral("has_video"), true},
            {QStringLiteral("warnings"),
             QVariantList{QStringLiteral("Октава клавиатуры определена по звуку")}},
            {QStringLiteral("files"), files},
        };
    }

    PipelineOutcome run(const QString& source, const PipelineOptions& options,
                        const ProgressFn& progress, const CancelFn& cancel) override {
        ++runs;
        {
            QMutexLocker lock(&mutex_);
            last_ = options;
            source_ = source;
        }
        return play(progress, cancel, false, options);
    }

    PipelineOutcome rebuild(const PipelineOptions& options, const ProgressFn& progress,
                            const CancelFn& cancel) override {
        ++rebuilds;
        {
            QMutexLocker lock(&mutex_);
            last_ = options;
        }
        return play(progress, cancel, true, options);
    }

    QVariantList keyChoices() override {
        return {
            QVariantMap{{QStringLiteral("key"), QStringLiteral("C major")},
                        {QStringLiteral("key_ru"), QStringLiteral("до мажор")},
                        {QStringLiteral("signature_ru"), QStringLiteral("без знаков")}},
            QVariantMap{{QStringLiteral("key"), QStringLiteral("E major")},
                        {QStringLiteral("key_ru"), QStringLiteral("ми мажор")},
                        {QStringLiteral("signature_ru"), QStringLiteral("4 диеза")}},
            QVariantMap{{QStringLiteral("key"), QStringLiteral("C# minor")},
                        {QStringLiteral("key_ru"), QStringLiteral("до-диез минор")},
                        {QStringLiteral("signature_ru"), QStringLiteral("4 диеза")}},
        };
    }

    QStringList meterChoices() override {
        return {QStringLiteral("3/4"), QStringLiteral("4/4"), QStringLiteral("12/8")};
    }

    // Что «нашлось» на компьютере; тест может поменять любое поле.
    QVariantMap tools = {{QStringLiteral("ffmpeg"), QStringLiteral("/usr/bin/ffmpeg")},
                         {QStringLiteral("musescore"), QString()},
                         {QStringLiteral("transcription"), QString()},
                         {QStringLiteral("model"), true},
                         {QStringLiteral("youtube"), QString()},
                         {QStringLiteral("yt_dlp"), QStringLiteral("2026.11.23")},
                         {QStringLiteral("js_runtime"), QStringLiteral("/usr/bin/deno")}};

    QVariantMap toolStatus(const PipelineOptions&) override { return tools; }

    qint64 clearCache(const QString&) override { return 0; }

private:
    PipelineOutcome play(const ProgressFn& progress, const CancelFn& cancel, bool rebuild,
                         const PipelineOptions& options) {
        const Stage stages[] = {Stage::Download, Stage::Demux,    Stage::Vision, Stage::Audio,
                                Stage::Fusion,   Stage::Notation, Stage::Export};
        PipelineOutcome outcome;
        for (Stage stage : stages) {
            if (rebuild && stage < Stage::Fusion) continue;
            progress(stage, 0.0);
            if (mode == Mode::WaitForCancel && stage == Stage::Vision) {
                while (!cancel()) QThread::msleep(5);
                outcome.cancelled = true;
                outcome.message = QStringLiteral("Обработка отменена");
                return outcome;
            }
            progress(stage, 1.0);
        }
        if (mode == Mode::Error) {
            outcome.message = QStringLiteral("Не удалось загрузить видео");
            outcome.details = QStringLiteral("DownloadError: HTTP 403");
            return outcome;
        }
        outcome.ok = true;
        const QString key = options.key.isEmpty() ? QStringLiteral("C# minor") : options.key;
        const QString meter = options.meter.isEmpty() ? QStringLiteral("4/4") : options.meter;
        outcome.summary = summary(key, meter, pdf, folder);
        return outcome;
    }

    mutable QMutex mutex_;
    PipelineOptions last_;
    QString source_;
};

}  // namespace mir
