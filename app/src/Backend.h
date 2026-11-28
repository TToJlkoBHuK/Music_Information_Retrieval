#pragma once

// Граница между окном и конвейером.
//
// Окно знает только этот интерфейс, а не pybind11: так главное окно
// проверяется тестами с поддельным конвейером, без интерпретатора, а
// настоящая реализация (PythonBackend) живёт отдельно.

#include <QMetaType>
#include <QString>
#include <QStringList>
#include <QVariantList>
#include <QVariantMap>

#include <functional>

namespace mir {

// Этап конвейера — те же значения, что у mir.common.enums.Stage.
enum class Stage { Download, Demux, Vision, Audio, Fusion, Notation, Export, Unknown };

Stage stageFromString(const QString& name);

// Настройки разбора и сборки — то, что пользователь меняет в окне.
// Пустая строка и ноль — «автоматически» (как Options в mir/pipeline.py).
struct PipelineOptions {
    double bpm = 0.0;
    QString key;                     // латиницей: «C# minor»
    QString meter;                   // «4/4»
    double quantizeStrength = -1.0;  // 0..1; меньше нуля — из конфигурации
    QString proxyMode;               // auto, none, manual
    QString proxy;
    QString device;  // auto, cpu, cuda
    QString cacheDir;
    QString musescore;
    bool pdf = true;
    QString title;

    // Словарь для Options.from_mapping: только заданные поля.
    QVariantMap toMap() const;
};

// Итог одного вызова конвейера.
struct PipelineOutcome {
    bool ok = false;
    bool cancelled = false;
    QString message;   // для пользователя, по-русски (MirError.user_message)
    QString details;   // технический текст и traceback — в журнал и «Подробнее»
    QVariantMap summary;  // PipelineResult.summary()

    QString file(const QString& kind) const;  // pdf, midi, musicxml
    QStringList warnings() const;
};

using ProgressFn = std::function<void(Stage, double)>;
using CancelFn = std::function<bool()>;

class Backend {
public:
    virtual ~Backend() = default;

    // Полный разбор. Вызывается из рабочего потока.
    virtual PipelineOutcome run(const QString& source, const PipelineOptions& options,
                                const ProgressFn& progress, const CancelFn& cancel) = 0;

    // Пересборка нот разобранного ролика. Вызывается из рабочего потока.
    virtual PipelineOutcome rebuild(const PipelineOptions& options, const ProgressFn& progress,
                                    const CancelFn& cancel) = 0;

    // 24 тональности: {key, key_ru, signature_ru}.
    virtual QVariantList keyChoices() = 0;
    virtual QStringList meterChoices() = 0;

    // Что установлено: ffmpeg, musescore, transcription, model.
    virtual QVariantMap toolStatus(const PipelineOptions& options) = 0;

    // Удалить скачанные ролики; возвращает освобождённые байты или -1.
    virtual qint64 clearCache(const QString& cacheDir) = 0;
};

}  // namespace mir

Q_DECLARE_METATYPE(mir::PipelineOutcome)
Q_DECLARE_METATYPE(mir::PipelineOptions)
Q_DECLARE_METATYPE(mir::Stage)
