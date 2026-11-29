#pragma once

// Конвейер mir.pipeline через встроенный интерпретатор.
//
// Один объект Pipeline на окно: после разбора ролика он держит в памяти
// ноты каналов и сетку долей, и пересборка (rebuild) идёт секунды (F-32).

#include "Backend.h"

#include <memory>

namespace mir {

class PythonBackend : public Backend {
public:
    // outputDir — папка сеанса: промежуточные файлы и готовые ноты.
    explicit PythonBackend(QString outputDir);
    ~PythonBackend() override;

    PipelineOutcome run(const QString& source, const PipelineOptions& options,
                        const ProgressFn& progress, const CancelFn& cancel) override;
    PipelineOutcome rebuild(const PipelineOptions& options, const ProgressFn& progress,
                            const CancelFn& cancel) override;
    QVariantList keyChoices() override;
    QStringList meterChoices() override;
    QVariantMap toolStatus(const PipelineOptions& options) override;
    qint64 clearCache(const QString& cacheDir) override;

private:
    struct State;
    PipelineOutcome call(const char* method, const QString* source, const PipelineOptions& options,
                         const ProgressFn& progress, const CancelFn& cancel);

    QString outputDir_;
    std::unique_ptr<State> state_;
};

}  // namespace mir
