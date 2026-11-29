#pragma once

// Обработка в отдельном потоке (#41).
//
// Разбор ролика идёт минуты; в потоке окна оно бы замёрзло. Работник
// живёт в своём QThread, вызывает конвейер и сообщает о ходе сигналами —
// Qt доставляет их в поток окна очередью.
//
// Отмена — флаг, который конвейер опрашивает при каждом сообщении о
// прогрессе и прерывается исключением на ближайшем шаге. Остановить поток
// силой нельзя: интерпретатор Python остался бы в неопределённом состоянии.

#include "Backend.h"

#include <QObject>
#include <QThread>

#include <atomic>

namespace mir {

class PipelineWorker : public QObject {
    Q_OBJECT
public:
    explicit PipelineWorker(Backend* backend, QObject* parent = nullptr);

    // Потокобезопасно: вызывается из окна, пока работник занят.
    void requestCancel() { cancel_.store(true); }
    // Сброс флага — при постановке задачи, а не в её начале: иначе отмена,
    // нажатая раньше, чем работник взялся за задачу, потерялась бы.
    void resetCancel() { cancel_.store(false); }
    bool isBusy() const { return busy_.load(); }

public slots:
    void run(const QString& source, const mir::PipelineOptions& options);
    void rebuild(const mir::PipelineOptions& options);

signals:
    void started(bool rebuild);
    void progressChanged(mir::Stage stage, double fraction);
    void finished(const mir::PipelineOutcome& outcome, bool rebuild);

private:
    void execute(bool rebuild, const QString& source, const PipelineOptions& options);

    Backend* backend_;
    std::atomic<bool> cancel_{false};
    std::atomic<bool> busy_{false};
};

// Поток с работником: создаёт, запускает и корректно останавливает.
class PipelineThread : public QObject {
    Q_OBJECT
public:
    explicit PipelineThread(Backend* backend, QObject* parent = nullptr);
    ~PipelineThread() override;

    PipelineWorker* worker() const { return worker_; }

    // Поставить задачу в очередь работника (из потока окна).
    void run(const QString& source, const PipelineOptions& options);
    void rebuild(const PipelineOptions& options);

    // Дождаться конца текущей задачи и остановить поток.
    void stop();

private:
    QThread thread_;
    PipelineWorker* worker_;
};

}  // namespace mir
