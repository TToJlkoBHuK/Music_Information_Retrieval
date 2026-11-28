#include "PipelineWorker.h"

#include <QMetaObject>

namespace mir {

PipelineWorker::PipelineWorker(Backend* backend, QObject* parent)
    : QObject(parent), backend_(backend) {}

void PipelineWorker::run(const QString& source, const PipelineOptions& options) {
    execute(false, source, options);
}

void PipelineWorker::rebuild(const PipelineOptions& options) {
    execute(true, QString(), options);
}

void PipelineWorker::execute(bool rebuild, const QString& source, const PipelineOptions& options) {
    busy_.store(true);
    emit started(rebuild);
    const ProgressFn progress = [this](Stage stage, double fraction) {
        emit progressChanged(stage, fraction);
    };
    const CancelFn cancel = [this]() { return cancel_.load(); };
    PipelineOutcome outcome = rebuild ? backend_->rebuild(options, progress, cancel)
                                      : backend_->run(source, options, progress, cancel);
    busy_.store(false);
    emit finished(outcome, rebuild);
}

PipelineThread::PipelineThread(Backend* backend, QObject* parent)
    : QObject(parent), worker_(new PipelineWorker(backend)) {
    qRegisterMetaType<mir::PipelineOutcome>();
    qRegisterMetaType<mir::PipelineOptions>();
    qRegisterMetaType<mir::Stage>();
    thread_.setObjectName(QStringLiteral("pipeline"));
    worker_->moveToThread(&thread_);
    connect(&thread_, &QThread::finished, worker_, &QObject::deleteLater);
    thread_.start();
}

PipelineThread::~PipelineThread() { stop(); }

void PipelineThread::run(const QString& source, const PipelineOptions& options) {
    worker_->resetCancel();
    QMetaObject::invokeMethod(
        worker_, [w = worker_, source, options]() { w->run(source, options); },
        Qt::QueuedConnection);
}

void PipelineThread::rebuild(const PipelineOptions& options) {
    worker_->resetCancel();
    QMetaObject::invokeMethod(
        worker_, [w = worker_, options]() { w->rebuild(options); }, Qt::QueuedConnection);
}

void PipelineThread::stop() {
    if (!thread_.isRunning()) return;
    worker_->requestCancel();
    thread_.quit();
    thread_.wait();
}

}  // namespace mir
