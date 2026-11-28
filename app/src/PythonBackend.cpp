#include "PythonBackend.h"

#include "PythonConvert.h"

namespace pyb = pybind11;

namespace mir {

// Питоновские объекты прячутся за указателем: заголовок не тянет pybind11,
// а уничтожение проходит под GIL (см. деструктор).
struct PythonBackend::State {
    pyb::object pipeline;
};

PythonBackend::PythonBackend(QString outputDir)
    : outputDir_(std::move(outputDir)), state_(std::make_unique<State>()) {}

PythonBackend::~PythonBackend() {
    pyb::gil_scoped_acquire gil;
    state_.reset();
}

PipelineOutcome PythonBackend::call(const char* method, const QString* source,
                                    const PipelineOptions& options, const ProgressFn& progress,
                                    const CancelFn& cancel) {
    PipelineOutcome outcome;
    pyb::gil_scoped_acquire gil;
    try {
        pyb::module_ pipeline = pyb::module_::import("mir.pipeline");
        if (!state_->pipeline) {
            state_->pipeline = pipeline.attr("Pipeline")(
                pyb::module_::import("pathlib").attr("Path")(py::str(outputDir_)));
        }
        const pyb::object opts =
            pipeline.attr("Options").attr("from_mapping")(py::fromVariant(options.toMap()));
        // Колбэки зовутся из Python в этом же потоке, под тем же GIL.
        const pyb::cpp_function onProgress([&progress](const pyb::object& stage, double fraction) {
            if (progress) progress(stageFromString(py::qstring(stage)), fraction);
        });
        const pyb::cpp_function isCancelled([&cancel]() { return cancel && cancel(); });
        pyb::object result;
        if (source != nullptr) {
            result = state_->pipeline.attr(method)(py::str(*source), opts, onProgress, isCancelled);
        } else {
            result = state_->pipeline.attr(method)(opts, onProgress, isCancelled);
        }
        outcome.summary = py::toVariant(result.attr("summary")()).toMap();
        outcome.ok = true;
    } catch (pyb::error_already_set& error) {
        const py::ErrorText text = py::describe(error);
        outcome.cancelled = text.cancelled;
        outcome.message = text.message;
        outcome.details = text.details;
    } catch (const std::exception& error) {
        outcome.message = QString::fromUtf8(error.what());
        outcome.details = outcome.message;
    }
    return outcome;
}

PipelineOutcome PythonBackend::run(const QString& source, const PipelineOptions& options,
                                   const ProgressFn& progress, const CancelFn& cancel) {
    return call("run", &source, options, progress, cancel);
}

PipelineOutcome PythonBackend::rebuild(const PipelineOptions& options, const ProgressFn& progress,
                                       const CancelFn& cancel) {
    return call("rebuild", nullptr, options, progress, cancel);
}

QVariantList PythonBackend::keyChoices() {
    pyb::gil_scoped_acquire gil;
    try {
        return py::toVariant(pyb::module_::import("mir.pipeline").attr("key_choices")()).toList();
    } catch (pyb::error_already_set&) {
        return {};
    }
}

QStringList PythonBackend::meterChoices() {
    pyb::gil_scoped_acquire gil;
    QStringList meters;
    try {
        const QVariantList list =
            py::toVariant(pyb::module_::import("mir.pipeline").attr("meter_choices")()).toList();
        for (const QVariant& meter : list) meters << meter.toString();
    } catch (pyb::error_already_set&) {
    }
    return meters;
}

QVariantMap PythonBackend::toolStatus(const PipelineOptions& options) {
    pyb::gil_scoped_acquire gil;
    try {
        pyb::module_ pipeline = pyb::module_::import("mir.pipeline");
        const pyb::object opts =
            pipeline.attr("Options").attr("from_mapping")(py::fromVariant(options.toMap()));
        return py::toVariant(pipeline.attr("tool_status")(opts)).toMap();
    } catch (pyb::error_already_set& error) {
        QVariantMap status;
        status.insert(QStringLiteral("error"), py::describe(error).message);
        return status;
    }
}

qint64 PythonBackend::clearCache(const QString& cacheDir) {
    pyb::gil_scoped_acquire gil;
    try {
        return pyb::module_::import("mir.app_runtime")
            .attr("clear_cache")(py::str(cacheDir))
            .cast<qint64>();
    } catch (pyb::error_already_set&) {
        return -1;
    }
}

}  // namespace mir
