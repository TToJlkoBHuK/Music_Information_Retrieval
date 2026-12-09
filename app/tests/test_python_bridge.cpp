// Мост к Python: настоящий интерпретатор и пакет mir.
//
// Разбор ролика здесь не запускается — он проверен тестами Python
// (tests/integration/test_pipeline_synthetic.py). Проверяется граница:
// значения доходят в обе стороны, ошибки mir приходят с текстом для
// пользователя, отмена срабатывает, справочники на месте.

#include "PythonBackend.h"
#include "PythonConvert.h"
#include "PythonRuntime.h"

#include <QCoreApplication>
#include <QFileInfo>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QtTest>

using namespace mir;

class TestPythonBridge : public QObject {
    Q_OBJECT
private:
    std::unique_ptr<PythonRuntime> runtime_;
    std::unique_ptr<PythonBackend> backend_;
    QTemporaryDir dir_;
    QStringList log_;

private slots:
    void initTestCase() {
        QString error;
        const RuntimeLayout layout = RuntimeLayout::detect(QCoreApplication::applicationDirPath());
        runtime_ = PythonRuntime::start(layout, &error);
        QVERIFY2(runtime_ != nullptr, qPrintable(error));
        QVERIFY(!runtime_->version().isEmpty());
        const QString logFile = runtime_->prepare(
            dir_.filePath(QStringLiteral("logs")), [this](const QString& line) { log_ << line; },
            &error);
        QVERIFY2(!logFile.isEmpty(), qPrintable(error));
        backend_ = std::make_unique<PythonBackend>(dir_.filePath(QStringLiteral("session")));
    }

    void cleanupTestCase() {
        backend_.reset();
        runtime_.reset();
    }

    void keyChoices() {
        const QVariantList keys = backend_->keyChoices();
        QCOMPARE(keys.size(), 24);
        bool found = false;
        for (const QVariant& key : keys) {
            const QVariantMap map = key.toMap();
            if (map.value(QStringLiteral("key")).toString() == QStringLiteral("C# minor")) {
                QCOMPARE(map.value(QStringLiteral("key_ru")).toString(), QStringLiteral("до-диез минор"));
                found = true;
            }
        }
        QVERIFY(found);
        QVERIFY(backend_->meterChoices().contains(QStringLiteral("6/8")));
    }

    void toolStatus() {
        const QVariantMap status = backend_->toolStatus(PipelineOptions());
        for (const char* key :
             {"ffmpeg", "musescore", "transcription", "model", "youtube", "yt_dlp", "js_runtime"}) {
            QVERIFY2(status.contains(QString::fromLatin1(key)), key);
        }
    }

    void errorsComeWithAUserMessage() {
        const PipelineOutcome outcome =
            backend_->run(QStringLiteral("   "), PipelineOptions(), {}, {});
        QVERIFY(!outcome.ok);
        QVERIFY(!outcome.cancelled);
        QCOMPARE(outcome.message, QStringLiteral("Укажите ссылку на ролик или выберите файл"));
        QVERIFY(outcome.details.contains(QStringLiteral("MirError")));
    }

    void missingFileIsReported() {
        const PipelineOutcome outcome = backend_->run(
            dir_.filePath(QStringLiteral("нет такого файла.wav")), PipelineOptions(), {}, {});
        QVERIFY(!outcome.ok);
        QVERIFY2(outcome.message.contains(QStringLiteral("не найден")), qPrintable(outcome.message));
    }

    void wrongOptionIsReported() {
        PipelineOptions options;
        options.quantizeStrength = 5.0;  // вне 0..1: проверка конфигурации
        const PipelineOutcome outcome =
            backend_->run(QStringLiteral("https://youtu.be/abc"), options, {}, {});
        QVERIFY(!outcome.ok);
        QVERIFY2(outcome.message.contains(QStringLiteral("Настройки")), qPrintable(outcome.message));
    }

    void rebuildBeforeRun() {
        const PipelineOutcome outcome = backend_->rebuild(PipelineOptions(), {}, {});
        QVERIFY(!outcome.ok);
        QCOMPARE(outcome.message, QStringLiteral("Сначала распознайте ролик"));
    }

    void cancelBeforeTheFirstStep() {
        // Звуковой файл без нейросети — ошибка; но отмена проверяется раньше.
        const QString wav = dir_.filePath(QStringLiteral("a.wav"));
        QFile file(wav);
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write("RIFF");
        file.close();
        int calls = 0;
        const PipelineOutcome outcome = backend_->run(
            wav, PipelineOptions(), [&calls](Stage, double) { ++calls; }, []() { return true; });
        QVERIFY(!outcome.ok);
        QVERIFY(outcome.cancelled);
        QCOMPARE(calls, 0);
    }

    // Настоящий разбор собранного ролика: видео → ноты через мост целиком.
    // Нейросеть звука не нужна: без неё конвейер берёт ноты из видео.
    void realClipEndToEnd() {
        if (QStandardPaths::findExecutable(QStringLiteral("ffmpeg")).isEmpty()) {
            QSKIP("FFmpeg не установлен");
        }
        const QString clip = dir_.filePath(QStringLiteral("Этюд.mp4"));
        {
            pybind11::gil_scoped_acquire gil;
            try {
                pybind11::module_::import("tests.fixtures.clip").attr("make_clip")(py::str(clip));
            } catch (pybind11::error_already_set& error) {
                QFAIL(qPrintable(py::describe(error).details));
            }
        }
        QList<Stage> stages;
        PipelineOptions options;
        options.pdf = false;
        PipelineOutcome outcome = backend_->run(
            clip, options, [&stages](Stage stage, double) { stages << stage; }, []() { return false; });
        QVERIFY2(outcome.ok, qPrintable(outcome.details));
        QCOMPARE(outcome.summary.value(QStringLiteral("title")).toString(), QStringLiteral("Этюд"));
        QCOMPARE(outcome.summary.value(QStringLiteral("key")).toString(), QStringLiteral("C major"));
        QCOMPARE(outcome.summary.value(QStringLiteral("notes")).toInt(), 24);
        QVERIFY(QFileInfo::exists(outcome.file(QStringLiteral("musicxml"))));
        QVERIFY(QFileInfo::exists(outcome.file(QStringLiteral("midi"))));
        for (Stage stage : {Stage::Demux, Stage::Vision, Stage::Audio, Stage::Notation, Stage::Export}) {
            QVERIFY(stages.contains(stage));
        }

        options.key = QStringLiteral("A minor");
        options.meter = QStringLiteral("3/4");
        stages.clear();
        outcome = backend_->rebuild(
            options, [&stages](Stage stage, double) { stages << stage; }, []() { return false; });
        QVERIFY2(outcome.ok, qPrintable(outcome.details));
        QCOMPARE(outcome.summary.value(QStringLiteral("key_ru")).toString(), QStringLiteral("ля минор"));
        QCOMPARE(outcome.summary.value(QStringLiteral("meter")).toString(), QStringLiteral("3/4"));
        QVERIFY(!stages.contains(Stage::Vision));  // видео заново не разбиралось
    }
};

int main(int argc, char* argv[]) {
    QCoreApplication app(argc, argv);
    TestPythonBridge test;
    return QTest::qExec(&test, argc, argv);
}

#include "test_python_bridge.moc"
