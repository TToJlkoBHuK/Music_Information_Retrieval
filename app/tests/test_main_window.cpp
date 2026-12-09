// Главное окно с поддельным конвейером: сценарий в три шага, пересборка с
// поправками, отмена, ошибка (#41, #42).

#include "FakeBackend.h"
#include "MainWindow.h"
#include "PdfPreview.h"
#include "ResultPanel.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QLineEdit>
#include <QPainter>
#include <QPdfWriter>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QWheelEvent>
#include <QtTest>

using namespace mir;

namespace {

constexpr int kTimeout = 5000;

template <typename T>
T* child(const QWidget& window, const char* name) {
    T* widget = window.findChild<T*>(QString::fromLatin1(name));
    if (widget == nullptr) qFatal("нет виджета %s", name);
    return widget;
}

QString bannerKind(const MainWindow& window) {
    QWidget* banner = child<QWidget>(window, "banner");
    return banner->isVisible() ? banner->property("kind").toString() : QString();
}

}  // namespace

class TestMainWindow : public QObject {
    Q_OBJECT
private:
    QTemporaryDir dir_;

    std::unique_ptr<AppSettings> settings() {
        return std::make_unique<AppSettings>(dir_.filePath(QStringLiteral("mir.ini")));
    }

    static bool runOnce(MainWindow& window) {
        QSignalSpy finished(&window, &MainWindow::processingFinished);
        child<QPushButton>(window, "startButton")->click();
        return finished.wait(kTimeout) && finished.first().first().toBool();
    }

private slots:
    void init() { QFile::remove(dir_.filePath(QStringLiteral("mir.ini"))); }

    void emptySourceAsksForALink() {
        FakeBackend backend;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        child<QPushButton>(window, "startButton")->click();
        QCOMPARE(bannerKind(window), QStringLiteral("warning"));
        QCOMPARE(backend.runs.load(), 0);
    }

    void linkToScore() {
        FakeBackend backend;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("  https://youtu.be/4Tr0otuiQuU  "));
        QVERIFY(runOnce(window));
        QCOMPARE(backend.runs.load(), 1);
        QCOMPARE(backend.lastSource(), QStringLiteral("https://youtu.be/4Tr0otuiQuU"));
        const PipelineOptions options = backend.lastOptions();
        QVERIFY(options.key.isEmpty());  // новый ролик — тональность определяется сама
        QCOMPARE(options.quantizeStrength, 0.7);
        QCOMPARE(child<QLabel>(window, "keyValue")->text(), QStringLiteral("до-диез минор"));
        QVERIFY(child<QLabel>(window, "agreementValue")->text().contains(QStringLiteral("99 %")));
        QVERIFY(child<QPushButton>(window, "rebuildButton")->isEnabled());
        QVERIFY(child<QPushButton>(window, "saveMidi")->isEnabled());
        // PDF нет — сохранить нечего, а предпросмотр объясняет почему.
        QVERIFY(!child<QPushButton>(window, "savePdf")->isEnabled());
        QVERIFY(child<QLabel>(window, "previewMessage")->text().contains(QStringLiteral("MuseScore")));
        QVERIFY(window.windowTitle().contains(QStringLiteral("Лунная соната")));
        QCOMPARE(bannerKind(window), QString());
    }

    void rebuildUsesCorrections() {
        FakeBackend backend;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QVERIFY(runOnce(window));

        auto* key = child<QComboBox>(window, "keyCombo");
        key->setCurrentIndex(key->findData(QStringLiteral("E major")));
        auto* meter = child<QComboBox>(window, "meterCombo");
        meter->setCurrentIndex(meter->findData(QStringLiteral("3/4")));
        child<QCheckBox>(window, "autoTempo")->setChecked(false);  // темп — вручную
        child<QDoubleSpinBox>(window, "tempoSpin")->setValue(100);

        QSignalSpy finished(&window, &MainWindow::processingFinished);
        child<QPushButton>(window, "rebuildButton")->click();
        QVERIFY(finished.wait(kTimeout));
        QCOMPARE(backend.runs.load(), 1);  // видео заново не разбиралось
        QCOMPARE(backend.rebuilds.load(), 1);
        const PipelineOptions options = backend.lastOptions();
        QCOMPARE(options.key, QStringLiteral("E major"));
        QCOMPARE(options.meter, QStringLiteral("3/4"));
        QCOMPARE(options.bpm, 100.0);
        QCOMPARE(child<QLabel>(window, "keyValue")->text(), QStringLiteral("ми мажор"));
    }

    void wheelScrollsPanelInsteadOfChangingMeter() {
        // Тестовый прогон: прокрутка правой панели прошла через «Размер»
        // и перебрала все варианты. Без фокуса колесо значение не меняет.
        FakeBackend backend;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QVERIFY(runOnce(window));
        auto* meter = child<QComboBox>(window, "meterCombo");
        meter->clearFocus();
        const int before = meter->currentIndex();
        const QPoint centre = meter->rect().center();
        QWheelEvent wheel(QPointF(centre), QPointF(meter->mapToGlobal(centre)), QPoint(),
                          QPoint(0, -120), Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase,
                          false);
        QApplication::sendEvent(meter, &wheel);
        QCOMPARE(meter->currentIndex(), before);
        QCOMPARE(meter->focusPolicy(), Qt::StrongFocus);
    }

    void outdatedYoutubeLoaderIsReported() {
        FakeBackend backend;
        auto store = settings();
        store->setBuildPdf(false);  // MuseScore не нужен — баннер только про YouTube
        MainWindow window(&backend, store.get());
        window.show();
        window.checkTools();
        QCOMPARE(bannerKind(window), QString());

        backend.tools[QStringLiteral("youtube")] =
            QStringLiteral("Загрузчик роликов yt-dlp 2024.12.13 устарел");
        window.checkTools();
        QCOMPARE(bannerKind(window), QStringLiteral("warning"));
        QVERIFY(child<QLabel>(window, "bannerText")->text().contains(QStringLiteral("2024.12.13")));

        // Без FFmpeg не разобрать вообще ничего — об этом в первую очередь.
        backend.tools[QStringLiteral("ffmpeg")] = QString();
        window.checkTools();
        QCOMPARE(bannerKind(window), QStringLiteral("error"));
    }

    void newVideoResetsCorrections() {
        FakeBackend backend;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QVERIFY(runOnce(window));
        auto* key = child<QComboBox>(window, "keyCombo");
        key->setCurrentIndex(key->findData(QStringLiteral("E major")));
        window.setSource(QStringLiteral("https://youtu.be/other"));
        QVERIFY(runOnce(window));
        QVERIFY(backend.lastOptions().key.isEmpty());
    }

    void cancelStopsProcessing() {
        FakeBackend backend;
        backend.mode = FakeBackend::Mode::WaitForCancel;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QSignalSpy finished(&window, &MainWindow::processingFinished);
        child<QPushButton>(window, "startButton")->click();
        QTRY_VERIFY_WITH_TIMEOUT(window.isBusy(), kTimeout);
        QVERIFY(child<QPushButton>(window, "cancelButton")->isVisible());
        QVERIFY(!child<QPushButton>(window, "startButton")->isEnabled());
        window.cancel();
        QVERIFY(finished.wait(kTimeout));
        QCOMPARE(finished.first().first().toBool(), false);
        QCOMPARE(bannerKind(window), QStringLiteral("info"));
        QVERIFY(child<QPushButton>(window, "startButton")->isEnabled());
    }

    void errorIsExplained() {
        FakeBackend backend;
        backend.mode = FakeBackend::Mode::Error;
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QVERIFY(!runOnce(window));
        QCOMPARE(bannerKind(window), QStringLiteral("error"));
        QCOMPARE(child<QLabel>(window, "bannerText")->text(),
                 QStringLiteral("Не удалось загрузить видео"));
        // Технические подробности — в журнале, не в сообщении.
        QVERIFY(child<QPlainTextEdit>(window, "logView")->toPlainText().contains(
            QStringLiteral("HTTP 403")));
    }

    void englishNoteNames() {
        FakeBackend backend;
        auto store = settings();
        store->setNoteNames(NoteNames::English);
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QVERIFY(runOnce(window));
        QCOMPARE(child<QLabel>(window, "keyValue")->text(), QStringLiteral("C♯ minor"));
        auto* key = child<QComboBox>(window, "keyCombo");
        QVERIFY(key->itemText(key->findData(QStringLiteral("E major"))).startsWith(QStringLiteral("E major")));
    }

    void previewShowsThePdf() {
        QTemporaryDir files;
        const QString pdf = files.filePath(QStringLiteral("ноты.pdf"));
        {
            QPdfWriter writer(pdf);
            QPainter painter(&writer);
            painter.drawText(QPointF(300, 300), QStringLiteral("до-диез минор"));
        }
        FakeBackend backend;
        backend.pdf = pdf;
        backend.folder = files.path();
        auto store = settings();
        MainWindow window(&backend, store.get());
        window.show();
        window.setSource(QStringLiteral("https://youtu.be/abc"));
        QVERIFY(runOnce(window));
        QCOMPARE(window.preview()->pageCount(), 1);
        QVERIFY(child<QPushButton>(window, "savePdf")->isEnabled());
    }
};

QTEST_MAIN(TestMainWindow)
#include "test_main_window.moc"
