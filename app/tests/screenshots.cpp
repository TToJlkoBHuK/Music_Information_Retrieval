// Снимки окна для документации (docs/ui.md, #40).
//
// Окно работает с поддельным конвейером и снимается в каждом состоянии:
// старт, обработка, результат с предпросмотром, ошибка, настройки.
// Запуск: mir_screenshots <папка для png> [ноты.pdf]

#include "FakeBackend.h"
#include "MainWindow.h"
#include "SettingsDialog.h"

#include <QApplication>
#include <QDir>
#include <QLibraryInfo>
#include <QPushButton>
#include <QSignalSpy>
#include <QTabWidget>
#include <QTemporaryDir>
#include <QTest>
#include <QTranslator>

using namespace mir;

namespace {

void shoot(QWidget& widget, const QDir& out, const QString& name) {
    QApplication::processEvents();
    QTest::qWait(150);
    widget.grab().save(out.filePath(name + QStringLiteral(".png")));
}

bool runAndWait(MainWindow& window) {
    QSignalSpy finished(&window, &MainWindow::processingFinished);
    window.start();
    return finished.wait(5000);
}

}  // namespace

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    if (argc < 2) {
        qWarning("usage: mir_screenshots <out-dir> [score.pdf]");
        return 1;
    }
    QTranslator translator;
    if (translator.load(QStringLiteral(":/i18n/mir_ru.qm"))) app.installTranslator(&translator);
    QTranslator qtTranslator;
    if (qtTranslator.load(QStringLiteral("qtbase_ru"),
                          QLibraryInfo::path(QLibraryInfo::TranslationsPath))) {
        app.installTranslator(&qtTranslator);
    }
    QApplication::setWindowIcon(QIcon(QStringLiteral(":/icons/mir.png")));

    QDir out(QString::fromLocal8Bit(argv[1]));
    out.mkpath(QStringLiteral("."));
    QTemporaryDir dir;
    AppSettings settings(dir.filePath(QStringLiteral("mir.ini")));
    settings.setSaveDir(QStringLiteral("C:/Users/Музыкант/Documents/Ноты"));
    FakeBackend backend;
    backend.folder = dir.path();
    const QSize size(1180, 820);

    {
        MainWindow window(&backend, &settings);
        window.resize(size);
        window.show();
        window.setSource(QStringLiteral("https://www.youtube.com/watch?v=4Tr0otuiQuU"));
        shoot(window, out, QStringLiteral("1-start"));

        backend.mode = FakeBackend::Mode::WaitForCancel;
        window.start();
        QTest::qWait(400);
        shoot(window, out, QStringLiteral("2-processing"));
        QSignalSpy finished(&window, &MainWindow::processingFinished);
        window.cancel();
        finished.wait(5000);

        backend.mode = FakeBackend::Mode::Ok;
        if (argc > 2) backend.pdf = QString::fromLocal8Bit(argv[2]);
        runAndWait(window);
        shoot(window, out, QStringLiteral("3-result"));

        backend.mode = FakeBackend::Mode::Error;
        runAndWait(window);
        shoot(window, out, QStringLiteral("4-error"));
    }
    {
        SettingsDialog dialog(&settings, &backend);
        dialog.show();
        shoot(dialog, out, QStringLiteral("5-settings"));
        auto* tabs = dialog.findChild<QTabWidget*>();
        tabs->setCurrentIndex(tabs->count() - 1);
        shoot(dialog, out, QStringLiteral("6-components"));
    }
    return 0;
}
