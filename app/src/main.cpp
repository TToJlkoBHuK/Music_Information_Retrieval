// Точка входа настольного приложения (этап 7).
//
// Порядок важен: сначала Qt и перевод (сообщение о сбое Python тоже должно
// быть по-русски), затем интерпретатор Python, затем окно. Уничтожается
// всё в обратном порядке: окно (с ним останавливается рабочий поток),
// конвейер (его питоновские объекты удаляются под GIL), интерпретатор.

#include "ActionLog.h"
#include "AppSettings.h"
#include "LogSink.h"
#include "MainWindow.h"
#include "PythonBackend.h"
#include "PythonRuntime.h"

#include <QApplication>
#include <QCommandLineParser>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLibraryInfo>
#include <QLocale>
#include <QMessageBox>
#include <QStandardPaths>
#include <QTextStream>
#include <QTimer>
#include <QTranslator>

#include <cstdio>

#ifndef MIR_APP_VERSION
#define MIR_APP_VERSION "0.0.0"
#endif

namespace {

// Перевод интерфейса (#44): свой файл из ресурсов и стандартные диалоги Qt
// (кнопки «Да/Нет», выбор файла).
void installTranslators(QApplication& app, const QString& language) {
    if (language != QStringLiteral("ru")) return;
    auto* own = new QTranslator(&app);
    if (own->load(QStringLiteral(":/i18n/mir_ru.qm"))) app.installTranslator(own);
    auto* qt = new QTranslator(&app);
    const QStringList places = {
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("translations")),
        QLibraryInfo::path(QLibraryInfo::TranslationsPath),
    };
    // windeployqt сводит переводы Qt в один qt_ru.qm; в установленном Qt
    // они лежат по модулям — qtbase_ru.qm.
    bool loaded = false;
    for (const QString& place : places) {
        for (const QString& name : {QStringLiteral("qt_ru"), QStringLiteral("qtbase_ru")}) {
            if (!loaded && qt->load(name, place)) loaded = true;
        }
    }
    if (loaded) app.installTranslator(qt);
}

// Сеансы прошлых запусков, которые не удалились (программа упала).
void removeOldSessions(const QDir& root) {
    const QDateTime limit = QDateTime::currentDateTime().addDays(-2);
    for (const QFileInfo& entry : root.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot)) {
        if (entry.fileName().startsWith(QStringLiteral("session-")) && entry.lastModified() < limit) {
            QDir(entry.absoluteFilePath()).removeRecursively();
        }
    }
}

int writeReport(const QString& path, const QVariantMap& report, const QString& error) {
    QVariantMap full = report;
    full.insert(QStringLiteral("app_version"), QStringLiteral(MIR_APP_VERSION));
    full.insert(QStringLiteral("qt"), QString::fromLatin1(qVersion()));
    if (!error.isEmpty()) full.insert(QStringLiteral("error"), error);
    const QByteArray json = QJsonDocument(QJsonObject::fromVariantMap(full)).toJson();
    if (path.isEmpty() || path == QStringLiteral("-")) {
        std::fwrite(json.constData(), 1, size_t(json.size()), stdout);
        std::fflush(stdout);
    } else {
        QFile file(path);
        if (file.open(QIODevice::WriteOnly | QIODevice::Truncate)) file.write(json);
    }
    return error.isEmpty() && report.value(QStringLiteral("ok")).toBool() ? 0 : 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    QApplication::setOrganizationName(QStringLiteral("MIR"));
    QApplication::setApplicationName(QStringLiteral("MIR"));
    QApplication::setApplicationVersion(QStringLiteral(MIR_APP_VERSION));
    QApplication::setWindowIcon(QIcon(QStringLiteral(":/icons/mir.png")));

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Piano Score Transcriber"));
    parser.addHelpOption();
    parser.addVersionOption();
    const QCommandLineOption selfTest(
        QStringLiteral("self-test"),
        QStringLiteral("Check the installation and write a JSON report to <file> ('-' — stdout)."),
        QStringLiteral("file"));
    const QCommandLineOption autostart(QStringLiteral("run"),
                                       QStringLiteral("Start processing the given source at once."));
    const QCommandLineOption exitWhenDone(
        QStringLiteral("exit-when-done"),
        QStringLiteral("With --run: quit when processing ends; exit code 0 — notes are ready."));
    parser.addOption(selfTest);
    parser.addOption(autostart);
    parser.addOption(exitWhenDone);
    parser.addPositionalArgument(QStringLiteral("source"), QStringLiteral("Video link or file."));
    parser.process(app);

    mir::AppSettings settings;
    installTranslators(app, settings.language());

    // Журнал действий: что человек нажимал и как шла обработка — чтобы
    // потом восстановить историю. Самопроверке он не нужен.
    mir::ActionLog actions;
    if (!parser.isSet(selfTest) && settings.actionLog() && actions.open(mir::ActionLog::folder())) {
        actions.setSettingsSource([&settings]() { return settings.snapshot(); });
        actions.install();
    }

    const QString appDir = QCoreApplication::applicationDirPath();
    const mir::RuntimeLayout layout = mir::RuntimeLayout::detect(appDir);
    // FFmpeg дистрибутива лежит рядом с программой; установленный в систему
    // (PATH) по-прежнему главнее — так его можно обновить без переустановки.
    const QString ffmpeg = QDir(appDir).filePath(QStringLiteral("tools/ffmpeg/bin"));
    if (QFileInfo::exists(ffmpeg) && !qEnvironmentVariableIsSet("MIR_FFMPEG_DIR")) {
        qputenv("MIR_FFMPEG_DIR", QDir::toNativeSeparators(ffmpeg).toUtf8());
    }
    // librosa компилирует функции через numba и кэширует их рядом с
    // пакетом. При установке в Program Files туда писать нельзя, и импорт
    // librosa падал бы с «cannot cache function … no locator available».
    if (layout.bundled && !qEnvironmentVariableIsSet("NUMBA_CACHE_DIR")) {
        const QString cache = QDir(QStandardPaths::writableLocation(QStandardPaths::CacheLocation))
                                  .filePath(QStringLiteral("numba"));
        qputenv("NUMBA_CACHE_DIR", QDir::toNativeSeparators(cache).toUtf8());
    }
    QString error;
    std::unique_ptr<mir::PythonRuntime> runtime = mir::PythonRuntime::start(layout, &error);
    if (!runtime) {
        if (parser.isSet(selfTest)) return writeReport(parser.value(selfTest), {}, error);
        QMessageBox::critical(nullptr, QObject::tr("Piano Score Transcriber"),
                              QObject::tr("The built-in Python could not be started.") +
                                  QStringLiteral("\n\n") + error);
        return 2;
    }

    mir::LogSink sink;
    QString prepareError;
    runtime->prepare(mir::ActionLog::folder(),
                     [&sink](const QString& line) { sink.post(line); }, &prepareError);

    if (parser.isSet(selfTest)) {
        QString testError = prepareError;
        const QVariantMap report = runtime->selfTest(&testError);
        return writeReport(parser.value(selfTest), report, testError);
    }

    QDir sessions(QStandardPaths::writableLocation(QStandardPaths::TempLocation));
    sessions.mkpath(QStringLiteral("MIR"));
    sessions.cd(QStringLiteral("MIR"));
    removeOldSessions(sessions);
    const QString session = sessions.filePath(
        QStringLiteral("session-%1-%2")
            .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss")))
            .arg(QCoreApplication::applicationPid()));
    QDir().mkpath(session);

    int code = 0;
    {
        mir::PythonBackend backend(session);
        mir::MainWindow window(&backend, &settings);
        window.setPythonExecutable(layout.executable);
        QObject::connect(&sink, &mir::LogSink::line, &window, &mir::MainWindow::appendLog);
        if (!prepareError.isEmpty()) window.appendLog(prepareError);
        window.appendLog(QObject::tr("Python %1, Qt %2").arg(runtime->version(), qVersion()));
        const QStringList sources = parser.positionalArguments();
        if (!sources.isEmpty()) window.setSource(sources.first());
        window.show();
        QTimer::singleShot(0, &window, &mir::MainWindow::checkTools);
        if (parser.isSet(autostart) && !sources.isEmpty()) {
            if (parser.isSet(exitWhenDone)) {
                // Для проверки установленной программы целиком: разбор и выход.
                QObject::connect(&window, &mir::MainWindow::processingFinished, &app,
                                 [](bool ok) { QApplication::exit(ok ? 0 : 1); });
            }
            QTimer::singleShot(0, &window, &mir::MainWindow::start);
        }
        code = QApplication::exec();
    }
    QDir(session).removeRecursively();
    runtime.reset();
    mir::ActionLog::note(QStringLiteral("app"), QStringLiteral("exit code %1").arg(code));
    return code;
}
