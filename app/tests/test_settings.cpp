// Настройки программы: значения по умолчанию, границы, перевод в
// настройки конвейера.

#include "AppSettings.h"
#include "InstallDialog.h"

#include <QTemporaryDir>
#include <QtTest>

using mir::AppSettings;
using mir::NoteNames;

class TestSettings : public QObject {
    Q_OBJECT
private slots:
    void defaults() {
        QTemporaryDir dir;
        AppSettings settings(dir.filePath(QStringLiteral("mir.ini")));
        QCOMPARE(settings.language(), QStringLiteral("ru"));
        QCOMPARE(settings.noteNames(), NoteNames::Russian);
        QCOMPARE(settings.proxyMode(), QStringLiteral("auto"));
        QCOMPARE(settings.device(), QStringLiteral("auto"));
        QVERIFY(settings.buildPdf());
        QCOMPARE(settings.quantizeStrength(), 0.7);
        QVERIFY(!settings.saveDir().isEmpty());
    }

    void storedBetweenRuns() {
        QTemporaryDir dir;
        const QString file = dir.filePath(QStringLiteral("mir.ini"));
        {
            AppSettings settings(file);
            settings.setLanguage(QStringLiteral("en"));
            settings.setNoteNames(NoteNames::English);
            settings.setProxyMode(QStringLiteral("manual"));
            settings.setProxy(QStringLiteral("  http://127.0.0.1:2080 "));
            settings.setMusescore(QStringLiteral("C:/Program Files/MuseScore 4/bin/MuseScore4.exe"));
            settings.setQuantizeStrength(0.25);
            settings.sync();
        }
        AppSettings settings(file);
        QCOMPARE(settings.language(), QStringLiteral("en"));
        QCOMPARE(settings.noteNames(), NoteNames::English);
        QCOMPARE(settings.proxy(), QStringLiteral("http://127.0.0.1:2080"));
        QCOMPARE(settings.quantizeStrength(), 0.25);
    }

    void unknownValuesFallBack() {
        QTemporaryDir dir;
        AppSettings settings(dir.filePath(QStringLiteral("mir.ini")));
        settings.setProxyMode(QStringLiteral("socks9"));
        settings.setDevice(QStringLiteral("tpu"));
        settings.setQuantizeStrength(7.0);
        QCOMPARE(settings.proxyMode(), QStringLiteral("auto"));
        QCOMPARE(settings.device(), QStringLiteral("auto"));
        QCOMPARE(settings.quantizeStrength(), 1.0);
    }

    void pipelineOptions() {
        QTemporaryDir dir;
        AppSettings settings(dir.filePath(QStringLiteral("mir.ini")));
        settings.setProxy(QStringLiteral("http://proxy:8080"));
        // Адрес прокси уходит в конвейер только в ручном режиме.
        QVERIFY(!settings.baseOptions().toMap().contains(QStringLiteral("proxy")));
        settings.setProxyMode(QStringLiteral("manual"));
        settings.setBuildPdf(false);
        const QVariantMap map = settings.baseOptions().toMap();
        QCOMPARE(map.value(QStringLiteral("proxy")).toString(), QStringLiteral("http://proxy:8080"));
        QCOMPARE(map.value(QStringLiteral("proxy_mode")).toString(), QStringLiteral("manual"));
        QCOMPARE(map.value(QStringLiteral("pdf")).toBool(), false);
        QCOMPARE(map.value(QStringLiteral("quantize_strength")).toDouble(), 0.7);
        // «Автоматически» не передаётся вовсе: решает конвейер.
        QVERIFY(!map.contains(QStringLiteral("bpm")));
        QVERIFY(!map.contains(QStringLiteral("key")));
        QVERIFY(!map.contains(QStringLiteral("musescore")));
    }

    void soundInstallCommands() {
        // Как `run audio-setup`: PyTorch со своего индекса, затем модель.
        const QList<QStringList> cpu = mir::InstallDialog::commands(false);
        QCOMPARE(cpu.size(), 2);
        QVERIFY(cpu[0].contains(QStringLiteral("torch")));
        QVERIFY(cpu[0].contains(QStringLiteral("https://download.pytorch.org/whl/cpu")));
        QVERIFY(cpu[1].join(QLatin1Char(' ')).contains(QStringLiteral("piano_transcription_inference")));
        QVERIFY(mir::InstallDialog::commands(true)[0].join(QLatin1Char(' ')).contains(QStringLiteral("/whl/cu")));
    }

    void loaderUpdateCommand() {
        // Свежий yt-dlp со скриптами для YouTube и Deno — одним вызовом pip.
        const mir::InstallDialog::Plan plan = mir::InstallDialog::loaderPlan();
        QCOMPARE(plan.steps.size(), 1);
        const QStringList& step = plan.steps.first();
        QVERIFY(step.contains(QStringLiteral("-U")));
        QVERIFY(step.contains(QStringLiteral("yt-dlp[default]")));
        QVERIFY(step.contains(QStringLiteral("deno")));
        QVERIFY(!plan.done.isEmpty());
    }
};

QTEST_MAIN(TestSettings)
#include "test_settings.moc"
