// Журнал действий: что попадает в файл, что не попадает (пароли, набор по
// буквам, повторы одного щелчка), старые файлы и незавершённый запуск.

#include "ActionLog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QFormLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QTemporaryDir>
#include <QVBoxLayout>
#include <QtTest>

using mir::ActionLog;

namespace {

QString contents(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) return QString();
    return QString::fromUtf8(file.readAll());
}

QStringList linesWith(const QString& path, const QString& part) {
    QStringList found;
    for (const QString& line : contents(path).split(QLatin1Char('\n'))) {
        if (line.contains(part)) found << line;
    }
    return found;
}

}  // namespace

class TestActionLog : public QObject {
    Q_OBJECT
private slots:
    void cleanHidesSecrets() {
        QCOMPARE(ActionLog::clean(QStringLiteral("http://user:secret@127.0.0.1:2080")),
                 QStringLiteral("http://user:***@127.0.0.1:2080"));
        QCOMPARE(ActionLog::clean(QStringLiteral("http://127.0.0.1:2080")),
                 QStringLiteral("http://127.0.0.1:2080"));
        const QString file = QDir::homePath() + QStringLiteral("/Videos/piece.mp4");
        QCOMPARE(ActionLog::clean(file), QStringLiteral("~/Videos/piece.mp4"));
        QCOMPARE(ActionLog::clean(QStringLiteral("a\n\tb   c")), QStringLiteral("a b c"));
        QCOMPARE(ActionLog::clean(QStringLiteral("abcdefghij"), 5).size(), 5);
    }

    void headerAndNotes() {
        QTemporaryDir dir;
        QString path;
        {
            ActionLog log;
            QVERIFY(log.open(dir.path()));
            path = log.path();
            QVERIFY(QFileInfo(path).fileName().startsWith(QStringLiteral("actions-")));
            ActionLog::note(QStringLiteral("stage"), QStringLiteral("vision"));
        }
        const QString text = contents(path);
        QVERIFY(text.startsWith(QStringLiteral("# MIR")));
        QVERIFY(text.contains(QStringLiteral("\tapp\tstart")));
        QVERIFY(text.contains(QStringLiteral("\tstage\t—\tvision")));
        QVERIFY(text.trimmed().endsWith(QStringLiteral("\tapp\tquit")));
        ActionLog::note(QStringLiteral("stage"), QStringLiteral("after"));  // журнал закрыт — ничего
        QVERIFY(!contents(path).contains(QStringLiteral("after")));
    }

    void pausedLogWritesNothing() {
        QTemporaryDir dir;
        ActionLog log;
        QVERIFY(log.open(dir.path()));
        ActionLog::setEnabled(true);  // уже включён — «OK» в настройках не событие
        QVERIFY(!contents(log.path()).contains(QStringLiteral("log-resumed")));
        ActionLog::setEnabled(false);
        ActionLog::note(QStringLiteral("stage"), QStringLiteral("hidden"));
        ActionLog::setEnabled(true);
        ActionLog::note(QStringLiteral("stage"), QStringLiteral("shown"));
        const QString text = contents(log.path());
        QVERIFY(!text.contains(QStringLiteral("hidden")));
        QVERIFY(text.contains(QStringLiteral("log-paused")));
        QVERIFY(text.contains(QStringLiteral("shown")));
    }

    void unfinishedRunAndOldFiles() {
        QTemporaryDir dir;
        // Прошлый запуск оборвался: в конце нет «quit».
        QFile crashed(dir.filePath(QStringLiteral("actions-20261201-100000.log")));
        QVERIFY(crashed.open(QIODevice::WriteOnly));
        crashed.write("# MIR\n10:00:00.000\t+0.000\tapp\tstart\n");
        crashed.close();
        // Очень старый файл удаляется.
        const QString ancient = dir.filePath(QStringLiteral("actions-20250101-100000.log"));
        QFile old(ancient);
        QVERIFY(old.open(QIODevice::WriteOnly));
        old.write("x\tapp\tquit\n");
        old.close();
        QVERIFY(old.open(QIODevice::ReadWrite));
        QVERIFY(old.setFileTime(QDateTime::currentDateTime().addDays(-90),
                                QFileDevice::FileModificationTime));
        old.close();

        ActionLog log;
        QVERIFY(log.open(dir.path()));
        QCOMPARE(log.previousUnfinished(), QStringLiteral("actions-20261201-100000.log"));
        QVERIFY(contents(log.path()).contains(QStringLiteral("previous-run-unfinished")));
        QVERIFY(!QFile::exists(ancient));
    }

    void keepsOnlyRecentFiles() {
        QTemporaryDir dir;
        for (int i = 0; i < 5; ++i) {
            QFile file(dir.filePath(QStringLiteral("actions-2026120%1-100000.log").arg(i + 1)));
            QVERIFY(file.open(QIODevice::WriteOnly));
            file.write("\tapp\tquit\n");
        }
        ActionLog log;
        QVERIFY(log.open(dir.path(), 30, 3));
        const QStringList left =
            QDir(dir.path()).entryList({QStringLiteral("actions-*.log")}, QDir::Files, QDir::Name);
        QCOMPARE(left.size(), 3);  // два последних старых и новый
        QVERIFY(left.contains(QStringLiteral("actions-20261205-100000.log")));
        QVERIFY(!left.contains(QStringLiteral("actions-20261201-100000.log")));
    }

    void pressIsLoggedBeforeItsHandler() {
        // Кнопка открывает окно: нажатие должно стоять в журнале раньше,
        // чем всё, что произошло в этом окне.
        QTemporaryDir dir;
        ActionLog log;
        QVERIFY(log.open(dir.path()));
        log.install();
        QWidget window;
        auto* layout = new QVBoxLayout(&window);
        auto* settings = new QPushButton(QStringLiteral("Settings"), &window);
        layout->addWidget(settings);
        QObject::connect(settings, &QPushButton::clicked, &window,
                         []() { ActionLog::note(QStringLiteral("handler"), QStringLiteral("ran")); });
        window.show();
        QVERIFY(QTest::qWaitForWindowExposed(&window));

        QTest::mouseClick(settings, Qt::LeftButton);
        const QString text = contents(log.path());
        const int press = int(text.indexOf(QStringLiteral("\tpress\tQPushButton «Settings»")));
        const int handler = int(text.indexOf(QStringLiteral("\thandler\t")));
        QVERIFY(press >= 0);
        QVERIFY(handler > press);
        QCOMPARE(linesWith(log.path(), QStringLiteral("«Settings»")).size(), 1);

        // С клавиатуры — тоже одна строка, уже по сигналу кнопки.
        settings->setFocus();
        QTest::keyClick(settings, Qt::Key_Space);
        QCOMPARE(linesWith(log.path(), QStringLiteral("«Settings»")).size(), 2);
    }

    void widgetsAreLogged() {
        QTemporaryDir dir;
        ActionLog log;
        QVERIFY(log.open(dir.path()));
        QVariantMap settings{{QStringLiteral("network/proxy_mode"), QStringLiteral("auto")}};
        log.setSettingsSource([&settings]() { return settings; });
        log.install();

        QWidget window;
        window.setObjectName(QStringLiteral("testWindow"));
        auto* form = new QFormLayout(&window);
        auto* tempo = new QSpinBox(&window);
        tempo->setRange(20, 300);
        tempo->setValue(120);
        auto* proxy = new QLineEdit(&window);
        auto* choice = new QComboBox(&window);
        choice->addItems({QStringLiteral("4/4"), QStringLiteral("3/4"), QStringLiteral("6/8")});
        auto* automatic = new QCheckBox(QStringLiteral("auto"), &window);
        auto* start = new QPushButton(QStringLiteral("&Start"), &window);
        auto* info = new QLabel(QStringLiteral("Channel agreement: 87 %"), &window);
        form->addRow(QStringLiteral("Tempo:"), tempo);
        form->addRow(QStringLiteral("Proxy address:"), proxy);
        form->addRow(QStringLiteral("Time signature:"), choice);
        form->addRow(automatic);
        form->addRow(start);
        form->addRow(info);
        window.show();
        QVERIFY(QTest::qWaitForWindowExposed(&window));

        QTest::mouseClick(start, Qt::LeftButton);
        QTest::mouseClick(automatic, Qt::LeftButton, {}, QPoint(6, automatic->height() / 2));
        // Щелчок по надписи доходит и до окна под ней — в журнале он один.
        QTest::mouseClick(info, Qt::LeftButton);
        emit choice->activated(2);  // выбор пункта пользователем
        choice->setCurrentIndex(1);  // программой — не пишется

        proxy->setFocus();
        QTest::keyClicks(proxy, QStringLiteral("http://user:secret@host:8080"));
        QTest::keyClick(proxy, Qt::Key_Return);

        tempo->setValue(90);  // программой — не пишется
        tempo->setFocus();
        QTest::keyClick(tempo, Qt::Key_Up);
        emit tempo->editingFinished();

        const QString path = log.path();
        QVERIFY(contents(path).contains(QStringLiteral("\tpress\tQPushButton «Start» — QWidget#testWindow")));
        QVERIFY(contents(path).contains(QStringLiteral("\ttoggle\tQCheckBox «auto»")));
        QCOMPARE(linesWith(path, QStringLiteral("\tclick\tQLabel «Channel agreement: 87 %»")).size(), 1);
        QCOMPARE(linesWith(path, QStringLiteral("\tselect\t")).size(), 1);
        QVERIFY(contents(path).contains(QStringLiteral("\tselect\tQComboBox «Time signature»")));
        QVERIFY(contents(path).contains(QStringLiteral("6/8")));
        QVERIFY(contents(path).contains(QStringLiteral("\tinput\tQLineEdit «Proxy address»")));
        QVERIFY(contents(path).contains(QStringLiteral("http://user:***@host:8080")));
        QVERIFY(!contents(path).contains(QStringLiteral("secret")));
        QVERIFY(contents(path).contains(QStringLiteral("\tkey\tQLineEdit «Proxy address»")));
        QCOMPARE(linesWith(path, QStringLiteral("\tvalue\tQSpinBox «Tempo»")).size(), 1);
        QVERIFY(contents(path).contains(QStringLiteral("\tvalue\tQSpinBox «Tempo» — QWidget#testWindow\t91")));

        // Окно сообщения: текст и закрытие; при закрытии — изменения настроек.
        QMessageBox box(QMessageBox::Question, QStringLiteral("Clear the cache"),
                        QStringLiteral("Delete downloaded videos?"), QMessageBox::Yes | QMessageBox::No);
        box.show();
        QVERIFY(QTest::qWaitForWindowExposed(&box));
        settings.insert(QStringLiteral("network/proxy_mode"), QStringLiteral("manual"));
        box.hide();
        QVERIFY(contents(path).contains(QStringLiteral("\topen\tQMessageBox «Clear the cache»\tDelete downloaded videos?")));
        QVERIFY(contents(path).contains(QStringLiteral("\tclose\tQMessageBox «Clear the cache»")));
        QVERIFY(contents(path).contains(QStringLiteral("\topen\tQWidget#testWindow")));
        QVERIFY(contents(path).contains(QStringLiteral("\tsetting\tnetwork/proxy_mode\tauto → manual")));
    }
};

QTEST_MAIN(TestActionLog)
#include "test_action_log.moc"
