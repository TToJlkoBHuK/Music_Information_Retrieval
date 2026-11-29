// Русская и латинская музыкальная терминология (F-28, #44).

#include "Terminology.h"

#include <QtTest>

using mir::NoteNames;
namespace terms = mir::terms;

class TestTerminology : public QObject {
    Q_OBJECT
private slots:
    void keyNames_data() {
        QTest::addColumn<QString>("latin");
        QTest::addColumn<QString>("russian");
        QTest::addColumn<QString>("english");
        QTest::newRow("до мажор") << "C major" << "до мажор" << "C major";
        QTest::newRow("до-диез минор") << "C# minor" << "до-диез минор" << "C♯ minor";
        QTest::newRow("си-бемоль мажор") << "Bb major" << "си-бемоль мажор" << "B♭ major";
        QTest::newRow("соль-бемоль мажор") << "Gb major" << "соль-бемоль мажор" << "G♭ major";
        QTest::newRow("ми-бемоль минор") << "Eb minor" << "ми-бемоль минор" << "E♭ minor";
        QTest::newRow("фа-диез мажор") << "F# major" << "фа-диез мажор" << "F♯ major";
    }

    void keyNames() {
        QFETCH(QString, latin);
        QFETCH(QString, russian);
        QFETCH(QString, english);
        QCOMPARE(terms::keyName(latin, NoteNames::Russian), russian);
        QCOMPARE(terms::keyName(latin, NoteNames::English), english);
    }

    void unknownKeyIsLeftAsIs() {
        QCOMPARE(terms::keyName(QStringLiteral("H dur"), NoteNames::Russian), QStringLiteral("H dur"));
        QCOMPARE(terms::keyName(QString(), NoteNames::Russian), QString());
    }

    void pitchNames() {
        QCOMPARE(terms::pitchName(60, NoteNames::Russian), QStringLiteral("до первой октавы"));
        QCOMPARE(terms::pitchName(61, NoteNames::Russian), QStringLiteral("до-диез первой октавы"));
        QCOMPARE(terms::pitchName(57, NoteNames::Russian), QStringLiteral("ля малой октавы"));
        QCOMPARE(terms::pitchName(21, NoteNames::Russian), QStringLiteral("ля субконтроктавы"));
        QCOMPARE(terms::pitchName(108, NoteNames::Russian), QStringLiteral("до пятой октавы"));
        QCOMPARE(terms::pitchName(60, NoteNames::English), QStringLiteral("C4"));
        QCOMPARE(terms::pitchName(70, NoteNames::English), QStringLiteral("A♯4"));
    }

    void durations() {
        QCOMPARE(terms::durationName(QStringLiteral("quarter"), NoteNames::Russian),
                 QStringLiteral("четвертная"));
        QCOMPARE(terms::durationName(QStringLiteral("16th"), NoteNames::Russian),
                 QStringLiteral("шестнадцатая"));
        QCOMPARE(terms::durationName(QStringLiteral("quarter"), NoteNames::English),
                 QStringLiteral("quarter"));
    }

    void tempo() {
        QCOMPARE(terms::tempoText(54.4, false, NoteNames::Russian), QStringLiteral("четверть = 54"));
        QCOMPARE(terms::tempoText(60.0, true, NoteNames::Russian),
                 QStringLiteral("четверть с точкой = 60"));
        QCOMPARE(terms::tempoText(120.0, false, NoteNames::English), QStringLiteral("♩ = 120"));
    }
};

QTEST_GUILESS_MAIN(TestTerminology)
#include "test_terminology.moc"
