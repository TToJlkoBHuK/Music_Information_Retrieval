// Прогресс по этапам (F-30): строки, доли, пропущенные этапы.

#include "StagePanel.h"

#include <QtTest>

using mir::Stage;
using mir::StagePanel;

class TestStagePanel : public QObject {
    Q_OBJECT
private slots:
    void stagesMapToFourRows() {
        QCOMPARE(StagePanel::stepOf(Stage::Download), StagePanel::Download);
        QCOMPARE(StagePanel::stepOf(Stage::Demux), StagePanel::Download);
        QCOMPARE(StagePanel::stepOf(Stage::Vision), StagePanel::Video);
        QCOMPARE(StagePanel::stepOf(Stage::Audio), StagePanel::Audio);
        QCOMPARE(StagePanel::stepOf(Stage::Fusion), StagePanel::Score);
        QCOMPARE(StagePanel::stepOf(Stage::Notation), StagePanel::Score);
        QCOMPARE(StagePanel::stepOf(Stage::Export), StagePanel::Score);
    }

    void rowFractionsGrow() {
        // Внутри строки «Сборка нот» этапы идут подряд, доля только растёт.
        double previous = -1.0;
        for (Stage stage : {Stage::Fusion, Stage::Notation, Stage::Export}) {
            for (double fraction : {0.0, 0.5, 1.0}) {
                const double row = StagePanel::rowFraction(stage, fraction);
                QVERIFY(row >= previous);
                previous = row;
            }
        }
        QCOMPARE(StagePanel::rowFraction(Stage::Export, 1.0), 1.0);
        QCOMPARE(StagePanel::rowFraction(Stage::Vision, 2.0), 1.0);
    }

    void fullRun() {
        StagePanel panel;
        panel.reset(false);
        panel.update(Stage::Download, 0.5);
        QCOMPARE(panel.state(StagePanel::Download), StagePanel::State::Running);
        QCOMPARE(panel.percent(StagePanel::Download), 45);
        panel.update(Stage::Vision, 0.2);
        // Начался следующий этап — предыдущий закончен.
        QCOMPARE(panel.state(StagePanel::Download), StagePanel::State::Done);
        QCOMPARE(panel.percent(StagePanel::Download), 100);
        panel.update(Stage::Notation, 0.0);
        panel.finish(true);
        // Звук не разбирался (например, поддельный конвейер): этап пропущен.
        QCOMPARE(panel.state(StagePanel::Audio), StagePanel::State::Skipped);
        QCOMPARE(panel.state(StagePanel::Score), StagePanel::State::Done);
        QCOMPARE(panel.percent(StagePanel::Score), 100);
    }

    void failureMarksTheCurrentStep() {
        StagePanel panel;
        panel.reset(false);
        panel.update(Stage::Vision, 0.4);
        panel.finish(false);
        QCOMPARE(panel.state(StagePanel::Video), StagePanel::State::Failed);
        QCOMPARE(panel.state(StagePanel::Audio), StagePanel::State::Waiting);
    }

    void rebuildShowsOnlyTheScoreRow() {
        StagePanel panel;
        panel.show();
        panel.reset(true);
        panel.update(Stage::Notation, 0.5);
        panel.finish(true);
        QCOMPARE(panel.state(StagePanel::Score), StagePanel::State::Done);
        QCOMPARE(panel.state(StagePanel::Video), StagePanel::State::Waiting);
    }
};

QTEST_MAIN(TestStagePanel)
#include "test_stage_panel.moc"
