#include "StagePanel.h"

#include <QGridLayout>
#include <QLabel>
#include <QProgressBar>

namespace mir {

namespace {

QString clock(qint64 ms) {
    const qint64 seconds = ms / 1000;
    return QStringLiteral("%1:%2").arg(seconds / 60).arg(seconds % 60, 2, 10, QLatin1Char('0'));
}

}  // namespace

StagePanel::StagePanel(QWidget* parent) : QWidget(parent) {
    auto* grid = new QGridLayout(this);
    grid->setContentsMargins(0, 0, 0, 0);
    grid->setHorizontalSpacing(12);
    const QString titles[StepCount] = {
        tr("Downloading the video"),
        tr("Analysing the picture"),
        tr("Analysing the sound"),
        tr("Building the score"),
    };
    for (int step = 0; step < StepCount; ++step) {
        icons_[step] = new QLabel(this);
        icons_[step]->setFixedWidth(18);
        icons_[step]->setAlignment(Qt::AlignCenter);
        titles_[step] = new QLabel(titles[step], this);
        bars_[step] = new QProgressBar(this);
        bars_[step]->setRange(0, 100);
        bars_[step]->setTextVisible(true);
        bars_[step]->setMinimumWidth(220);
        times_[step] = new QLabel(this);
        times_[step]->setMinimumWidth(60);
        times_[step]->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        grid->addWidget(icons_[step], step, 0);
        grid->addWidget(titles_[step], step, 1);
        grid->addWidget(bars_[step], step, 2);
        grid->addWidget(times_[step], step, 3);
    }
    grid->setColumnStretch(2, 1);
    total_ = new QLabel(this);
    total_->setObjectName(QStringLiteral("totalTime"));
    grid->addWidget(total_, StepCount, 1, 1, 3);
    ticker_.setInterval(500);
    connect(&ticker_, &QTimer::timeout, this, &StagePanel::tick);
    reset(false);
    ticker_.stop();  // часы идут только во время обработки
    total_->clear();
}

StagePanel::Step StagePanel::stepOf(Stage stage) {
    switch (stage) {
        case Stage::Download:
        case Stage::Demux:
            return Download;
        case Stage::Vision:
            return Video;
        case Stage::Audio:
            return Audio;
        default:
            return Score;
    }
}

double StagePanel::rowFraction(Stage stage, double fraction) {
    fraction = qBound(0.0, fraction, 1.0);
    switch (stage) {
        case Stage::Download:
            return 0.9 * fraction;
        case Stage::Demux:
            return 0.9 + 0.1 * fraction;
        case Stage::Fusion:
            return 0.1 * fraction;
        case Stage::Notation:
            return 0.1 + 0.5 * fraction;
        case Stage::Export:
            return 0.6 + 0.4 * fraction;
        default:
            return fraction;
    }
}

void StagePanel::reset(bool rebuildOnly) {
    for (int step = 0; step < StepCount; ++step) {
        const bool used = !rebuildOnly || step == Score;
        used_[step] = used;
        icons_[step]->setVisible(used);
        titles_[step]->setVisible(used);
        bars_[step]->setVisible(used);
        times_[step]->setVisible(used);
        bars_[step]->setValue(0);
        times_[step]->clear();
        stepMs_[step] = 0;
        setState(Step(step), State::Waiting);
    }
    current_ = -1;
    clock_.start();
    total_->clear();
    ticker_.start();
}

void StagePanel::update(Stage stage, double fraction) {
    const Step step = stepOf(stage);
    if (step != current_) {
        // Следующий этап начался — предыдущие закончены, даже если
        // последнее сообщение о прогрессе было меньше 100 %.
        for (int before = 0; before < step; ++before) {
            if (states_[before] == State::Running) {
                bars_[before]->setValue(100);
                stepMs_[before] = stepTimers_[before].elapsed();
                setState(Step(before), State::Done);
            }
        }
        current_ = step;
        stepTimers_[step].start();
        setState(step, State::Running);
    }
    bars_[step]->setValue(qRound(100.0 * rowFraction(stage, fraction)));
    tick();
}

void StagePanel::finish(bool ok) {
    ticker_.stop();
    for (int step = 0; step < StepCount; ++step) {
        if (states_[step] == State::Running) {
            stepMs_[step] = stepTimers_[step].elapsed();
            if (ok) bars_[step]->setValue(100);
            setState(Step(step), ok ? State::Done : State::Failed);
        } else if (states_[step] == State::Waiting && used_[step]) {
            setState(Step(step), ok ? State::Skipped : State::Waiting);
        }
        if (stepMs_[step] > 0) times_[step]->setText(clock(stepMs_[step]));
    }
    total_->setText(tr("Total: %1").arg(elapsedText()));
}

int StagePanel::percent(Step step) const { return bars_[step]->value(); }

QString StagePanel::elapsedText() const { return clock(clock_.elapsed()); }

void StagePanel::tick() {
    if (current_ >= 0 && states_[current_] == State::Running) {
        times_[current_]->setText(clock(stepTimers_[current_].elapsed()));
    }
    total_->setText(tr("Elapsed: %1").arg(elapsedText()));
}

void StagePanel::setState(Step step, State state) {
    states_[step] = state;
    static const QString marks[] = {
        QStringLiteral("○"), QStringLiteral("▶"), QStringLiteral("✓"), QStringLiteral("–"),
        QStringLiteral("✗"),
    };
    icons_[step]->setText(marks[int(state)]);
    QString tip;
    switch (state) {
        case State::Waiting:
            tip = tr("waiting");
            break;
        case State::Running:
            tip = tr("in progress");
            break;
        case State::Done:
            tip = tr("done");
            break;
        case State::Skipped:
            tip = tr("skipped");
            bars_[step]->setFormat(tr("skipped"));
            break;
        case State::Failed:
            tip = tr("stopped");
            break;
    }
    if (state != State::Skipped) bars_[step]->setFormat(QStringLiteral("%p %"));
    icons_[step]->setToolTip(tip);
    titles_[step]->setEnabled(state != State::Waiting && state != State::Skipped);
}

}  // namespace mir
