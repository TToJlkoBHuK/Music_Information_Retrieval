#include "InstallDialog.h"

#include <QHBoxLayout>
#include <QLabel>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollBar>
#include <QVBoxLayout>

namespace mir {

namespace {

const QString kCpuIndex = QStringLiteral("https://download.pytorch.org/whl/cpu");
const QString kCudaIndex = QStringLiteral("https://download.pytorch.org/whl/cu126");

const QStringList kPip = {QStringLiteral("-m"), QStringLiteral("pip"), QStringLiteral("install"),
                          QStringLiteral("--no-warn-script-location"),
                          QStringLiteral("--disable-pip-version-check")};

}  // namespace

QList<QStringList> InstallDialog::commands(bool cuda) {
    const QStringList& pip = kPip;
    // Те же шаги, что у `run audio-setup`: PyTorch — со своего индекса
    // (pip сам не выберет CPU- или CUDA-сборку), затем библиотека модели.
    return {
        pip + QStringList{QStringLiteral("torch"), QStringLiteral("--index-url"),
                          cuda ? kCudaIndex : kCpuIndex},
        pip + QStringList{QStringLiteral("piano_transcription_inference>=0.0.6"),
                          QStringLiteral("torchlibrosa>=0.1.0"), QStringLiteral("audioread>=2.1")},
    };
}

InstallDialog::Plan InstallDialog::soundPlan(bool cuda) {
    return {tr("Install sound recognition"),
            tr("The neural network that recognises notes by sound (PyTorch and the ByteDance "
               "piano model) will be downloaded and installed: about %1 to download, about %2 on "
               "the disk. The model weights (170 MB) are downloaded on the first analysis.")
                .arg(cuda ? tr("2.5 GB") : tr("250 MB"), cuda ? tr("5 GB") : tr("1 GB")),
            commands(cuda),
            tr("Installed. Sound recognition will be used from the next analysis.")};
}

InstallDialog::Plan InstallDialog::loaderPlan() {
    // yt-dlp[default] приносит скрипты yt-dlp-ejs, пакет deno — сам движок
    // (в папку Scripts этого Python, где его найдёт mir.ingest.jsruntime).
    return {tr("Update the YouTube loader"),
            tr("YouTube changes the protection of its video links from time to time, and only a "
               "fresh version of the loader (yt-dlp) gets past it. The loader and the JavaScript "
               "engine Deno it needs will be downloaded: about 50 MB."),
            {kPip + QStringList{QStringLiteral("-U"), QStringLiteral("yt-dlp[default]"),
                                QStringLiteral("deno")}},
            tr("Updated. Restart the program so that the new loader is used.")};
}

InstallDialog::InstallDialog(const QString& python, bool cuda, QWidget* parent)
    : InstallDialog(python, soundPlan(cuda), parent) {}

InstallDialog::InstallDialog(const QString& python, const Plan& plan, QWidget* parent)
    : QDialog(parent), python_(python), steps_(plan.steps), done_(plan.done) {
    setWindowTitle(plan.title);
    setMinimumSize(640, 420);
    auto* layout = new QVBoxLayout(this);
    auto* intro = new QLabel(plan.intro, this);
    intro->setWordWrap(true);
    status_ = new QLabel(this);
    progress_ = new QProgressBar(this);
    progress_->setRange(0, int(steps_.size()));
    progress_->setValue(0);
    output_ = new QPlainTextEdit(this);
    output_->setReadOnly(true);
    output_->setMaximumBlockCount(5000);
    startButton_ = new QPushButton(tr("Install"), this);
    startButton_->setDefault(true);
    closeButton_ = new QPushButton(tr("Close"), this);
    auto* buttons = new QHBoxLayout();
    buttons->addStretch(1);
    buttons->addWidget(startButton_);
    buttons->addWidget(closeButton_);
    layout->addWidget(intro);
    layout->addWidget(status_);
    layout->addWidget(progress_);
    layout->addWidget(output_, 1);
    layout->addLayout(buttons);

    process_.setProcessChannelMode(QProcess::MergedChannels);
    connect(&process_, &QProcess::readyRead, this, &InstallDialog::readOutput);
    connect(&process_, &QProcess::finished, this, &InstallDialog::stepFinished);
    connect(&process_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            finish(false, tr("Python was not started: %1").arg(python_));
        }
    });
    connect(startButton_, &QPushButton::clicked, this, &InstallDialog::start);
    connect(closeButton_, &QPushButton::clicked, this, &InstallDialog::reject);
}

void InstallDialog::start() {
    startButton_->setEnabled(false);
    succeeded_ = false;
    step_ = -1;
    output_->clear();
    runStep();
}

void InstallDialog::runStep() {
    ++step_;
    progress_->setValue(step_);
    if (step_ >= steps_.size()) {
        finish(true, done_);
        return;
    }
    status_->setText(tr("Step %1 of %2: installing…").arg(step_ + 1).arg(steps_.size()));
    output_->appendPlainText(QStringLiteral("> python %1").arg(steps_[step_].join(QLatin1Char(' '))));
    process_.start(python_, steps_[step_]);
}

void InstallDialog::readOutput() {
    const QString text = QString::fromUtf8(process_.readAll());
    output_->moveCursor(QTextCursor::End);
    output_->insertPlainText(text);
    output_->verticalScrollBar()->setValue(output_->verticalScrollBar()->maximum());
}

void InstallDialog::stepFinished(int exitCode, QProcess::ExitStatus status) {
    if (status != QProcess::NormalExit || exitCode != 0) {
        finish(false, tr("Installation failed (code %1). Check the internet connection and try "
                         "again; the output is above.")
                          .arg(exitCode));
        return;
    }
    runStep();
}

void InstallDialog::finish(bool ok, const QString& message) {
    succeeded_ = ok;
    status_->setText(message);
    startButton_->setEnabled(!ok);
    startButton_->setText(ok ? tr("Install") : tr("Try again"));
    closeButton_->setText(tr("Close"));
}

void InstallDialog::reject() {
    if (process_.state() != QProcess::NotRunning) {
        process_.kill();
        process_.waitForFinished(3000);
    }
    QDialog::reject();
}

}  // namespace mir
