#include "MainWindow.h"

#include "ActionLog.h"
#include "PdfPreview.h"
#include "ResultPanel.h"
#include "SettingsDialog.h"
#include "StagePanel.h"
#include "Terminology.h"

#include <QApplication>
#include <QCloseEvent>
#include <QDesktopServices>
#include <QDir>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMimeData>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QShortcut>
#include <QTextDocumentFragment>
#include <QSplitter>
#include <QStatusBar>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>

namespace mir {

namespace {

constexpr int kLogLines = 2000;

// Имена этапов для журнала действий — те же, что в mir/pipeline.py.
QString stageName(Stage stage) {
    switch (stage) {
        case Stage::Download: return QStringLiteral("download");
        case Stage::Demux: return QStringLiteral("demux");
        case Stage::Vision: return QStringLiteral("vision");
        case Stage::Audio: return QStringLiteral("audio");
        case Stage::Fusion: return QStringLiteral("fusion");
        case Stage::Notation: return QStringLiteral("notation");
        case Stage::Export: return QStringLiteral("export");
        case Stage::Unknown: break;
    }
    return QStringLiteral("unknown");
}

// Итог обработки одной строкой: по ней в журнале видно, что получил человек.
QString outcomeLine(const PipelineOutcome& outcome, const QString& elapsed) {
    if (outcome.cancelled) return QStringLiteral("cancelled after ") + elapsed;
    if (!outcome.ok) return QStringLiteral("error after ") + elapsed + QStringLiteral(": ") + outcome.message;
    const QVariantMap& s = outcome.summary;
    auto value = [&s](const char* key) { return s.value(QString::fromLatin1(key)).toString(); };
    return QStringLiteral("ok in %1 · %2 notes, %3 bars · key %4 · meter %5 · %6 bpm (confidence %7) "
                          "· agreement %8 · video %9")
        .arg(elapsed, value("notes"), value("measures"), value("key"), value("meter"),
             value("bpm"), value("tempo_confidence"), value("agreement"),
             value("has_video") == QStringLiteral("true") ? QStringLiteral("yes")
                                                          : QStringLiteral("no")) +
           QStringLiteral(" · warnings %1").arg(outcome.warnings().size());
}

const char* kBannerStyles[] = {
    // error
    "QFrame#banner { background: #fdecea; border: 1px solid #f5c2c0; border-radius: 4px; }",
    // warning
    "QFrame#banner { background: #fff4e5; border: 1px solid #ffd8a8; border-radius: 4px; }",
    // info
    "QFrame#banner { background: #e8f1fb; border: 1px solid #b6d4f2; border-radius: 4px; }",
};

}  // namespace

MainWindow::MainWindow(Backend* backend, AppSettings* settings, QWidget* parent)
    : QMainWindow(parent),
      backend_(backend),
      settings_(settings),
      thread_(new PipelineThread(backend, this)) {
    buildUi();
    connect(thread_->worker(), &PipelineWorker::started, this, &MainWindow::onStarted);
    connect(thread_->worker(), &PipelineWorker::progressChanged, this, &MainWindow::onProgress);
    connect(thread_->worker(), &PipelineWorker::finished, this, &MainWindow::onFinished);

    result_->setChoices(backend_->keyChoices(), backend_->meterChoices());
    result_->setNoteNames(settings_->noteNames());
    result_->setQuantizeStrength(settings_->quantizeStrength());
    connect(result_, &ResultPanel::quantizeStrengthChanged, this,
            [this](double strength) { settings_->setQuantizeStrength(strength); });

    if (!settings_->windowGeometry().isEmpty()) restoreGeometry(settings_->windowGeometry());
    setAcceptDrops(true);
}

MainWindow::~MainWindow() {
    // Поток останавливается раньше, чем исчезнут виджеты, куда он пишет.
    thread_->stop();
}

void MainWindow::buildUi() {
    setWindowTitle(tr("Piano Score Transcriber"));
    setObjectName(QStringLiteral("mainWindow"));
    auto* central = new QWidget(this);
    auto* layout = new QVBoxLayout(central);
    layout->setSpacing(10);

    // --- заголовок
    auto* header = new QHBoxLayout();
    auto* title = new QLabel(tr("Piano Score Transcriber"), central);
    title->setObjectName(QStringLiteral("title"));
    QFont titleFont = title->font();
    titleFont.setPointSizeF(titleFont.pointSizeF() * 1.5);
    titleFont.setBold(true);
    title->setFont(titleFont);
    settingsButton_ = new QToolButton(central);
    settingsButton_->setText(QStringLiteral("⚙"));
    settingsButton_->setToolTip(tr("Settings"));
    settingsButton_->setObjectName(QStringLiteral("settingsButton"));
    helpButton_ = new QToolButton(central);
    helpButton_->setText(QStringLiteral("?"));
    helpButton_->setToolTip(tr("About the program"));
    header->addWidget(title);
    header->addStretch(1);
    header->addWidget(settingsButton_);
    header->addWidget(helpButton_);
    layout->addLayout(header);

    // --- шаг 1: ссылка или файл
    auto* hint = new QLabel(
        tr("Paste a link to a piano visualizer video (YouTube, VK Video, Rutube) or choose a "
           "file — the program will write out the notes."),
        central);
    hint->setWordWrap(true);
    layout->addWidget(hint);
    auto* sourceRow = new QHBoxLayout();
    source_ = new QLineEdit(central);
    source_->setObjectName(QStringLiteral("sourceEdit"));
    source_->setPlaceholderText(tr("https://www.youtube.com/watch?v=…  or a path to a video file"));
    source_->setClearButtonEnabled(true);
    openFile_ = new QPushButton(tr("Open file…"), central);
    sourceRow->addWidget(source_, 1);
    sourceRow->addWidget(openFile_);
    layout->addLayout(sourceRow);

    // --- шаг 2: кнопка
    auto* actions = new QHBoxLayout();
    startButton_ = new QPushButton(tr("Transcribe"), central);
    startButton_->setObjectName(QStringLiteral("startButton"));
    startButton_->setDefault(true);
    startButton_->setMinimumHeight(36);
    startButton_->setMinimumWidth(220);
    QFont startFont = startButton_->font();
    startFont.setBold(true);
    startButton_->setFont(startFont);
    cancelButton_ = new QPushButton(tr("Cancel"), central);
    cancelButton_->setObjectName(QStringLiteral("cancelButton"));
    cancelButton_->setMinimumHeight(36);
    cancelButton_->hide();
    actions->addStretch(1);
    actions->addWidget(startButton_);
    actions->addWidget(cancelButton_);
    actions->addStretch(1);
    layout->addLayout(actions);

    // --- сообщение об ошибке или предупреждение
    auto* banner = new QFrame(central);
    banner->setObjectName(QStringLiteral("banner"));
    auto* bannerLayout = new QHBoxLayout(banner);
    bannerText_ = new QLabel(banner);
    bannerText_->setObjectName(QStringLiteral("bannerText"));
    bannerText_->setWordWrap(true);
    bannerText_->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::LinksAccessibleByMouse);
    bannerText_->setOpenExternalLinks(true);
    bannerDetails_ = new QPushButton(tr("Details"), banner);
    bannerRetry_ = new QPushButton(tr("Try again"), banner);
    auto* bannerClose = new QToolButton(banner);
    bannerClose->setText(QStringLiteral("✕"));
    bannerClose->setAutoRaise(true);
    bannerLayout->addWidget(bannerText_, 1);
    bannerLayout->addWidget(bannerDetails_);
    bannerLayout->addWidget(bannerRetry_);
    bannerLayout->addWidget(bannerClose);
    banner_ = banner;
    banner_->hide();
    layout->addWidget(banner_);

    // --- ход обработки
    auto* progress = new QGroupBox(tr("Progress"), central);
    auto* progressLayout = new QVBoxLayout(progress);
    stages_ = new StagePanel(progress);
    progressLayout->addWidget(stages_);
    progressBox_ = progress;
    progressBox_->hide();
    layout->addWidget(progressBox_);

    // --- шаг 3: ноты
    splitter_ = new QSplitter(Qt::Horizontal, central);
    preview_ = new PdfPreview(splitter_);
    preview_->clear(tr("The score will appear here.\n\nPaste a link above and press "
                       "«Transcribe». Analysing a video takes a few minutes."));
    auto* side = new QScrollArea(splitter_);
    side->setWidgetResizable(true);
    side->setFrameShape(QFrame::NoFrame);
    side->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    result_ = new ResultPanel(side);
    side->setWidget(result_);
    side->setMinimumWidth(400);
    splitter_->addWidget(preview_);
    splitter_->addWidget(side);
    splitter_->setStretchFactor(0, 3);
    splitter_->setStretchFactor(1, 1);
    splitter_->setCollapsible(1, false);
    // До первого результата справа нечего показывать: на старте — только
    // ссылка и кнопка (сценарий в три шага, #40).
    side_ = side;
    side_->hide();
    layout->addWidget(splitter_, 1);

    // --- журнал
    auto* logBox = new QGroupBox(tr("Log"), central);
    auto* logLayout = new QVBoxLayout(logBox);
    log_ = new QPlainTextEdit(logBox);
    log_->setObjectName(QStringLiteral("logView"));
    log_->setReadOnly(true);
    log_->setMaximumBlockCount(kLogLines);
    log_->setMinimumHeight(120);
    logLayout->addWidget(log_);
    logBox_ = logBox;
    logBox_->hide();
    layout->addWidget(logBox_);

    setCentralWidget(central);
    status_ = new QLabel(this);
    statusBar()->addWidget(status_, 1);
    logToggle_ = new QToolButton(this);
    logToggle_->setText(tr("Log"));
    logToggle_->setCheckable(true);
    logToggle_->setAutoRaise(true);
    statusBar()->addPermanentWidget(logToggle_);
    status_->setText(tr("Ready"));
    resize(1180, 820);

    connect(openFile_, &QPushButton::clicked, this, &MainWindow::browse);
    connect(startButton_, &QPushButton::clicked, this, &MainWindow::start);
    connect(source_, &QLineEdit::returnPressed, this, &MainWindow::start);
    connect(cancelButton_, &QPushButton::clicked, this, &MainWindow::cancel);
    connect(settingsButton_, &QToolButton::clicked, this, &MainWindow::openSettings);
    connect(helpButton_, &QToolButton::clicked, this, &MainWindow::showAbout);
    connect(bannerClose, &QToolButton::clicked, this, &MainWindow::hideBanner);
    connect(bannerRetry_, &QPushButton::clicked, this, &MainWindow::start);
    connect(bannerDetails_, &QPushButton::clicked, this, [this]() {
        logToggle_->setChecked(true);
        log_->verticalScrollBar()->setValue(log_->verticalScrollBar()->maximum());
    });
    connect(logToggle_, &QToolButton::toggled, logBox_, &QWidget::setVisible);
    connect(result_, &ResultPanel::rebuildRequested, this, &MainWindow::rebuild);
    connect(result_, &ResultPanel::saveRequested, this, &MainWindow::save);
    connect(result_, &ResultPanel::openInEditorRequested, this, &MainWindow::openInEditor);
    connect(result_, &ResultPanel::showFolderRequested, this, &MainWindow::showFolder);
    auto* escape = new QShortcut(QKeySequence(Qt::Key_Escape), this);
    connect(escape, &QShortcut::activated, this, [this]() {
        if (running_) cancel();
    });
}

void MainWindow::setSource(const QString& source) { source_->setText(source); }

bool MainWindow::isBusy() const { return running_; }

PipelineOptions MainWindow::currentOptions(bool withCorrections) const {
    PipelineOptions options = settings_->baseOptions();
    options.quantizeStrength = result_->quantizeStrength();
    if (withCorrections) result_->applyCorrections(&options);
    return options;
}

void MainWindow::start() {
    if (running_) return;
    const QString source = source_->text().trimmed();
    if (source.isEmpty()) {
        showBanner(QStringLiteral("warning"),
                   tr("Paste a link to a video or choose a file on the disk."));
        source_->setFocus();
        return;
    }
    hideBanner();
    // Новый ролик — свои тональность и размер: прошлые поправки сбрасываются.
    result_->resetCorrections();
    preview_->clear(tr("Processing…"));
    last_ = PipelineOutcome();
    runningSource_ = source;
    stages_->reset(false);
    progressBox_->show();
    setRunning(true);
    appendLog(tr("— start: %1").arg(source));
    loggedStage_ = Stage::Unknown;
    thread_->run(source, currentOptions(false));
}

void MainWindow::rebuild() {
    if (running_ || !last_.ok) return;
    hideBanner();
    stages_->reset(true);
    progressBox_->show();
    setRunning(true);
    appendLog(tr("— rebuild"));
    const PipelineOptions options = currentOptions(true);
    ActionLog::note(QStringLiteral("run"),
                    QStringLiteral("rebuild: bpm %1 · key %2 · meter %3 · quantize %4")
                        .arg(options.bpm > 0 ? QString::number(options.bpm) : QStringLiteral("auto"),
                             options.key.isEmpty() ? QStringLiteral("auto") : options.key,
                             options.meter.isEmpty() ? QStringLiteral("auto") : options.meter,
                             QString::number(options.quantizeStrength, 'f', 2)));
    loggedStage_ = Stage::Unknown;
    thread_->rebuild(options);
}

void MainWindow::cancel() {
    if (!running_) return;
    thread_->worker()->requestCancel();
    cancelButton_->setEnabled(false);
    status_->setText(tr("Cancelling… the current step is being finished"));
}

void MainWindow::setRunning(bool running) {
    running_ = running;
    startButton_->setEnabled(!running);
    source_->setEnabled(!running);
    openFile_->setEnabled(!running);
    settingsButton_->setEnabled(!running);
    cancelButton_->setVisible(running);
    cancelButton_->setEnabled(running);
    result_->setBusy(running);
    if (running) status_->setText(tr("Processing…"));
}

void MainWindow::onStarted(bool rebuild) {
    status_->setText(rebuild ? tr("Rebuilding the score…") : tr("Processing…"));
}

void MainWindow::onProgress(Stage stage, double fraction) {
    if (stage != loggedStage_) {
        loggedStage_ = stage;
        ActionLog::note(QStringLiteral("stage"), stageName(stage));
    }
    stages_->update(stage, fraction);
}

void MainWindow::onFinished(const PipelineOutcome& outcome, bool rebuild) {
    stages_->finish(outcome.ok);
    ActionLog::note(rebuild ? QStringLiteral("rebuilt") : QStringLiteral("result"),
                    outcomeLine(outcome, stages_->elapsedText()));
    setRunning(false);
    if (outcome.ok) {
        last_ = outcome;
        result_->showOutcome(outcome);
        side_->show();
        progressBox_->hide();  // итог — в строке состояния, место — нотам
        showPreview();
        const QString title = outcome.summary.value(QStringLiteral("title")).toString();
        setWindowTitle(title.isEmpty() ? tr("Piano Score Transcriber")
                                       : tr("%1 — Piano Score Transcriber").arg(title));
        status_->setText(rebuild ? tr("Score rebuilt in %1").arg(stages_->elapsedText())
                                 : tr("Done in %1").arg(stages_->elapsedText()));
        for (const QString& warning : outcome.warnings()) appendLog(tr("note: %1").arg(warning));
        if (!rebuild) QApplication::alert(this);
    } else if (outcome.cancelled) {
        status_->setText(tr("Cancelled"));
        showBanner(QStringLiteral("info"), tr("Processing was cancelled."), QString(), !rebuild);
        if (!rebuild) preview_->clear(tr("Processing was cancelled."));
    } else {
        status_->setText(tr("Error"));
        appendLog(outcome.details);
        showBanner(QStringLiteral("error"), outcome.message, outcome.details, !rebuild);
        if (!rebuild) {
            preview_->clear(tr("No score: the processing stopped with an error."));
        } else {
            result_->showOutcome(last_);  // прежний результат остаётся
        }
        QApplication::alert(this);
    }
    emit processingFinished(outcome.ok);
}

void MainWindow::showPreview() {
    const QString pdf = last_.file(QStringLiteral("pdf"));
    if (!pdf.isEmpty() && preview_->load(pdf)) return;
    if (settings_->buildPdf()) {
        preview_->clear(tr("No preview: the PDF was not typeset (MuseScore not found or failed).\n\n"
                           "MIDI and MusicXML are ready — save them on the right. The path to "
                           "MuseScore can be set in Settings (⚙)."));
    } else {
        preview_->clear(tr("PDF typesetting is turned off in Settings. MIDI and MusicXML are "
                           "ready — save them on the right."));
    }
}

void MainWindow::showBanner(const QString& kind, const QString& message, const QString& details,
                            bool retry, bool rich) {
    int style = 0;
    if (kind == QStringLiteral("warning")) style = 1;
    if (kind == QStringLiteral("info")) style = 2;
    banner_->setStyleSheet(QString::fromLatin1(kBannerStyles[style]));
    ActionLog::note(QStringLiteral("banner"),
                    kind + QStringLiteral(": ") +
                        (rich ? QTextDocumentFragment::fromHtml(message).toPlainText() : message));
    banner_->setProperty("kind", kind);
    bannerText_->setText(rich ? message
                              : message.toHtmlEscaped().replace(QLatin1Char('\n'),
                                                                QStringLiteral("<br>")));
    bannerDetailsText_ = details;
    bannerDetails_->setVisible(!details.isEmpty());
    bannerRetry_->setVisible(retry);
    banner_->show();
}

void MainWindow::hideBanner() { banner_->hide(); }

void MainWindow::appendLog(const QString& line) {
    if (line.isEmpty()) return;
    ActionLog::note(QStringLiteral("journal"), line);
    log_->appendPlainText(line);
}

void MainWindow::browse() {
    const QString filter =
        tr("Video and audio (*.mp4 *.mkv *.webm *.mov *.avi *.wav *.mp3 *.flac *.ogg *.m4a);;"
           "All files (*)");
    const QString file = QFileDialog::getOpenFileName(this, tr("Choose a video"),
                                                      settings_->saveDir(), filter);
    ActionLog::note(QStringLiteral("file"), file.isEmpty() ? QStringLiteral("open: cancelled")
                                                           : QStringLiteral("open: ") + file);
    if (!file.isEmpty()) source_->setText(QDir::toNativeSeparators(file));
}

void MainWindow::save(const QString& kind) {
    const QString from = last_.file(kind);
    if (from.isEmpty()) return;
    const QFileInfo info(from);
    QString filter;
    if (kind == QStringLiteral("pdf")) {
        filter = tr("PDF (*.pdf)");
    } else if (kind == QStringLiteral("midi")) {
        filter = tr("MIDI (*.mid)");
    } else {
        filter = tr("MusicXML (*.musicxml)");
    }
    const QString target = QFileDialog::getSaveFileName(
        this, tr("Save the score"), QDir(settings_->saveDir()).filePath(info.fileName()), filter);
    if (target.isEmpty()) {
        ActionLog::note(QStringLiteral("save"), kind + QStringLiteral(": cancelled"));
        return;
    }
    if (QFileInfo(target).absoluteFilePath() == info.absoluteFilePath()) return;
    if (QFile::exists(target)) QFile::remove(target);
    if (!QFile::copy(from, target)) {
        showBanner(QStringLiteral("error"), tr("Could not save the file: %1")
                                                .arg(QDir::toNativeSeparators(target)));
        return;
    }
    settings_->setSaveDir(QFileInfo(target).absolutePath());
    ActionLog::note(QStringLiteral("save"), kind + QStringLiteral(": ") + target);
    status_->setText(tr("Saved: %1").arg(QDir::toNativeSeparators(target)));
}

void MainWindow::openInEditor() {
    const QString file = last_.file(QStringLiteral("musicxml"));
    if (file.isEmpty()) return;
    if (!QDesktopServices::openUrl(QUrl::fromLocalFile(file))) {
        showBanner(QStringLiteral("warning"),
                   tr("No program is associated with MusicXML files. Install MuseScore "
                      "(musescore.org) or open the saved file in your score editor."));
    }
}

void MainWindow::showFolder() {
    const QString file = last_.file(QStringLiteral("musicxml"));
    if (!file.isEmpty()) QDesktopServices::openUrl(QUrl::fromLocalFile(QFileInfo(file).absolutePath()));
}

void MainWindow::openSettings() {
    SettingsDialog dialog(settings_, backend_, python_, this);
    if (dialog.exec() == QDialog::Accepted) {
        result_->setNoteNames(settings_->noteNames());
        checkTools();
    }
}

void MainWindow::checkTools() {
    const QVariantMap status = backend_->toolStatus(settings_->baseOptions());
    QStringList components;
    for (auto it = status.cbegin(); it != status.cend(); ++it) {
        const QString value = it.value().toString();
        components << it.key() + QLatin1Char('=') + (value.isEmpty() ? QStringLiteral("(empty)") : value);
    }
    ActionLog::note(QStringLiteral("components"), components.join(QStringLiteral(" · ")));
    if (status.value(QStringLiteral("ffmpeg")).toString().isEmpty()) {
        showBanner(QStringLiteral("error"),
                   tr("FFmpeg was not found — videos cannot be processed without it. "
                      "Install it (Windows: winget install Gyan.FFmpeg) and restart the program."));
    } else if (const QString youtube = status.value(QStringLiteral("youtube")).toString();
               !youtube.isEmpty()) {
        // Ролики с YouTube не скачаются, файлы с диска — разбираются как обычно.
        showBanner(QStringLiteral("warning"),
                   tr("Videos from YouTube will not download until this is fixed (video files "
                      "from the computer work as usual). The quickest way: Settings (⚙) → "
                      "Components → «Update the YouTube loader».") +
                       QLatin1Char('\n') + youtube);
    } else if (settings_->buildPdf() && status.value(QStringLiteral("musescore")).toString().isEmpty()) {
        showBanner(QStringLiteral("warning"),
                   tr("MuseScore was not found: the notes will be saved as MIDI and MusicXML, "
                      "but there will be no PDF and no preview. Free download: "
                      "<a href=\"https://musescore.org/download\">musescore.org</a>; if it is "
                      "installed elsewhere, set the path in Settings."),
                   QString(), false, true);
    } else if (!status.value(QStringLiteral("transcription")).toString().isEmpty()) {
        showBanner(QStringLiteral("info"),
                   tr("Sound recognition is not installed: the notes will come from the picture "
                      "only, without checking by sound. It can be installed in Settings (⚙) → "
                      "Components."));
    }
}

void MainWindow::showAbout() {
    QMessageBox::about(
        this, tr("About the program"),
        tr("<h3>Piano Score Transcriber</h3>"
           "<p>Writes out sheet music from piano visualizer videos: the notes are recognised "
           "from the falling blocks on the picture and checked against the sound.</p>"
           "<p>The result is an automatic transcription: check it against the recording and "
           "correct it in a score editor if needed.</p>"
           "<p>Diploma project, Python and C++/Qt. "
           "<a href=\"https://github.com/TToJlkoBHuK/Music_Information_Retrieval\">Source "
           "code</a>.</p>"));
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (running_) {
        const auto answer = QMessageBox::question(
            this, tr("Processing is running"),
            tr("The video is still being processed. Stop and quit?"));
        if (answer != QMessageBox::Yes) {
            event->ignore();
            return;
        }
        status_->setText(tr("Stopping…"));
        thread_->stop();
    }
    preview_->clear();  // отпустить файл PDF: папку сеанса удалят после окна
    settings_->setWindowGeometry(saveGeometry());
    settings_->sync();
    event->accept();
}

void MainWindow::dragEnterEvent(QDragEnterEvent* event) {
    if (!running_ && (event->mimeData()->hasUrls() || event->mimeData()->hasText())) {
        event->acceptProposedAction();
    }
}

void MainWindow::dropEvent(QDropEvent* event) {
    const QMimeData* mime = event->mimeData();
    if (mime->hasUrls() && !mime->urls().isEmpty()) {
        const QUrl url = mime->urls().first();
        source_->setText(url.isLocalFile() ? QDir::toNativeSeparators(url.toLocalFile())
                                           : url.toString());
    } else if (mime->hasText()) {
        source_->setText(mime->text().trimmed());
    }
    event->acceptProposedAction();
}

}  // namespace mir
