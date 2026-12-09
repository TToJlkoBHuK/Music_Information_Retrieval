#include "SettingsDialog.h"

#include "ActionLog.h"
#include "InstallDialog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QTabWidget>
#include <QUrl>
#include <QVBoxLayout>

namespace mir {

namespace {

void addChoice(QComboBox* combo, const QString& text, const QString& value) {
    combo->addItem(text, value);
}

void select(QComboBox* combo, const QString& value) {
    const int index = combo->findData(value);
    combo->setCurrentIndex(index >= 0 ? index : 0);
}

QString statusText(bool ok, const QString& good, const QString& bad) {
    const QString mark = ok ? QStringLiteral("<span style=\"color:#2e7d32\">✓</span> ")
                            : QStringLiteral("<span style=\"color:#c62828\">✗</span> ");
    return mark + (ok ? good : bad);
}

}  // namespace

SettingsDialog::SettingsDialog(AppSettings* settings, Backend* backend, const QString& python,
                               QWidget* parent)
    : QDialog(parent), settings_(settings), backend_(backend), python_(python) {
    setWindowTitle(tr("Settings"));
    setObjectName(QStringLiteral("settingsDialog"));
    auto* tabs = new QTabWidget(this);
    tabs_ = tabs;

    // --- Общие
    auto* general = new QWidget(tabs);
    auto* generalForm = new QFormLayout(general);
    language_ = new QComboBox(general);
    addChoice(language_, QStringLiteral("Русский"), QStringLiteral("ru"));
    addChoice(language_, QStringLiteral("English"), QStringLiteral("en"));
    select(language_, settings_->language());
    noteNames_ = new QComboBox(general);
    addChoice(noteNames_, tr("Russian: do, re, mi — C-sharp minor as «до-диез минор»"),
              QStringLiteral("ru"));
    addChoice(noteNames_, tr("Letter names: C, D, E — «C♯ minor»"), QStringLiteral("en"));
    select(noteNames_, settings_->noteNames() == NoteNames::English ? QStringLiteral("en")
                                                                     : QStringLiteral("ru"));
    QHBoxLayout* saveRow = nullptr;
    saveDir_ = pathEdit(general, settings_->saveDir(), true, tr("Folder for saved scores"), &saveRow);
    generalForm->addRow(tr("Interface language:"), language_);
    generalForm->addRow(tr("Note names:"), noteNames_);
    generalForm->addRow(tr("Save scores to:"), saveRow);
    auto* languageHint = new QLabel(tr("The interface language changes after a restart."), general);
    languageHint->setWordWrap(true);
    generalForm->addRow(languageHint);
    // Журнал действий: что нажималось и как шла обработка — для поиска ошибок.
    actionLog_ = new QCheckBox(tr("Keep a log of my actions (helps to find errors)"), general);
    actionLog_->setChecked(settings_->actionLog());
    actionLog_->setToolTip(tr("A text file on this computer: which buttons were pressed, what was "
                              "chosen, how the processing went. It is not sent anywhere."));
    auto* openLogs = new QPushButton(tr("Open the log folder"), general);
    auto* logRow = new QHBoxLayout();
    logRow->addWidget(actionLog_, 1);
    logRow->addWidget(openLogs);
    generalForm->addRow(logRow);
    connect(openLogs, &QPushButton::clicked, this, []() {
        QDir().mkpath(ActionLog::folder());
        QDesktopServices::openUrl(QUrl::fromLocalFile(ActionLog::folder()));
    });
    tabs->addTab(general, tr("General"));

    // --- Соединение
    auto* network = new QWidget(tabs);
    auto* networkForm = new QFormLayout(network);
    proxyMode_ = new QComboBox(network);
    addChoice(proxyMode_, tr("Automatic (recommended)"), QStringLiteral("auto"));
    addChoice(proxyMode_, tr("Direct connection"), QStringLiteral("none"));
    addChoice(proxyMode_, tr("Through a proxy"), QStringLiteral("manual"));
    select(proxyMode_, settings_->proxyMode());
    proxy_ = new QLineEdit(settings_->proxy(), network);
    proxy_->setPlaceholderText(QStringLiteral("http://127.0.0.1:2080"));
    networkForm->addRow(tr("Connection:"), proxyMode_);
    networkForm->addRow(tr("Proxy address:"), proxy_);
    auto* networkHint = new QLabel(
        tr("Automatic mode needs no setup: a VPN in TUN mode covers the program by itself, "
           "and in proxy mode the address is found among the usual ports. Enter it by hand only "
           "for a non-standard port or an external proxy."),
        network);
    networkHint->setWordWrap(true);
    networkForm->addRow(networkHint);
    tabs->addTab(network, tr("Connection"));
    connect(proxyMode_, &QComboBox::currentIndexChanged, this, &SettingsDialog::updateProxyField);
    updateProxyField();

    // --- Обработка
    auto* processing = new QWidget(tabs);
    auto* processingForm = new QFormLayout(processing);
    device_ = new QComboBox(processing);
    addChoice(device_, tr("Automatic"), QStringLiteral("auto"));
    addChoice(device_, tr("Processor (CPU)"), QStringLiteral("cpu"));
    addChoice(device_, tr("Graphics card (CUDA)"), QStringLiteral("cuda"));
    select(device_, settings_->device());
    pdf_ = new QCheckBox(tr("Typeset PDF with MuseScore"), processing);
    pdf_->setChecked(settings_->buildPdf());
    QHBoxLayout* museRow = nullptr;
    musescore_ = pathEdit(processing, settings_->musescore(), false, tr("MuseScore program"),
                          &museRow);
    musescore_->setPlaceholderText(tr("found automatically"));
    QHBoxLayout* cacheRow = nullptr;
    cacheDir_ = pathEdit(processing, settings_->cacheDir(), true, tr("Cache folder"), &cacheRow);
    cacheDir_->setPlaceholderText(QDir::toNativeSeparators(QDir::homePath() + QStringLiteral("/.mir_cache")));
    auto* clear = new QPushButton(tr("Clear downloaded videos"), processing);
    processingForm->addRow(tr("Sound recognition runs on:"), device_);
    processingForm->addRow(pdf_);
    processingForm->addRow(tr("MuseScore:"), museRow);
    processingForm->addRow(tr("Cache:"), cacheRow);
    processingForm->addRow(QString(), clear);
    tabs->addTab(processing, tr("Processing"));
    connect(clear, &QPushButton::clicked, this, &SettingsDialog::clearCache);

    // --- Компоненты
    auto* tools = new QWidget(tabs);
    auto* toolsLayout = new QFormLayout(tools);
    ffmpegStatus_ = new QLabel(tools);
    musescoreStatus_ = new QLabel(tools);
    networkStatus_ = new QLabel(tools);
    modelStatus_ = new QLabel(tools);
    youtubeStatus_ = new QLabel(tools);
    youtubeStatus_->setObjectName(QStringLiteral("youtubeStatus"));
    for (QLabel* label : {ffmpegStatus_, musescoreStatus_, networkStatus_, modelStatus_, youtubeStatus_}) {
        label->setWordWrap(true);
        label->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::LinksAccessibleByMouse);
        label->setOpenExternalLinks(true);
    }
    toolsLayout->addRow(QStringLiteral("FFmpeg:"), ffmpegStatus_);
    toolsLayout->addRow(QStringLiteral("MuseScore:"), musescoreStatus_);
    toolsLayout->addRow(tr("Sound recognition:"), networkStatus_);
    install_ = new QPushButton(tr("Install sound recognition…"), tools);
    install_->setObjectName(QStringLiteral("installSound"));
    install_->hide();
    toolsLayout->addRow(QString(), install_);
    connect(install_, &QPushButton::clicked, this, &SettingsDialog::installSound);
    toolsLayout->addRow(tr("Model weights:"), modelStatus_);
    toolsLayout->addRow(QStringLiteral("YouTube:"), youtubeStatus_);
    // Всегда под рукой: YouTube ломает загрузку и тогда, когда всё «в порядке».
    updateLoader_ = new QPushButton(tr("Update the YouTube loader…"), tools);
    updateLoader_->setObjectName(QStringLiteral("updateLoader"));
    updateLoader_->setVisible(!python_.isEmpty());
    toolsLayout->addRow(QString(), updateLoader_);
    connect(updateLoader_, &QPushButton::clicked, this, &SettingsDialog::updateLoader);
    auto* recheck = new QPushButton(tr("Check again"), tools);
    toolsLayout->addRow(QString(), recheck);
    tabs->addTab(tools, tr("Components"));
    connect(recheck, &QPushButton::clicked, this, &SettingsDialog::refreshTools);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &SettingsDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &SettingsDialog::reject);

    auto* layout = new QVBoxLayout(this);
    layout->addWidget(tabs);
    layout->addWidget(buttons);
    resize(620, 380);
    refreshTools();
}

QLineEdit* SettingsDialog::pathEdit(QWidget* parent, const QString& value, bool directory,
                                    const QString& caption, QHBoxLayout** row) {
    auto* edit = new QLineEdit(QDir::toNativeSeparators(value), parent);
    auto* browse = new QPushButton(tr("Browse…"), parent);
    *row = new QHBoxLayout();
    (*row)->addWidget(edit, 1);
    (*row)->addWidget(browse);
    connect(browse, &QPushButton::clicked, this, [this, edit, directory, caption]() {
        const QString start = edit->text().isEmpty() ? QDir::homePath() : edit->text();
        const QString chosen = directory ? QFileDialog::getExistingDirectory(this, caption, start)
                                         : QFileDialog::getOpenFileName(this, caption, start);
        if (!chosen.isEmpty()) edit->setText(QDir::toNativeSeparators(chosen));
    });
    return edit;
}

void SettingsDialog::updateProxyField() {
    proxy_->setEnabled(proxyMode_->currentData().toString() == QStringLiteral("manual"));
}

void SettingsDialog::refreshTools() {
    PipelineOptions options = settings_->baseOptions();
    options.musescore = QDir::fromNativeSeparators(musescore_->text().trimmed());
    options.cacheDir = QDir::fromNativeSeparators(cacheDir_->text().trimmed());
    const QVariantMap status = backend_->toolStatus(options);
    const QString ffmpeg = status.value(QStringLiteral("ffmpeg")).toString();
    ffmpegStatus_->setText(statusText(
        !ffmpeg.isEmpty(), QDir::toNativeSeparators(ffmpeg),
        tr("not found. Without it videos cannot be processed. Windows: "
           "<code>winget install Gyan.FFmpeg</code>, then restart the program.")));
    const QString muse = status.value(QStringLiteral("musescore")).toString();
    musescoreStatus_->setText(statusText(
        !muse.isEmpty(), QDir::toNativeSeparators(muse),
        tr("not found — there will be no PDF and no preview, MIDI and MusicXML still work. "
           "Free download: <a href=\"https://musescore.org/download\">musescore.org</a>.")));
    const QString problem = status.value(QStringLiteral("transcription")).toString();
    networkStatus_->setText(statusText(
        problem.isEmpty(), tr("installed"),
        tr("not installed — notes come from the picture only, without checking by sound.") +
            QStringLiteral("<br><small>") + problem.toHtmlEscaped().replace(QLatin1Char('\n'), QStringLiteral("<br>")) +
            QStringLiteral("</small>")));
    install_->setVisible(!problem.isEmpty() && !python_.isEmpty());
    const bool model = status.value(QStringLiteral("model")).toBool();
    modelStatus_->setText(model ? statusText(true, tr("downloaded"), QString())
                                : tr("will be downloaded on the first analysis (about 170 MB)"));
    // Загрузчик роликов: версия yt-dlp и движок JavaScript для защиты YouTube.
    const QString youtube = status.value(QStringLiteral("youtube")).toString();
    const QString runtime = status.value(QStringLiteral("js_runtime")).toString();
    youtubeStatus_->setText(statusText(
        youtube.isEmpty(),
        tr("ready — yt-dlp %1, JavaScript: %2")
            .arg(status.value(QStringLiteral("yt_dlp")).toString(),
                 QDir::toNativeSeparators(runtime).toHtmlEscaped()),
        youtube.toHtmlEscaped()));
    if (status.contains(QStringLiteral("error"))) {
        ffmpegStatus_->setText(status.value(QStringLiteral("error")).toString());
    }
}

void SettingsDialog::showComponents() { tabs_->setCurrentIndex(tabs_->count() - 1); }

void SettingsDialog::installSound() {
    InstallDialog dialog(python_, device_->currentData().toString() == QStringLiteral("cuda"), this);
    dialog.exec();
    refreshTools();
}

void SettingsDialog::updateLoader() {
    InstallDialog dialog(python_, InstallDialog::loaderPlan(), this);
    dialog.exec();
    refreshTools();
}

void SettingsDialog::clearCache() {
    const auto answer = QMessageBox::question(
        this, tr("Clear the cache"),
        tr("Delete downloaded videos? They will be downloaded again when needed. "
           "The sound model stays."));
    if (answer != QMessageBox::Yes) return;
    const qint64 freed = backend_->clearCache(QDir::fromNativeSeparators(cacheDir_->text().trimmed()));
    if (freed < 0) {
        QMessageBox::warning(this, tr("Clear the cache"), tr("The cache could not be cleared."));
    } else {
        QMessageBox::information(this, tr("Clear the cache"),
                                 tr("Freed %1 MB.").arg(double(freed) / (1024.0 * 1024.0), 0, 'f', 1));
    }
}

bool SettingsDialog::save() {
    const bool languageChanged = language_->currentData().toString() != settings_->language();
    settings_->setLanguage(language_->currentData().toString());
    settings_->setNoteNames(noteNames_->currentData().toString() == QStringLiteral("en")
                                ? NoteNames::English
                                : NoteNames::Russian);
    settings_->setSaveDir(QDir::fromNativeSeparators(saveDir_->text().trimmed()));
    settings_->setProxyMode(proxyMode_->currentData().toString());
    settings_->setProxy(proxy_->text());
    settings_->setDevice(device_->currentData().toString());
    settings_->setBuildPdf(pdf_->isChecked());
    settings_->setMusescore(QDir::fromNativeSeparators(musescore_->text().trimmed()));
    settings_->setCacheDir(QDir::fromNativeSeparators(cacheDir_->text().trimmed()));
    settings_->setActionLog(actionLog_->isChecked());
    settings_->sync();
    // Выключить — сразу; включить — сразу, если журнал открыт при запуске,
    // иначе со следующего запуска.
    ActionLog::setEnabled(actionLog_->isChecked());
    return languageChanged;
}

void SettingsDialog::accept() {
    if (proxyMode_->currentData().toString() == QStringLiteral("manual") &&
        proxy_->text().trimmed().isEmpty()) {
        QMessageBox::warning(this, tr("Settings"), tr("Enter the proxy address or choose "
                                                      "the automatic connection."));
        return;
    }
    if (save()) {
        QMessageBox::information(this, tr("Settings"),
                                 tr("The interface language will change after a restart."));
    }
    QDialog::accept();
}

}  // namespace mir
