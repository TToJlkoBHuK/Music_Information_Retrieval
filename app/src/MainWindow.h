#pragma once

// Главное окно (#41, F-29): вставил ссылку → нажал кнопку → получил ноты.
//
// Всё остальное убрано с первого плана (#40): поправки к нотам появляются
// рядом с результатом, технические настройки — за кнопкой ⚙.

#include "AppSettings.h"
#include "Backend.h"
#include "PipelineWorker.h"

#include <QMainWindow>

class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QSplitter;
class QToolButton;

namespace mir {

class PdfPreview;
class ResultPanel;
class StagePanel;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    MainWindow(Backend* backend, AppSettings* settings, QWidget* parent = nullptr);
    ~MainWindow() override;

    // Для тестов и запуска с аргументом: подставить источник.
    void setSource(const QString& source);
    // Встроенный Python: в него ставится распознавание звука из настроек.
    void setPythonExecutable(const QString& python) { python_ = python; }
    bool isBusy() const;

    PdfPreview* preview() const { return preview_; }
    ResultPanel* resultPanel() const { return result_; }
    StagePanel* stagePanel() const { return stages_; }

public slots:
    void start();
    void rebuild();
    void cancel();
    void appendLog(const QString& line);
    void openSettings();
    void showAbout();
    // Проверка внешних программ при запуске: без FFmpeg разбор невозможен,
    // без свежего yt-dlp и движка JavaScript не скачиваются ролики YouTube.
    void checkTools();

signals:
    // Обработка закончилась (для тестов и автоматического запуска).
    void processingFinished(bool ok);

protected:
    void closeEvent(QCloseEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;

private slots:
    void onStarted(bool rebuild);
    void onProgress(mir::Stage stage, double fraction);
    void onFinished(const mir::PipelineOutcome& outcome, bool rebuild);
    void browse();
    void save(const QString& kind);
    void openInEditor();
    void showFolder();

private:
    void buildUi();
    void setRunning(bool running);
    // kind: error, warning, info. rich — сообщение уже размечено (ссылки).
    void showBanner(const QString& kind, const QString& message, const QString& details = QString(),
                    bool retry = false, bool rich = false);
    void hideBanner();
    void showPreview();
    PipelineOptions currentOptions(bool withCorrections) const;

    Backend* backend_;
    AppSettings* settings_;
    PipelineThread* thread_;

    QLineEdit* source_;
    QPushButton* openFile_;
    QPushButton* startButton_;
    QPushButton* cancelButton_;
    QToolButton* settingsButton_;
    QToolButton* helpButton_;
    QWidget* banner_;
    QLabel* bannerText_;
    QPushButton* bannerDetails_;
    QPushButton* bannerRetry_;
    QWidget* progressBox_;
    StagePanel* stages_;
    QSplitter* splitter_;
    QWidget* side_;
    PdfPreview* preview_;
    ResultPanel* result_;
    QWidget* logBox_;
    QPlainTextEdit* log_;
    QToolButton* logToggle_;
    QLabel* status_;

    PipelineOutcome last_;
    QString bannerDetailsText_;
    QString runningSource_;
    QString python_;
    bool running_ = false;
    Stage loggedStage_ = Stage::Unknown;  // журнал действий: смена этапа
};

}  // namespace mir
