#pragma once

// Установка распознавания звука из окна программы (#45).
//
// PyTorch в дистрибутив не входит: CPU-сборка весит около 1 ГБ в
// установленном виде, CUDA-сборка — ещё больше, а нужна она не всем
// (без неё ноты берутся по видео). Поэтому дистрибутив несёт pip, и эта
// кнопка ставит PyTorch и библиотеку модели во встроенный Python —
// так же, как `run audio-setup` у разработчика. Веса модели (172 МБ)
// скачиваются при первом разборе сами.

#include <QDialog>
#include <QProcess>
#include <QStringList>

class QLabel;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;

namespace mir {

class InstallDialog : public QDialog {
    Q_OBJECT
public:
    // python — интерпретатор, в который ставить; cuda — сборка для видеокарты.
    InstallDialog(const QString& python, bool cuda, QWidget* parent = nullptr);

    // Команды установки — отдельно, чтобы их можно было проверить тестом.
    static QList<QStringList> commands(bool cuda);

    bool succeeded() const { return succeeded_; }

public slots:
    void start();

protected:
    void reject() override;

private slots:
    void readOutput();
    void stepFinished(int exitCode, QProcess::ExitStatus status);

private:
    void runStep();
    void finish(bool ok, const QString& message);

    QString python_;
    QList<QStringList> steps_;
    int step_ = -1;
    bool succeeded_ = false;
    QProcess process_;
    QLabel* status_;
    QProgressBar* progress_;
    QPlainTextEdit* output_;
    QPushButton* startButton_;
    QPushButton* closeButton_;
};

}  // namespace mir
