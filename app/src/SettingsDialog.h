#pragma once

// Дополнительные настройки (⚙): всё техническое, что музыканту обычно
// трогать не нужно (#40) — язык, названия нот, соединение, где считать
// нейросеть, MuseScore, кэш. И проверка внешних программ: найдены ли
// FFmpeg, MuseScore и нейросеть, — с объяснением, что делать, если нет.

#include "AppSettings.h"
#include "Backend.h"

#include <QDialog>

class QCheckBox;
class QComboBox;
class QHBoxLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QTabWidget;

namespace mir {

class SettingsDialog : public QDialog {
    Q_OBJECT
public:
    // python — встроенный интерпретатор: в него ставится распознавание
    // звука (InstallDialog). Пусто — кнопки установки нет.
    SettingsDialog(AppSettings* settings, Backend* backend, const QString& python = QString(),
                   QWidget* parent = nullptr);

    // Открыть сразу вкладку «Компоненты».
    void showComponents();

    // Сохранить в AppSettings. true — сменился язык: нужен перезапуск.
    bool save();

public slots:
    void accept() override;
    void refreshTools();

private:
    QLineEdit* pathEdit(QWidget* parent, const QString& value, bool directory,
                        const QString& caption, QHBoxLayout** row);
    void clearCache();
    void updateProxyField();
    void installSound();
    void updateLoader();

    AppSettings* settings_;
    Backend* backend_;
    QString python_;
    QTabWidget* tabs_;
    QPushButton* install_;
    QPushButton* updateLoader_;
    QComboBox* language_;
    QComboBox* noteNames_;
    QLineEdit* saveDir_;
    QCheckBox* actionLog_;
    QComboBox* proxyMode_;
    QLineEdit* proxy_;
    QComboBox* device_;
    QCheckBox* pdf_;
    QLineEdit* musescore_;
    QLineEdit* cacheDir_;
    QLabel* ffmpegStatus_;
    QLabel* musescoreStatus_;
    QLabel* networkStatus_;
    QLabel* modelStatus_;
    QLabel* youtubeStatus_;
};

}  // namespace mir
