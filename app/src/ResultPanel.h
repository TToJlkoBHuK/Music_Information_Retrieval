#pragma once

// Итог разбора и ручные поправки (#42, F-31, F-34).
//
// Автоматика ошибается, поэтому рядом с нотами — то, что она определила
// (тональность, размер, темп, согласие каналов), и поля, где это можно
// поправить. «Пересобрать» строит ноты заново из уже разобранного ролика:
// видео и звук повторно не анализируются, это секунды.

#include "AppSettings.h"
#include "Backend.h"

#include <QVariantList>
#include <QWidget>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QSlider;

namespace mir {

class ResultPanel : public QWidget {
    Q_OBJECT
public:
    explicit ResultPanel(QWidget* parent = nullptr);

    // Справочники от конвейера: 24 тональности и размеры.
    void setChoices(const QVariantList& keys, const QStringList& meters);
    void setNoteNames(NoteNames names);
    void setQuantizeStrength(double strength);

    // Показать итог сборки.
    void showOutcome(const PipelineOutcome& outcome);
    // Сбросить поправки — для нового ролика.
    void resetCorrections();
    void setBusy(bool busy);

    // Поправки пользователя: музыкальные поля PipelineOptions.
    void applyCorrections(PipelineOptions* options) const;
    double quantizeStrength() const;

    bool hasFile(const QString& kind) const;

signals:
    void rebuildRequested();
    void saveRequested(const QString& kind);
    void openInEditorRequested();
    void showFolderRequested();
    void quantizeStrengthChanged(double strength);

private:
    void refreshTexts();
    void updateEnabled();
    void updateQuantizeLabel();

    QLabel* keyValue_;
    QLabel* meterValue_;
    QLabel* tempoValue_;
    QLabel* sizeValue_;
    QLabel* agreementValue_;
    QLabel* warnings_;
    QCheckBox* autoTempo_;
    QDoubleSpinBox* tempo_;
    QComboBox* key_;
    QComboBox* meter_;
    QSlider* quantize_;
    QLabel* quantizeValue_;
    QPushButton* rebuild_;
    QPushButton* savePdf_;
    QPushButton* saveMidi_;
    QPushButton* saveXml_;
    QPushButton* openEditor_;
    QPushButton* showFolder_;

    QVariantList keys_;
    QVariantMap summary_;
    NoteNames names_ = NoteNames::Russian;
    bool busy_ = false;
};

}  // namespace mir
