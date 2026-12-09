#include "ResultPanel.h"

#include "Terminology.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QSlider>
#include <QVBoxLayout>

#include <initializer_list>

namespace mir {

namespace {

QLabel* valueLabel(QWidget* parent, const char* name) {
    auto* label = new QLabel(parent);
    label->setObjectName(QString::fromLatin1(name));
    label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    label->setWordWrap(true);
    return label;
}

// Колесо мыши над списком, полем с числом или ползунком меняет значение,
// даже если человек просто прокручивал панель: на тестовом прогоне
// прокрутка прошла через «Размер» и перебрала все двенадцать вариантов.
// Пока элемент не в фокусе, колесо достаётся панели и прокручивает её.
class WheelGuard : public QObject {
public:
    using QObject::QObject;

    void guard(QWidget* widget) {
        widget->setFocusPolicy(Qt::StrongFocus);
        widget->installEventFilter(this);
    }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() == QEvent::Wheel && !static_cast<QWidget*>(watched)->hasFocus()) {
            event->ignore();  // не принято — Qt передаст колесо родителю
            return true;
        }
        return false;
    }
};

}  // namespace

ResultPanel::ResultPanel(QWidget* parent) : QWidget(parent) {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    // --- что определилось
    auto* found = new QGroupBox(tr("Detected"), this);
    auto* form = new QFormLayout(found);
    keyValue_ = valueLabel(found, "keyValue");
    meterValue_ = valueLabel(found, "meterValue");
    tempoValue_ = valueLabel(found, "tempoValue");
    sizeValue_ = valueLabel(found, "sizeValue");
    agreementValue_ = valueLabel(found, "agreementValue");
    form->addRow(tr("Key:"), keyValue_);
    form->addRow(tr("Time signature:"), meterValue_);
    form->addRow(tr("Tempo:"), tempoValue_);
    form->addRow(tr("Length:"), sizeValue_);
    form->addRow(tr("Channel agreement:"), agreementValue_);
    agreementValue_->setToolTip(
        tr("Share of notes confirmed by both the picture and the sound. "
           "Below 60 % the channels disagree a lot: check the result carefully."));
    warnings_ = new QLabel(found);
    warnings_->setObjectName(QStringLiteral("warnings"));
    warnings_->setWordWrap(true);
    warnings_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    form->addRow(warnings_);
    layout->addWidget(found);

    // --- поправки
    auto* fix = new QGroupBox(tr("Correct and rebuild"), this);
    auto* grid = new QGridLayout(fix);
    autoTempo_ = new QCheckBox(tr("auto"), fix);
    autoTempo_->setObjectName(QStringLiteral("autoTempo"));
    autoTempo_->setChecked(true);
    tempo_ = new QDoubleSpinBox(fix);
    tempo_->setObjectName(QStringLiteral("tempoSpin"));
    tempo_->setRange(20.0, 300.0);
    tempo_->setDecimals(0);
    tempo_->setSuffix(tr(" bpm"));
    tempo_->setValue(90.0);
    tempo_->setEnabled(false);
    tempo_->setToolTip(tr("Beats per minute. Set it if the tempo was detected twice too fast "
                          "or too slow."));
    key_ = new QComboBox(fix);
    key_->setObjectName(QStringLiteral("keyCombo"));
    meter_ = new QComboBox(fix);
    meter_->setObjectName(QStringLiteral("meterCombo"));
    quantize_ = new QSlider(Qt::Horizontal, fix);
    quantize_->setObjectName(QStringLiteral("quantizeSlider"));
    quantize_->setRange(0, 100);
    quantize_->setValue(70);
    quantize_->setTickPosition(QSlider::TicksBelow);
    quantize_->setTickInterval(10);
    quantize_->setToolTip(
        tr("How strongly notes are pulled to simple rhythms. Left — closer to how it was "
           "played, right — simpler notation."));
    quantizeValue_ = new QLabel(fix);
    auto* wheel = new WheelGuard(this);
    for (QWidget* widget : {static_cast<QWidget*>(tempo_), static_cast<QWidget*>(key_),
                            static_cast<QWidget*>(meter_), static_cast<QWidget*>(quantize_)}) {
        wheel->guard(widget);
    }
    auto* tempoRow = new QHBoxLayout();
    tempoRow->addWidget(tempo_, 1);
    tempoRow->addWidget(autoTempo_);
    grid->addWidget(new QLabel(tr("Tempo:"), fix), 0, 0);
    grid->addLayout(tempoRow, 0, 1);
    grid->addWidget(new QLabel(tr("Key:"), fix), 1, 0);
    grid->addWidget(key_, 1, 1);
    grid->addWidget(new QLabel(tr("Time signature:"), fix), 2, 0);
    grid->addWidget(meter_, 2, 1);
    grid->addWidget(new QLabel(tr("Quantization:"), fix), 3, 0);
    grid->addWidget(quantize_, 3, 1);
    grid->addWidget(quantizeValue_, 4, 1);
    rebuild_ = new QPushButton(tr("Rebuild the score"), fix);
    rebuild_->setObjectName(QStringLiteral("rebuildButton"));
    rebuild_->setToolTip(tr("Build the notes again with these settings. The video is not "
                            "analysed again: it takes seconds."));
    grid->addWidget(rebuild_, 5, 0, 1, 2);
    grid->setColumnStretch(1, 1);
    layout->addWidget(fix);

    // --- файлы
    auto* files = new QGroupBox(tr("Files"), this);
    auto* buttons = new QVBoxLayout(files);
    savePdf_ = new QPushButton(tr("Save PDF…"), files);
    saveMidi_ = new QPushButton(tr("Save MIDI…"), files);
    saveXml_ = new QPushButton(tr("Save MusicXML…"), files);
    openEditor_ = new QPushButton(tr("Open in score editor"), files);
    openEditor_->setToolTip(tr("Open MusicXML in the program associated with it, for example "
                               "MuseScore, to fix the notes by hand."));
    showFolder_ = new QPushButton(tr("Show folder"), files);
    savePdf_->setObjectName(QStringLiteral("savePdf"));
    saveMidi_->setObjectName(QStringLiteral("saveMidi"));
    saveXml_->setObjectName(QStringLiteral("saveMusicXml"));
    for (QPushButton* button : {savePdf_, saveMidi_, saveXml_, openEditor_, showFolder_}) {
        buttons->addWidget(button);
    }
    layout->addWidget(files);
    layout->addStretch(1);

    connect(autoTempo_, &QCheckBox::toggled, this, [this]() { updateEnabled(); });
    connect(quantize_, &QSlider::valueChanged, this, [this]() {
        updateQuantizeLabel();
        emit quantizeStrengthChanged(quantizeStrength());
    });
    connect(rebuild_, &QPushButton::clicked, this, &ResultPanel::rebuildRequested);
    connect(savePdf_, &QPushButton::clicked, this, [this]() { emit saveRequested("pdf"); });
    connect(saveMidi_, &QPushButton::clicked, this, [this]() { emit saveRequested("midi"); });
    connect(saveXml_, &QPushButton::clicked, this, [this]() { emit saveRequested("musicxml"); });
    connect(openEditor_, &QPushButton::clicked, this, &ResultPanel::openInEditorRequested);
    connect(showFolder_, &QPushButton::clicked, this, &ResultPanel::showFolderRequested);
    updateQuantizeLabel();
    refreshTexts();
}

void ResultPanel::setChoices(const QVariantList& keys, const QStringList& meters) {
    keys_ = keys;
    meter_->clear();
    meter_->addItem(QString(), QString());  // «авто» — подпись в refreshTexts
    for (const QString& meter : meters) meter_->addItem(meter, meter);
    refreshTexts();
}

void ResultPanel::setNoteNames(NoteNames names) {
    names_ = names;
    refreshTexts();
}

void ResultPanel::setQuantizeStrength(double strength) {
    quantize_->setValue(qRound(qBound(0.0, strength, 1.0) * 100));
}

double ResultPanel::quantizeStrength() const { return quantize_->value() / 100.0; }

void ResultPanel::updateQuantizeLabel() {
    const int value = quantize_->value();
    QString mood;
    if (value < 30) {
        mood = tr("close to the performance");
    } else if (value < 70) {
        mood = tr("balanced");
    } else {
        mood = tr("simple rhythms");
    }
    quantizeValue_->setText(QStringLiteral("%1 % — %2").arg(value).arg(mood));
}

void ResultPanel::refreshTexts() {
    // Тональности: подписи зависят от выбранных названий нот, значение —
    // латиницей, как его понимает конвейер.
    const QString chosenKey = key_->currentData().toString();
    const QString foundKey = summary_.value(QStringLiteral("key")).toString();
    key_->blockSignals(true);
    key_->clear();
    key_->addItem(foundKey.isEmpty() ? tr("auto")
                                     : tr("auto (%1)").arg(terms::keyName(foundKey, names_)),
                  QString());
    for (const QVariant& item : keys_) {
        const QVariantMap key = item.toMap();
        const QString latin = key.value(QStringLiteral("key")).toString();
        const QString signature = key.value(QStringLiteral("signature_ru")).toString();
        QString label = terms::keyName(latin, names_);
        if (names_ == NoteNames::Russian && !signature.isEmpty()) {
            label += QStringLiteral(" — %1").arg(signature);
        }
        key_->addItem(label, latin);
    }
    const int keyIndex = key_->findData(chosenKey);
    key_->setCurrentIndex(keyIndex >= 0 ? keyIndex : 0);
    key_->blockSignals(false);

    const QString foundMeter = summary_.value(QStringLiteral("meter")).toString();
    if (meter_->count() == 0) meter_->addItem(QString(), QString());
    meter_->setItemText(0, foundMeter.isEmpty() ? tr("auto") : tr("auto (%1)").arg(foundMeter));

    if (summary_.isEmpty()) {
        for (QLabel* label : {keyValue_, meterValue_, tempoValue_, sizeValue_, agreementValue_}) {
            label->setText(QStringLiteral("—"));
        }
        warnings_->clear();
        warnings_->hide();
        updateEnabled();
        return;
    }

    keyValue_->setText(terms::keyName(foundKey, names_));
    const QStringList meterOthers = summary_.value(QStringLiteral("meter_alternatives")).toStringList();
    meterValue_->setText(meterOthers.isEmpty()
                             ? foundMeter
                             : tr("%1 (also possible: %2)").arg(foundMeter, meterOthers.join(QStringLiteral(", "))));
    const bool compound = summary_.value(QStringLiteral("compound")).toBool();
    const double bpm = summary_.value(QStringLiteral("bpm")).toDouble();
    tempoValue_->setText(terms::tempoText(bpm, compound, names_));
    // Поле темпа начинается с найденного: поправить проще, чем набрать.
    if (autoTempo_->isChecked() && bpm > 0) tempo_->setValue(bpm);
    sizeValue_->setText(tr("%1 bars, %2 notes")
                            .arg(summary_.value(QStringLiteral("measures")).toInt())
                            .arg(summary_.value(QStringLiteral("notes")).toInt()));

    const bool video = summary_.value(QStringLiteral("has_video")).toBool();
    const int confirmed = summary_.value(QStringLiteral("notes_confirmed")).toInt();
    const int videoOnly = summary_.value(QStringLiteral("notes_video_only")).toInt();
    const int audioOnly = summary_.value(QStringLiteral("notes_audio_only")).toInt();
    if (!video) {
        agreementValue_->setText(tr("sound only — nothing to compare with"));
    } else if (confirmed == 0) {
        agreementValue_->setText(videoOnly > 0 ? tr("picture only — the sound was not recognised")
                                               : tr("sound only — the keyboard was not found"));
    } else {
        const double share = summary_.value(QStringLiteral("agreement")).toDouble();
        const QString color = share >= 0.8 ? QStringLiteral("#2e7d32")
                              : share >= 0.6 ? QStringLiteral("#ef6c00")
                                             : QStringLiteral("#c62828");
        agreementValue_->setText(
            tr("<b style=\"color:%1\">%2 %</b> (both: %3, picture only: %4, sound only: %5)")
                .arg(color)
                .arg(qRound(share * 100))
                .arg(confirmed)
                .arg(videoOnly)
                .arg(audioOnly));
    }

    const QStringList warnings = PipelineOutcome{true, false, {}, {}, summary_}.warnings();
    if (warnings.isEmpty()) {
        warnings_->hide();
    } else {
        QStringList items;
        for (const QString& warning : warnings) items << warning.toHtmlEscaped();
        warnings_->setText(QStringLiteral("<b>%1</b><ul style=\"margin-left:-20px\"><li>%2</li></ul>")
                               .arg(tr("Please note:"), items.join(QStringLiteral("</li><li>"))));
        warnings_->show();
    }

    savePdf_->setToolTip(hasFile(QStringLiteral("pdf"))
                             ? QString()
                             : tr("No PDF: MuseScore was not found. Its path can be set in Settings."));
    updateEnabled();
}

void ResultPanel::updateEnabled() {
    // Поправлять и сохранять можно, когда ноты есть и ничего не считается.
    const bool ready = !busy_ && !summary_.isEmpty();
    for (QWidget* widget :
         std::initializer_list<QWidget*>{rebuild_, key_, meter_, autoTempo_, quantize_}) {
        widget->setEnabled(ready);
    }
    tempo_->setEnabled(ready && !autoTempo_->isChecked());
    savePdf_->setEnabled(ready && hasFile(QStringLiteral("pdf")));
    saveMidi_->setEnabled(ready && hasFile(QStringLiteral("midi")));
    saveXml_->setEnabled(ready && hasFile(QStringLiteral("musicxml")));
    openEditor_->setEnabled(ready && hasFile(QStringLiteral("musicxml")));
    showFolder_->setEnabled(ready && hasFile(QStringLiteral("musicxml")));
}

void ResultPanel::showOutcome(const PipelineOutcome& outcome) {
    summary_ = outcome.summary;
    refreshTexts();
}

void ResultPanel::resetCorrections() {
    summary_.clear();
    autoTempo_->setChecked(true);
    key_->setCurrentIndex(0);
    meter_->setCurrentIndex(0);
    refreshTexts();
}

void ResultPanel::setBusy(bool busy) {
    busy_ = busy;
    updateEnabled();
}

void ResultPanel::applyCorrections(PipelineOptions* options) const {
    options->bpm = autoTempo_->isChecked() ? 0.0 : tempo_->value();
    options->key = key_->currentData().toString();
    options->meter = meter_->currentData().toString();
    options->quantizeStrength = quantizeStrength();
}

bool ResultPanel::hasFile(const QString& kind) const {
    return !summary_.value(QStringLiteral("files")).toMap().value(kind).toString().isEmpty();
}

}  // namespace mir
