#include "Terminology.h"

#include <QHash>
#include <QStringList>

#include <iterator>

namespace mir::terms {

namespace {

const QHash<QChar, QString> kStepsRu = {
    {QLatin1Char('C'), QStringLiteral("до")},   {QLatin1Char('D'), QStringLiteral("ре")},
    {QLatin1Char('E'), QStringLiteral("ми")},   {QLatin1Char('F'), QStringLiteral("фа")},
    {QLatin1Char('G'), QStringLiteral("соль")}, {QLatin1Char('A'), QStringLiteral("ля")},
    {QLatin1Char('B'), QStringLiteral("си")},
};

const QHash<QString, QString> kAccidentalsRu = {
    {QString(), QString()},
    {QStringLiteral("#"), QStringLiteral("-диез")},
    {QStringLiteral("##"), QStringLiteral("-дубль-диез")},
    {QStringLiteral("b"), QStringLiteral("-бемоль")},
    {QStringLiteral("bb"), QStringLiteral("-дубль-бемоль")},
};

const QHash<QString, QString> kAccidentalsEn = {
    {QString(), QString()},
    {QStringLiteral("#"), QStringLiteral("♯")},
    {QStringLiteral("##"), QStringLiteral("𝄪")},
    {QStringLiteral("b"), QStringLiteral("♭")},
    {QStringLiteral("bb"), QStringLiteral("𝄫")},
};

// Классы высоты с диезами: так их называет и listing в mir.notation.
const char* const kSharpSpelling[12] = {"C",  "C#", "D",  "D#", "E",  "F",
                                        "F#", "G",  "G#", "A",  "A#", "B"};

// Октавы по русской традиции: до первой октавы — номер MIDI 60.
const char* const kOctavesRu[] = {
    "субконтроктавы", "контроктавы", "большой октавы", "малой октавы", "первой октавы",
    "второй октавы",  "третьей октавы", "четвёртой октавы", "пятой октавы",
};

const QHash<QString, QString> kDurationsRu = {
    {QStringLiteral("breve"), QStringLiteral("бревис")},
    {QStringLiteral("whole"), QStringLiteral("целая")},
    {QStringLiteral("half"), QStringLiteral("половинная")},
    {QStringLiteral("quarter"), QStringLiteral("четвертная")},
    {QStringLiteral("eighth"), QStringLiteral("восьмая")},
    {QStringLiteral("16th"), QStringLiteral("шестнадцатая")},
    {QStringLiteral("32nd"), QStringLiteral("тридцать вторая")},
    {QStringLiteral("64th"), QStringLiteral("шестьдесят четвёртая")},
};

}  // namespace

QString tonicName(const QString& latin, NoteNames names) {
    const QString text = latin.trimmed();
    if (text.isEmpty()) return text;
    const QChar step = text.at(0).toUpper();
    const QString accidental = text.mid(1);
    if (!kStepsRu.contains(step) || !kAccidentalsRu.contains(accidental)) return latin;
    if (names == NoteNames::English) return QString(step) + kAccidentalsEn.value(accidental);
    return kStepsRu.value(step) + kAccidentalsRu.value(accidental);
}

QString keyName(const QString& latin, NoteNames names) {
    const QStringList parts = latin.trimmed().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (parts.size() != 2) return latin;
    const QString mode = parts.at(1).toLower();
    if (mode != QStringLiteral("major") && mode != QStringLiteral("minor")) return latin;
    const QString tonic = tonicName(parts.at(0), names);
    if (tonic == parts.at(0) && names == NoteNames::Russian) return latin;  // не распознана
    if (names == NoteNames::English) return tonic + QLatin1Char(' ') + mode;
    return tonic + (mode == QStringLiteral("major") ? QStringLiteral(" мажор")
                                                    : QStringLiteral(" минор"));
}

QString pitchName(int midi, NoteNames names) {
    if (midi < 0 || midi > 127) return QString::number(midi);
    const QString latin = QString::fromLatin1(kSharpSpelling[midi % 12]);
    const int octave = midi / 12 - 1;  // научная нотация: до первой октавы = C4
    if (names == NoteNames::English) return tonicName(latin, names) + QString::number(octave);
    const int index = octave;  // нулевая октава (ля, си) — субконтроктава
    if (index < 0 || index >= int(std::size(kOctavesRu))) return tonicName(latin, names);
    return tonicName(latin, names) + QLatin1Char(' ') + QString::fromUtf8(kOctavesRu[index]);
}

QString durationName(const QString& type, NoteNames names) {
    if (names == NoteNames::English) return type;
    return kDurationsRu.value(type, type);
}

QString tempoText(double bpm, bool compoundMeter, NoteNames names) {
    const QString value = QString::number(qRound(bpm));
    if (names == NoteNames::English) {
        return (compoundMeter ? QStringLiteral("♩. = ") : QStringLiteral("♩ = ")) + value;
    }
    return (compoundMeter ? QStringLiteral("четверть с точкой = ") : QStringLiteral("четверть = ")) +
           value;
}

}  // namespace mir::terms
