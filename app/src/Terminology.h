#pragma once

// Музыкальная терминология по-русски и по-английски (F-28, #44).
//
// Конвейер называет тональности латиницей («C# minor»), как music21 и
// MusicXML. Показывать их можно двумя способами — пользователь выбирает
// в настройках (#44 Б):
//
//   русские названия:  до-диез минор, си-бемоль мажор, четвертная
//   латинские:         C♯ minor, B♭ major, quarter
//
// Это не перевод интерфейса (tr), а выбор системы названий: музыкант,
// учившийся по латинским обозначениям, может читать их и в русском окне.

#include "AppSettings.h"

#include <QString>

namespace mir::terms {

// Тоника латиницей → название: «C#» → «до-диез» / «C♯».
QString tonicName(const QString& latin, NoteNames names);

// Тональность: «C# minor» → «до-диез минор» / «C♯ minor».
// Нераспознанная строка возвращается как есть.
QString keyName(const QString& latin, NoteNames names);

// Высота по номеру MIDI: 61 → «до-диез первой октавы» / «C♯4».
QString pitchName(int midi, NoteNames names);

// Длительность по имени MusicXML: quarter → «четвертная» / «quarter».
QString durationName(const QString& type, NoteNames names);

// Темп: «четверть = 92» / «♩ = 92»; в сложном размере — четверть с точкой.
QString tempoText(double bpm, bool compoundMeter, NoteNames names);

}  // namespace mir::terms
