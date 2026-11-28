"""Эталон нотного текста: «Лунная соната», ч. 1, такты 1–16.

Набрано по изданию SheetMusic-Free (общественное достояние) — тому, с
которым сверялся результат глазами. Голоса и станы — как в издании: в
тактах 13–14 триоли записаны на нижнем стане, а первая триоль такта 5 и
последняя такта 12 — тоже внизу. Размер в издании ¢ (2/2); длительности
в четвертях от этого не зависят.

Высоты — номера MIDI: си-диез и до, ми-диез и фа здесь одно и то же.

`reference_notes()` даёт ноты для `mir.eval.compare_scores`,
`write_reference_musicxml()` — тот же эталон файлом MusicXML для
`run compare` и `run notate --reference`.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from mir.eval import ScoreNote

T = Fraction(1, 3)
"""Триольная восьмая."""

Chord = tuple[int, ...]
Token = tuple[Chord, Fraction, str]
"""Знак: высоты (пусто — пауза), длительность и лига: "", "start" или "stop"."""


def _triplets(*groups: tuple[int, int, int]) -> list[Token]:
    return [((pitch,), T, "") for group in groups for pitch in group]


def _rest(duration: Fraction | int) -> Token:
    return ((), Fraction(duration), "")


def _note(pitches: Chord | int, duration: Fraction | int, tie: str = "") -> Token:
    chord = pitches if isinstance(pitches, tuple) else (pitches,)
    return (chord, Fraction(duration), tie)


C_E = (56, 61, 64)  # соль-диез — до-диез — ми

BARS: list[dict[tuple[int, int], list[Token]]] = [
    # 1
    {(0, 1): _triplets(C_E, C_E, C_E, C_E), (1, 1): [_note((37, 49), 4)]},
    # 2
    {(0, 1): _triplets(C_E, C_E, C_E, C_E), (1, 1): [_note((35, 47), 4)]},
    # 3
    {
        (0, 1): _triplets((57, 61, 64), (57, 61, 64), (57, 62, 66), (57, 62, 66)),
        (1, 1): [_note((33, 45), 2), _note((30, 42), 2)],
    },
    # 4
    {
        (0, 1): _triplets((56, 60, 66), (56, 61, 64), (56, 61, 63), (54, 60, 63)),
        (1, 1): [_note((32, 44), 2), _note((32, 44), 2)],
    },
    # 5: первая триоль — на нижнем стане
    {
        (0, 1): [_rest(3), _note(68, Fraction(3, 4)), _note(68, Fraction(1, 4))],
        (0, 2): [_rest(1), *_triplets(C_E, C_E, C_E)],
        (1, 1): [*_triplets((52, 56, 61)), _rest(3)],
        (1, 2): [_note((37, 44, 49), 4)],
    },
    # 6
    {
        (0, 1): [_note(68, 3), _note(68, Fraction(3, 4)), _note(68, Fraction(1, 4))],
        (0, 2): _triplets(*[(56, 63, 66)] * 4),
        (1, 1): [_note((36, 44, 48), 4)],
    },
    # 7
    {
        (0, 1): [_note(68, 2), _note(69, 2)],
        (0, 2): _triplets(C_E, C_E, (57, 61, 66), (57, 61, 66)),
        (1, 1): [_note((37, 49), 2), _note((30, 42), 2)],
    },
    # 8
    {
        (0, 1): [_note(68, 2), _note(66, 1), _note(71, 1)],
        (0, 2): _triplets((56, 59, 64), (56, 59, 64), (57, 59, 63), (57, 59, 63)),
        (1, 1): [_note((35, 47), 2), _note((35, 47), 2)],
    },
    # 9
    {
        (0, 1): [_note(64, 1), _rest(1), _rest(2)],
        (0, 2): _triplets(*[(56, 59, 64)] * 4),
        (1, 1): [_note((40, 52), 4)],
    },
    # 10
    {
        (0, 1): [_rest(2), _rest(1), _note(67, Fraction(3, 4)), _note(67, Fraction(1, 4))],
        (0, 2): _triplets(*[(55, 59, 64)] * 4),
        (1, 1): [_note((40, 52), 4)],
    },
    # 11
    {
        (0, 1): [_note(67, 3), _note(67, Fraction(3, 4)), _note(67, Fraction(1, 4))],
        (0, 2): _triplets(*[(55, 59, 65)] * 4),
        (1, 1): [_note((38, 50), 4)],
    },
    # 12: последняя триоль — на нижнем стане
    {
        (0, 1): [_note(67, 3), _note(66, 1)],
        (0, 2): [*_triplets((55, 60, 64), (55, 59, 64), (55, 61, 64)), _rest(1)],
        (1, 1): [_rest(3), *_triplets((54, 61, 64))],
        (1, 2): [_note((36, 48), 1), _note((35, 47), 1), _note((34, 46), 2)],
    },
    # 13: триоли — на нижнем стане
    {
        (0, 1): [_note(66, 2), _note(67, 1), _note(64, 1)],
        (1, 1): _triplets((54, 59, 62), (54, 59, 62), (55, 59, 61), (52, 59, 61)),
        (1, 2): [_note((35, 47), 2), _note(40, 1), _note(43, 1)],
    },
    # 14
    {
        (0, 1): [_note(66, 2), _note(66, 2)],
        (1, 1): _triplets((54, 59, 62), (54, 59, 62), (54, 58, 61), (54, 58, 61)),
        (1, 2): [_note(42, 2), _note((30, 42), 2)],
    },
    # 15: бас залигован в такт 16
    {
        (0, 1): [_rest(1), _rest(1), _rest(1), _note(71, 1)],
        (0, 2): _triplets((59, 62, 66), (59, 62, 66), (59, 63, 66), (59, 63, 66)),
        (1, 1): [_note((35, 47), 4, "start")],
    },
    # 16
    {
        (0, 1): [_note(72, 3), _note(70, 1)],
        (0, 2): _triplets(*[(59, 64, 67)] * 4),
        (1, 1): [
            _note((35, 47), 1, "stop"),
            _note((40, 52), 1),
            _note((43, 55), 1),
            _note((40, 52), 1),
        ],
    },
]
"""Такты 1–16 по голосам: (стан, голос) → знаки подряд от начала такта."""


def reference_notes() -> list[ScoreNote]:
    """Ноты эталона; залигованные части слиты в одну ноту."""
    notes: list[ScoreNote] = []
    open_ties: dict[tuple[int, int, int], ScoreNote] = {}
    for number, bar in enumerate(BARS, start=1):
        for (staff, voice), tokens in bar.items():
            offset = Fraction(0)
            for pitches, duration, tie in tokens:
                for pitch in pitches:
                    key = (staff, voice, pitch)
                    if tie == "stop":
                        start = open_ties.pop(key)
                        total = start.duration + duration
                        notes.append(
                            ScoreNote(start.measure, start.offset, total, pitch, staff, voice)
                        )
                        continue
                    note = ScoreNote(number, offset, duration, pitch, staff, voice)
                    if tie == "start":
                        open_ties[key] = note
                    else:
                        notes.append(note)
                offset += duration
    return notes


def write_reference_musicxml(path: Path) -> Path:
    """Записать эталон в MusicXML: два стана, голоса, лиги через такт."""
    import music21

    # Подсказки типов music21 разные в версиях 9 и 10 (в 9 `meter.TimeSignature`
    # не экспортирован явно), поэтому модуль — как в mir.export: без проверки имён.
    m21: Any = music21
    document = m21.stream.Score()
    document.metadata = m21.metadata.Metadata()
    document.metadata.title = "Лунная соната, такты 1–16 (эталон)"
    parts = []
    for staff in (0, 1):
        part = m21.stream.PartStaff(id=f"P1-Staff{staff + 1}")
        for number, bar in enumerate(BARS, start=1):
            measure = m21.stream.Measure(number=number)
            if number == 1:
                measure.insert(0, m21.clef.TrebleClef() if staff == 0 else m21.clef.BassClef())
                measure.insert(0, m21.key.KeySignature(4))
                measure.insert(0, m21.meter.TimeSignature("2/2"))
            for voice in sorted(v for s, v in bar if s == staff):
                container = m21.stream.Voice(id=str(voice))
                offset = Fraction(0)
                for pitches, duration, tie in bar[(staff, voice)]:
                    container.insert(float(offset), _sign(m21, pitches, duration, tie))
                    offset += duration
                measure.insert(0, container)
            part.append(measure)
        parts.append(part)
        document.insert(0, part)
    document.insert(0, m21.layout.StaffGroup(parts, symbol="brace", barTogether=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    document.write("musicxml", fp=str(path))
    return path


def _sign(m21: Any, pitches: Chord, duration: Fraction, tie: str) -> Any:
    """Знак music21: аккорд (или нота) с лигой либо пауза."""
    if not pitches:
        rest = m21.note.Rest()
        rest.duration = m21.duration.Duration(duration)
        return rest
    sound = m21.chord.Chord([m21.pitch.Pitch(midi=p) for p in pitches])
    if tie:
        sound.tie = m21.tie.Tie(tie)
    sound.duration = m21.duration.Duration(duration)
    return sound
