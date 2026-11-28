"""Синтетика для этапа 5: ноты с известной записью и сетка темпа к ним.

Главный пример — начало «Лунной сонаты» (такты 1–4): триоли правой руки
поверх басовых октав. На нём сходится всё, ради чего этап сделан:
трекер темпа находит триольную восьмую, а не четверть; триоли
соль-диеза малой октавы лежат ниже до первой октавы, но играет их
правая рука; в четвёртом такте — си-диез.
"""

from __future__ import annotations

import numpy as np

from mir.common.types import NoteEvent, TempoMap

QUARTER = 60.0 / 41.0
"""Четверть «Лунной сонаты» в исполнении Rousseau, секунды."""

TRIPLET = QUARTER / 3

MOONLIGHT_TRIPLETS = [
    [(56, 61, 64)] * 4,
    [(56, 61, 64)] * 4,
    [(57, 61, 64), (57, 61, 64), (57, 62, 66), (57, 62, 66)],
    [(56, 60, 66), (56, 61, 64), (56, 61, 63), (54, 60, 63)],
]
"""Триоли правой руки по долям тактов 1–4 (номера MIDI)."""

MOONLIGHT_BASS = [
    [((37, 49), 0, 4)],
    [((35, 47), 0, 4)],
    [((33, 45), 0, 2), ((30, 42), 2, 4)],
    [((32, 44), 0, 4)],
]
"""Басовые октавы: высоты, начало и конец в долях такта."""


def moonlight_opening(
    start: float = 5.0, jitter: float = 0.015, seed: int = 0
) -> tuple[list[NoteEvent], TempoMap]:
    """Такты 1–4 «Лунной сонаты» и сетка темпа на уровне триольной восьмой.

    Args:
        start: Момент первой ноты, секунды.
        jitter: Разброс начала нот, секунды — неточность исполнения и
            распознавания.
        seed: Зерно генератора разброса.

    Returns:
        Ноты и сетка темпа, какую дал бы трекер: пульсация — триольная
        восьмая, 123 в минуту.
    """
    rng = np.random.default_rng(seed)
    notes: list[NoteEvent] = []
    for bar, beats in enumerate(MOONLIGHT_TRIPLETS):
        for beat, triplet in enumerate(beats):
            for index, pitch in enumerate(triplet):
                onset = start + (bar * 12 + beat * 3 + index) * TRIPLET
                onset += float(rng.normal(0, jitter))
                velocity = (52, 42, 38)[index]
                notes.append(NoteEvent(pitch, onset, onset + TRIPLET * 0.95, velocity))
    for bar, octaves in enumerate(MOONLIGHT_BASS):
        for pitches, first, last in octaves:
            onset = start + (bar * 4 + first) * QUARTER + float(rng.normal(0, jitter))
            offset = start + (bar * 4 + last) * QUARTER - 0.1
            for pitch in pitches:
                notes.append(NoteEvent(pitch, onset, offset, 56))
    pulses = TempoMap(beats=(start + np.arange(-3, 4 * 12 + 4) * TRIPLET).astype(np.float64))
    return sorted(notes, key=lambda n: n.onset), pulses


def steady_pulses(period: float, count: int, start: float = 0.0) -> TempoMap:
    """Ровная сетка темпа."""
    return TempoMap(beats=(start + np.arange(count) * period).astype(np.float64))


MelodyBar = tuple[
    list[tuple[int, int, int]],
    list[tuple[int, float, float]],
    list[tuple[tuple[int, ...], int, int]],
]
"""Триоли по долям, мелодия (высота, начало в долях, записанная длительность), бас."""

MOONLIGHT_MELODY_BARS: list[MelodyBar] = [
    (
        [(56, 61, 64)] * 4,
        [(68, 3.0, 0.75), (68, 3.78, 0.25)],
        [((37, 44, 49), 0, 4)],
    ),
    (
        [(56, 63, 66)] * 4,
        [(68, 0.0, 3.0), (68, 3.0, 0.75), (68, 3.78, 0.25)],
        [((36, 44, 48), 0, 4)],
    ),
    (
        [(56, 61, 64), (56, 61, 64), (57, 61, 66), (57, 61, 66)],
        [(68, 0.0, 2.0), (69, 2.0, 2.0)],
        [((37, 49), 0, 2), ((30, 42), 2, 4)],
    ),
    (
        [(56, 59, 64), (56, 59, 64), (57, 59, 63), (57, 59, 63)],
        [(68, 0.0, 2.0), (66, 2.0, 1.0), (71, 3.0, 1.0)],
        [((35, 47), 0, 2), ((35, 47), 2, 4)],
    ),
]
"""Такты 5–8: мелодия над триолями, пунктир на четвёртой доле тактов 5 и 6.

Шестнадцатая пунктира сыграна на 0.78 доли — после третьей ноты триоли,
как в записи Rousseau (В-17)."""


def moonlight_with_melody(
    start: float = 5.0, jitter: float = 0.01, seed: int = 0
) -> tuple[list[NoteEvent], TempoMap]:
    """Такты 1–8 «Лунной»: начало без мелодии и такты 5–8 с мелодией.

    Мелодия громче триолей (62 против 52–38) и под педалью отпущена рано —
    на 60 % записанной длительности: так её играют, и именно поэтому
    голоса нельзя разделить по длительностям (В-20).
    """
    notes, _ = moonlight_opening(start, jitter, seed)
    rng = np.random.default_rng(seed + 100)
    first = start + 4 * 4 * QUARTER
    for bar, (beats, melody, bass) in enumerate(MOONLIGHT_MELODY_BARS):
        bar_start = first + bar * 4 * QUARTER
        for beat, triplet in enumerate(beats):
            for index, pitch in enumerate(triplet):
                onset = bar_start + (beat * 3 + index) * TRIPLET + float(rng.normal(0, jitter))
                velocity = (52, 42, 38)[index]
                notes.append(NoteEvent(pitch, onset, onset + TRIPLET * 0.95, velocity))
        for pitch, position, length in melody:
            onset = bar_start + position * QUARTER + float(rng.normal(0, jitter))
            held = max(length * 0.6, 0.15) * QUARTER
            notes.append(NoteEvent(pitch, onset, onset + held, 62))
        for pitches, begin, end in bass:
            onset = bar_start + begin * QUARTER + float(rng.normal(0, jitter))
            offset = bar_start + end * QUARTER - 0.1
            for pitch in pitches:
                notes.append(NoteEvent(pitch, onset, offset, 56))
    pulses = TempoMap(beats=(start + np.arange(-3, 8 * 12 + 4) * TRIPLET).astype(np.float64))
    return sorted(notes, key=lambda n: n.onset), pulses
