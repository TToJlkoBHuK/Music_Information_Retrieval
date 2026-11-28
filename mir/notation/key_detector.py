"""Тональность и запись высот (#32, F-15).

**Тональность — алгоритм Крумхансля — Шмуклера.** Строится распределение
классов высоты пьесы, взвешенное длительностью нот, и сравнивается
коэффициентом корреляции Пирсона с профилями мажора и минора
(Krumhansl, Kessler, 1982), повёрнутыми к каждой из 12 тоник. Ответ —
тональность с наибольшей корреляцией.

**Запись высот.** Одна чёрная клавиша — это и фа-диез, и соль-бемоль;
какая запись верна, решает тональность. Высота записывается той ступенью,
что ближе всего к тональности на линии квинт (… F C G D A E B F♯ C♯ …):
в ре мажоре клавиша 66 — фа-диез, в ля-бемоль мажоре клавиша 68 —
ля-бемоль. В миноре повышенные шестая и седьмая ступени (гармонический и
мелодический минор) пишутся от своих ступеней: в до-диез миноре вводный
тон — си-диез, а не до.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from mir.common.types import NoteEvent
from mir.notation.model import Key, spell_position

__all__ = ["KeyEstimate", "detect_key", "spell"]

MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
"""Профиль мажора Крумхансля — Кесслера: оценка ступеней от тоники."""

MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
"""Профиль минора Крумхансля — Кесслера."""

_WEIGHT_CAP_SECONDS = 2.0
"""Дольше нота весит как двухсекундная: у нот только из звука конец тянет
педаль, и одна такая нота перевесила бы десяток коротких."""

_STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass(frozen=True)
class KeyEstimate:
    """Найденная тональность.

    Attributes:
        key: Тональность.
        correlation: Корреляция распределения высот с её профилем.
        margin: Отрыв от второго места — мера уверенности.
        alternatives: Следующие тональности с их корреляцией.
    """

    key: Key
    correlation: float
    margin: float
    alternatives: list[tuple[Key, float]] = field(default_factory=list)


def pitch_class_histogram(notes: Sequence[NoteEvent]) -> npt.NDArray[np.float64]:
    """Распределение классов высоты, взвешенное длительностью."""
    weights = np.array([min(n.duration, _WEIGHT_CAP_SECONDS) for n in notes])
    classes = np.array([n.pitch % 12 for n in notes])
    return np.bincount(classes, weights=weights, minlength=12).astype(np.float64)


def detect_key(notes: Sequence[NoteEvent]) -> KeyEstimate:
    """Определить тональность по нотам.

    Returns:
        Тональность и уверенность. На пустом входе — до мажор
        с нулевой уверенностью.
    """
    if not notes:
        return KeyEstimate(Key(0, "major", 0), 0.0, 0.0)
    histogram = pitch_class_histogram(notes)
    scores: list[tuple[float, int, str]] = []
    for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        for tonic in range(12):
            rotated = np.roll(profile, tonic)
            value = 0.0 if histogram.std() == 0 else float(np.corrcoef(histogram, rotated)[0, 1])
            scores.append((value, tonic, mode))
    scores.sort(reverse=True)
    best, tonic, mode = scores[0]
    alternatives = [(Key.from_tonic(t, m), v) for v, t, m in scores[1:4]]
    return KeyEstimate(Key.from_tonic(tonic, mode), best, best - scores[1][0], alternatives)


def spell(pitch: int, key: Key) -> tuple[str, int, int]:
    """Запись высоты в тональности.

    Returns:
        Ступень (C … B), альтерация (−2 … +2) и октава в научной нотации:
        в до-диез миноре 60 → («B», +1, 3) — си-диез малой октавы.
    """
    pc = pitch % 12
    position = _position(pc, key)
    name = spell_position(position)
    step, alter = name[0], name.count("#") - name.count("b")
    octave = (pitch - _STEP_SEMITONES[step] - alter) // 12 - 1
    return step, alter, octave


def _position(pc: int, key: Key) -> int:
    """Позиция класса высоты на линии квинт, ближайшая к тональности."""
    if key.mode == "minor":
        tonic = key.tonic_position
        if pc == (key.tonic + 11) % 12:
            return tonic + 5  # вводный тон: седьмая ступень, повышенная
        if pc == (key.tonic + 9) % 12:
            return tonic + 3  # повышенная шестая ступень мелодического минора
    base = (7 * pc) % 12  # позиция по модулю 12: C 0, G 1, … F 11
    center = key.fifths + 2  # середина семи ступеней тональности
    candidates = [base - 12, base, base + 12]
    return min(
        candidates,
        key=lambda q: (abs(q - center), -q if key.fifths >= 0 else q),
    )
