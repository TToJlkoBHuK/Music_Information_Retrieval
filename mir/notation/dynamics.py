"""Динамические оттенки из громкости (#35, F-20).

Оттенок у каждой ноты дал бы нечитаемую кашу: громкость отдельных нот
скачет и от исполнения, и от распознавания. Поэтому громкость усредняется
по тактам скользящим окном `dynamics_window_beats`, переводится в оттенок
по шкале `dynamics_levels` (pp | p | mp | mf | f | ff), и знак ставится
только там, где оттенок сменился и держится хотя бы два такта, — или
сменился сразу на две ступени (внезапное forte).

Громкость берётся из звука: блок визуализатора её не кодирует. Шкала
громкости нейросети сжата к середине, поэтому границы — настройка, а не
константа MIDI.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from mir.config import NotationConfig
from mir.notation.model import Measure, Meter

__all__ = ["DYNAMICS", "assign_dynamics", "dynamic_for"]

DYNAMICS = ("pp", "p", "mp", "mf", "f", "ff")

_MARGIN = 3.0
"""Запас по громкости MIDI, на который надо выйти за границу оттенка, чтобы
он сменился."""


def dynamic_for(velocity: float, levels: Sequence[int]) -> str:
    """Оттенок для громкости MIDI."""
    return DYNAMICS[bisect_right(list(levels), velocity)]


def assign_dynamics(measures: list[Measure], meter: Meter, config: NotationConfig) -> None:
    """Расставить оттенки в тактах (верхний стан, у первой ноты такта)."""
    levels: list[float | None] = []
    for measure in measures:
        velocities = [
            element.velocity
            for elements in measure.voices.values()
            for element in elements
            if not element.is_rest and not element.tie_stop
        ]
        levels.append(float(np.median(velocities)) if velocities else None)

    # Окно в тактах по обе стороны: 4 доли в 4/4 — соседний такт с каждой стороны.
    reach = max(round(config.dynamics_window_beats / meter.beats_per_bar), 1)
    smooth: list[float | None] = []
    for index, level in enumerate(levels):
        window = [v for v in levels[max(index - reach, 0) : index + reach + 1] if v is not None]
        smooth.append(float(np.mean(window)) if level is not None and window else None)

    bounds = [0.0, *map(float, config.dynamics_levels), 128.0]
    current: int | None = None
    for index, (measure, value) in enumerate(zip(measures, smooth, strict=True)):
        if value is None:
            continue
        step = DYNAMICS.index(dynamic_for(value, config.dynamics_levels))
        if current is not None:
            # Гистерезис: на границе соседних оттенков громкость колеблется,
            # и без запаса знак менялся бы каждый такт.
            low, high = bounds[current] - _MARGIN, bounds[current + 1] + _MARGIN
            if low <= value < high:
                continue
            following = next((v for v in smooth[index + 1 :] if v is not None), value)
            lasting = DYNAMICS.index(dynamic_for(following, config.dynamics_levels)) == step
            if not lasting and abs(step - current) < 2:
                continue
        measure.dynamics.append((_first_note_offset(measure), DYNAMICS[step]))
        current = step


def _first_note_offset(measure: Measure) -> Fraction:
    starts = [
        element.offset
        for elements in measure.voices.values()
        for element in elements
        if not element.is_rest
    ]
    return min(starts) if starts else Fraction(0)
