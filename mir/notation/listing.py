"""Нотный текст словами — для сверки с нотами в консоли.

```
Такт 1 · 0:05.1
  правая : соль#3 1/8т  до#4 1/8т  ми4 1/8т | соль#3 1/8т  до#4 1/8т  ми4 1/8т | …
  левая  : до#2+до#3 1
```

Высоты — русскими названиями с октавой в научной нотации (до первой
октавы — до4) и знаками по тональности: в до-диез миноре — «си#3», а не
«до4». Длительности — долями целой: 1/4 — четверть, точка — с точкой,
«т» — триольная, «~» — лига к следующей ноте. Вертикальная черта
разделяет доли.
"""

from __future__ import annotations

from fractions import Fraction

from mir.notation.key_detector import spell
from mir.notation.model import LOWER, UPPER, Element, Key, Measure, Score

__all__ = ["describe_score", "duration_name", "format_measures", "pitch_name"]

_STEPS_RU = {"C": "до", "D": "ре", "E": "ми", "F": "фа", "G": "соль", "A": "ля", "B": "си"}
_ALTER = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}

_PLAIN_NAMES = {
    Fraction(6): "1.",
    Fraction(4): "1",
    Fraction(3): "1/2.",
    Fraction(2): "1/2",
    Fraction(3, 2): "1/4.",
    Fraction(1): "1/4",
    Fraction(3, 4): "1/8.",
    Fraction(1, 2): "1/8",
    Fraction(3, 8): "1/16.",
    Fraction(1, 4): "1/16",
    Fraction(1, 8): "1/32",
    Fraction(2, 3): "1/4т",
    Fraction(1, 3): "1/8т",
    Fraction(1, 6): "1/16т",
}

_STAFF_NAMES = {UPPER: "правая", LOWER: "левая"}


def pitch_name(pitch: int, key: Key) -> str:
    """Русское название высоты в тональности: 61 в до-диез миноре → «до#4»."""
    step, alter, octave = spell(pitch, key)
    return f"{_STEPS_RU[step]}{_ALTER[alter]}{octave}"


def duration_name(value: Fraction) -> str:
    """Длительность в четвертях → «1/4», «1/8т», «1/2.»."""
    return _PLAIN_NAMES.get(value, f"{value}ч")


def _element_text(element: Element, key: Key) -> str:
    if element.is_rest:
        return f"пауза {duration_name(element.duration)}"
    pitches = "+".join(pitch_name(p, key) for p in element.pitches)
    tie = "~" if element.tie_start else ""
    return f"{pitches} {duration_name(element.duration)}{tie}"


def _voice_text(elements: list[Element], key: Key, beat: Fraction) -> str:
    parts: list[str] = []
    for element in elements:
        if parts and (element.offset / beat).denominator == 1:
            parts.append("|")
        parts.append(_element_text(element, key))
    return "  ".join(parts)


def _time(seconds: float) -> str:
    minutes, rest = divmod(max(seconds, 0.0), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def format_measure(measure: Measure, score: Score) -> str:
    """Один такт: заголовок и строка на каждый голос."""
    title = "Затакт" if measure.pickup else f"Такт {measure.number}"
    lines = [f"{title} · {_time(measure.start_time)}"]
    if measure.dynamics:
        marks = ", ".join(mark for _, mark in measure.dynamics)
        lines[0] += f" · {marks}"
    for staff in (UPPER, LOWER):
        voices = measure.staff_voices(staff)
        for voice in voices:
            label = _STAFF_NAMES[staff]
            if len(voices) > 1:
                label += f" {voice}"
            text = _voice_text(measure.voices[(staff, voice)], score.key, score.meter.beat_ql)
            lines.append(f"  {label:<8}: {text}")
    return "\n".join(lines)


def format_measures(score: Score, first: int = 1, last: int | None = None) -> str:
    """Такты с номерами от `first` до `last` включительно (затакт — номер 0)."""
    chosen = [m for m in score.measures if m.number >= first and (last is None or m.number <= last)]
    return "\n\n".join(format_measure(m, score) for m in chosen)


def describe_score(score: Score) -> str:
    """Сводка: тональность, размер, темп, станы, предупреждения."""
    meter = score.meter
    if meter.compound:
        division = "доля — четверть с точкой, делится на три восьмые"
    elif meter.triplets:
        division = "доля — четверть, деление на три записано триолями"
    else:
        division = "доля — четверть"
    lines = [f"тональность     : {score.key.name_ru()} ({score.key.signature_ru()})"]
    if score.key_alternatives:
        others = ", ".join(f"{k.name_ru()} {v:.2f}" for k, v in score.key_alternatives[:2])
        lines[-1] += f"; далее: {others}"
    lines.append(f"размер          : {meter} — {division}")
    if score.meter_alternatives:
        others = ", ".join(f"{m} {v:.2f}" for m, v in score.meter_alternatives[:2])
        lines[-1] += f"; уверенность {score.meter_confidence:.2f}, далее: {others}"
    reference = "четверть с точкой" if meter.compound else "четверть"
    lines.append(f"темп            : {reference} = {score.beat_bpm:.0f} в минуту")
    pulses = meter.pulses_per_beat
    if pulses > 1:
        lines[-1] += f" (трекер нашёл пульсацию в {pulses} раза чаще — это деление доли)"
    hands = "по цвету блоков" if score.hands_from_video else "по высоте и охвату руки"
    lines.append(f"станы           : {hands}")
    full = [m for m in score.measures if not m.pickup]
    pickup = " и затакт" if len(full) < len(score.measures) else ""
    lines.append(f"тактов          : {len(full)}{pickup}, нот {len(score.notes)}")
    for warning in score.warnings:
        lines.append(f"предупреждение  : {warning}")
    return "\n".join(lines)
