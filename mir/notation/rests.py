"""Такты, лиги и паузы (#33, #34, F-16, F-18).

Голоса раскладываются по тактам: нота, пересекающая тактовую черту,
делится на части, связанные лигой. Затем каждая часть и каждый промежуток
без нот записываются **стандартными длительностями** — целой, половинной,
…, с точкой или триольной, — по правилам нотной записи:

* сумма длительностей в такте равна размеру точно (здесь и нужны дроби);
* знак не скрывает метрическую структуру. Короче доли — не выходит за
  пределы своей доли; от доли и длиннее — начинается на доле; в такте из
  четырёх долей не пересекает его середину, если не начинается с начала
  такта. Пауза на три доли со второй доли в 4/4 пишется как четвертная и
  половинная, а не как половинная с точкой;
* в доле с трёхдольным делением в простом размере используются только
  триольные длительности, и доля заполняется до конца — тогда триоль
  замыкается и получает скобку;
* такт, в котором голосу нечего играть, — одна целотактовая пауза; если
  молчит первый голос, а играет второй, такт записывается одним голосом.

Разложение жадное: на каждом шаге — самая крупная длительность, которая
укладывается в остаток и не нарушает правил.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from mir.common.logging import get_logger
from mir.common.types import TempoMap
from mir.notation.model import Element, Measure, Meter
from mir.notation.voices import VoiceChord

__all__ = ["decompose", "layout_measures"]

_log = get_logger(__name__)

_PLAIN = [Fraction(x) for x in ("6", "4", "3", "2", "3/2", "1", "3/4", "1/2", "3/8", "1/4", "1/8")]
"""Длительности в четвертях: целая с точкой, целая, половинная с точкой,
половинная, четверть с точкой, четверть, восьмая с точкой, восьмая,
шестнадцатая с точкой, шестнадцатая, тридцать вторая."""

_TRIPLET = [Fraction(2, 3), Fraction(1, 3), Fraction(1, 6)]
"""Триольные: четверть, восьмая, шестнадцатая."""

_BINARY_GRID = Fraction(1, 8)


def _on_binary_grid(value: Fraction) -> bool:
    return (value / _BINARY_GRID).denominator == 1


def decompose(
    start: Fraction,
    end: Fraction,
    meter: Meter,
    shift: Fraction = Fraction(0),
    unwritten: list[Fraction] | None = None,
) -> list[tuple[Fraction, Fraction]]:
    """Разложить отрезок такта на записываемые длительности.

    Args:
        start: Начало от начала такта, четверти.
        end: Конец, четверти.
        meter: Размер.
        shift: Метрическое положение начала такта — у затакта он
            начинается не с сильной доли.
        unwritten: Куда сложить остатки, которые стандартными
            длительностями не записать; без него — предупреждение в журнал
            на каждый такой остаток.

    Returns:
        Пары (начало, длительность) подряд, без промежутков.
    """
    beat = meter.beat_ql
    bar = meter.bar_ql
    pieces: list[tuple[Fraction, Fraction]] = []
    position = start
    while position < end:
        value = _largest(position + shift, end + shift, meter, beat, bar)
        if value is None:
            value = end - position
            if unwritten is None:
                _log.warning("длительность %s не раскладывается — записана как есть", value)
            else:
                unwritten.append(value)
        pieces.append((position, value))
        position += value
    return pieces


def _largest(
    position: Fraction, end: Fraction, meter: Meter, beat: Fraction, bar: Fraction
) -> Fraction | None:
    """Самая крупная допустимая длительность с метрической позиции `position`."""
    beat_start = (position // beat) * beat
    beat_end = beat_start + beat
    within_beat_end = min(end, beat_end)
    ternary = meter.triplets and not (
        _on_binary_grid(position - beat_start) and _on_binary_grid(within_beat_end - beat_start)
    )
    candidates = _TRIPLET if ternary else _PLAIN
    for value in candidates:
        if position + value > end:
            continue
        if value < beat:
            if position + value > beat_end:
                continue  # короче доли — внутри своей доли
        else:
            if ternary or position != beat_start or position + value > bar:
                continue  # от доли и длиннее — с начала доли и в пределах такта
            if not _ends_cleanly(position + value, end, beat):
                continue  # не обрывается внутри доли, которой нужны триоли
            if meter.compound and (value / beat).denominator != 1:
                continue  # в 6/8 длинные длительности — целые доли с точкой
            middle = bar / 2
            if meter.beats_per_bar == 4 and position < middle < position + value and position:
                continue  # середину такта из четырёх долей видно всегда
        return value
    return None


def _ends_cleanly(stop: Fraction, end: Fraction, beat: Fraction) -> bool:
    """Длинная длительность, кончающаяся внутри доли, не портит её остаток.

    Остаток доли должен остаться двоичным: иначе в одной доле смешались бы
    четверть с точкой и триоль.
    """
    beat_start = (stop // beat) * beat
    if stop == beat_start:
        return True
    rest_end = min(end, beat_start + beat)
    return _on_binary_grid(stop - beat_start) and _on_binary_grid(rest_end - beat_start)


@dataclass
class _Piece:
    """Часть аккорда внутри одного такта."""

    measure: int
    start: Fraction
    end: Fraction
    chord: VoiceChord
    tie_stop: bool
    tie_start: bool


def layout_measures(
    chords: Sequence[VoiceChord],
    meter: Meter,
    beats: TempoMap,
    origin: int = 0,
) -> list[Measure]:
    """Разложить голоса по тактам, разделить длительности, вставить паузы.

    Args:
        chords: Аккорды по голосам, время в долях сетки `beats`.
        meter: Размер.
        beats: Сетка долей такта — для времени начала тактов в секундах.
        origin: Доля, с которой начинается запись. Не кратная числу долей
            в такте — затакт: первый такт неполный.

    Returns:
        Такты по порядку; у затакта номер 0.
    """
    if not chords:
        return []
    beat = meter.beat_ql
    per_bar = meter.beats_per_bar
    pickup = origin % per_bar != 0
    first_bar = origin - origin % per_bar  # сильная доля такта, где начинается запись

    def to_ql(position: Fraction) -> Fraction:
        return (position - origin) * beat

    last = max(c.end for c in chords)
    bar_starts: list[Fraction] = [Fraction(0)]
    boundary = Fraction(first_bar + per_bar)
    while boundary < last:
        bar_starts.append(to_ql(boundary))
        boundary += per_bar
    bar_starts.append(to_ql(boundary))

    measures = []
    for index in range(len(bar_starts) - 1):
        number = index if pickup else index + 1
        start, end = bar_starts[index], bar_starts[index + 1]
        seconds = beats.beats_to_seconds(float(origin + start / beat))
        measures.append(Measure(number, start, end - start, seconds, pickup=pickup and index == 0))

    pieces = _split_at_barlines(chords, bar_starts, to_ql)
    # Нестандартные остатки — одной строкой на всю пьесу, с номерами
    # тактов: по строке на каждый журнал превращался в простыню.
    odd: Counter[Fraction] = Counter()
    odd_bars: list[int] = []
    for measure_index, measure in enumerate(measures):
        shift = meter.bar_ql - measure.length if measure.pickup else Fraction(0)
        mine = [p for p in pieces if p.measure == measure_index]
        for staff in (0, 1):
            voices = {1} | {p.chord.voice for p in mine if p.chord.staff == staff}
            filled = {}
            for voice in sorted(voices):
                own = sorted(
                    (p for p in mine if p.chord.staff == staff and p.chord.voice == voice),
                    key=lambda p: p.start,
                )
                unwritten: list[Fraction] = []
                filled[voice] = _fill_voice(own, measure, meter, shift, unwritten)
                if unwritten:
                    odd.update(unwritten)
                    if measure.number not in odd_bars:
                        odd_bars.append(measure.number)
            # Первый голос молчит весь такт, а второй играет — это один голос:
            # такт целой паузы над триолями читать незачем.
            if 2 in filled and all(e.is_rest for e in filled[1]):
                filled = {1: filled[2]}
            for voice, elements in filled.items():
                measure.voices[(staff, voice)] = elements
    if odd:
        _log.warning(
            "%d длительностей не записать стандартными знаками (%s) — записаны как есть; такты %s",
            sum(odd.values()),
            ", ".join(f"{value} ×{count}" for value, count in odd.most_common()),
            ", ".join(str(number) for number in odd_bars),
        )
    return measures


def _split_at_barlines(
    chords: Sequence[VoiceChord],
    bar_starts: list[Fraction],
    to_ql: Callable[[Fraction], Fraction],
) -> list[_Piece]:
    """Аккорды → части по тактам; части одного аккорда связаны лигами."""
    pieces: list[_Piece] = []
    for chord in chords:
        start, end = to_ql(chord.start), to_ql(chord.end)
        for index in range(len(bar_starts) - 1):
            bar_start, bar_end = bar_starts[index], bar_starts[index + 1]
            if end <= bar_start or start >= bar_end:
                continue
            piece_start, piece_end = max(start, bar_start), min(end, bar_end)
            pieces.append(
                _Piece(
                    index,
                    piece_start - bar_start,
                    piece_end - bar_start,
                    chord,
                    tie_stop=piece_start > start,
                    tie_start=piece_end < end,
                )
            )
    return pieces


def _fill_voice(
    pieces: list[_Piece],
    measure: Measure,
    meter: Meter,
    shift: Fraction,
    unwritten: list[Fraction],
) -> list[Element]:
    """Знаки голоса в такте: ноты с лигами и паузы в промежутках."""
    if not pieces:
        if measure.pickup:
            return _rests(Fraction(0), measure.length, meter, shift, unwritten)
        return [Element(Fraction(0), measure.length, full_measure=True)]
    elements: list[Element] = []
    cursor = Fraction(0)
    for piece in pieces:
        start = max(piece.start, cursor)  # перекрытие внутри голоса уже снято
        if start >= piece.end:
            continue
        if start > cursor:
            elements.extend(_rests(cursor, start, meter, shift, unwritten))
        parts = decompose(start, piece.end, meter, shift, unwritten)
        for number, (offset, value) in enumerate(parts):
            elements.append(
                Element(
                    offset,
                    value,
                    piece.chord.pitches,
                    tie_start=piece.tie_start or number < len(parts) - 1,
                    tie_stop=piece.tie_stop or number > 0,
                    velocity=piece.chord.velocity,
                )
            )
        cursor = piece.end
    if cursor < measure.length:
        elements.extend(_rests(cursor, measure.length, meter, shift, unwritten))
    return elements


def _rests(
    start: Fraction, end: Fraction, meter: Meter, shift: Fraction, unwritten: list[Fraction]
) -> list[Element]:
    return [
        Element(offset, value) for offset, value in decompose(start, end, meter, shift, unwritten)
    ]
