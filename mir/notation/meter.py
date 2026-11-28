"""Тактовый размер и сильные доли (#33, F-16).

Трекер темпа находит одну регулярную пульсацию — и не обязательно ту, что
записана в нотах долей. У «Лунной сонаты» это триольная восьмая (123 в
минуту), а доля — четверть (41 в минуту): в ней три пульсации (В-06).
Поэтому размер — это выбор двух множителей: сколько пульсаций в доле и
сколько долей в такте, — и фазы, то есть где сильная доля.

**Признак — акценты.** На каждой пульсации считается, насколько она
выделена: длинными нотами (агогический акцент — длинная нота обычно
начинается на сильной доле), громкостью и басом. Сильные доли отмечены
всем этим сразу.

**Модель — метрическая сетка.** Гипотеза о размере задаёт вес каждой
пульсации: число уровней метра, на которые она попадает (пульсация, доля,
половина такта, такт; Lerdahl, Jackendoff, 1983). Сравниваются гипотезы
по коэффициенту корреляции между весами и акцентами: лишний уровень,
которого нет в музыке, корреляцию понижает, поэтому сложная гипотеза
выигрывает, только если акценты её подтверждают.

**Сбои трекера.** Трекер иногда вставляет лишнюю пульсацию или
пропускает настоящую (на «Лунной сонате» — раз в несколько десятков
тактов), и единая фаза на весь ролик после первого же сбоя съезжает.
Поэтому метрическая позиция каждой пульсации ищется скрытой марковской
моделью: из позиции $s$ следующая пульсация переходит в $s + 1$ бесплатно,
а в $s$ (лишняя пульсация) или $s + 2$ (пропущенная) — за штраф
`_SLIP_COST`. Награда пульсации — её акцент, умноженный на метрический
вес позиции. Алгоритм Витерби находит самую выгодную расстановку, и сетка
долей строится уже по ней: лишние пульсации выбрасываются, пропущенные
достраиваются посередине.

**Деление доли.** Если атаки между долями ложатся на трети доли, деление
трёхдольное. Чисто трёхдольное деление записывается сложным размером
(6/8, 12/8), а трёхдольное вперемешку с двоичным (триоли и пунктир, как в
«Лунной сонате») — простым размером с триолями.

Решает не только доля двоичных атак, но и **пунктир**: атаки на четверти и
трёх четвертях доли. В сложном размере их не записать — доля там делится
на шесть шестнадцатых, и 3/4 доли выпадает на тридцать вторую. На «Лунной»
таких атак 18 из 560 между долями (3 %, шестнадцатые пунктира мелодии), и
по общей доле двоичных (4 %) ролик проходил в 12/8, где пунктир
превращался в лиги и тридцать вторые. Случайно на эти позиции попадают
единицы атак: трети отстоят от них на 1/12 доли, втрое больше разброса
исполнения.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from mir.common.logging import get_logger
from mir.common.types import NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation.model import Meter

__all__ = ["MeterEstimate", "detect_meter", "pulse_accents"]

_log = get_logger(__name__)

_ON_PULSE = 0.2
"""Атака дальше этой доли пульсации от ближайшей — между пульсациями."""

_PULSES_PER_BEAT = (1, 3)
"""Сколько пульсаций трекера может входить в долю.

Двойку здесь не перебираем: ошибку темпа вдвое исправляет уже анализ звука
(`mir.audio.tempo`, выбор метрического уровня), а втрое — нет, и это
делается здесь."""

_BEATS_PER_BAR = (2, 3, 4)

_PREFERENCE = {4: 0.05, 3: 0.02, 2: 0.0}
"""Слабое предпочтение при почти равной оценке: 4/4 и 3/4 в фортепианной
литературе встречаются чаще 2/4. Это правило выбора при ничьей, а не
порог: настоящий 2/4 с равными сильными долями обгоняет 4/4 примерно
на 0.2 — вчетверо больше этой поправки."""

_SLIP_COST = 6.0
"""Штраф за сбой трекера (лишнюю или пропущенную пульсацию), в единицах
награды. Награда сильной доли такта — около 10, поэтому сбой признаётся,
только если без него не сходится хотя бы такт."""

_SUBDIVISION_TOLERANCE = 0.06
"""Насколько атака может отстоять от трети или четверти доли, доли."""

_DOTTED_MIN = 4
"""Столько атак на четвертях доли — уже пунктир, а не случайность."""

_DOTTED_SHARE = 0.01
"""…или такая доля атак между долями, если ролик длинный."""


@dataclass(frozen=True)
class MeterEstimate:
    """Найденный размер и его привязка к сетке темпа.

    Attributes:
        meter: Размер.
        beats: Сетка долей такта: доля 0 — сильная доля не позже первой
            ноты, через каждые `beats_per_bar` долей — снова сильная.
        confidence: Средняя награда пульсации в лучшей гипотезе —
            по смыслу корреляция акцентов с метрическими весами.
        alternatives: Другие размеры с их оценкой, по убыванию.
        slips: Сколько сбоев трекера исправлено.
        ternary_share: Доля атак между долями, лёгших на трети доли.
        binary_share: Доля атак между долями, лёгших на половину или четверти.
    """

    meter: Meter
    beats: TempoMap
    confidence: float
    alternatives: list[tuple[Meter, float]] = field(default_factory=list)
    slips: int = 0
    ternary_share: float = 0.0
    binary_share: float = 0.0


def pulse_accents(
    notes: Sequence[NoteEvent], pulses: TempoMap
) -> tuple[int, npt.NDArray[np.float64]]:
    """Насколько выделена каждая пульсация сетки темпа.

    Returns:
        Номер первой пульсации и акценты подряд начиная с неё.
        Акцент — сумма трёх признаков, каждый приведён к нулевому среднему
        и единичному разбросу: агогический (логарифм длительности нот,
        начавшихся здесь), громкость и бас (длительность низких нот).
    """
    onsets = np.array([n.onset for n in notes])
    position = pulses.seconds_to_beats_array(onsets)
    index = np.rint(position).astype(int)
    on_pulse = np.abs(position - index) <= _ON_PULSE
    if not np.any(on_pulse):
        return 0, np.zeros(1)

    period = float(np.median(np.diff(pulses.beats)))
    duration = np.clip(np.array([n.duration for n in notes]) / period, 0.0, 8.0)
    agogic = np.log1p(duration)
    velocity = np.array([n.velocity for n in notes], dtype=np.float64)
    pitches = np.array([n.pitch for n in notes])
    low = pitches <= np.percentile(pitches, 25)

    first = int(index[on_pulse].min())
    count = int(index[on_pulse].max()) - first + 1
    slot = index[on_pulse] - first
    by_length = np.bincount(slot, weights=agogic[on_pulse], minlength=count).astype(np.float64)
    by_bass = np.bincount(slot, weights=(agogic * low)[on_pulse], minlength=count).astype(
        np.float64
    )
    loudest = np.zeros(count, dtype=np.float64)
    np.maximum.at(loudest, slot, velocity[on_pulse])

    def standard(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        spread = float(values.std())
        if spread == 0:
            return np.zeros_like(values)
        return np.asarray((values - float(values.mean())) / spread, dtype=np.float64)

    return first, standard(by_length) + standard(loudest) + standard(by_bass)


def _weights(per_beat: int, beats: int) -> npt.NDArray[np.float64]:
    """Метрический вес позиций такта: на скольких уровнях метра стоит каждая.

    Уровни: пульсация, доля, половина такта (в тактах из четырёх долей),
    такт. Веса центрируются и нормируются — тогда награда гипотез с
    разной длиной такта сравнима.
    """
    per_bar = per_beat * beats
    position = np.arange(per_bar)
    weight = 1.0 + (position % per_beat == 0) + (position == 0)
    if beats == 4:
        weight = weight + (position % (per_bar // 2) == 0)
    weight = weight.astype(np.float64)
    normalized: npt.NDArray[np.float64] = (weight - weight.mean()) / weight.std()
    return normalized


def _track(
    accents: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> tuple[float, list[int], list[int]]:
    """Витерби: метрическая позиция каждой пульсации с учётом сбоев трекера.

    Returns:
        Средняя награда на пульсацию, позиции и шаги (1 — обычный,
        0 — лишняя пульсация, 2 — пропущенная перед этой).
    """
    count, states = len(accents), len(weights)
    steps = (1, 0, 2)
    penalty = (0.0, _SLIP_COST, _SLIP_COST)
    total = -accents[0] * weights
    back_state = np.zeros((count, states), dtype=np.int64)
    back_step = np.zeros((count, states), dtype=np.int64)
    for i in range(1, count):
        options = np.stack(
            [np.roll(total, step) + cost for step, cost in zip(steps, penalty, strict=True)]
        )
        best = np.argmin(options, axis=0)
        back_step[i] = np.array(steps)[best]
        back_state[i] = (np.arange(states) - back_step[i]) % states
        total = options[best, np.arange(states)] - accents[i] * weights
    state = int(np.argmin(total))
    reward = -float(total[state]) / count
    positions, moves = [state], [1]
    for i in range(count - 1, 0, -1):
        moves.append(int(back_step[i, state]))
        state = int(back_state[i, state])
        positions.append(state)
    return reward, positions[::-1], moves[::-1]


def detect_meter(
    notes: Sequence[NoteEvent],
    pulses: TempoMap,
    config: NotationConfig,
    fixed: Meter | None = None,
) -> MeterEstimate:
    """Определить размер и построить сетку долей такта.

    Args:
        notes: Ноты, время — в шкале сетки темпа.
        pulses: Сетка темпа из анализа звука.
        config: Секция `[notation]`.
        fixed: Размер, заданный пользователем (F-31). Тогда ищутся только
            число пульсаций в доле и сильные доли.

    Returns:
        Размер, сетка долей, уверенность и альтернативы.
    """
    if not notes:
        meter = fixed or Meter()
        return MeterEstimate(meter, pulses, 0.0)
    first, accents = pulse_accents(notes, pulses)
    period = float(np.median(np.diff(pulses.beats)))

    beats_options = (fixed.beats_per_bar,) if fixed else _BEATS_PER_BAR
    scored: list[tuple[float, float, int, int, list[int], list[int]]] = []
    for per_beat in _PULSES_PER_BEAT:
        beat_seconds = per_beat * period
        for beats in beats_options:
            plausible = (
                config.min_beat_seconds <= beat_seconds <= config.max_beat_seconds
                and beat_seconds * beats <= config.max_bar_seconds
            )
            reward, positions, moves = _track(accents, _weights(per_beat, beats))
            score = reward + _PREFERENCE.get(beats, 0.0) - (0.0 if plausible else 10.0)
            scored.append((score, reward, per_beat, beats, positions, moves))
    scored.sort(key=lambda item: item[0], reverse=True)
    _, confidence, per_beat, beats, positions, moves = scored[0]

    grid = _beat_times(pulses, first, positions, moves, per_beat, beats, notes)
    ternary, binary = _subdivision_shares(notes, grid)
    dotted, off_beat = _dotted_onsets(notes, grid)
    if fixed is not None and fixed.compound:
        subdivision, compound = 3, True
    else:
        subdivision = 3 if per_beat == 3 or ternary > 0.5 else 2
        compound = (
            fixed is None
            and subdivision == 3
            and binary <= config.compound_max_binary_share
            and dotted < max(_DOTTED_MIN, _DOTTED_SHARE * off_beat)
        )
    if not config.allow_triplets and not compound:
        subdivision = 2
    meter = Meter(
        beats_per_bar=beats,
        subdivision=subdivision,
        compound=compound,
        pulses_per_beat=per_beat,
        alla_breve=fixed.alla_breve if fixed else False,
    )

    alternatives: list[tuple[Meter, float]] = []
    seen = {str(meter)}
    for _, value, alt_beat, alt_beats, _, _ in scored[1:]:
        alt = Meter(beats_per_bar=alt_beats, subdivision=3 if alt_beat == 3 else 2,
                    compound=alt_beat == 3, pulses_per_beat=alt_beat)  # fmt: skip
        if str(alt) not in seen:
            seen.add(str(alt))
            alternatives.append((alt, value))
    slips = sum(move != 1 for move in moves)
    _log.info(
        "размер %s: %d пульсаций в доле, сбоев трекера %d, оценка %.2f; деление доли: "
        "трети %.0f%%, четверти %.0f%%",
        meter,
        per_beat,
        slips,
        confidence,
        100 * ternary,
        100 * binary,
    )
    return MeterEstimate(meter, grid, confidence, alternatives[:3], slips, ternary, binary)


def _beat_times(
    pulses: TempoMap,
    first: int,
    positions: list[int],
    moves: list[int],
    per_beat: int,
    beats: int,
    notes: Sequence[NoteEvent],
) -> TempoMap:
    """Сетка долей такта по метрическим позициям пульсаций.

    Лишние пульсации выбрасываются, пропущенные достраиваются посередине.
    Доля 0 — сильная доля не позже первой ноты; за краями сетка
    продолжается с темпом крайнего интервала.
    """
    times = pulses.beats_to_seconds_array(np.arange(first, first + len(positions)))
    metric: list[tuple[int, float]] = []
    index = positions[0]
    for i, (time, move) in enumerate(zip(times, moves, strict=True)):
        if i == 0:
            metric.append((index, float(time)))
            continue
        if move == 0:
            continue  # лишняя пульсация трекера
        if move == 2:
            metric.append((index + 1, float((time + times[i - 1]) / 2)))
        index += move
        metric.append((index, float(time)))

    beat_points = [(g // per_beat, t) for g, t in metric if g % per_beat == 0]
    numbers = np.array([b for b, _ in beat_points], dtype=np.float64)
    seconds = np.array([t for _, t in beat_points])
    if len(numbers) < 2:
        return pulses
    # Сильная доля не позже первой ноты: номер доли, кратный числу долей в такте.
    first_onset = min(n.onset for n in notes)
    first_beat = np.interp(first_onset, seconds, numbers, left=np.nan)
    if np.isnan(first_beat):
        step = (seconds[1] - seconds[0]) / (numbers[1] - numbers[0])
        first_beat = numbers[0] - (seconds[0] - first_onset) / step
    # Нота чуть раньше сильной доли (на четверть пульсации) — это всё ещё она.
    start = int(np.floor((first_beat + 0.25 / per_beat) / beats)) * beats
    last_offset = max(n.offset for n in notes)
    last_beat = float(np.interp(last_offset, seconds, numbers))
    if last_offset > seconds[-1]:
        last_beat = numbers[-1] + (last_offset - seconds[-1]) / (seconds[-1] - seconds[-2])
    wanted = np.arange(start, int(np.ceil(last_beat)) + beats + 2, dtype=np.float64)
    grid = _interpolate(wanted, numbers, seconds)
    return TempoMap(
        beats=grid,
        downbeats=grid[::beats],
        beats_per_bar=beats,
        confidence=pulses.confidence,
        is_manual=pulses.is_manual,
    )


def _interpolate(
    wanted: npt.NDArray[np.float64],
    numbers: npt.NDArray[np.float64],
    seconds: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Время долей по номерам; за краями — с темпом крайнего интервала."""
    result = np.interp(wanted, numbers, seconds)
    head = (seconds[1] - seconds[0]) / (numbers[1] - numbers[0])
    tail = (seconds[-1] - seconds[-2]) / (numbers[-1] - numbers[-2])
    result = np.where(wanted < numbers[0], seconds[0] - (numbers[0] - wanted) * head, result)
    result = np.where(wanted > numbers[-1], seconds[-1] + (wanted - numbers[-1]) * tail, result)
    return result


def _dotted_onsets(notes: Sequence[NoteEvent], beats: TempoMap) -> tuple[int, int]:
    """Сколько атак на четверти или трёх четвертях доли и сколько всего между долями."""
    position = beats.seconds_to_beats_array([n.onset for n in notes])
    fraction = position - np.floor(position)
    tol = _SUBDIVISION_TOLERANCE
    off_beat = (fraction > tol) & (fraction < 1 - tol)
    quarters = (np.abs(fraction - 0.25) < tol) | (np.abs(fraction - 0.75) < tol)
    return int(np.sum(off_beat & quarters)), int(np.sum(off_beat))


def _subdivision_shares(notes: Sequence[NoteEvent], beats: TempoMap) -> tuple[float, float]:
    """Доли атак между долями на третях и на половине или четвертях доли."""
    position = beats.seconds_to_beats_array([n.onset for n in notes])
    fraction = position - np.floor(position)
    tol = _SUBDIVISION_TOLERANCE
    off_beat = (fraction > tol) & (fraction < 1 - tol)
    thirds = (np.abs(fraction - 1 / 3) < tol) | (np.abs(fraction - 2 / 3) < tol)
    quarters = (
        (np.abs(fraction - 0.25) < tol)
        | (np.abs(fraction - 0.5) < tol)
        | (np.abs(fraction - 0.75) < tol)
    )
    ternary = int(np.sum(off_beat & thirds & ~quarters))
    binary = int(np.sum(off_beat & quarters & ~thirds))
    total = ternary + binary
    if total == 0:
        return 0.0, 0.0
    return ternary / total, binary / total
