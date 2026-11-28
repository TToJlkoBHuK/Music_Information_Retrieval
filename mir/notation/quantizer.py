r"""Квантизация: начала и концы нот → узлы сетки долей (#31, F-17).

Сыгранное время неточно: исполнитель не попадает в сетку, распознавание
добавляет свои миллисекунды. Нужно поставить каждой ноте позицию из
конечного набора — тех, что можно записать нотами.

**Две сетки внутри доли.** Двоичная — половины и четверти доли (восьмые и
шестнадцатые при доле-четверти), трёхдольная — трети (триольные восьмые).
Узлы сетки 1/4 и 1/3 отстоят друг от друга на 1/12 доли — при медленном
темпе это сотня миллисекунд, при быстром — двадцать. Решать «двоичная или
триольная» по каждой ноте отдельно — значит путать их на каждом шумном
отсчёте. Поэтому сетка выбирается **на долю целиком**, а последовательность
выборов — скрытой марковской моделью: цена доли — суммарная ошибка
привязки её атак, а смена сетки от доли к доле стоит `triplet_switch_cost`.
Алгоритм Витерби находит последовательность с наименьшей ценой; триоли
вспыхивают только там, где их подтверждает несколько атак подряд.

**Цена узла.** Атака $x$ привязывается к узлу $g$ с ценой

$$
\left(\frac{x - g}{\sigma}\right)^2 + \lambda \cdot \text{глубина}(g),
$$

где $\sigma$ — `grid_tolerance_beats`, глубина — уровень деления (доля 0,
половина и трети 1, четверти 2, восьмые доли 3), а $\lambda$ —
`quantize_strength`. Это компромисс точности и простоты записи
(Cemgil et al., 2000): чем больше $\lambda$, тем охотнее нота встаёт на
крупную долю.

В сложном размере (6/8, 12/8) деление доли на три — естественная сетка, и
выбирать между сетками не нужно.

**Каждому голосу — своя сетка (В-17).** Мелодия, найденная до квантизации
(`mir.notation.melody`), квантуется отдельно от аккомпанемента: в одной
доле мелодия может идти пунктиром (восьмая с точкой и шестнадцатая), а
триоли под ней — тройками. Потоки квантуются по очереди, от самого
плотного: аккомпанемент правой руки, левая рука, мелодия. Скрытая
марковская модель каждого потока идёт только по долям, где у него есть
атаки, — иначе редкой мелодии пришлось бы платить за смену сетки на
каждой доле, где она молчит. При равенстве поток берёт сетку, которую
доле уже выбрал более плотный.

**Порядок атак сохраняется.** Нота, сыгранная заметно позже уже
квантованной ноты другого потока (на 0.1 доли и 60 мс), не может встать
в тот же узел или раньше. Шестнадцатая пунктира звучит после третьей
ноты триоли — на 0.78 доли против 0.62, — и триольный узел 2/3 для неё
занят: остаётся двоичный 3/4. Без этого правила разница в цене узлов —
доли единицы, и решал бы случай.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from fractions import Fraction

import numpy as np
import numpy.typing as npt

from mir.common.types import NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation.model import FREE, MELODY, Meter, QNote

__all__ = ["Grid", "grids_for", "quantize"]

_TIE_BREAK = 0.01
"""Цена несогласия с сеткой, которую доле выбрал более плотный поток: решает ничьи."""

_BLOCKED = 1e6
"""Цена сетки, все узлы которой нарушают порядок атак."""

_ORDER_BEATS = 0.1
"""Атаки дальше друг от друга — разные моменты, и порядок их сохраняется, доли."""

_ORDER_SECONDS = 0.06
"""То же в секундах: в быстром темпе 0.1 доли — меньше разброса аккорда."""

_ANCHOR_REACH = 2.0
"""Насколько далеко смотреть на чужие атаки при проверке порядка, доли."""


class Grid:
    """Узлы сетки внутри доли, от 0 до 1 включительно, с глубиной деления."""

    def __init__(self, name: str, denominator: int, depths: dict[int, int]) -> None:
        self.name = name
        self.step = Fraction(1, denominator)
        self.points = [Fraction(m, denominator) for m in range(denominator + 1)]
        self.depth = np.array([depths.get(m, 3) for m in range(denominator + 1)], dtype=float)
        self._values = np.array([float(p) for p in self.points])

    def costs(self, fraction: float, sigma: float, strength: float) -> npt.NDArray[np.float64]:
        """Цена привязки к каждому узлу."""
        return ((fraction - self._values) / sigma) ** 2 + strength * self.depth

    def snap(self, fraction: float, sigma: float, strength: float) -> Fraction:
        """Узел с наименьшей ценой."""
        return self.points[int(np.argmin(self.costs(fraction, sigma, strength)))]

    def allowed(
        self, beat: int, low: Fraction | None, high: Fraction | None
    ) -> npt.NDArray[np.bool_]:
        """Какие узлы лежат строго между `low` и `high` (позиции в долях от начала)."""
        mask = np.ones(len(self.points), dtype=bool)
        for k, point in enumerate(self.points):
            position = beat + point
            if (low is not None and position <= low) or (high is not None and position >= high):
                mask[k] = False
        return mask


def _binary(max_subdivision: int) -> Grid:
    per_beat = max(max_subdivision // 4, 1)  # шестнадцатые: 4 узла в доле-четверти
    depths = {}
    for m in range(per_beat + 1):
        fraction = Fraction(m, per_beat)
        depths[m] = 0 if fraction.denominator == 1 else int(math.log2(fraction.denominator))
    return Grid("двоичная", per_beat, depths)


def _ternary() -> Grid:
    return Grid("триольная", 3, {0: 0, 1: 1, 2: 1, 3: 0})


def _compound(max_subdivision: int) -> Grid:
    # Доля — четверть с точкой: трети — восьмые, шестые — шестнадцатые.
    per_beat = 6 if max_subdivision <= 16 else 12
    depths = {}
    for m in range(per_beat + 1):
        fraction = Fraction(m, per_beat)
        depths[m] = {1: 0, 3: 1, 6: 2}.get(fraction.denominator, 3)
    return Grid("сложная", per_beat, depths)


def grids_for(meter: Meter, config: NotationConfig) -> list[Grid]:
    """Сетки, между которыми выбирается каждая доля."""
    if meter.compound:
        return [_compound(config.max_subdivision)]
    grids = [_binary(config.max_subdivision)]
    if config.allow_triplets:
        grids.append(_ternary())
    return grids


def quantize(
    notes: Sequence[NoteEvent],
    staves: Sequence[int],
    beats: TempoMap,
    meter: Meter,
    config: NotationConfig,
    roles: Sequence[int] | None = None,
) -> list[QNote]:
    """Привязать ноты к сетке долей такта.

    Args:
        notes: Ноты в секундах.
        staves: Стан каждой ноты.
        beats: Сетка долей такта (`mir.notation.meter.beat_grid`): доля 0 —
            первая сильная доля.
        meter: Размер — от него зависят сетки внутри доли.
        config: Секция `[notation]`.
        roles: Роль каждой ноты (`mir.notation.melody`); мелодия
            квантуется отдельным потоком. `None` — роли не заданы.

    Returns:
        Ноты в долях, по возрастанию начала. Ноты короче
        `min_duration_beats` отброшены, повторы одной высоты на одном стане
        с одним началом слиты.
    """
    grids = grids_for(meter, config)
    role_of = list(roles) if roles is not None else [FREE] * len(notes)
    on = beats.seconds_to_beats_array([n.onset for n in notes])
    off = beats.seconds_to_beats_array([n.offset for n in notes])
    kept = [i for i in range(len(notes)) if off[i] - on[i] >= config.min_duration_beats]
    if not kept:
        return []

    streams: dict[tuple[bool, int], list[int]] = {}
    for i in kept:
        streams.setdefault((role_of[i] == MELODY, staves[i]), []).append(i)
    # Сначала плотные потоки без мелодии: их выбор сетки — подсказка остальным.
    order = sorted(streams, key=lambda key: (key[0], -len(streams[key])))

    known: dict[int, int] = {}
    anchors = _Anchors(beats)
    result: list[QNote] = []
    for key in order:
        members = streams[key]
        choice = _choose_grids(members, on, grids, known, anchors, config)
        snapped = _snap(notes, members, on, off, key[1], grids, choice, known, anchors, config)
        for i, note in zip(members, snapped, strict=True):
            result.append(
                QNote(
                    note.pitch,
                    note.start,
                    note.end,
                    note.staff,
                    note.velocity,
                    note.source,
                    role_of[i],
                )
            )
        for beat, grid in choice.items():
            known.setdefault(beat, grid)
        anchors.extend((float(on[i]), note.start) for i, note in zip(members, snapped, strict=True))
    return _merge_duplicates(result)


class _Anchors:
    """Уже квантованные атаки: где они сыграны и куда встали."""

    def __init__(self, beats: TempoMap) -> None:
        self._beats = beats
        self._played: list[float] = []
        self._placed: list[Fraction] = []

    def extend(self, items: Iterable[tuple[float, Fraction]]) -> None:
        merged = sorted([*zip(self._played, self._placed, strict=True), *items])
        self._played = [played for played, _ in merged]
        self._placed = [placed for _, placed in merged]

    def bounds(self, position: float) -> tuple[Fraction | None, Fraction | None]:
        """Узлы, между которыми должна встать атака, сыгранная в `position`.

        Нижняя граница — самая поздняя из атак, сыгранных заметно раньше,
        верхняя — самая ранняя из сыгранных заметно позже.
        """
        if not self._played:
            return None, None
        local = self._beats.beats_to_seconds(position + 0.5) - self._beats.beats_to_seconds(
            position - 0.5
        )
        separation = max(_ORDER_BEATS, _ORDER_SECONDS / local) if local > 0 else _ORDER_BEATS
        low_index = bisect_left(self._played, position - _ANCHOR_REACH)
        cut = bisect_right(self._played, position - separation)
        earlier = self._placed[low_index:cut]
        start = bisect_left(self._played, position + separation)
        high_index = bisect_right(self._played, position + _ANCHOR_REACH)
        later = self._placed[start:high_index]
        return (max(earlier) if earlier else None, min(later) if later else None)


def _choose_grids(
    members: list[int],
    on: npt.NDArray[np.float64],
    grids: list[Grid],
    known: dict[int, int],
    anchors: _Anchors,
    config: NotationConfig,
) -> dict[int, int]:
    """Сетка для каждой доли, где у потока есть атаки."""
    sigma, strength = config.grid_tolerance_beats, config.quantize_strength
    own = sorted({int(np.floor(on[i])) for i in members})
    row = {beat: k for k, beat in enumerate(own)}
    emission = np.zeros((len(own), len(grids)))
    for i in members:
        beat = int(np.floor(on[i]))
        fraction = float(on[i] - beat)
        low, high = anchors.bounds(float(on[i]))
        costs = []
        for grid in grids:
            values = grid.costs(fraction, sigma, strength)
            mask = grid.allowed(beat, low, high)
            costs.append(float(values[mask].min()) if mask.any() else _BLOCKED)
        if min(costs) >= _BLOCKED:  # порядок не выполним ни в одной сетке — без него
            costs = [float(grid.costs(fraction, sigma, strength).min()) for grid in grids]
        emission[row[beat]] += costs
    for beat, k in row.items():
        if beat in known:
            emission[k] += _TIE_BREAK * (np.arange(len(grids)) != known[beat])
    path = _viterbi(emission, config.triplet_switch_cost, start_binary=not known)
    return {beat: path[k] for beat, k in row.items()}


def _snap(
    notes: Sequence[NoteEvent],
    members: list[int],
    on: npt.NDArray[np.float64],
    off: npt.NDArray[np.float64],
    staff: int,
    grids: list[Grid],
    choice: dict[int, int],
    known: dict[int, int],
    anchors: _Anchors,
    config: NotationConfig,
) -> list[QNote]:
    """Начала и концы нот потока → узлы выбранных сеток."""
    sigma, strength = config.grid_tolerance_beats, config.quantize_strength
    own = sorted(choice)

    def grid_at(beat: int) -> Grid:
        if beat in choice:
            return grids[choice[beat]]
        if beat in known:
            return grids[known[beat]]  # в этой доле поток молчит — сетка более плотного
        index = bisect_right(own, beat) - 1
        return grids[choice[own[max(index, 0)]]] if own else grids[0]

    quantized: list[QNote] = []
    for i in members:
        beat = int(np.floor(on[i]))
        grid = grid_at(beat)
        fraction = float(on[i] - beat)
        costs = grid.costs(fraction, sigma, strength)
        low, high = anchors.bounds(float(on[i]))
        mask = grid.allowed(beat, low, high)
        if mask.any():
            costs = np.where(mask, costs, np.inf)
        start = beat + grid.points[int(np.argmin(costs))]
        # Конец ноты известен хуже начала: пианист отпускает клавишу раньше,
        # чем кончается записанная длительность. Поэтому к крупным долям
        # конец тянется вдвое сильнее.
        end_beat = int(np.floor(off[i]))
        end = end_beat + grid_at(end_beat).snap(float(off[i] - end_beat), sigma, 2 * strength)
        if end <= start:
            end = start + grid_at(beat).step
        note = notes[i]
        quantized.append(QNote(note.pitch, start, end, staff, note.velocity, note))
    return quantized


def _viterbi(
    emission: npt.NDArray[np.float64], switch_cost: float, *, start_binary: bool = True
) -> list[int]:
    """Последовательность сеток по долям с наименьшей суммарной ценой.

    Первый поток начинает с двоичной сетки; остальные — с той, что выбрал
    более плотный: она уже учтена в цене долей.
    """
    count, states = emission.shape
    if states == 1 or count == 0:
        return [0] * count
    transition = switch_cost * (1 - np.eye(states))
    total = emission[0] + (switch_cost * (np.arange(states) > 0) if start_binary else 0.0)
    back = np.zeros((count, states), dtype=np.int64)
    for t in range(1, count):
        candidates = total[:, None] + transition
        back[t] = np.argmin(candidates, axis=0)
        total = candidates[back[t], np.arange(states)] + emission[t]
    path = [int(np.argmin(total))]
    for t in range(count - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]


def _merge_duplicates(notes: list[QNote]) -> list[QNote]:
    """Одна высота на одном стане с одним началом — одна нота, самая длинная.

    Если одна из слитых нот — мелодия, нота остаётся мелодией: клавишу не
    ударить дважды одновременно, и звучит она как мелодия.
    """
    best: dict[tuple[int, int, Fraction], QNote] = {}
    for note in notes:
        key = (note.staff, note.pitch, note.start)
        current = best.get(key)
        if current is None:
            best[key] = note
            continue
        longest = note if note.end > current.end else current
        best[key] = QNote(
            longest.pitch,
            longest.start,
            longest.end,
            longest.staff,
            max(note.velocity, current.velocity),
            longest.source,
            MELODY if MELODY in (note.role, current.role) else longest.role,
        )
    return sorted(best.values(), key=lambda n: (n.start, n.staff, n.pitch))
