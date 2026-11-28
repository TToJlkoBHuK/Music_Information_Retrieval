r"""Распределение нот по станам (#35, F-19).

Если визуализатор красит руки по-разному, стан берётся из цвета блока:
это сыгранная партия, надёжнее любой эвристики. Иначе граница между
станами ищется как **скользящая высота** $\theta$: ноты ниже неё — левой
руке и басовому ключу, остальные — правой.

Граница выбирается динамическим программированием по времени (алгоритм
Витерби) из трёх соображений:

* **охват руки.** Ноты одной руки, звучащие одновременно, укладываются
  примерно в дециму (`hand_span`) и в пять пальцев. Аккорд, растянутый
  шире, нужно делить между руками;
* **непрерывность.** Граница не прыгает от аккорда к аккорду: каждый
  полутон сдвига стоит `hand_move_cost`;
* **привычка.** При прочих равных граница тянется к до первой октавы
  (`hand_split_pitch`) — но слабо, чтобы не перевешивать охват.

Пример, ради которого это сделано: в «Лунной сонате» триоли идут от
соль-диеза малой октавы, ниже до первой октавы, а играет их правая рука.
Неподвижная граница по до отдала бы их левой; скользящая видит, что левая
в это время держит басовую октаву и шире разойтись не может.

**Фигурация не рвётся между станами (В-21).** Граница выбирается по
аккордам, а триоль — это три аккорда подряд, и первая её нота звучит
вместе с басом. В такте 22 «Лунной» граница прошла между до малой октавы
и фа-диезом: первая нота каждой триоли до — фа-диез — ля ушла в левую
руку отдельным голосом с паузами. Поэтому после выбора границы каждая
доля проверяется: если в ней после первой атаки идут одиночные ноты одной
линии (две и больше) на одном стане, нота первого аккорда, ближайшая к
линии по высоте, переходит на тот же стан. Крайние ноты — бас левой руки
и верх правой (среди всего, что звучит в этот момент) — не переносятся:
это бас и мелодия, а не фигурация.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from mir.common.enums import Hand
from mir.common.types import PITCH_MAX, PITCH_MIN, NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation.model import LOWER, UPPER

__all__ = ["assign_staves"]

_GROUP_SECONDS = 0.035
"""Атаки ближе — один аккорд."""

_HOLD_CAP_SECONDS = 8.0
"""Дольше нота считается отпущенной: у нот только из звука конец тянется
педалью, а охват руки — про пальцы, а не про педаль."""

_SPAN_COST = 1.0
"""Штраф за каждый полутон сверх охвата руки — заведомо больше сдвига границы."""

_FINGER_COST = 2.0
"""Штраф за каждую ноту сверх числа пальцев."""

_PRIOR_COST = 0.005
"""Притяжение границы к `hand_split_pitch`, за полутон. Решает только ничьи."""

_KNOWN_HANDS_SHARE = 0.8
"""Сколько нот должны иметь руку из видео, чтобы станы брались из цвета."""

_LINE_SPAN = 12
"""Ноты фигурации внутри доли укладываются в октаву."""

_LINE_REACH = 9
"""Нота первого аккорда дальше от линии — не её начало, полутонов."""

_DOWNBEAT_SLACK = 0.08
"""Атака раньше доли на столько — ещё её первый аккорд, доли."""


def assign_staves(
    notes: Sequence[NoteEvent], config: NotationConfig, beats: TempoMap | None = None
) -> tuple[list[int], bool]:
    """Определить стан каждой ноты.

    Args:
        notes: Ноты в секундах.
        config: Секция `[notation]`.
        beats: Сетка долей такта. С ней фигурация внутри доли собирается на
            одном стане; без неё — только скользящая граница.

    Returns:
        Стан для каждой ноты в порядке входа (`UPPER` или `LOWER`) и
        признак того, что станы взяты из цвета блоков.
    """
    if not notes:
        return [], False
    hands = [n.hand for n in notes]
    known = sum(h is not Hand.UNKNOWN for h in hands)
    from_video = (
        known >= _KNOWN_HANDS_SHARE * len(notes) and Hand.LEFT in hands and Hand.RIGHT in hands
    )
    split = _sliding_split(notes, config)
    staves: list[int] = []
    for note, threshold in zip(notes, split, strict=True):
        if from_video and note.hand is Hand.RIGHT:
            staves.append(UPPER)
        elif from_video and note.hand is Hand.LEFT:
            staves.append(LOWER)
        else:
            staves.append(LOWER if note.pitch < threshold else UPPER)
    if beats is not None and not from_video:
        _keep_figuration(notes, staves, beats)
    return staves, from_video


def _keep_figuration(notes: Sequence[NoteEvent], staves: list[int], beats: TempoMap) -> None:
    """Первая нота фигурации доли — на стан остальных её нот."""
    order = sorted(range(len(notes)), key=lambda i: notes[i].onset)
    events: list[list[int]] = []
    for i in order:
        if events and notes[i].onset - notes[events[-1][0]].onset <= _GROUP_SECONDS:
            events[-1].append(i)
        else:
            events.append([i])
    positions = beats.seconds_to_beats_array([notes[e[0]].onset for e in events])
    by_beat: dict[int, list[int]] = {}
    for k, position in enumerate(positions):
        by_beat.setdefault(int(np.floor(position + _DOWNBEAT_SLACK)), []).append(k)
    for members in by_beat.values():
        first, later = events[members[0]], [events[k] for k in members[1:]]
        singles = [e[0] for e in later if len(e) == 1]
        if len(later) < 2 or len(singles) != len(later):
            continue
        move = _line_head(first, singles, notes, staves, order)
        if move is not None:
            head, target = move
            staves[head] = target


def _line_head(
    first: list[int],
    singles: list[int],
    notes: Sequence[NoteEvent],
    staves: list[int],
    order: list[int],
) -> tuple[int, int] | None:
    """Нота первого аккорда доли, которую надо перенести к её линии, и стан линии."""
    line_staves = {staves[i] for i in singles}
    pitches = [notes[i].pitch for i in singles]
    if len(line_staves) != 1 or max(pitches) - min(pitches) > _LINE_SPAN:
        return None
    target = line_staves.pop()

    def distance(i: int) -> int:
        return abs(notes[i].pitch - pitches[0])

    def beyond(i: int) -> bool:
        """Нота за линией с внешней стороны — мелодия над ней или бас под ней."""
        if target == UPPER:
            return notes[i].pitch > max(pitches)
        return notes[i].pitch < min(pitches)

    movable = [i for i in first if staves[i] != target and distance(i) <= _LINE_REACH]
    if not movable:
        return None
    head = min(movable, key=distance)
    if notes[head].pitch == _edge(_sounding(first, notes, order), staves, notes, staves[head]):
        return None  # бас левой руки или верх правой — не фигурация
    if any(staves[j] == target and distance(j) < distance(head) and not beyond(j) for j in first):
        return None  # линия уже начинается на своём стане
    return head, target


def _sounding(chord: list[int], notes: Sequence[NoteEvent], order: list[int]) -> list[int]:
    """Ноты аккорда и всё, что звучит в момент его начала."""
    time = notes[chord[0]].onset
    held = [
        i
        for i in order
        if notes[i].onset < time - _GROUP_SECONDS
        and min(notes[i].offset, notes[i].onset + _HOLD_CAP_SECONDS) > time + _GROUP_SECONDS
    ]
    return [*chord, *held]


def _edge(
    chord: list[int], staves: list[int], notes: Sequence[NoteEvent], staff: int
) -> int | None:
    """Крайняя звучащая нота стана: нижняя у левой руки, верхняя у правой."""
    own = [notes[i].pitch for i in chord if staves[i] == staff]
    if not own:
        return None
    return min(own) if staff == LOWER else max(own)


def _sliding_split(notes: Sequence[NoteEvent], config: NotationConfig) -> list[int]:
    """Граница станов в момент начала каждой ноты (Витерби по аккордам)."""
    order = sorted(range(len(notes)), key=lambda i: notes[i].onset)
    groups: list[list[int]] = []
    for i in order:
        if groups and notes[i].onset - notes[groups[-1][0]].onset <= _GROUP_SECONDS:
            groups[-1].append(i)
        else:
            groups.append([i])

    thresholds = np.arange(PITCH_MIN, PITCH_MAX + 2)
    move = config.hand_move_cost * np.abs(thresholds[:, None] - thresholds[None, :])
    prior = _PRIOR_COST * np.abs(thresholds - config.hand_split_pitch)

    total = np.zeros(len(thresholds))
    back = np.zeros((len(groups), len(thresholds)), dtype=np.int16)
    active: list[int] = []
    for g, members in enumerate(groups):
        time = notes[members[0]].onset + _GROUP_SECONDS
        active = [
            i for i in active if min(notes[i].offset, notes[i].onset + _HOLD_CAP_SECONDS) > time
        ]
        sounding = np.sort(np.array([notes[i].pitch for i in active + members]))
        emission = _emission(sounding, thresholds, config) + prior
        if g == 0:
            total = emission
        else:
            candidates = total[None, :] + move
            back[g] = np.argmin(candidates, axis=1)
            total = candidates[np.arange(len(thresholds)), back[g]] + emission
        active.extend(members)

    path = np.zeros(len(groups), dtype=np.int64)
    path[-1] = int(np.argmin(total))
    for g in range(len(groups) - 1, 0, -1):
        path[g - 1] = back[g, path[g]]

    split = [0] * len(notes)
    for g, members in enumerate(groups):
        for i in members:
            split[i] = int(thresholds[path[g]])
    return split


def _emission(
    sounding: npt.NDArray[np.int64], thresholds: npt.NDArray[np.int64], config: NotationConfig
) -> npt.NDArray[np.float64]:
    """Цена каждой границы для набора одновременно звучащих высот."""
    count = len(sounding)
    lower = np.searchsorted(sounding, thresholds)  # сколько нот уходит левой руке
    upper = count - lower
    low_top = sounding[np.clip(lower - 1, 0, count - 1)]
    high_bottom = sounding[np.clip(lower, 0, count - 1)]
    low_span = np.where(lower > 0, low_top - sounding[0], 0)
    high_span = np.where(upper > 0, sounding[-1] - high_bottom, 0)
    span = np.maximum(low_span - config.hand_span, 0) + np.maximum(high_span - config.hand_span, 0)
    fingers = np.maximum(lower - config.hand_max_notes, 0) + np.maximum(
        upper - config.hand_max_notes, 0
    )
    cost: npt.NDArray[np.float64] = (_SPAN_COST * span + _FINGER_COST * fingers).astype(np.float64)
    return cost
