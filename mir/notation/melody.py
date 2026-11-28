r"""Мелодия над аккомпанементом: какие ноты стана — отдельный голос (В-20).

В «Лунной сонате» правая рука ведёт мелодию поверх триолей. В нотах это
два голоса: мелодия штилями вверх, триоли — вниз, у каждого свой ритм.
Раньше голоса разделялись по квантованным длительностям: нота, звучащая
поверх следующих, уходила во второй голос. Под педалью это не работает —
пианист отпускает клавишу мелодии задолго до конца её длительности, и
четверть в исполнении длится как триольная восьмая. Тогда мелодическое ми
сливалось с ми триоли в одну линию, а пунктир мелодии квантовался по
триольной сетке аккомпанемента (В-17).

Здесь мелодия ищется до квантизации, по исполнению, а не по записи. Нота
стана — **кандидат в мелодию**, если она:

* **верхняя** в своём аккорде и выше всего, что на стане звучит в момент
  её начала;
* **над фактурой**: не ниже (с запасом в два полутона) нот, сыгранных
  рядом заметно тише, — так большой палец, отмечающий долю в триоли, не
  принимается за мелодию: он громкий, но под остальными нотами триоли;
* и при этом либо **держится над аккомпанементом** — под ней, пока клавиша
  нажата, начинается хотя бы одна нота того же стана (не считая legato
  внахлёст в десятую долю), — либо **выделена громкостью**: громче медианы
  стана вокруг (±`melody_window_beats` долей) не меньше чем на
  `melody_velocity_margin`. Пианист ведёт мелодию громче сопровождения
  (Goebl, 2001: «выход мелодии»): на «Лунной» в тактах 5–16 медиана
  мелодии — около 60, триолей — около 43. Но не всегда: в тактах 12–13
  мелодия фа-диез не громче триолей, и её выдаёт только длительность.

Держащаяся нота — мелодия сразу: под ней движется другой голос, и одним
голосом это не записать. Громкая, но короткая — только рядом с такой (не
дальше полутора долей): шестнадцатая пунктира и четверть, отпущенная под
педалью, звучат коротко, но рядом с ними мелодия держится. Так же рядом с
мелодией принимается верхний звук аккорда, взятого вместе с первой нотой
фигурации: третья четверть до-диеза в такте 22 не громче триолей и
отпущена через полдоли, но взята вместе с басом доли, как и вся мелодия. Одиночный
громкий звук без держащейся мелодии рядом — акцент в аккомпанементе: в
такте 3 «Лунной» верхнее фа-диез триоли громче соседей на 13, а мелодии
там нет.

Остальные ноты стана в тактах, где звучит мелодия, — аккомпанемент: второй
голос. В тактах без мелодии роль нот не задана, и голоса выбираются как
прежде, по длительностям и регистру (`mir.notation.voices`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from mir.common.types import NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation.model import ACCOMPANIMENT, FREE, MELODY

__all__ = ["find_melody"]

_CHORD_SECONDS = 0.06
"""Атаки ближе — один аккорд."""

_SOUNDING_MARGIN = 0.05
"""Нота, отпущенная позже начала другой меньше чем на столько, уже не звучит над ней."""

_NEAR_BEATS = 1.0
"""Окно «фактуры вокруг», доли: с ним сравнивается высота кандидата."""

_ABOVE_SLACK = 2
"""Насколько кандидат может быть ниже тихих нот рядом, полутонов."""

_HELD_MARGIN_BEATS = 0.1
"""Атака под нотой должна начаться раньше её конца хотя бы на столько, доли:
меньший нахлёст — legato одной линии, а не второй голос."""

_HELD_MARGIN_SECONDS = 0.1
"""То же в секундах — в быстром темпе десятая доли меньше нахлёста пальцев."""

_BAR_SLACK = 0.1
"""Атака раньше сильной доли на столько — уже следующий такт, доли."""

_NEIGHBOUR_BEATS = 1.5
"""Кандидат ближе к принятой ноте мелодии принимается вместе с ней, доли."""


def find_melody(
    notes: Sequence[NoteEvent],
    staves: Sequence[int],
    beats: TempoMap,
    beats_per_bar: int,
    config: NotationConfig,
) -> list[int]:
    """Роль каждой ноты: мелодия, аккомпанемент под ней или не задана.

    Args:
        notes: Ноты в секундах.
        staves: Стан каждой ноты.
        beats: Сетка долей такта: доля 0 — сильная.
        beats_per_bar: Долей в такте — аккомпанемент отмечается тактами.
        config: Секция `[notation]`.

    Returns:
        Для каждой ноты `MELODY`, `ACCOMPANIMENT` или `FREE`.
    """
    roles = [FREE] * len(notes)
    if not notes:
        return roles
    starts = beats.seconds_to_beats_array([n.onset for n in notes])
    ends = beats.seconds_to_beats_array([n.offset for n in notes])
    for staff in sorted(set(staves)):
        members = sorted(
            (i for i in range(len(notes)) if staves[i] == staff), key=lambda i: notes[i].onset
        )
        onsets = np.array([notes[i].onset for i in members])
        held: list[int] = []
        loud: list[int] = []
        for i in members:
            if not _on_top(i, members, notes, starts, config):
                continue
            if _holds(i, members, notes, onsets, beats, float(starts[i])):
                held.append(i)
            elif _prominent(i, members, notes, starts, config) or _chord_top(i, members, notes):
                loud.append(i)
        melody = _with_neighbours(held, loud, starts)
        for i in melody:
            roles[i] = MELODY

        def bar(position: float) -> int:
            return int(np.floor((position + _BAR_SLACK) / beats_per_bar))

        bars: set[int] = set()
        for i in melody:
            bars.update(range(bar(starts[i]), bar(max(ends[i] - 2 * _BAR_SLACK, starts[i])) + 1))
        for i in members:
            if roles[i] == FREE and bar(starts[i]) in bars:
                roles[i] = ACCOMPANIMENT
    return roles


def _on_top(
    i: int,
    members: list[int],
    notes: Sequence[NoteEvent],
    starts: npt.NDArray[np.float64],
    config: NotationConfig,
) -> bool:
    """Верхняя в аккорде, под звучащими нотами не лежит и не ниже тихой фактуры."""
    note = notes[i]
    chord = [j for j in members if abs(notes[j].onset - note.onset) <= _CHORD_SECONDS]
    if note.pitch < max(notes[j].pitch for j in chord):
        return False
    margin = config.melody_velocity_margin
    for j in members:
        other = notes[j]
        if (
            other.onset < note.onset - _CHORD_SECONDS
            and other.offset > note.onset + _SOUNDING_MARGIN
            and other.pitch > note.pitch
        ):
            return False  # под звучащей нотой выше — не верхний голос
        if j in chord or abs(starts[j] - starts[i]) > _NEAR_BEATS:
            continue
        if other.velocity <= note.velocity - margin and other.pitch > note.pitch + _ABOVE_SLACK:
            return False  # тихая фактура выше: это громкий нижний звук, а не мелодия
    return True


def _holds(
    i: int,
    members: list[int],
    notes: Sequence[NoteEvent],
    onsets: npt.NDArray[np.float64],
    beats: TempoMap,
    start: float,
) -> bool:
    """Держится ли нота над аккомпанементом.

    Под ней, пока клавиша нажата, начинается нота того же стана ниже неё, и
    выше неё за это время начинается не больше одной ноты: одна — это
    legato мелодии внахлёст, а несколько — арпеджио, которое проходит над
    удержанной нотой, и она не верхний голос. Нота аккомпанемента, над
    которой прозвучала шестнадцатая мелодии, держащейся не считается:
    под ней ничего не началось.
    """
    note = notes[i]
    beat = beats.beats_to_seconds(start + 0.5) - beats.beats_to_seconds(start - 0.5)
    margin = max(_HELD_MARGIN_SECONDS, _HELD_MARGIN_BEATS * beat)
    low = int(np.searchsorted(onsets, note.onset + _CHORD_SECONDS, side="right"))
    high = int(np.searchsorted(onsets, note.offset - margin, side="left"))
    started = [notes[j].pitch for j in members[low:high]]
    below = sum(pitch < note.pitch for pitch in started)
    above = sum(pitch > note.pitch for pitch in started)
    return below >= 1 and above <= 1


def _prominent(
    i: int,
    members: list[int],
    notes: Sequence[NoteEvent],
    starts: npt.NDArray[np.float64],
    config: NotationConfig,
) -> bool:
    """Громче медианы стана вокруг не меньше чем на `melody_velocity_margin`."""
    window = config.melody_window_beats
    around = [notes[j].velocity for j in members if abs(starts[j] - starts[i]) <= window]
    return notes[i].velocity - float(np.median(around)) >= config.melody_velocity_margin


def _chord_top(i: int, members: list[int], notes: Sequence[NoteEvent]) -> bool:
    """Верхний звук аккорда стана: с ним вместе взята ещё хотя бы одна нота."""
    onset = notes[i].onset
    return sum(abs(notes[j].onset - onset) <= _CHORD_SECONDS for j in members) >= 2


def _with_neighbours(
    held: list[int], loud: list[int], starts: npt.NDArray[np.float64]
) -> list[int]:
    """Держащиеся ноты и громкие рядом с ними (цепочкой)."""
    accepted = set(held)
    pending = set(loud)
    changed = True
    while changed and pending:
        changed = False
        for i in sorted(pending):
            if any(abs(starts[i] - starts[j]) <= _NEIGHBOUR_BEATS for j in accepted):
                accepted.add(i)
                pending.discard(i)
                changed = True
    return sorted(accepted, key=lambda i: float(starts[i]))
