"""Голоса внутри стана.

В фортепианной музыке на одном стане часто звучат две линии сразу: в
«Лунной сонате» правая рука ведёт мелодию долгими нотами поверх триолей.
Записать это одним голосом нельзя: у аккорда в нотах одна длительность
на все звуки, и долгая нота мелодии, начавшаяся вместе с триольной
восьмой, превратилась бы в восьмую.

Поэтому ноты стана собираются в аккорды (одно начало, один конец), а
аккорды раскладываются максимум по двум голосам так, чтобы внутри голоса
ничто не перекрывалось:

* одновременно начавшиеся аккорды разной длины расходятся по голосам —
  верхний в первый, нижний во второй;
* одиночный аккорд идёт в свободный голос, ближайший по регистру и по
  времени, — так линия не перескакивает из голоса в голос;
* нота, заходящая на следующую совсем немного (`legato_overlap_beats`), —
  это legato одной линии: она обрывается на следующей, а не уходит
  во второй голос;
* если свободного голоса нет, звучащая нота обрывается в момент новой
  атаки: третий голос читать труднее, чем укороченную ноту.

Ноты одного начала с почти одинаковым концом (ближе
`chord_end_tolerance_beats`) считаются одним аккордом: иначе неровно
отпущенный аккорд распался бы на голоса.

**Короткие промежутки закрываются.** Пианист отпускает клавишу чуть раньше
следующей ноты, особенно под педалью, и по времени нажатия между нотами
остаются щели. Записанные буквально, они дают россыпь шестнадцатых пауз.
Промежуток внутри голоса короче `close_gaps_beats` или половины
предыдущей ноты закрывается — нота длится до следующей. Так же записали бы
и стаккато без точек: восьмые, а не шестнадцатые с паузами. Нота, после
которой голос молчит до следующей доли, дотягивается до конца своей доли:
мелодическое ми в такте 9 «Лунной» отпущено через 0.42 доли, а в нотах —
четверть, и обрывок «триольная восьмая и две паузы» читать незачем.

**Мелодия и аккомпанемент — заранее (В-20).** Если `mir.notation.melody`
нашла мелодию, её ноты идут в первый голос, аккомпанемент — во второй,
каждый одной линией. Правила выше работают там, где ролей нет.

**Аккорд отпускается вместе.** Ноты одного стана и одной роли, начатые
вместе, с концами ближе трети доли или четверти длительности, получают
общий конец до квантизации (`even_chord_ends`): басовую октаву пианист
отпускает неровно, верхнюю ноту на десятую долю секунды раньше, и после
квантизации концы расходились по разным узлам — октава распадалась на два
голоса (такты 3 и 7 «Лунной»).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby, pairwise

from mir.common.types import NoteEvent, TempoMap
from mir.notation.model import ACCOMPANIMENT, FREE, MELODY, QNote

__all__ = ["VoiceChord", "assign_voices", "even_chord_ends"]

_MAX_VOICES = 2

_CHORD_SECONDS = 0.06
"""Атаки ближе — один аккорд."""

_EVEN_END_BEATS = 1 / 3
"""Концы аккорда ближе — один конец, доли."""

_EVEN_END_SHARE = 0.25
"""…или ближе этой доли длительности самой долгой ноты аккорда."""

_TO_BEAT_END = Fraction(2, 3)
"""Нота дотягивается до конца доли, если до него не дальше, доли."""


@dataclass
class VoiceChord:
    """Аккорд (или одна нота) в своём голосе.

    Attributes:
        start: Начало, доли.
        end: Конец, доли.
        pitches: Высоты по возрастанию.
        staff: Стан.
        voice: Голос, 1 или 2.
        velocity: Громкость — наибольшая в аккорде.
        accompaniment: Аккомпанемент под мелодией (`ACCOMPANIMENT`).
        melody: Мелодия над аккомпанементом (`MELODY`).
    """

    start: Fraction
    end: Fraction
    pitches: tuple[int, ...]
    staff: int
    voice: int
    velocity: int
    accompaniment: bool = False
    melody: bool = False

    @property
    def mean_pitch(self) -> float:
        """Средняя высота — по ней голос выбирается для следующего аккорда."""
        return sum(self.pitches) / len(self.pitches)


def assign_voices(
    notes: Sequence[QNote],
    end_tolerance: float,
    close_gaps: float = 0.0,
    legato: float = 0.0,
) -> list[VoiceChord]:
    """Собрать ноты в аккорды и разложить по голосам каждого стана.

    Args:
        notes: Квантованные ноты.
        end_tolerance: Ноты одного начала с концами ближе — один аккорд, доли.
        close_gaps: Промежутки внутри голоса короче — закрываются, доли.
        legato: Нота, заходящая на следующую не дальше этого, — legato
            одной линии, а не второй голос, доли.
    """
    result: list[VoiceChord] = []
    for staff in sorted({n.staff for n in notes}):
        staff_notes = sorted((n for n in notes if n.staff == staff), key=lambda n: n.start)
        result.extend(_assign_staff(staff_notes, staff, Fraction(end_tolerance), _fraction(legato)))
    _close_gaps(result, _fraction(close_gaps))
    return sorted(result, key=lambda c: (c.start, c.staff, c.voice))


def even_chord_ends(
    notes: Sequence[NoteEvent],
    staves: Sequence[int],
    roles: Sequence[int],
    beats: TempoMap,
) -> list[NoteEvent]:
    """Общий конец у нот одного аккорда, отпущенных неровно.

    Args:
        notes: Ноты в секундах.
        staves: Стан каждой ноты.
        roles: Роль каждой ноты (`mir.notation.melody`).
        beats: Сетка долей — порог задан в долях.

    Returns:
        Ноты в том же порядке; у выровненных конец — самый поздний в аккорде.
    """
    result = list(notes)
    order = sorted(range(len(notes)), key=lambda i: (staves[i], roles[i], notes[i].onset))
    groups: list[list[int]] = []
    for i in order:
        if groups:
            first = groups[-1][0]
            same = staves[first] == staves[i] and roles[first] == roles[i]
            if same and notes[i].onset - notes[first].onset <= _CHORD_SECONDS:
                groups[-1].append(i)
                continue
        groups.append([i])
    for group in groups:
        if len(group) < 2:
            continue
        last = max(group, key=lambda i: notes[i].offset)
        end = notes[last].offset
        position = beats.seconds_to_beats(end)
        beat = beats.beats_to_seconds(position + 0.5) - beats.beats_to_seconds(position - 0.5)
        limit = max(_EVEN_END_BEATS * beat, _EVEN_END_SHARE * notes[last].duration)
        for i in group:
            if 0 < end - notes[i].offset <= limit:
                result[i] = replace(notes[i], offset=end)
    return result


def _fraction(value: float) -> Fraction:
    return Fraction(value).limit_denominator(48)


def _close_gaps(chords: list[VoiceChord], limit: Fraction) -> None:
    """Продлить ноту до следующей в том же голосе, если щель между ними мала.

    Нота, после которой голос молчит дольше, дотягивается до конца своей
    доли, если до него не дальше двух третей доли.

    Аккомпанемент под мелодией через долю не тянется: на доле его первую
    ноту часто берёт сама мелодия (такт 28 «Лунной»: соль-диез мелодии —
    первая нота триоли), и продление дало бы лигу через каждую долю там,
    где в нотах — скрытая пауза второго голоса. Мелодия, наоборот, тянется
    дальше: щель короче самой ноты закрывается — под педалью мелодию
    отпускают задолго до следующей ноты, а записана она legato.
    """
    voices: dict[tuple[int, int], list[VoiceChord]] = {}
    for chord in chords:
        voices.setdefault((chord.staff, chord.voice), []).append(chord)
    for line in voices.values():
        line.sort(key=lambda c: c.start)
        for current, following in pairwise(line):
            gap = following.start - current.end
            share = 1 if current.melody else Fraction(1, 2)
            if 0 < gap <= max(limit, (current.end - current.start) * share):
                stop = following.start
                if current.accompaniment:
                    stop = min(stop, Fraction(math.ceil(current.end)))
                current.end = max(current.end, stop)
        for index, current in enumerate(line):
            beat_end = Fraction(math.ceil(current.end))
            next_start = line[index + 1].start if index + 1 < len(line) else None
            if (
                current.end < beat_end
                and beat_end - current.end <= _TO_BEAT_END
                and (next_start is None or next_start >= beat_end)
            ):
                current.end = beat_end


def _chords_at(notes: list[QNote], tolerance: Fraction) -> list[tuple[Fraction, list[int], int]]:
    """Ноты одного начала → аккорды (конец, высоты, громкость), верхний первым."""
    ordered = sorted(notes, key=lambda n: n.end)
    clusters: list[list[QNote]] = []
    for note in ordered:
        if clusters:
            longest = clusters[-1][-1]
            span = max(tolerance, (longest.end - longest.start) / 5)
            if note.end - clusters[-1][0].end <= span:
                clusters[-1].append(note)
                continue
        clusters.append([note])
    chords = [
        (max(n.end for n in c), sorted({n.pitch for n in c}), max(n.velocity for n in c))
        for c in clusters
    ]
    return sorted(chords, key=lambda c: -max(c[1]))


def _assign_staff(
    notes: list[QNote], staff: int, tolerance: Fraction, legato: Fraction
) -> list[VoiceChord]:
    placed: list[VoiceChord] = []
    current: dict[int, VoiceChord | None] = dict.fromkeys(range(1, _MAX_VOICES + 1))
    recent: dict[int, list[tuple[Fraction, float]]] = {v: [] for v in current}

    def available(voice: int, start: Fraction) -> bool:
        chord = current[voice]
        return chord is None or chord.end - start <= legato

    for start, members in groupby(notes, key=lambda n: n.start):
        group = list(members)
        forced = {
            role: [n for n in group if n.role == role]
            for role in (MELODY, ACCOMPANIMENT)
            if any(n.role == role for n in group)
        }
        loose = [n for n in group if n.role == FREE]
        if forced and loose:
            # Граница такта с мелодией: свободные ноты того же начала — в аккорд
            # аккомпанемента (или мелодии, если аккомпанемента нет).
            home = ACCOMPANIMENT if ACCOMPANIMENT in forced else MELODY
            forced[home] = forced[home] + loose
            loose = []
        for voice, chord_notes in forced.items():
            previous = current[voice]
            if previous is not None and previous.end > start:
                previous.end = start  # одна линия: следующая нота голоса обрывает предыдущую
            chord = VoiceChord(
                start,
                max(n.end for n in chord_notes),
                tuple(sorted({n.pitch for n in chord_notes})),
                staff,
                voice,
                max(n.velocity for n in chord_notes),
                accompaniment=voice == ACCOMPANIMENT,
                melody=voice == MELODY,
            )
            placed.append(chord)
            current[voice] = chord
            recent[voice] = [*recent[voice][-2:], (start, chord.mean_pitch)]
        if not loose:
            continue
        chords = _chords_at(loose, tolerance)
        # Больше аккордов, чем голосов, — лишние сливаются с ближайшим по высоте.
        while len(chords) > _MAX_VOICES:
            extra = chords.pop()
            target = min(chords, key=lambda c: abs(sum(c[1]) / len(c[1]) - max(extra[1])))
            target[1].extend(p for p in extra[1] if p not in target[1])
            target[1].sort()
        # Не хватает голосов — звучащая нота, ближайшая по высоте к новому
        # аккорду, обрывается на новой атаке.
        while sum(available(v, start) for v in current) < len(chords):
            mean = sum(chords[0][1]) / len(chords[0][1])
            busy = [c for v, c in current.items() if c is not None and not available(v, start)]
            nearest = min(busy, key=lambda c: abs(c.mean_pitch - mean))
            nearest.end = start
        free = [v for v in current if available(v, start)]
        if len(chords) == 2:
            pairs = [(1, chords[0]), (2, chords[1])]
        else:
            pairs = [(_choose_voice(free, current, recent, chords[0][1], start), chords[0])]
        for voice, (end, pitches, velocity) in pairs:
            previous = current[voice]
            if previous is not None and previous.end > start:
                previous.end = start  # legato внахлёст: предыдущая нота линии кончается здесь
            chord = VoiceChord(start, end, tuple(sorted(pitches)), staff, voice, velocity)
            placed.append(chord)
            current[voice] = chord
            recent[voice] = [*recent[voice][-2:], (start, chord.mean_pitch)]
    return placed


_GAP_COST = 6.0
"""Цена паузы перед нотой при выборе голоса: полутонов за долю.

Линия, которая только что звучала, — естественное продолжение; голос,
молчавший целую долю, проигрывает ей, если только не ближе на шесть
полутонов."""

_REGISTER_BEATS = 8
"""Регистр голоса — по его аккордам за столько последних долей.

Голос, молчавший несколько тактов, не должен помнить регистр давно
прошедшего аккорда: в коде «Лунной» второй голос левой руки помнил ля
малой октавы из середины пьесы, и шестнадцатая пунктира соль-диеза уходила
к басу вместо линии, где только что звучала."""


def _choose_voice(
    free: list[int],
    current: dict[int, VoiceChord | None],
    recent: dict[int, list[tuple[Fraction, float]]],
    pitches: list[int],
    start: Fraction,
) -> int:
    """Голос для одиночного аккорда: ближайший по регистру и по времени.

    Пока второй голос не понадобился, всё идёт в первый.
    """
    if len(free) == 1:
        return free[0]
    if current[2] is None:
        return 1
    mean = sum(pitches) / len(pitches)
    costs = []
    for voice in free:
        chord = current[voice]
        assert chord is not None
        fresh = [
            mean_pitch for when, mean_pitch in recent[voice] if start - when <= _REGISTER_BEATS
        ]
        register = sum(fresh) / len(fresh) if fresh else chord.mean_pitch
        gap = float(max(start - chord.end, Fraction(0)))
        cost = abs(register - mean) + _GAP_COST * gap
        costs.append((cost, voice))
    return min(costs)[1]
