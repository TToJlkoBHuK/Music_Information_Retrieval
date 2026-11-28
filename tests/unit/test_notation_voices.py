"""Мелодия и аккомпанемент, своя сетка у голоса, общий конец аккорда, фигурация на стане."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from mir.common.types import NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation import LOWER, UPPER, Meter, detect_meter
from mir.notation.melody import find_melody
from mir.notation.model import ACCOMPANIMENT, FREE, MELODY, QNote
from mir.notation.quantizer import quantize
from mir.notation.staves import assign_staves
from mir.notation.voices import assign_voices, even_chord_ends
from tests.fixtures.notation import steady_pulses

CONFIG = NotationConfig()
F = Fraction
BEAT = 1.5
"""Доля, секунды: темп «Лунной», четверть = 40."""

TRIPLET = BEAT / 3


def beats(count: int = 64) -> TempoMap:
    return steady_pulses(BEAT, count)


def triplets(bars: int, pitches: tuple[int, int, int] = (56, 61, 64)) -> list[NoteEvent]:
    """Триоли правой руки: тихо, нота держится до следующей (legato)."""
    notes = []
    for k in range(bars * 12):
        onset = k * TRIPLET
        notes.append(NoteEvent(pitches[k % 3], onset, onset + TRIPLET * 0.95, (50, 40, 36)[k % 3]))
    return notes


class TestMelody:
    def test_held_loud_top_note_is_melody(self) -> None:
        notes = [*triplets(2), NoteEvent(68, 0.0, 2.6 * BEAT, 62)]
        roles = find_melody(notes, [UPPER] * len(notes), beats(), 4, CONFIG)
        assert roles[-1] == MELODY
        assert set(roles[:12]) == {ACCOMPANIMENT}  # такт мелодии — аккомпанемент
        assert set(roles[12:-1]) == {FREE}  # в следующем такте мелодии нет

    def test_held_note_is_melody_even_when_not_louder(self) -> None:
        """Такты 12–13 «Лунной»: мелодию выдаёт только длительность."""
        notes = [*triplets(2), NoteEvent(68, 0.0, 2.6 * BEAT, 45)]
        roles = find_melody(notes, [UPPER] * len(notes), beats(), 4, CONFIG)
        assert roles[-1] == MELODY

    def test_loud_short_accent_alone_is_not_melody(self) -> None:
        """Такт 3: верхняя нота триоли громче соседей, но мелодии там нет."""
        notes = triplets(2)
        accent = 5
        notes[accent] = NoteEvent(
            notes[accent].pitch, notes[accent].onset, notes[accent].offset, 62
        )
        roles = find_melody(notes, [UPPER] * len(notes), beats(), 4, CONFIG)
        assert set(roles) == {FREE}

    def test_loud_top_of_block_chords_is_one_voice(self) -> None:
        """Аккорды с выделенным верхним звуком: под ним ничего не движется."""
        notes = []
        for k in range(8):
            onset = k * BEAT
            notes += [NoteEvent(p, onset, onset + BEAT * 0.9, 45) for p in (55, 60, 64)]
            notes.append(NoteEvent(72, onset, onset + BEAT * 0.9, 70))
        roles = find_melody(notes, [UPPER] * len(notes), beats(), 4, CONFIG)
        assert set(roles) == {FREE}

    def test_arpeggio_passing_over_a_held_note_is_not_melody(self) -> None:
        """Нота держится, а арпеджио уходит выше неё — она не верхний голос."""
        notes = [NoteEvent(60 + 3 * k, k * TRIPLET, (k + 6) * TRIPLET, 50) for k in range(8)]
        roles = find_melody(notes, [UPPER] * len(notes), beats(), 4, CONFIG)
        assert set(roles) == {FREE}


class TestOwnGrid:
    def test_dotted_rhythm_over_triplets(self) -> None:
        """Шестнадцатая пунктира после третьей ноты триоли — на 3/4 доли (В-17)."""
        notes = [
            *triplets(1),
            NoteEvent(68, 3 * BEAT, 3 * BEAT + 0.9, 62),
            NoteEvent(68, 3.78 * BEAT, 3.78 * BEAT + 0.15, 62),
        ]
        roles = [ACCOMPANIMENT] * 12 + [MELODY, MELODY]
        quantized = quantize(
            notes, [UPPER] * len(notes), beats(), Meter(subdivision=3), CONFIG, roles
        )
        melody = sorted(q.start for q in quantized if q.role == MELODY)
        accompaniment = sorted(q.start for q in quantized if q.role == ACCOMPANIMENT)
        assert melody == [3, F(15, 4)]
        assert accompaniment == [F(k, 3) for k in range(12)]

    def test_without_roles_the_staff_shares_one_grid(self) -> None:
        notes = [*triplets(1), NoteEvent(68, 3.78 * BEAT, 3.78 * BEAT + 0.15, 62)]
        quantized = quantize(notes, [UPPER] * len(notes), beats(), Meter(subdivision=3), CONFIG)
        sixteenth = next(q for q in quantized if q.pitch == 68)
        assert sixteenth.start.denominator == 3


class TestChordEnds:
    def test_uneven_octave_release_gets_one_end(self) -> None:
        """Верхнюю ноту басовой октавы отпустили на 0.1 с раньше (такт 7 «Лунной»)."""
        notes = [NoteEvent(37, 0.0, 2.29, 54), NoteEvent(49, 0.0, 2.17, 50)]
        evened = even_chord_ends(notes, [LOWER, LOWER], [FREE, FREE], beats())
        assert evened[0].offset == evened[1].offset == 2.29

    def test_melody_and_accompaniment_keep_their_ends(self) -> None:
        notes = [NoteEvent(68, 0.0, 4.0, 62), NoteEvent(56, 0.0, 0.5, 50)]
        evened = even_chord_ends(notes, [UPPER, UPPER], [MELODY, ACCOMPANIMENT], beats())
        assert [n.offset for n in evened] == [4.0, 0.5]


class TestVoiceLines:
    @staticmethod
    def _q(pitch: int, start: F, end: F, role: int = FREE) -> QNote:
        return QNote(pitch, start, end, UPPER, 60, None, role)

    def test_roles_choose_the_voices(self) -> None:
        notes = [self._q(68, F(0), F(1, 2), MELODY)] + [
            self._q(p, F(k, 3), F(k + 1, 3), ACCOMPANIMENT) for k, p in enumerate((56, 61, 64))
        ]
        chords = assign_voices(notes, 0.25, close_gaps=0.5, legato=0.34)
        melody = next(c for c in chords if c.pitches == (68,))
        assert melody.voice == 1 and melody.end == 1  # дотянута до конца доли
        assert {c.voice for c in chords if c.pitches != (68,)} == {2}

    def test_note_before_silence_reaches_the_end_of_its_beat(self) -> None:
        chords = assign_voices([self._q(64, F(0), F(1, 3)), self._q(64, F(2), F(3))], 0.25)
        assert chords[0].end == 1


class TestFiguration:
    def test_head_of_a_triplet_joins_its_line(self) -> None:
        """Такт 22 «Лунной»: до малой октавы звучит с басом, а фа-диез и ля — справа."""
        notes: list[NoteEvent] = []
        for beat in range(8):
            onset = beat * BEAT
            if beat % 2 == 0:
                notes.append(NoteEvent(37, onset, onset + 2 * BEAT - 0.1, 50))  # бас
                notes.append(NoteEvent(61, onset, onset + 2 * BEAT - 0.1, 55))  # мелодия
            notes.append(NoteEvent(49, onset, onset + TRIPLET, 45))
            notes.append(NoteEvent(54, onset + TRIPLET, onset + 2 * TRIPLET, 40))
            notes.append(NoteEvent(57, onset + 2 * TRIPLET, onset + BEAT, 40))
        staves, _ = assign_staves(notes, CONFIG, beats())
        line = [staves[i] for i, n in enumerate(notes) if n.pitch in (49, 54, 57)]
        assert set(line) == {UPPER}
        assert {staves[i] for i, n in enumerate(notes) if n.pitch == 37} == {LOWER}


class TestDottedMeter:
    def test_dotted_rhythm_keeps_a_simple_meter(self) -> None:
        """Пунктир против триолей в 12/8 не записать — размер 4/4 с триолями."""
        notes = triplets(6)
        for bar in range(6):
            onset = (bar * 4 + 3) * BEAT
            notes += [
                NoteEvent(68, onset, onset + 0.9, 62),
                NoteEvent(68, onset + 0.78 * BEAT, onset + 0.78 * BEAT + 0.15, 62),
            ]
        for bar in range(6):
            notes.append(NoteEvent(37, bar * 4 * BEAT, (bar + 1) * 4 * BEAT - 0.1, 60))
        pulses = TempoMap(beats=(np.arange(-3, 6 * 12 + 3) * TRIPLET).astype(np.float64))
        estimate = detect_meter(sorted(notes, key=lambda n: n.onset), pulses, CONFIG)
        assert not estimate.meter.compound
        assert estimate.meter.triplets
