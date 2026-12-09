"""Станы, голоса, такты и паузы, динамика."""

from __future__ import annotations

import logging
from fractions import Fraction

import numpy as np
import pytest

from mir.common.enums import Hand
from mir.common.types import NoteEvent
from mir.config import NotationConfig
from mir.notation import LOWER, UPPER, Meter
from mir.notation.dynamics import assign_dynamics
from mir.notation.model import Element, Measure, QNote
from mir.notation.rests import decompose, layout_measures
from mir.notation.staves import assign_staves
from mir.notation.voices import VoiceChord, assign_voices
from tests.fixtures.notation import moonlight_opening, steady_pulses

CONFIG = NotationConfig()
F = Fraction


class TestStaves:
    def test_moonlight_triplets_go_to_the_right_hand(self) -> None:
        notes, _ = moonlight_opening()
        staves, from_video = assign_staves(notes, CONFIG)
        assert not from_video
        for note, staff in zip(notes, staves, strict=True):
            # Соль-диез малой октавы (56) ниже до первой октавы, но левая рука
            # держит басовую октаву и шире разойтись не может.
            assert staff == (UPPER if note.pitch >= 54 else LOWER), note

    def test_plain_split_near_middle_c(self) -> None:
        notes = [NoteEvent(p, i * 0.5, i * 0.5 + 0.4, 64) for i, p in enumerate([72, 48, 67, 43])]
        staves, _ = assign_staves(notes, CONFIG)
        assert staves == [UPPER, LOWER, UPPER, LOWER]

    def test_hands_from_video_win(self) -> None:
        notes = [
            NoteEvent(50, 0.0, 0.4, 64, hand=Hand.RIGHT),
            NoteEvent(70, 0.5, 0.9, 64, hand=Hand.LEFT),
            NoteEvent(60, 1.0, 1.4, 64, hand=Hand.RIGHT),
            NoteEvent(40, 1.5, 1.9, 64, hand=Hand.LEFT),
        ]
        staves, from_video = assign_staves(notes, CONFIG)
        assert from_video and staves == [UPPER, LOWER, UPPER, LOWER]

    def test_chord_wider_than_a_hand_is_split(self) -> None:
        notes = [NoteEvent(p, 0.0, 1.0, 64) for p in (40, 47, 64, 71)]
        staves, _ = assign_staves(notes, CONFIG)
        assert staves == [LOWER, LOWER, UPPER, UPPER]


def _q(pitch: int, start: F, end: F, staff: int = UPPER) -> QNote:
    return QNote(pitch, start, end, staff, 64)


class TestVoices:
    def test_melody_over_triplets_gets_its_own_voice(self) -> None:
        notes = [_q(68, F(0), F(2))] + [
            _q(p, F(i, 3), F(i + 1, 3)) for i, p in enumerate([56, 61, 64] * 2)
        ]
        chords = assign_voices(notes, 0.25)
        melody = [c for c in chords if 68 in c.pitches]
        triplets = [c for c in chords if 68 not in c.pitches]
        assert melody[0].voice == 1 and melody[0].end == 2
        assert {c.voice for c in triplets} == {2}

    def test_equal_chord_is_one_voice(self) -> None:
        chords = assign_voices([_q(60, F(0), F(1)), _q(64, F(0), F(1)), _q(67, F(0), F(1))], 0.25)
        assert len(chords) == 1 and chords[0].pitches == (60, 64, 67)

    def test_legato_overlap_stays_in_one_line(self) -> None:
        # Каждая нота арпеджио заходит на следующую — пальцевое legato.
        notes = [_q(p, F(i, 3), F(i, 3) + F(1, 2)) for i, p in enumerate([56, 61, 64, 56, 61, 64])]
        chords = assign_voices(notes, 0.25, legato=0.34)
        assert {c.voice for c in chords} == {1}
        assert all(c.end - c.start == F(1, 3) for c in chords[:-1])

    def test_small_gap_closed(self) -> None:
        chords = assign_voices([_q(60, F(0), F(3, 4)), _q(62, F(1), F(2))], 0.25, close_gaps=0.5)
        assert chords[0].end == 1


class TestDecompose:
    def test_rest_after_first_beat_shows_the_middle(self) -> None:
        assert decompose(F(1), F(4), Meter()) == [(F(1), F(1)), (F(2), F(2))]

    def test_dotted_half_from_the_downbeat(self) -> None:
        assert decompose(F(0), F(3), Meter()) == [(F(0), F(3))]

    def test_quarter_then_triplet(self) -> None:
        meter = Meter(subdivision=3)
        assert decompose(F(0), F(4, 3), meter) == [(F(0), F(1)), (F(1), F(1, 3))]

    def test_no_dotted_quarter_into_a_triplet_beat(self) -> None:
        meter = Meter(subdivision=3)
        assert decompose(F(0), F(5, 3), meter) == [(F(0), F(1)), (F(1), F(2, 3))]

    def test_compound_meter_uses_dotted_values(self) -> None:
        meter = Meter.parse("12/8")
        assert decompose(F(0), F(3), meter) == [(F(0), F(3))]
        assert decompose(F(0), F(2), meter) == [(F(0), F(3, 2)), (F(3, 2), F(1, 2))]

    @pytest.mark.parametrize("seed", range(5))
    def test_pieces_tile_the_span_with_known_values(self, seed: int) -> None:
        # Как после квантизации: в каждой доле своя сетка — четверти или шестые.
        rng = np.random.default_rng(seed)
        meter = Meter(subdivision=3)
        steps = [F(1, 4) if rng.random() < 0.5 else F(1, 6) for _ in range(4)]

        def point() -> F:
            beat = int(rng.integers(0, 4))
            return beat + steps[beat] * int(rng.integers(0, int(1 / steps[beat]) + 1))

        for _ in range(50):
            start, end = sorted((point(), point()))
            if start == end:
                continue
            pieces = decompose(start, end, meter)
            assert pieces[0][0] == start
            assert sum(value for _, value in pieces) == end - start
            known = {F(x) for x in ("4", "3", "2", "3/2", "1", "3/4", "1/2", "3/8", "1/4", "1/8")}
            known |= {F(2, 3), F(1, 3), F(1, 6)}
            assert all(value in known for _, value in pieces), pieces


def _chord(pitch: int, start: F, end: F, staff: int = UPPER, voice: int = 1) -> VoiceChord:
    return VoiceChord(start, end, (pitch,), staff, voice, 64)


class TestMeasures:
    def test_unwritable_durations_are_reported_once(self, caplog: pytest.LogCaptureFixture) -> None:
        """Остатки 1/12 в двух тактах — одна строка журнала с номерами тактов, а не по строке."""
        chords = [_chord(60, F(0), F(1, 12)), _chord(62, F(4), F(4) + F(1, 12))]
        with caplog.at_level(logging.WARNING, logger="mir.notation.rests"):
            layout_measures(chords, Meter(subdivision=3), steady_pulses(0.5, 40))
        lines = [r.getMessage() for r in caplog.records if r.name == "mir.notation.rests"]
        assert len(lines) == 1, lines
        assert "1/12 ×2" in lines[0]
        assert lines[0].endswith("такты 1, 2")

    def test_note_across_barline_is_tied(self) -> None:
        beats = steady_pulses(0.5, 40)
        measures = layout_measures([_chord(60, F(3), F(6))], Meter(), beats)
        first = measures[0].voices[(UPPER, 1)]
        second = measures[1].voices[(UPPER, 1)]
        assert first[-1].tie_start and not first[-1].tie_stop
        assert second[0].tie_stop and second[0].duration == 2

    def test_empty_voice_gets_a_whole_measure_rest(self) -> None:
        measures = layout_measures([_chord(60, F(0), F(4))], Meter(), steady_pulses(0.5, 20))
        rest = measures[0].voices[(LOWER, 1)]
        assert len(rest) == 1 and rest[0].full_measure and rest[0].duration == 4

    def test_every_voice_fills_its_measure(self) -> None:
        chords = [
            _chord(60, F(1, 3), F(2)),
            _chord(64, F(5, 2), F(13, 4)),
            _chord(48, F(1), F(7), LOWER),
            _chord(67, F(0), F(1, 2), voice=2),
        ]
        for measure in layout_measures(chords, Meter(subdivision=3), steady_pulses(0.5, 40)):
            for elements in measure.voices.values():
                assert sum(e.duration for e in elements) == measure.length

    def test_pickup_measure(self) -> None:
        measures = layout_measures(
            [_chord(67, F(3), F(4)), _chord(72, F(4), F(8))], Meter(), steady_pulses(0.5, 40), 3
        )
        assert measures[0].pickup and measures[0].number == 0 and measures[0].length == 1
        assert measures[1].number == 1 and measures[1].length == 4


class TestDynamics:
    @staticmethod
    def _measures(velocities: list[int]) -> list[Measure]:
        result = []
        for index, velocity in enumerate(velocities):
            measure = Measure(index + 1, F(4 * index), F(4))
            measure.voices[(UPPER, 1)] = [Element(F(0), F(4), (60,), velocity=velocity)]
            result.append(measure)
        return result

    def test_quiet_then_loud(self) -> None:
        measures = self._measures([30] * 4 + [95] * 4)
        assign_dynamics(measures, Meter(), CONFIG)
        marks = [(m.number, mark) for m in measures for _, mark in m.dynamics]
        assert marks[0] == (1, "pp") and marks[-1][1] == "f"

    def test_no_flapping_at_a_boundary(self) -> None:
        measures = self._measures([54, 56, 53, 57, 54, 56, 55, 54])
        assign_dynamics(measures, Meter(), CONFIG)
        assert sum(len(m.dynamics) for m in measures) == 1


def test_silent_first_voice_collapses() -> None:
    chords = [_chord(68, F(0), F(4)), _chord(56, F(4), F(8), voice=2)]
    measures = layout_measures(chords, Meter(), steady_pulses(0.5, 40))
    assert measures[1].staff_voices(UPPER) == [1]
    assert measures[1].voices[(UPPER, 1)][0].pitches == (56,)
