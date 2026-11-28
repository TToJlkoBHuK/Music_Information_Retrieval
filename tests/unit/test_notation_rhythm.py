"""Размер и сильные доли, квантизация: двоичная и триольная сетка."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from mir.common.types import NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation import Meter, detect_meter
from mir.notation.quantizer import quantize
from tests.fixtures.notation import moonlight_opening, steady_pulses

CONFIG = NotationConfig()


def _grid(period: float = 1.0, count: int = 64) -> TempoMap:
    return steady_pulses(period, count)


class TestQuantize:
    def test_triplets_land_on_thirds(self) -> None:
        rng = np.random.default_rng(1)
        notes = [
            NoteEvent(60 + i % 3, t, t + 0.3, 64)
            for i, t in enumerate(np.arange(12) / 3 + rng.normal(0, 0.02, 12))
        ]
        result = quantize(notes, [0] * len(notes), _grid(), Meter(), CONFIG)
        assert [n.start for n in result] == [Fraction(i, 3) for i in range(12)]

    def test_sixteenths_land_on_quarters(self) -> None:
        rng = np.random.default_rng(2)
        times = np.arange(16) / 4 + rng.normal(0, 0.015, 16)
        notes = [NoteEvent(60, t, t + 0.2, 64) for t in times]
        result = quantize(notes, [0] * 16, _grid(), Meter(), CONFIG)
        assert [n.start for n in result] == [Fraction(i, 4) for i in range(16)]

    def test_one_ambiguous_note_does_not_switch_grid(self) -> None:
        # Двоичный пассаж; одна атака на 0.31 доли — ближе к трети, но это
        # неточная шестнадцатая, а не одинокая триоль.
        times = [0, 0.5, 1, 1.5, 2, 2.31, 2.5, 3, 3.5]
        notes = [NoteEvent(60 + i, t, t + 0.2, 64) for i, t in enumerate(times)]
        starts = {n.pitch: n.start for n in quantize(notes, [0] * 9, _grid(), Meter(), CONFIG)}
        assert starts[65] == Fraction(9, 4)

    def test_grid_switches_where_triplets_begin(self) -> None:
        times = [0, 0.5, 1, 1.5, 2, 2 + 1 / 3, 2 + 2 / 3, 3, 3 + 1 / 3, 3 + 2 / 3]
        notes = [NoteEvent(60, t, t + 0.15, 64) for t in times]
        starts = [n.start for n in quantize(notes, [0] * 10, _grid(), Meter(), CONFIG)]
        assert starts[1] == Fraction(1, 2)
        assert starts[5:7] == [Fraction(7, 3), Fraction(8, 3)]

    def test_without_triplets_only_binary(self) -> None:
        config = NotationConfig(allow_triplets=False)
        notes = [NoteEvent(60, t, t + 0.2, 64) for t in (0, 1 / 3, 2 / 3, 1)]
        starts = [n.start for n in quantize(notes, [0] * 4, _grid(), Meter(), config)]
        assert all(s.denominator in (1, 2, 4) for s in starts)

    def test_compound_meter_divides_beat_in_three(self) -> None:
        meter = Meter.parse("6/8")
        notes = [NoteEvent(60, t, t + 0.2, 64) for t in (0, 0.34, 0.65, 1)]
        starts = [n.start for n in quantize(notes, [0] * 4, _grid(), meter, CONFIG)]
        assert starts == [0, Fraction(1, 3), Fraction(2, 3), 1]

    def test_short_fragments_dropped_and_ends_after_starts(self) -> None:
        notes = [NoteEvent(60, 0.0, 0.01, 64), NoteEvent(62, 1.0, 1.1, 64)]
        result = quantize(notes, [0, 0], _grid(), Meter(), CONFIG)
        assert [n.pitch for n in result] == [62]
        assert result[0].end > result[0].start


def _bar_notes(
    pattern: list[tuple[int, int, float, int]], bars: int, period: float
) -> list[NoteEvent]:
    """Повторить такт: (номер пульсации, высота, длительность в пульсациях, громкость)."""
    per_bar = max(p for p, *_ in pattern) + 1
    notes = []
    for bar in range(bars):
        for pulse, pitch, length, velocity in pattern:
            onset = (bar * per_bar + pulse) * period + 1.0
            notes.append(NoteEvent(pitch, onset, onset + length * period * 0.95, velocity))
    return notes


class TestMeterDetection:
    def test_waltz(self) -> None:
        pattern = [(0, 41, 2.8, 70), (0, 60, 0.9, 60), (1, 64, 0.9, 50), (2, 67, 0.9, 50)]
        notes = _bar_notes(pattern, 16, 0.5)
        estimate = detect_meter(notes, steady_pulses(0.5, 60, start=1.0), CONFIG)
        assert (estimate.meter.beats_per_bar, estimate.meter.pulses_per_beat) == (3, 1)

    def test_march_with_eighths(self) -> None:
        pattern = [(0, 36, 1.9, 85), (1, 60, 0.4, 50), (2, 43, 1.9, 60), (3, 60, 0.4, 50)]
        notes = _bar_notes(pattern, 12, 0.5)
        for bar in range(12):  # восьмые между долями — двоичное деление
            for pulse in range(4):
                onset = 1.0 + (bar * 4 + pulse + 0.5) * 0.5
                notes.append(NoteEvent(72, onset, onset + 0.2, 45))
        estimate = detect_meter(notes, steady_pulses(0.5, 60, start=1.0), CONFIG)
        meter = estimate.meter
        assert (str(meter), meter.subdivision) == ("4/4", 2)
        assert estimate.beats.seconds_to_beats(1.0) == 0  # сильная доля — с первой ноты

    def test_moonlight_beat_is_three_pulses(self) -> None:
        notes, pulses = moonlight_opening()
        estimate = detect_meter(notes, pulses, CONFIG)
        meter = estimate.meter
        assert meter.pulses_per_beat == 3 and meter.beats_per_bar == 4
        # Одни триоли без двоичного деления — сложный размер.
        assert str(meter) == "12/8"
        assert abs(estimate.beats.bpm - 41) < 1

    def test_fixed_meter_keeps_triplet_grouping(self) -> None:
        notes, pulses = moonlight_opening()
        estimate = detect_meter(notes, pulses, CONFIG, fixed=Meter.parse("4/4"))
        assert str(estimate.meter) == "4/4" and estimate.meter.triplets
        assert estimate.meter.pulses_per_beat == 3

    def test_tracker_slip_is_repaired(self) -> None:
        # Трекер вставил лишнюю пульсацию после второго такта: без исправления
        # все сильные доли дальше уехали бы на триольную восьмую.
        notes, pulses = moonlight_opening(jitter=0.0)
        beats = list(pulses.beats)
        extra = (beats[3 + 24] + beats[3 + 25]) / 2
        slipped = TempoMap(beats=np.array(sorted([*beats, extra])))
        estimate = detect_meter(notes, slipped, CONFIG, fixed=Meter.parse("4/4"))
        assert estimate.slips >= 1
        bass = [n for n in notes if n.pitch in (37, 35, 33, 32)]
        positions = estimate.beats.seconds_to_beats_array([n.onset for n in bass])
        assert np.allclose(positions, [0, 4, 8, 12], atol=0.05)
