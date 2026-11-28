"""Размер, тональность и запись высот — модель и алгоритм Крумхансля — Шмуклера."""

from __future__ import annotations

from fractions import Fraction

import pytest

from mir.common.types import NoteEvent
from mir.notation import Key, Meter, detect_key, spell


class TestMeter:
    def test_simple(self) -> None:
        meter = Meter.parse("3/4")
        assert (meter.beats_per_bar, meter.compound, str(meter)) == (3, False, "3/4")
        assert meter.bar_ql == 3

    def test_compound(self) -> None:
        meter = Meter.parse("12/8")
        assert meter.compound and meter.beats_per_bar == 4
        assert meter.beat_ql == Fraction(3, 2) and meter.bar_ql == 6

    def test_alla_breve_is_four_quarters(self) -> None:
        meter = Meter.parse("2/2")
        assert str(meter) == "2/2" and meter.bar_ql == 4

    @pytest.mark.parametrize("text", ["5/16", "4", "7/8", ""])
    def test_unsupported(self, text: str) -> None:
        with pytest.raises(ValueError):
            Meter.parse(text)


class TestKey:
    @pytest.mark.parametrize(
        ("tonic", "mode", "fifths", "name"),
        [
            (1, "minor", 4, "C# minor"),
            (3, "minor", -6, "Eb minor"),  # чаще, чем ре-диез минор
            (6, "major", 6, "F# major"),
            (10, "minor", -5, "Bb minor"),
            (5, "major", -1, "F major"),
            (8, "minor", 5, "G# minor"),
        ],
    )
    def test_signature_from_tonic(self, tonic: int, mode: str, fifths: int, name: str) -> None:
        key = Key.from_tonic(tonic, mode)
        assert key.fifths == fifths and key.name() == name

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("C# minor", "C# minor"),
            ("c#", "C# minor"),
            ("Eb", "Eb major"),
            ("D# minor", "D# minor"),
            ("Gb major", "Gb major"),
            ("a moll", "A minor"),
        ],
    )
    def test_parse(self, text: str, expected: str) -> None:
        assert Key.parse(text).name() == expected

    def test_russian_names(self) -> None:
        assert Key.parse("C# minor").name_ru() == "до-диез минор"
        assert Key.parse("C# minor").signature_ru() == "4 диеза"
        assert Key.parse("Bb major").signature_ru() == "2 бемоля"
        assert Key.parse("Db major").signature_ru() == "5 бемолей"
        assert Key.parse("G").signature_ru() == "1 диез"


def _notes(pitches: list[int], length: float = 0.5) -> list[NoteEvent]:
    return [NoteEvent(p, i * length, (i + 1) * length, 64) for i, p in enumerate(pitches)]


class TestKeyDetection:
    def test_c_major_scale(self) -> None:
        scale = [60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60]
        assert detect_key(_notes(scale)).key.name() == "C major"

    def test_harmonic_minor(self) -> None:
        tune = [57, 60, 64, 69, 68, 69, 64, 60, 57, 59, 68, 69, 57]
        assert detect_key(_notes(tune)).key.name() == "A minor"

    def test_moonlight_arpeggio(self) -> None:
        arpeggio = [37, 49, *[56, 61, 64] * 8, 35, 47, *[56, 61, 64] * 4, 56, 60, 66]
        estimate = detect_key(_notes(arpeggio))
        assert estimate.key.name() == "C# minor"
        assert estimate.key.fifths == 4
        assert len(estimate.alternatives) == 3


class TestSpelling:
    @pytest.mark.parametrize(
        ("pitch", "key", "expected"),
        [
            (60, "C# minor", ("B", 1, 3)),  # вводный тон до-диез минора — си-диез
            (66, "C# minor", ("F", 1, 4)),
            (70, "C# minor", ("A", 1, 4)),  # повышенная шестая
            (68, "Ab major", ("A", -1, 4)),
            (66, "D major", ("F", 1, 4)),
            (67, "G# minor", ("F", 2, 4)),  # фа-дубль-диез
            (63, "C major", ("E", -1, 4)),
            (66, "C major", ("F", 1, 4)),
            (59, "Gb major", ("C", -1, 4)),  # до-бемоль
        ],
    )
    def test_spelling(self, pitch: int, key: str, expected: tuple[str, int, int]) -> None:
        assert spell(pitch, Key.parse(key)) == expected
