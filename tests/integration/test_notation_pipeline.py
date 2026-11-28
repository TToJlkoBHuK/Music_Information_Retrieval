"""Этап 5 целиком: начало «Лунной сонаты» → такты, MusicXML, MIDI, консоль."""

from __future__ import annotations

import importlib.util
import struct
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

from mir.common.types import NoteEvent
from mir.config import NotationConfig
from mir.eval import compare_scores, read_musicxml_notes, score_notes, write_notes_csv
from mir.export import write_score_midi
from mir.notation import LOWER, UPPER, Meter, Score, build_score, format_measures
from tests.fixtures.moonlight_reference import reference_notes, write_reference_musicxml
from tests.fixtures.notation import MOONLIGHT_TRIPLETS, moonlight_opening, moonlight_with_melody

CONFIG = NotationConfig()
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "notation_cli.py"
REFERENCE = Path(__file__).resolve().parents[1] / "fixtures" / "moonlight_1-16.musicxml"


@pytest.fixture(scope="module")
def cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("notation_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def score() -> Score:
    notes, pulses = moonlight_opening()
    return build_score(notes, pulses, CONFIG, meter=Meter.parse("4/4"), title="Лунная")


def _pitch_sequence(score: Score, number: int, staff: int) -> list[tuple[int, ...]]:
    measure = next(m for m in score.measures if m.number == number)
    return [
        element.pitches
        for voice in measure.staff_voices(staff)
        for element in measure.voices[(staff, voice)]
        if not element.is_rest
    ]


def test_key_and_meter(score: Score) -> None:
    assert score.key.name() == "C# minor"
    assert str(score.meter) == "4/4" and score.meter.triplets
    assert abs(score.beat_bpm - 41) < 1
    assert len([m for m in score.measures if not m.pickup]) == 4


def test_right_hand_triplets_bar_by_bar(score: Score) -> None:
    for number, beats in enumerate(MOONLIGHT_TRIPLETS, start=1):
        expected = [(pitch,) for triplet in beats for pitch in triplet]
        assert _pitch_sequence(score, number, UPPER) == expected
        measure = next(m for m in score.measures if m.number == number)
        assert all(e.duration == Fraction(1, 3) for e in measure.voices[(UPPER, 1)])


def test_bass_octaves(score: Score) -> None:
    assert _pitch_sequence(score, 1, LOWER) == [(37, 49)]
    assert _pitch_sequence(score, 3, LOWER) == [(33, 45), (30, 42)]
    durations = [e.duration for e in score.measures[2].voices[(LOWER, 1)]]
    assert durations == [2, 2]


def test_listing_spells_b_sharp(score: Score) -> None:
    text = format_measures(score, 4, 4)
    assert text.startswith("Такт 4")
    assert "си#3 1/8т" in text and "до4" not in text


def test_automatic_meter_is_compound(score: Score) -> None:
    notes, pulses = moonlight_opening(seed=3)
    automatic = build_score(notes, pulses, CONFIG)
    assert str(automatic.meter) == "12/8"
    assert [e.duration for e in automatic.measures[0].voices[(UPPER, 1)]] == [Fraction(1, 2)] * 12


def test_score_midi(score: Score, tmp_path: Path) -> None:
    path = write_score_midi(score, tmp_path / "score.mid")
    data = path.read_bytes()
    assert data[:4] == b"MThd"
    _, kind, tracks, ppq = struct.unpack(">IHHH", data[4:14])
    assert (kind, tracks, ppq) == (1, 3, 480)
    assert b"\xff\x58\x04\x04\x02" in data  # размер 4/4
    assert b"\xff\x59\x02\x04\x01" in data  # 4 диеза, минор
    assert data.count(b"\x90") + data.count(b"\x91") >= len(score.notes)


def test_musicxml_round_trip(score: Score, tmp_path: Path) -> None:
    music21 = pytest.importorskip("music21")
    from mir.export import write_musicxml

    path = write_musicxml(score, tmp_path / "score.musicxml")
    parsed = music21.converter.parse(str(path))
    assert len(parsed.parts) == 2
    upper = parsed.parts[0]
    assert upper.recurse().getElementsByClass("KeySignature").first().sharps == 4
    assert upper.recurse().getElementsByClass("TimeSignature").first().ratioString == "4/4"
    bar4 = [n.nameWithOctave for n in upper.measure(4).recurse().notes]
    assert bar4[:3] == ["G#3", "B#3", "F#4"]


def test_cli_prints_bars(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes, _ = moonlight_opening()
    csv_path = tmp_path / "fused.csv"
    write_notes_csv(notes, csv_path)
    code = cli.main(
        ["notate", "--notes", str(csv_path), "--bpm", "123", "--meter", "4/4", "--bars", "1-2"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "до-диез минор" in out and "Такт 1" in out and "Такт 3" not in out


def test_cli_explains_missing_tempo(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "fused.csv"
    write_notes_csv([NoteEvent(60, 0.0, 0.5, 64)], csv_path)
    assert cli.main(["notate", "--notes", str(csv_path)]) == 1
    assert "--bpm" in capsys.readouterr().out


@pytest.fixture(scope="module")
def melody_score() -> Score:
    notes, pulses = moonlight_with_melody()
    return build_score(notes, pulses, CONFIG, meter=Meter.parse("4/4"), title="Лунная")


def test_melody_has_its_own_voice_and_dotted_rhythm(melody_score: Score) -> None:
    """Такт 5: пунктир мелодии на четвёртой доле, триоли — во втором голосе (В-17, В-20)."""
    measure = next(m for m in melody_score.measures if m.number == 5)
    melody = [e for e in measure.voices[(UPPER, 1)] if not e.is_rest]
    assert [(e.pitches, e.duration) for e in melody] == [
        ((68,), Fraction(3, 4)),
        ((68,), Fraction(1, 4)),
    ]
    assert all(e.duration == Fraction(1, 3) for e in measure.voices[(UPPER, 2)])


def test_against_the_published_edition(score: Score, melody_score: Score) -> None:
    """Сверка с эталоном: начало без мелодии и такты с мелодией — без расхождений.

    Такт 4 синтетики проще издания (бас целой, а не двумя половинными), поэтому
    начало сверяется по такт 3.
    """
    opening = compare_scores(reference_notes(), score_notes(score), (1, 3))
    assert opening.f1 == 1.0 and opening.duration_accuracy == 1.0
    melody = compare_scores(reference_notes(), score_notes(melody_score), (6, 8))
    assert melody.f1 == 1.0
    assert melody.duration_accuracy == 1.0
    assert melody.voice_accuracy == 1.0
    assert melody.staff_accuracy == 1.0


def test_reference_file_matches_its_source(tmp_path: Path) -> None:
    """Эталон в MusicXML читается обратно тем же списком нот."""
    pytest.importorskip("music21")
    path = write_reference_musicxml(tmp_path / "reference.musicxml")
    back = compare_scores(reference_notes(), read_musicxml_notes(path))
    assert back.f1 == 1.0 and back.duration_accuracy == 1.0 and back.voice_accuracy == 1.0
    stored = compare_scores(reference_notes(), read_musicxml_notes(REFERENCE))
    assert stored.f1 == 1.0 and stored.duration_accuracy == 1.0


def test_triplet_numbers_only_on_the_first_group(score: Score, tmp_path: Path) -> None:
    pytest.importorskip("music21")
    from mir.export import write_musicxml

    text = write_musicxml(score, tmp_path / "score.musicxml").read_text(encoding="utf-8")
    starts = [line for line in text.splitlines() if "<tuplet " in line and 'type="start"' in line]
    assert len(starts) == 4 * 4  # четыре такта по четыре группы правой руки
    assert 'show-number="none"' not in starts[0] and 'bracket="no"' in starts[0]
    assert all('show-number="none"' in line for line in starts[1:])


def test_cli_compares_with_the_edition(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes, _ = moonlight_opening()
    csv_path = tmp_path / "fused.csv"
    write_notes_csv(notes, csv_path)
    code = cli.main(
        [
            "notate",
            "--notes",
            str(csv_path),
            "--bpm",
            "123",
            "--meter",
            "4/4",
            "--bars",
            "0",
            "--reference",
            str(REFERENCE),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "сверка с эталоном, такты 1–16" in out and "голоса" in out
