"""Конвейер целиком: порядок этапов, отмена, пересборка, запасные пути.

Этапы подменены: видео и звук «распознаются» в начало «Лунной сонаты»
(`tests/fixtures/notation.py`). Проверяется связка этапов, а не их
качество — оно проверено в тестах каждого этапа.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mir.common.enums import Source, Stage
from mir.common.errors import (
    CancelledError,
    ConfigError,
    DownloadError,
    KeyboardNotFoundError,
    MirError,
    TranscriptionError,
)
from mir.common.types import MediaBundle, NoteEvent, TempoMap
from mir.pipeline import (
    Options,
    Pipeline,
    Stages,
    _file_name,
    key_choices,
    meter_choices,
)
from tests.fixtures.notation import moonlight_opening


class FakeStages:
    """Этапы-заглушки со счётчиками вызовов."""

    def __init__(self, tmp: Path, *, transcription: str | None = None) -> None:
        self.notes, self.pulses = moonlight_opening(jitter=0.005)
        self.calls: list[str] = []
        self.transcription = transcription
        self.keyboard = True
        self.video = tmp / "clip.mp4"
        self.audio = tmp / "clip.wav"
        self.video.write_bytes(b"")
        self.audio.write_bytes(b"")

    def stages(self) -> Stages:
        return Stages(
            ingest=self.ingest,
            vision=self.vision,
            audio=self.analyze_audio,
            load_model=self.load_model,
            transcription_problem=lambda: self.transcription,
        )

    def ingest(self, source: str, config: Any, work_dir: Path, progress: Any) -> MediaBundle:
        self.calls.append("ingest")
        progress(Stage.DOWNLOAD, 0.5)
        progress(Stage.DOWNLOAD, 1.0)
        return MediaBundle(
            self.video, self.audio, 30.0, 30.0, 1280, 720, title="Лунная соната: 1/4?"
        )

    def vision(self, bundle: MediaBundle, config: Any, progress: Any) -> Any:
        self.calls.append("vision")
        if not self.keyboard:
            raise KeyboardNotFoundError("нет клавиатуры")
        for step in range(5):
            progress(Stage.VISION, step / 4)
        notes = [replace(n, source=Source.VIDEO) for n in self.notes]
        return SimpleNamespace(
            notes=notes, unconfirmed=[], layout=None, source="blocks", warnings=[]
        )

    def analyze_audio(self, path: Path, config: Any, **kwargs: Any) -> Any:
        transcribe = kwargs.get("transcribe", True)
        bpm = kwargs.get("force_bpm")
        self.calls.append(f"audio transcribe={transcribe} bpm={bpm}")
        progress = kwargs.get("progress")
        if progress is not None:
            progress(Stage.AUDIO, 1.0)
        notes: list[NoteEvent] = []
        if transcribe:
            notes = [replace(n, source=Source.AUDIO, onset=n.onset + 0.01) for n in self.notes]
        pulses = self.pulses
        if bpm:
            start = self.notes[0].onset
            pulses = TempoMap.constant(bpm * 3, self.notes[-1].offset + 5, start=start)
        return SimpleNamespace(notes=notes, tempo=pulses, warnings=[])

    def load_model(self, config: Any, progress: Any, cancel: Any) -> tuple[object, list[str]]:
        self.calls.append("load_model")
        progress(1.0)
        return object(), []


@pytest.fixture()
def fake(tmp_path: Path) -> FakeStages:
    return FakeStages(tmp_path)


def pipeline(tmp_path: Path, fake: FakeStages) -> Pipeline:
    return Pipeline(tmp_path / "out", stages=fake.stages())


NO_PDF = Options(pdf=False)


class TestRun:
    def test_from_link_to_files(self, tmp_path: Path, fake: FakeStages) -> None:
        result = pipeline(tmp_path, fake).run("https://youtu.be/abc", NO_PDF)
        assert set(result.files) == {"midi", "musicxml"}
        assert all(path.exists() and path.stat().st_size > 0 for path in result.files.values())
        summary = result.summary()
        assert summary["key"] == "C# minor"
        assert summary["key_ru"] == "до-диез минор"
        assert summary["agreement"] == pytest.approx(1.0)
        assert summary["has_video"] is True
        assert summary["notes"] == len(fake.notes)
        assert summary["files"]["midi"].endswith(".mid")

    def test_stages_in_order_and_fractions_in_range(self, tmp_path: Path, fake: FakeStages) -> None:
        seen: list[tuple[Stage, float]] = []
        pipeline(tmp_path, fake).run(
            "https://youtu.be/abc", NO_PDF, progress=lambda s, f: seen.append((s, f))
        )
        order = list(dict.fromkeys(stage for stage, _ in seen))
        assert order == [
            Stage.DOWNLOAD,
            Stage.DEMUX,
            Stage.VISION,
            Stage.AUDIO,
            Stage.FUSION,
            Stage.NOTATION,
            Stage.EXPORT,
        ]
        assert all(0.0 <= fraction <= 1.0 for _, fraction in seen)
        assert seen[-1] == (Stage.EXPORT, 1.0)

    def test_timings_per_stage(self, tmp_path: Path, fake: FakeStages) -> None:
        result = pipeline(tmp_path, fake).run("https://youtu.be/abc", NO_PDF)
        assert {"vision", "audio", "notation", "export"} <= set(result.timings)
        assert all(seconds >= 0 for seconds in result.timings.values())

    def test_title_from_video_and_safe_file_name(self, tmp_path: Path, fake: FakeStages) -> None:
        result = pipeline(tmp_path, fake).run("https://youtu.be/abc", NO_PDF)
        assert result.score.title == "Лунная соната: 1/4?"
        assert result.files["midi"].name == "Лунная соната 1 4.mid"

    def test_cancel_stops_and_keeps_nothing(self, tmp_path: Path, fake: FakeStages) -> None:
        runner = pipeline(tmp_path, fake)
        stage: list[Stage] = []
        with pytest.raises(CancelledError):
            runner.run(
                "https://youtu.be/abc",
                NO_PDF,
                progress=lambda s, f: stage.append(s),
                cancel=lambda: Stage.VISION in stage,
            )
        assert runner.analysis is None
        assert not any(call.startswith("audio") for call in fake.calls)

    def test_download_error_after_cancel_reads_as_cancel(
        self, tmp_path: Path, fake: FakeStages, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Отмена во время загрузки, а потом сбой сети — это отмена, не ошибка."""
        pressed: list[bool] = []

        def ingest(source: str, config: Any, work_dir: Path, progress: Any) -> MediaBundle:
            pressed.append(True)  # человек нажал «Отменить», yt-dlp ещё повторяет
            raise DownloadError("скачивание не удалось: The page needs to be reloaded")

        monkeypatch.setattr(fake, "ingest", ingest)
        runner = pipeline(tmp_path, fake)
        with pytest.raises(CancelledError):
            runner.run("https://youtu.be/abc", NO_PDF, cancel=lambda: bool(pressed))

    def test_download_error_without_cancel_stays_error(
        self, tmp_path: Path, fake: FakeStages, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def ingest(source: str, config: Any, work_dir: Path, progress: Any) -> MediaBundle:
            raise DownloadError("скачивание не удалось", "Не удалось загрузить видео")

        monkeypatch.setattr(fake, "ingest", ingest)
        runner = pipeline(tmp_path, fake)
        with pytest.raises(DownloadError):
            runner.run("https://youtu.be/abc", NO_PDF, cancel=lambda: False)

    def test_model_loaded_once_per_pipeline(self, tmp_path: Path, fake: FakeStages) -> None:
        runner = pipeline(tmp_path, fake)
        runner.run("https://youtu.be/abc", NO_PDF)
        runner.run("https://youtu.be/abc", NO_PDF)
        assert fake.calls.count("load_model") == 1

    def test_empty_source(self, tmp_path: Path, fake: FakeStages) -> None:
        with pytest.raises(MirError, match="пустой"):
            pipeline(tmp_path, fake).run("  ", NO_PDF)


class TestFallbacks:
    def test_without_neural_network_notes_come_from_video(self, tmp_path: Path) -> None:
        fake = FakeStages(tmp_path, transcription="Не установлены библиотеки: torch")
        result = Pipeline(tmp_path / "out", stages=fake.stages()).run("https://youtu.be/a", NO_PDF)
        assert "audio transcribe=False bpm=None" in fake.calls
        assert "load_model" not in fake.calls
        assert any("только по видео" in w for w in result.warnings)
        assert result.summary()["notes_video_only"] == len(fake.notes)

    def test_audio_file_needs_the_network(self, tmp_path: Path) -> None:
        fake = FakeStages(tmp_path, transcription="Не установлены библиотеки: torch")
        with pytest.raises(TranscriptionError):
            Pipeline(tmp_path / "out", stages=fake.stages()).run(str(fake.audio), NO_PDF)

    def test_audio_file_skips_video(self, tmp_path: Path, fake: FakeStages) -> None:
        result = pipeline(tmp_path, fake).run(str(fake.audio), NO_PDF)
        assert "vision" not in fake.calls and "ingest" not in fake.calls
        assert result.summary()["has_video"] is False
        assert result.score.title == "clip"

    def test_no_keyboard_falls_back_to_sound(self, tmp_path: Path, fake: FakeStages) -> None:
        fake.keyboard = False
        result = pipeline(tmp_path, fake).run("https://youtu.be/a", NO_PDF)
        assert any("не найдена клавиатура" in w for w in result.warnings)
        assert result.summary()["notes_audio_only"] == len(fake.notes)

    def test_no_keyboard_and_no_network_is_an_error(self, tmp_path: Path) -> None:
        fake = FakeStages(tmp_path, transcription="нет torch")
        fake.keyboard = False
        with pytest.raises(KeyboardNotFoundError):
            Pipeline(tmp_path / "out", stages=fake.stages()).run("https://youtu.be/a", NO_PDF)

    def test_missing_musescore_is_a_warning(self, tmp_path: Path, fake: FakeStages) -> None:
        options = Options(musescore=str(tmp_path / "нет" / "MuseScore4.exe"))
        result = pipeline(tmp_path, fake).run("https://youtu.be/a", options)
        assert "pdf" not in result.files
        assert any("MuseScore не найден" in w for w in result.warnings)


class TestRebuild:
    def test_needs_a_run_first(self, tmp_path: Path, fake: FakeStages) -> None:
        with pytest.raises(MirError, match="пересборка"):
            pipeline(tmp_path, fake).rebuild(NO_PDF)

    def test_key_and_meter_without_new_analysis(self, tmp_path: Path, fake: FakeStages) -> None:
        runner = pipeline(tmp_path, fake)
        first = runner.run("https://youtu.be/a", NO_PDF)
        calls = len(fake.calls)
        second = runner.rebuild(replace(NO_PDF, key="E major", meter="12/8"))
        assert len(fake.calls) == calls  # ни видео, ни звук не разбирались заново
        assert second.score.key.name() == "E major"
        assert str(second.score.meter) == "12/8"
        assert second.files["midi"].parent != first.files["midi"].parent
        assert first.files["midi"].exists()  # прошлая сборка цела: её держит предпросмотр

    def test_new_tempo_needs_only_onsets(self, tmp_path: Path, fake: FakeStages) -> None:
        runner = pipeline(tmp_path, fake)
        runner.run("https://youtu.be/a", NO_PDF)
        runner.rebuild(replace(NO_PDF, bpm=50.0))
        runner.rebuild(replace(NO_PDF, bpm=50.0, key="E major"))
        assert fake.calls.count("audio transcribe=False bpm=50.0") == 1
        assert "vision" in fake.calls and fake.calls.count("vision") == 1

    def test_quantize_strength_reaches_the_config(self, tmp_path: Path, fake: FakeStages) -> None:
        runner = pipeline(tmp_path, fake)
        runner.run("https://youtu.be/a", NO_PDF)
        result = runner.rebuild(replace(NO_PDF, quantize_strength=0.0))
        assert result.score.notes  # ноты собраны и без притяжения к сетке

    def test_bad_key_is_explained(self, tmp_path: Path, fake: FakeStages) -> None:
        runner = pipeline(tmp_path, fake)
        runner.run("https://youtu.be/a", NO_PDF)
        with pytest.raises(ConfigError) as error:
            runner.rebuild(replace(NO_PDF, key="H dur moll"))
        assert "не распознана" in error.value.user_message


class TestOptions:
    def test_empty_strings_mean_automatic(self) -> None:
        options = Options.from_mapping({"key": " ", "meter": "", "bpm": 0, "proxy": ""})
        assert options.key is None and options.meter is None
        assert options.bpm is None and options.proxy is None

    def test_values_from_the_application(self) -> None:
        options = Options.from_mapping(
            {"bpm": "92", "quantize_strength": 0.4, "device": "cpu", "pdf": 0}
        )
        assert options.bpm == 92.0 and options.pdf is False
        assert options.overrides() == {
            "notation": {"quantize_strength": 0.4},
            "audio": {"device": "cpu"},
        }

    def test_unknown_key_is_rejected(self) -> None:
        with pytest.raises(ConfigError):
            Options.from_mapping({"tempo": 90})

    def test_wrong_type_is_rejected(self) -> None:
        with pytest.raises(ConfigError):
            Options.from_mapping({"bpm": "быстро"})

    def test_out_of_range_strength_is_rejected_by_config(self, tmp_path: Path) -> None:
        fake = FakeStages(tmp_path)
        with pytest.raises(ConfigError):
            Pipeline(tmp_path, stages=fake.stages()).run(
                "https://youtu.be/a", Options(quantize_strength=3.0)
            )


def test_key_choices_cover_all_24() -> None:
    choices = key_choices()
    assert len(choices) == 24
    assert len({c["key"] for c in choices}) == 24
    assert {"key": "C# minor", "key_ru": "до-диез минор", "signature_ru": "4 диеза"} in choices


def test_meter_choices() -> None:
    assert {"4/4", "3/4", "6/8", "12/8"} <= set(meter_choices())


@pytest.mark.parametrize(
    ("title", "name"),
    [("Лунная соната", "Лунная соната"), ('a<b>:"c"', "a b c"), ("...", "ноты"), ("", "ноты")],
)
def test_file_name(title: str, name: str) -> None:
    assert _file_name(title) == name
