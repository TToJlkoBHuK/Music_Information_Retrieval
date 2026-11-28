"""Весь конвейер на собранном ролике: файл → ноты (F-29, F-32).

Ролик рендерится генератором видео, звук — генератором звука из тех же
нот, FFmpeg сводит их в mp4 с AAC, как у настоящих роликов. Дальше —
настоящие этапы: загрузка локального файла, разбор видеоряда, сетка
долей по звуку, нотный текст, MIDI и MusicXML. Нейросеть не нужна: без
неё конвейер берёт ноты из видео — это и проверяется.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mir.common.enums import Stage
from mir.pipeline import Options, Pipeline, Stages
from tests.fixtures.clip import make_clip, waltz_melody

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg не установлен")

pytest.importorskip("music21")


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_clip(tmp_path_factory.mktemp("clip") / "Этюд.mp4")


def test_local_file_to_score(clip: Path, tmp_path: Path) -> None:
    seen: list[Stage] = []
    stages = Stages(transcription_problem=lambda: "нейросеть не установлена")
    pipeline = Pipeline(tmp_path, stages=stages)
    result = pipeline.run(
        str(clip), Options(pdf=False), progress=lambda stage, _: seen.append(stage)
    )

    summary = result.summary()
    print("\n" + "\n".join(f"{key:18}: {value}" for key, value in summary.items()))
    assert summary["title"] == "Этюд"
    assert summary["key"] == "C major"
    assert summary["notes"] == len(waltz_melody())
    assert summary["has_video"] is True
    assert result.files["musicxml"].stat().st_size > 0
    assert result.files["midi"].stat().st_size > 0
    assert {Stage.DEMUX, Stage.VISION, Stage.AUDIO, Stage.NOTATION, Stage.EXPORT} <= set(seen)

    rebuilt = pipeline.rebuild(Options(pdf=False, key="A minor", meter="3/4"))
    assert rebuilt.summary()["key_ru"] == "ля минор"
    assert rebuilt.summary()["meter"] == "3/4"
    # Пересборка не трогает видео: секунды, а не минуты (NF-03).
    assert sum(rebuilt.timings.values()) < 5.0


def test_console_command(clip: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`run transcribe`: файлы в папке и сводка в JSON — для прогона многих роликов."""
    import importlib.util
    import json

    script = Path(__file__).resolve().parents[2] / "scripts" / "pipeline_cli.py"
    spec = importlib.util.spec_from_file_location("pipeline_cli", script)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    out = tmp_path / "out"
    summary_path = tmp_path / "summary.json"
    args = ["transcribe", str(clip), "--out", str(out), "--no-pdf", "--json", str(summary_path)]
    code = cli.main(args)
    assert code == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["key"] == "C major"
    assert (out / "Этюд.musicxml").exists() and (out / "Этюд.mid").exists()
    assert "до мажор" in capsys.readouterr().out
