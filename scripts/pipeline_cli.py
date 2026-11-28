"""Весь конвейер из консоли: ссылка или файл → ноты (`run transcribe`).

То же, что делает окно программы (`app/`), — `mir.pipeline.Pipeline`, —
но без окна: удобно для прогона многих роликов подряд (этап 8) и для
проверки без сборки приложения.

    python scripts/pipeline_cli.py transcribe "https://youtu.be/..." --out output
    python scripts/pipeline_cli.py transcribe video.mp4 --key "C# minor" --meter 4/4
    python scripts/pipeline_cli.py transcribe video.mp4 --json summary.json --no-pdf

Готовые файлы копируются в `--out`; сводка печатается и, с `--json`,
сохраняется словарём — тем же, что получает окно (`PipelineResult.summary`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from mir.common.enums import Stage
from mir.common.errors import MirError
from mir.common.logging import setup_logging
from mir.pipeline import Options, Pipeline


class Progress:
    """Строка прогресса: этап и доля, перерисовывается на месте."""

    def __init__(self) -> None:
        self.stage: Stage | None = None
        self.shown = -1

    def __call__(self, stage: Stage, fraction: float) -> None:
        """Показать долю этапа."""
        percent = int(fraction * 100)
        if stage is not self.stage:
            self.finish()
            self.stage, self.shown = stage, -1
        if percent == self.shown:
            return
        self.shown = percent
        print(f"\r{stage.title_ru}: {percent:3d} %", end="", flush=True)

    def finish(self) -> None:
        """Перевести строку, чтобы следующий вывод не налез на прогресс."""
        if self.stage is not None:
            print()
        self.stage = None


def print_summary(summary: dict[str, object]) -> None:
    """Итог словами — как в правой панели окна."""
    rows = [
        ("название", summary["title"] or "—"),
        ("тональность", f"{summary['key_ru']} ({summary['key_signature_ru']})"),
        ("размер", summary["meter"]),
        ("темп", f"{summary['beat_ru']} = {summary['bpm']}"),
        ("тактов / нот", f"{summary['measures']} / {summary['notes']}"),
        (
            "совпадение",
            f"{float(summary['agreement']):.0%} "  # type: ignore[arg-type]
            f"(оба канала {summary['notes_confirmed']}, "
            f"только видео {summary['notes_video_only']}, "
            f"только звук {summary['notes_audio_only']})",
        ),
    ]
    for name, value in rows:
        print(f"{name:16}: {value}")
    for warning in summary["warnings"]:  # type: ignore[attr-defined]
        print(f"предупреждение  : {warning}")
    timings = summary["timings"]
    print("время, с        : " + ", ".join(f"{k} {v}" for k, v in timings.items()))  # type: ignore[attr-defined]


def command_transcribe(args: argparse.Namespace) -> int:
    """Разобрать ролик и сохранить ноты."""
    options = Options(
        bpm=args.bpm,
        key=args.key,
        meter=args.meter,
        quantize_strength=args.quantize,
        musescore=args.musescore,
        pdf=not args.no_pdf,
        title=args.title or "",
    )
    out = Path(args.out)
    progress = Progress()
    with tempfile.TemporaryDirectory(prefix="mir_transcribe_") as work:
        try:
            result = Pipeline(Path(work)).run(args.source, options, progress=progress)
        except MirError as error:
            progress.finish()
            print(f"ошибка: {error.user_message}")
            return 1
        progress.finish()
        summary = result.summary()
        out.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}
        for kind, path in result.files.items():
            target = out / path.name
            shutil.copy2(path, target)
            saved[kind] = str(target)
        summary["files"] = saved
    print()
    print_summary(summary)
    for kind, file in saved.items():
        print(f"{kind:16}: {file}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"сводка          : {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Весь конвейер: ссылка или файл → ноты")
    parser.add_argument("--verbose", action="store_true", help="подробный журнал")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("transcribe", help="разобрать ролик и сохранить ноты")
    run.add_argument("source", help="ссылка на ролик, видеофайл или звуковой файл")
    run.add_argument("--out", default="output", help="куда сохранить файлы (по умолчанию output)")
    run.add_argument("--bpm", type=float, help="темп, долей в минуту (F-31)")
    run.add_argument("--key", help='тональность: "C# minor", "Eb major"')
    run.add_argument("--meter", help="размер: 4/4, 6/8")
    run.add_argument("--quantize", type=float, help="жёсткость квантизации 0..1 (F-17)")
    run.add_argument("--title", help="название для заголовка нот")
    run.add_argument("--musescore", help="путь к MuseScore, если он не находится сам")
    run.add_argument("--no-pdf", action="store_true", help="без PDF")
    run.add_argument("--json", help="сохранить сводку в JSON — для прогона многих роликов")
    run.set_defaults(handler=command_transcribe)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=10 if args.verbose else 30)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
