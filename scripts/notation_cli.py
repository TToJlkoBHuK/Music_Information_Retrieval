r"""Нотный текст из распознанных нот: такты в консоли, MusicXML, MIDI, PDF (этап 5).

Ноты берутся из итога слияния каналов (`run fuse --csv`) или сливаются на
месте из нот видео и звука. Звук ролика нужен для сетки темпа: из него
за секунды считаются атаки и доли, нейросеть для этого не нужна.

```
python scripts/notation_cli.py notate video.mp4 --notes fused.csv --bars 1-8
python scripts/notation_cli.py notate video.mp4 --video-csv video.csv --audio-csv audio.csv \
    --musicxml moonlight.musicxml --midi moonlight.mid
python scripts/notation_cli.py notate audio.wav --notes fused.csv --meter 4/4 --key "C# minor"
python scripts/notation_cli.py notate video.mp4 --notes fused.csv \
    --reference tests/fixtures/moonlight_1-16.musicxml
python scripts/notation_cli.py compare edition.musicxml result.musicxml --bars 1-16
```

Что смотреть:

* сводку — тональность, размер, темп и откуда взяты станы;
* такты словами (`--bars`) — их удобно сверять с оригинальными нотами;
* `--musicxml` — открыть в MuseScore и посмотреть ноты целиком;
* `--pdf` — то же сразу в PDF, если MuseScore установлен;
* `--midi` — нотный MIDI с размером и тональностью;
* `--reference` — сверка с изданными нотами (MusicXML): совпавшие ноты,
  длительности, голоса и станы в тактах эталона (`mir.eval.score_compare`).
  Для начала «Лунной сонаты» эталон лежит в `tests/fixtures`;
* `compare` — та же сверка двух готовых файлов MusicXML.

Если размер или тональность определились неверно, их можно задать
(`--meter`, `--key`, F-31): всё остальное пересчитается от них за секунды,
без повторного разбора видео (F-32).
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

try:
    import numpy  # noqa: F401 — проверка окружения до импорта пакета
except ImportError as exc:  # pragma: no cover - зависит от окружения
    raise SystemExit(
        f"Не найдена библиотека {exc.name}.\n\n"
        f"Текущий интерпретатор: {sys.executable}\n\n"
        "Установите зависимости именно в него:\n"
        '    python -m pip install -e ".[dev]"\n\n'
        "Либо запускайте через run.cmd — он сам выберет подходящий Python:\n"
        "    run notate --help"
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mir.common.errors import MirError
from mir.common.logging import setup_logging
from mir.common.types import NoteEvent, TempoMap
from mir.config import MirConfig, load_config
from mir.eval import (
    compare_scores,
    format_comparison,
    read_musicxml_notes,
    read_notes_csv,
    score_notes,
)
from mir.notation import Key, Meter, Score, build_score, describe_score, format_measures


def parse_bars(text: str) -> tuple[int, int | None] | None:
    """«1-8» → (1, 8), «5» → (5, 5), «all» → (0, None), «0» → не печатать."""
    if text.strip() == "0":
        return None
    if text.lower() in ("all", "все"):
        return 0, None
    if "-" in text:
        first, last = text.split("-", 1)
        return int(first), int(last) if last else None
    number = int(text)
    return number, number


def load_notes(args: argparse.Namespace, config: MirConfig, work_dir: Path) -> list[NoteEvent]:
    """Ноты для записи: готовый итог слияния или слияние на месте.

    Raises:
        MirError: Нот взять неоткуда.
    """
    if args.notes:
        path = Path(args.notes)
        if not path.exists():
            raise MirError(f"{path} не найден", f"Файл с нотами не найден: {path}")
        notes = read_notes_csv(path)
        print(f"ноты            : {len(notes)} из {path}")
        return notes
    if not (args.video_csv or args.audio_csv or args.source):
        raise MirError(
            "нет нот",
            "Укажите итог слияния (--notes fused.csv) или ноты каналов (--video-csv и --audio-csv)",
        )
    from fusion_cli import load_channels

    from mir.fusion import fuse

    channels = load_channels(args, config, work_dir)
    result = fuse(
        channels.video,
        channels.audio,
        config.fusion,
        candidates=channels.candidates,
        layout=channels.layout,
        video_reliable=channels.video_reliable,
    )
    print(f"после слияния   : {len(result.notes)} нот")
    return result.notes


def load_pulses(
    args: argparse.Namespace, config: MirConfig, notes: list[NoteEvent], work_dir: Path
) -> TempoMap:
    """Сетка темпа: из звука ролика или ровная по заданному темпу.

    Raises:
        MirError: Нет ни звука, ни темпа.
    """
    if args.source:
        from audio_cli import resolve_media

        from mir.audio import analyze_audio

        _, audio_path = resolve_media(args.source, config, work_dir)
        result = analyze_audio(audio_path, config, transcribe=False, force_bpm=args.bpm)
        tempo = result.tempo
        print(
            f"сетка темпа     : {tempo.bpm:.1f} в минуту, {len(tempo.beats)} пульсаций, "
            f"совпадение с атаками {tempo.confidence:.0%}"
        )
        for warning in result.warnings:
            print(f"  предупреждение: {warning}")
        return tempo
    if args.bpm:
        start = min(n.onset for n in notes)
        end = max(n.offset for n in notes)
        print(f"сетка темпа     : ровная, {args.bpm:g} в минуту от первой ноты")
        return TempoMap.constant(args.bpm, end + 60.0 / args.bpm, start=start)
    raise MirError(
        "нет звука для сетки темпа",
        "Укажите ролик или звуковой файл — по нему находятся доли, — либо темп: --bpm 120",
    )


def command_notate(args: argparse.Namespace) -> int:
    """Построить нотный текст, напечатать такты, сохранить файлы."""
    config = load_config()
    try:
        meter = Meter.parse(args.meter) if args.meter else None
        key = Key.parse(args.key) if args.key else None
    except ValueError as error:
        print(f"ошибка: {error}")
        return 1
    try:
        with tempfile.TemporaryDirectory(prefix="mir_notate_") as tmp:
            work_dir = Path(tmp)
            notes = load_notes(args, config, work_dir)
            pulses = load_pulses(args, config, notes, work_dir)
        title = args.title or (Path(args.source).stem if args.source else "")
        score = build_score(notes, pulses, config.notation, meter=meter, key=key, title=title)
    except MirError as error:
        print(f"ошибка: {error.user_message}")
        return 1

    print()
    print(describe_score(score))
    try:
        bars = parse_bars(args.bars)
    except ValueError:
        print(f"ошибка: такты «{args.bars}» не распознаны — пример: 1-8, 5, all")
        return 1
    if bars is not None:
        print()
        print(format_measures(score, *bars))
    if args.reference:
        try:
            reference = read_musicxml_notes(Path(args.reference))
        except MirError as error:
            print(f"ошибка: {error.user_message}")
            return 1
        print()
        print(format_comparison(compare_scores(reference, score_notes(score))))
    print()
    return save_outputs(score, args)


def command_compare(args: argparse.Namespace) -> int:
    """Сверить два файла MusicXML: эталон и результат."""
    try:
        reference = read_musicxml_notes(Path(args.reference))
        result = read_musicxml_notes(Path(args.result))
        measures = parse_bars(args.bars) if args.bars else None
    except MirError as error:
        print(f"ошибка: {error.user_message}")
        return 1
    except ValueError:
        print(f"ошибка: такты «{args.bars}» не распознаны — пример: 1-16")
        return 1
    window = None
    if measures is not None:
        first, last = measures
        window = (first, last if last is not None else max(n.measure for n in reference))
    print(format_comparison(compare_scores(reference, result, window)))
    return 0


def save_outputs(score: Score, args: argparse.Namespace) -> int:
    """MusicXML, PDF и MIDI — что попросили."""
    from mir.export import render_pdf, write_musicxml, write_score_midi

    status = 0
    musicxml = Path(args.musicxml) if args.musicxml else None
    if args.pdf and musicxml is None:
        musicxml = Path(args.pdf).with_suffix(".musicxml")
    if musicxml is not None:
        try:
            write_musicxml(score, musicxml)
            print(f"MusicXML        : {musicxml}")
        except MirError as error:
            print(f"ошибка: {error.user_message}")
            status = 1
    if args.pdf and musicxml is not None and musicxml.exists():
        try:
            render_pdf(musicxml, Path(args.pdf))
            print(f"PDF             : {args.pdf}")
        except MirError as error:
            print(f"PDF не собран   : {error.user_message}")
            if error.technical != error.user_message:
                print(f"  причина       : {error.technical}")
    if args.midi:
        write_score_midi(score, Path(args.midi))
        print(f"нотный MIDI     : {args.midi}")
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Нотный текст из распознанных нот")
    parser.add_argument("--verbose", action="store_true", help="подробный журнал")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("notate", help="такты, MusicXML, MIDI")
    run.add_argument("source", nargs="?", help="ролик, ссылка или звук — для сетки темпа")
    run.add_argument("--notes", help="итог слияния каналов, CSV (run fuse --csv)")
    run.add_argument("--video-csv", help="ноты видео — если итога слияния нет")
    run.add_argument("--audio-csv", help="ноты звука — если итога слияния нет")
    run.add_argument(
        "--bars", default="1-8", help="какие такты напечатать: 1-8, 5, all; 0 — ни одного"
    )
    run.add_argument("--musicxml", help="куда сохранить MusicXML")
    run.add_argument("--pdf", help="куда сохранить PDF (нужен MuseScore)")
    run.add_argument("--midi", help="куда сохранить нотный MIDI")
    run.add_argument("--meter", help="размер вручную: 4/4, 3/4, 6/8, 12/8, 2/2")
    run.add_argument("--key", help='тональность вручную: "C# minor", "Eb major", "c#"')
    run.add_argument("--bpm", type=float, help="темп вручную, пульсаций в минуту")
    run.add_argument("--title", help="название в заголовке нот")
    run.add_argument("--reference", help="MusicXML изданных нот — сверить с результатом")
    run.set_defaults(handler=command_notate)

    compare = sub.add_parser("compare", help="сверить MusicXML с изданными нотами")
    compare.add_argument("reference", help="эталон: MusicXML изданных нот")
    compare.add_argument("result", help="результат: MusicXML из run notate --musicxml")
    compare.add_argument("--bars", help="такты сверки: 1-16; без него — такты эталона")
    compare.set_defaults(handler=command_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(logging.INFO if args.verbose else logging.WARNING)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())
