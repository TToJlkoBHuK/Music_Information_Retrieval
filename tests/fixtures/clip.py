"""Собранный ролик для проверки конвейера целиком: видео и звук из одних нот.

Видео рендерится генератором piano visualizer (`synth.py`), звук — генератором
звука (`audio_synth.py`), FFmpeg сводит их в mp4 с AAC, как у настоящих
роликов. Нужен тестам `mir.pipeline` и моста приложения к Python.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from mir.common.types import NoteEvent
from tests.fixtures.audio_synth import render_notes, write_wav
from tests.fixtures.synth import SynthConfig, render_visualizer_video

QUARTER = 0.5
"""Четверть при темпе 120."""


def waltz_melody() -> list[NoteEvent]:
    """Восемь тактов до мажора: мелодия четвертями над басом через долю."""
    notes: list[NoteEvent] = []
    melody = [72, 74, 76, 77, 79, 77, 76, 74, 72, 71, 72, 74, 76, 74, 72, 72]
    start = 1.0
    for index, pitch in enumerate(melody):
        onset = start + index * QUARTER
        notes.append(NoteEvent(pitch, onset, onset + QUARTER * 0.9, 90))
        if index % 2 == 0:
            notes.append(NoteEvent(48 if index % 4 == 0 else 43, onset, onset + QUARTER * 1.8, 70))
    return notes


def make_clip(path: Path) -> Path:
    """Собрать ролик `path` (mp4) из `waltz_melody`.

    Raises:
        subprocess.CalledProcessError: FFmpeg не смог свести дорожки.
    """
    path = Path(path)
    work = path.parent
    notes = waltz_melody()
    video = render_visualizer_video(
        notes, work / f"{path.stem}.video.mp4", SynthConfig(width=854, height=480, fps=30.0)
    )
    audio = write_wav(work / f"{path.stem}.wav", render_notes(notes))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", str(path)],
        check=True,
        capture_output=True,
    )  # fmt: skip
    return path
