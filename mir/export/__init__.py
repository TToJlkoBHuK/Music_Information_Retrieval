"""Выгрузка результата в MIDI, MusicXML и PDF.

Есть исполнительский MIDI — для проверки слияния каналов на слух, — а
также нотный MIDI и MusicXML из нотного текста (`mir.notation`) и PDF
через MuseScore, если он установлен.

Подробное описание устройства — в README.md рядом с этим файлом.
"""

from __future__ import annotations

from mir.export.midi_writer import write_performance_midi, write_score_midi
from mir.export.musicxml_writer import write_musicxml
from mir.export.pdf_renderer import find_musescore, render_pdf

__all__ = [
    "find_musescore",
    "render_pdf",
    "write_musicxml",
    "write_performance_midi",
    "write_score_midi",
]
