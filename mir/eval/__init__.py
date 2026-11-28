"""Оценка качества: распознавание по правилам MIREX, сверка каналов, сверка нот с изданием."""

from mir.eval.compare import ChannelAgreement, compare_channels
from mir.eval.metrics import TranscriptionScore, evaluate, match_notes
from mir.eval.notes_io import candidates_path, read_notes_csv, write_notes_csv
from mir.eval.score_compare import (
    ScoreComparison,
    ScoreNote,
    compare_scores,
    format_comparison,
    read_musicxml_notes,
    score_notes,
)

__all__ = [
    "ChannelAgreement",
    "ScoreComparison",
    "ScoreNote",
    "TranscriptionScore",
    "candidates_path",
    "compare_channels",
    "compare_scores",
    "evaluate",
    "format_comparison",
    "match_notes",
    "read_musicxml_notes",
    "read_notes_csv",
    "score_notes",
    "write_notes_csv",
]
