"""Сверка нотного текста с изданными нотами (Д-05, NF-07).

Метрики транскрипции (`mir.eval.metrics`, правила MIREX) сравнивают ноты в
секундах. Нотный текст сравнивается в тактах и долях: не «когда прозвучала
нота», а «где она записана и какой длительностью». Метрики устроены по
образцу MV2H (McLeod, Steedman, 2018) — несколько независимых оценок, по
одной на каждое решение нотной записи, — но проще:

* **ноты** — точность, полнота и F1 по тройкам «такт, позиция в такте,
  высота». Позиция — в четвертях от начала такта, точными дробями: после
  квантизации у верной ноты она совпадает точно;
* **длительности** — доля совпавших нот с той же записанной длительностью
  (лиги сливаются: половинная, залигованная с четвертью, — это три
  четверти);
* **голоса** — связи соседних нот одного голоса эталона внутри такта
  (каждая нота аккорда — с каждой нотой следующего аккорда): какая доля
  связей между совпавшими нотами осталась внутри одного голоса и в
  результате. Номера голосов не сравниваются: важно, что вместе, а не под
  каким номером. Через тактовую черту связи не считаются: издания
  нумеруют голоса потактно, и бас бывает первым голосом в одном такте и
  вторым в следующем;
* **станы** — доля совпавших нот на том же стане.

Высота сравнивается номером MIDI: до-диез и ре-бемоль — одна нота, а
выбор знака альтерации — отдельный вопрос, не про ритм и голоса.

Эталон — MusicXML из любого нотного редактора (MuseScore, IMSLP) или
набранный вручную; в `tests/fixtures` лежит начало «Лунной сонаты».
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

from mir.common.errors import MirError
from mir.notation.model import Score

__all__ = [
    "ScoreComparison",
    "ScoreNote",
    "compare_scores",
    "format_comparison",
    "read_musicxml_notes",
    "score_notes",
]

_GRID = 1440
"""Позиции и длительности приводятся к долям четверти с таким знаменателем:
у MusicXML из редакторов они бывают записаны с округлением."""


@dataclass(frozen=True)
class ScoreNote:
    """Нота нотного текста.

    Attributes:
        measure: Номер такта (как в нотах; затакт — 0).
        offset: Начало от начала такта, четверти.
        duration: Записанная длительность с учётом лиг, четверти.
        pitch: MIDI-номер.
        staff: Стан: 0 — верхний, 1 — нижний.
        voice: Голос внутри стана.
    """

    measure: int
    offset: Fraction
    duration: Fraction
    pitch: int
    staff: int
    voice: int

    @property
    def key(self) -> tuple[int, Fraction, int]:
        """По чему ноты сопоставляются: такт, позиция, высота."""
        return self.measure, self.offset, self.pitch


@dataclass(frozen=True)
class ScoreComparison:
    """Итог сверки.

    Attributes:
        reference: Нот в эталоне (в сравниваемых тактах).
        transcribed: Нот в результате.
        matched: Совпало по такту, позиции и высоте.
        same_duration: Из совпавших — с той же длительностью.
        same_staff: Из совпавших — на том же стане.
        voice_links: Связей соседних нот голоса эталона между совпавшими нотами.
        voice_kept: Из них — тоже в одном голосе результата.
        measures: Сравниваемые такты.
    """

    reference: int
    transcribed: int
    matched: int
    same_duration: int
    same_staff: int
    voice_links: int
    voice_kept: int
    measures: tuple[int, int]

    @property
    def precision(self) -> float:
        """Доля нот результата, которые есть в эталоне."""
        return self.matched / self.transcribed if self.transcribed else 0.0

    @property
    def recall(self) -> float:
        """Доля нот эталона, найденных в результате."""
        return self.matched / self.reference if self.reference else 0.0

    @property
    def f1(self) -> float:
        """Гармоническое среднее точности и полноты."""
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    @property
    def duration_accuracy(self) -> float:
        """Доля совпавших нот с верной длительностью."""
        return self.same_duration / self.matched if self.matched else 0.0

    @property
    def staff_accuracy(self) -> float:
        """Доля совпавших нот на верном стане."""
        return self.same_staff / self.matched if self.matched else 0.0

    @property
    def voice_accuracy(self) -> float:
        """Доля связей голоса эталона, сохранённых в результате."""
        return self.voice_kept / self.voice_links if self.voice_links else 0.0


def compare_scores(
    reference: Sequence[ScoreNote],
    transcribed: Sequence[ScoreNote],
    measures: tuple[int, int] | None = None,
) -> ScoreComparison:
    """Сверить ноты результата с эталоном.

    Args:
        reference: Ноты эталона.
        transcribed: Ноты результата.
        measures: Первый и последний такт сверки включительно; `None` —
            такты эталона.
    """
    if measures is None:
        numbers = [n.measure for n in reference] or [0]
        measures = (min(numbers), max(numbers))
    first, last = measures
    ref = [n for n in reference if first <= n.measure <= last]
    out = [n for n in transcribed if first <= n.measure <= last]
    pool: dict[tuple[int, Fraction, int], list[ScoreNote]] = defaultdict(list)
    for note in out:
        pool[note.key].append(note)
    pairs: dict[ScoreNote, ScoreNote] = {}
    for note in ref:
        candidates = pool.get(note.key)
        if candidates:
            pairs[note] = candidates.pop(0)

    links = kept = 0
    for line in _voices(ref):
        for current, following in pairwise(line):
            for a in current:
                for b in following:
                    if a in pairs and b in pairs:
                        links += 1
                        pa, pb = pairs[a], pairs[b]
                        kept += (pa.staff, pa.voice) == (pb.staff, pb.voice)
    return ScoreComparison(
        reference=len(ref),
        transcribed=len(out),
        matched=len(pairs),
        same_duration=sum(r.duration == t.duration for r, t in pairs.items()),
        same_staff=sum(r.staff == t.staff for r, t in pairs.items()),
        voice_links=links,
        voice_kept=kept,
        measures=(first, last),
    )


def _voices(notes: Iterable[ScoreNote]) -> list[list[list[ScoreNote]]]:
    """Голоса эталона по тактам: для каждого голоса такта — аккорды по порядку."""
    lines: dict[tuple[int, int, int], dict[Fraction, list[ScoreNote]]] = defaultdict(dict)
    for note in notes:
        lines[(note.measure, note.staff, note.voice)].setdefault(note.offset, []).append(note)
    return [[chords[k] for k in sorted(chords)] for chords in lines.values()]


def score_notes(score: Score) -> list[ScoreNote]:
    """Ноты нашего нотного текста; залигованные части сливаются в одну."""
    result: list[ScoreNote] = []
    open_ties: dict[tuple[int, int, int], tuple[ScoreNote, Fraction]] = {}
    for measure in score.measures:
        for (staff, voice), elements in sorted(measure.voices.items()):
            for element in elements:
                for pitch in element.pitches:
                    key = (staff, voice, pitch)
                    if element.tie_stop and key in open_ties:
                        start, total = open_ties.pop(key)
                        total += element.duration
                    else:
                        start = ScoreNote(
                            measure.number, element.offset, element.duration, pitch, staff, voice
                        )
                        total = element.duration
                    if element.tie_start:
                        open_ties[key] = (start, total)
                    else:
                        result.append(_with_duration(start, total))
    result.extend(_with_duration(start, total) for start, total in open_ties.values())
    return result


def read_musicxml_notes(path: Path) -> list[ScoreNote]:
    """Ноты из MusicXML: стан — по порядку партий-станов, голос — по `<voice>`.

    Raises:
        MirError: Файл не читается.
    """
    try:
        import music21
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise MirError("не установлена библиотека music21", "Для сверки нужна music21") from exc
    try:
        document = music21.converter.parse(str(path))
    except Exception as exc:  # music21 бросает разное на разных ошибках разметки
        raise MirError(f"MusicXML не читается: {exc}", f"Не удалось прочитать {path}") from exc
    parts = list(getattr(document, "parts", [document]))
    result: list[ScoreNote] = []
    for staff, part in enumerate(parts):
        result.extend(_part_notes(part, staff))
    return result


def _part_notes(part: Any, staff: int) -> list[ScoreNote]:
    notes: list[ScoreNote] = []
    open_ties: dict[tuple[int, int], tuple[ScoreNote, Fraction]] = {}
    for measure in part.getElementsByClass("Measure"):
        number = int(measure.number)
        voices = list(measure.voices) or [measure]
        for index, voice in enumerate(voices, start=1):
            voice_id = 1 if voice is measure else _voice_number(voice, index)
            for element in voice.notes:
                offset = _snap(Fraction(element.getOffsetBySite(voice)))
                if voice is not measure:
                    offset += _snap(Fraction(voice.getOffsetBySite(measure)))
                duration = _snap(Fraction(element.duration.quarterLength))
                parts = list(element.notes) if element.isChord else [element]
                for part_note in parts:
                    tied = part_note.tie or element.tie
                    tie = tied.type if tied is not None else None
                    pitch = part_note.pitch
                    key = (voice_id, int(pitch.midi))
                    if tie in ("stop", "continue") and key in open_ties:
                        start, total = open_ties.pop(key)
                        total += duration
                    else:
                        start = ScoreNote(
                            number, offset, duration, int(pitch.midi), staff, voice_id
                        )
                        total = duration
                    if tie in ("start", "continue"):
                        open_ties[key] = (start, total)
                    else:
                        notes.append(_with_duration(start, total))
    notes.extend(_with_duration(start, total) for start, total in open_ties.values())
    return notes


def _voice_number(voice: Any, index: int) -> int:
    """Номер голоса из `<voice>`; если его нет — порядковый."""
    text = str(voice.id)
    return int(text) if text.isdigit() and len(text) < 4 else index


def _snap(value: Fraction) -> Fraction:
    return Fraction(round(value * _GRID), _GRID)


def _with_duration(note: ScoreNote, duration: Fraction) -> ScoreNote:
    return ScoreNote(note.measure, note.offset, duration, note.pitch, note.staff, note.voice)


def format_comparison(result: ScoreComparison) -> str:
    """Отчёт для консоли."""
    first, last = result.measures
    return "\n".join(
        [
            f"сверка с эталоном, такты {first}–{last}",
            f"  ноты          : F1 {result.f1:.3f} (точность {result.precision:.3f}, "
            f"полнота {result.recall:.3f}; совпало {result.matched} из {result.reference} "
            f"эталона, у нас {result.transcribed})",
            f"  длительности  : {result.duration_accuracy:.1%} совпавших нот "
            f"({result.same_duration} из {result.matched})",
            f"  голоса        : {result.voice_accuracy:.1%} связей соседних нот голоса "
            f"({result.voice_kept} из {result.voice_links})",
            f"  станы         : {result.staff_accuracy:.1%} совпавших нот "
            f"({result.same_staff} из {result.matched})",
        ]
    )
