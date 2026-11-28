"""Сборка нотного текста из нот слияния каналов.

Порядок шагов важен, и каждый опирается на предыдущий:

1. размер и сильные доли — по сетке темпа и акцентам (`meter`);
2. сетка долей такта — из пульсаций трекера с исправлением его сбоев;
3. станы — по цвету блоков или скользящей границе, фигурация доли — на
   одном стане (`staves`);
4. мелодия над аккомпанементом — по исполнению, до квантизации
   (`melody`); неровно отпущенные аккорды получают общий конец (`voices`);
5. квантизация — для каждого стана и для мелодии своя (`quantizer`);
6. тональность — по всем нотам (`key_detector`);
7. голоса внутри стана (`voices`);
8. такты, лиги и паузы (`rests`);
9. динамические оттенки (`dynamics`).

Ручные значения размера и тональности (F-31) подменяют шаги 1 и 5,
остальное пересчитывается от них — это и есть пересборка без повторного
разбора видео (F-32): на семиминутном ролике она занимает доли секунды.
"""

from __future__ import annotations

from collections.abc import Sequence

from mir.common.errors import MirError
from mir.common.logging import get_logger
from mir.common.types import NoteEvent, TempoMap
from mir.config import NotationConfig
from mir.notation.dynamics import assign_dynamics
from mir.notation.key_detector import detect_key
from mir.notation.melody import find_melody
from mir.notation.meter import detect_meter
from mir.notation.model import Key, Meter, NotatedNote, Score
from mir.notation.quantizer import quantize
from mir.notation.rests import layout_measures
from mir.notation.staves import assign_staves
from mir.notation.voices import assign_voices, even_chord_ends

__all__ = ["build_score"]

_log = get_logger(__name__)


def build_score(
    notes: Sequence[NoteEvent],
    pulses: TempoMap,
    config: NotationConfig,
    *,
    meter: Meter | None = None,
    key: Key | None = None,
    title: str = "",
) -> Score:
    """Построить нотный текст.

    Args:
        notes: Итог слияния каналов; время — в шкале звука, как у `pulses`.
        pulses: Сетка темпа из анализа звука.
        config: Секция `[notation]`.
        meter: Размер, заданный пользователем; `None` — определить.
        key: Тональность, заданная пользователем; `None` — определить.
        title: Название для заголовка нот.

    Raises:
        MirError: Нот нет.
    """
    if not notes:
        raise MirError("нет нот для нотной записи", "Распознавание не дало ни одной ноты")
    warnings: list[str] = []

    estimate = detect_meter(notes, pulses, config, fixed=meter)
    beats = estimate.beats
    staves, from_video = assign_staves(notes, config, beats)
    roles = find_melody(notes, staves, beats, estimate.meter.beats_per_bar, config)
    evened = even_chord_ends(notes, staves, roles, beats)
    quantized = quantize(evened, staves, beats, estimate.meter, config, roles)
    if not quantized:
        raise MirError("все ноты короче минимальной длительности", "Нот для записи не осталось")

    key_estimate = None
    if key is None:
        key_estimate = detect_key(notes)
        key = key_estimate.key

    chords = assign_voices(
        quantized,
        config.chord_end_tolerance_beats,
        config.close_gaps_beats,
        config.legato_overlap_beats,
    )
    first = min(c.start for c in chords)
    origin = int(first) if first >= 1 else 0  # первая нота не в первой доле — затакт
    measures = layout_measures(chords, estimate.meter, beats, origin)
    assign_dynamics(measures, estimate.meter, config)

    beat_ql = estimate.meter.beat_ql
    notated = [
        NotatedNote(
            pitch,
            (chord.start - origin) * beat_ql,
            (chord.end - origin) * beat_ql,
            chord.staff,
            chord.voice,
            chord.velocity,
        )
        for chord in chords
        for pitch in chord.pitches
    ]

    if pulses.confidence < 0.5:
        warnings.append(
            "Сетка долей совпала с атаками меньше чем наполовину: темп свободный, "
            "длительности могут быть неточны. Задайте темп или размер вручную"
        )
    if estimate.confidence < 0.2:
        warnings.append(
            f"Размер {estimate.meter} определён неуверенно — проверьте и при "
            "необходимости задайте вручную"
        )
    if key_estimate is not None and key_estimate.margin < 0.02:
        warnings.append(
            f"Тональность {key.name_ru()} почти не отличается от "
            f"{key_estimate.alternatives[0][0].name_ru()} — проверьте ключевые знаки"
        )

    _log.info(
        "ноты: %d → %d после квантизации, %d тактов, %s, %s",
        len(notes),
        len(quantized),
        len(measures),
        estimate.meter,
        key.name(),
    )
    return Score(
        key=key,
        meter=estimate.meter,
        beat_bpm=beats.bpm,
        measures=measures,
        notes=sorted(notated, key=lambda n: (n.start, n.staff, n.pitch)),
        key_alternatives=key_estimate.alternatives if key_estimate else [],
        meter_alternatives=estimate.alternatives,
        key_confidence=key_estimate.margin if key_estimate else 1.0,
        meter_confidence=estimate.confidence,
        hands_from_video=from_video,
        title=title,
        warnings=warnings,
    )
