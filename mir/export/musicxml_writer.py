"""Нотный текст → MusicXML (F-23).

MusicXML открывается в MuseScore, Sibelius, Finale и Dorico: там ноты
можно посмотреть, доправить руками и сохранить в PDF. Это главный выход
для сверки результата с оригинальными нотами.

Файл строится через music21: такты, голоса и длительности приходят уже
готовыми из `mir.notation`, а music21 добавляет то, что относится
к вёрстке, — вязку штилей, скобки триолей и знаки альтерации с учётом
ключевых знаков и действия знака до конца такта.

**Цифры триолей.** Когда триоли идут сплошь, как в «Лунной сонате», цифра
«3» над каждой группой только засоряет стан: в изданиях её ставят над
первыми группами, дальше триольность видна по вязке по три. Поэтому
группа из трёх триольных восьмых (паузы второго голоса скрыты и тоже
считаются) печатается без скобки, а цифра — только у первой такой группы
на стане. Неполные группы — четверть с восьмой, с видимой паузой —
оставляют и цифру, и скобку: без них ритм не прочесть.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mir.common.errors import MirError
from mir.notation.key_detector import spell
from mir.notation.model import LOWER, UPPER, Element, Key, Measure, Score

__all__ = ["write_musicxml"]

_ALTER_SIGNS = {-2: "--", -1: "-", 0: "", 1: "#", 2: "##"}
"""Альтерация в записи music21: «-» — бемоль, «#» — диез."""


def _music21() -> Any:
    try:
        import music21
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise MirError(
            "не установлена библиотека music21",
            'Для MusicXML нужна библиотека music21: python -m pip install -e "."',
        ) from exc
    return music21


def write_musicxml(score: Score, path: Path) -> Path:
    """Записать нотный текст в MusicXML.

    Args:
        score: Результат `mir.notation.build_score`.
        path: Куда писать (`.musicxml` или `.xml`).

    Returns:
        Путь к записанному файлу.
    """
    m21 = _music21()
    document = m21.stream.Score()
    document.metadata = m21.metadata.Metadata()
    document.metadata.title = score.title or "Распознанные ноты"
    document.metadata.composer = "Автоматическая транскрипция (mir)"

    staves = []
    for staff in (UPPER, LOWER):
        part = m21.stream.PartStaff(id=f"P1-Staff{staff + 1}")
        part.partName = "Фортепиано" if staff == UPPER else ""
        shown = [False]  # цифра «3» уже напечатана на этом стане
        for index, measure in enumerate(score.measures):
            part.append(_measure(m21, measure, staff, score, shown, first=index == 0))
        staves.append(part)
        document.insert(0, part)
    document.insert(0, m21.layout.StaffGroup(staves, symbol="brace", barTogether=True))

    path.parent.mkdir(parents=True, exist_ok=True)
    document.write("musicxml", fp=str(path))
    return path


def _measure(
    m21: Any, measure: Measure, staff: int, score: Score, shown: list[bool], *, first: bool
) -> Any:
    result = m21.stream.Measure(number=measure.number)
    if first:
        result.insert(0, m21.clef.TrebleClef() if staff == UPPER else m21.clef.BassClef())
        signature = m21.key.KeySignature(score.key.fifths)
        result.insert(0, signature)
        meter = score.meter
        result.insert(0, m21.meter.TimeSignature(f"{meter.numerator}/{meter.denominator}"))
        if staff == UPPER:
            referent = m21.duration.Duration(float(meter.beat_ql))
            mark = m21.tempo.MetronomeMark(number=round(score.beat_bpm), referent=referent)
            result.insert(0, mark)
    if measure.pickup:
        result.paddingLeft = float(score.meter.bar_ql - measure.length)

    beat = score.meter.beat_ql
    voices = measure.staff_voices(staff)
    if len(voices) == 1:
        signs = []
        for element in measure.voices[(staff, voices[0])]:
            sign = _element(m21, element, score.key)
            result.insert(element.offset, sign)
            signs.append((element, sign, False))
        _style_triplets(m21, result, signs, beat, shown)
    else:
        for voice in voices:
            container = m21.stream.Voice(id=str(voice))
            signs = []
            for element in measure.voices[(staff, voice)]:
                sign = _element(m21, element, score.key)
                hidden = voice > 1 and element.is_rest
                if hidden:
                    # Паузы второго голоса только заполняют такт: в фортепианных
                    # нотах их принято не печатать, иначе стан засорён.
                    sign.style.hideObjectOnPrint = True
                container.insert(element.offset, sign)
                signs.append((element, sign, hidden))
            _style_triplets(m21, container, signs, beat, shown)
            result.insert(0, container)
    if staff == UPPER:
        for offset, mark in measure.dynamics:
            result.insert(offset, m21.dynamics.Dynamic(mark))
    return result


def _style_triplets(
    m21: Any, container: Any, signs: list[tuple[Element, Any, bool]], beat: Any, shown: list[bool]
) -> None:
    """Скобки и цифры триолей: у полных групп восьмых — только первая цифра на стане.

    Начала и концы групп music21 расставляет сам лишь в простых тактах, а в
    голосах — нет; без них MuseScore рисует цифру у каждой группы по
    умолчанию. Поэтому группы размечаются здесь явно.
    """
    m21.stream.makeNotation.makeTupletBrackets(container, inPlace=True)
    groups: dict[Any, list[tuple[Element, Any, bool]]] = {}
    for element, sign, hidden in signs:
        if (element.duration / beat).denominator % 3 == 0 or element.duration.denominator % 3 == 0:
            groups.setdefault(element.offset // beat, []).append((element, sign, hidden))
    for members in groups.values():
        plain = len(members) == 3 and all(
            element.duration * 3 == beat and (hidden or not element.is_rest)
            for element, _, hidden in members
        )
        if not plain:
            continue
        for _, sign, _ in members:
            for tuplet in sign.duration.tuplets:
                tuplet.bracket = False
                tuplet.tupletActualShow = "number" if not shown[0] else None
        shown[0] = True


def _element(m21: Any, element: Element, key: Key) -> Any:
    if element.is_rest:
        rest = m21.note.Rest()
        if element.full_measure:
            rest.fullMeasure = True
        rest.duration = m21.duration.Duration(element.duration)
        return rest
    pitches = [_pitch(m21, p, key) for p in element.pitches]
    sound = m21.note.Note(pitches[0]) if len(pitches) == 1 else m21.chord.Chord(pitches)
    sound.duration = m21.duration.Duration(element.duration)
    sound.volume.velocity = element.velocity
    if element.tie_start and element.tie_stop:
        sound.tie = m21.tie.Tie("continue")
    elif element.tie_start:
        sound.tie = m21.tie.Tie("start")
    elif element.tie_stop:
        sound.tie = m21.tie.Tie("stop")
    return sound


def _pitch(m21: Any, pitch: int, key: Key) -> Any:
    step, alter, octave = spell(pitch, key)
    return m21.pitch.Pitch(f"{step}{_ALTER_SIGNS[alter]}{octave}")
