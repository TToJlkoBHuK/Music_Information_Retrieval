"""Модель нотного текста: размер, тональность, такты, голоса.

Всё время здесь — точные дроби (`Fraction`), а не `float`: три триольные
восьмые обязаны дать ровно одну долю, иначе проверка заполненности такта
ломается на округлении. Единица длительности — четверть (`ql`, как в
music21): четверть = 1, восьмая = 1/2, триольная восьмая = 1/3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

from mir.common.types import NoteEvent

__all__ = [
    "ACCOMPANIMENT",
    "FREE",
    "LOWER",
    "MELODY",
    "UPPER",
    "Element",
    "Key",
    "Measure",
    "Meter",
    "NotatedNote",
    "QNote",
    "Score",
]

UPPER = 0
"""Верхний стан — скрипичный ключ, правая рука."""

LOWER = 1
"""Нижний стан — басовый ключ, левая рука."""

FREE = 0
"""Роль ноты не определена: голос выбирается по длительностям и регистру."""

MELODY = 1
"""Нота мелодии над аккомпанементом — первый голос стана (`mir.notation.melody`)."""

ACCOMPANIMENT = 2
"""Аккомпанемент под мелодией — второй голос стана."""


@dataclass(frozen=True)
class Meter:
    """Тактовый размер и то, как он лёг на сетку темпа.

    Attributes:
        beats_per_bar: Долей в такте.
        subdivision: На сколько частей делится доля: 2 или 3.
        compound: Сложный размер (6/8, 9/8, 12/8): доля — четверть с точкой,
            делится на три восьмые. Иначе доля — четверть, а трёхдольное
            деление записывается триолями.
        pulses_per_beat: Сколько долей сетки темпа входит в одну долю такта.
            Трекер темпа находит одну пульсацию, и не обязательно ту, что
            записана в нотах: у «Лунной сонаты» это триольная восьмая, и
            в долю входят три такие пульсации.
        alla_breve: Показывать 4/4 как 2/2. На запись нот не влияет.
    """

    beats_per_bar: int = 4
    subdivision: int = 2
    compound: bool = False
    pulses_per_beat: int = 1
    alla_breve: bool = False

    def __post_init__(self) -> None:
        if self.beats_per_bar < 1:
            raise ValueError(f"beats_per_bar={self.beats_per_bar} должен быть положительным")
        if self.subdivision not in (2, 3):
            raise ValueError(f"subdivision={self.subdivision}: допустимо 2 или 3")
        if self.compound and self.subdivision != 3:
            raise ValueError("в сложном размере доля делится на три")
        if self.pulses_per_beat < 1:
            raise ValueError(f"pulses_per_beat={self.pulses_per_beat} должен быть положительным")

    @property
    def numerator(self) -> int:
        """Верхнее число размера."""
        if self.alla_breve:
            return self.beats_per_bar // 2
        return self.beats_per_bar * 3 if self.compound else self.beats_per_bar

    @property
    def denominator(self) -> int:
        """Нижнее число размера."""
        if self.alla_breve:
            return 2
        return 8 if self.compound else 4

    @property
    def beat_ql(self) -> Fraction:
        """Длительность доли в четвертях: 1 или 3/2 (четверть с точкой)."""
        return Fraction(3, 2) if self.compound else Fraction(1)

    @property
    def bar_ql(self) -> Fraction:
        """Длительность полного такта в четвертях."""
        return self.beat_ql * self.beats_per_bar

    @property
    def triplets(self) -> bool:
        """Трёхдольное деление в простом размере — записывается триолями."""
        return self.subdivision == 3 and not self.compound

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"

    @classmethod
    def parse(cls, text: str) -> Meter:
        """Размер из строки: «4/4», «3/4», «2/2», «6/8», «12/8».

        Raises:
            ValueError: Размер не распознан или не поддерживается.
        """
        match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", text)
        if not match:
            raise ValueError(f"размер «{text}» не распознан: ожидается вид 3/4 или 6/8")
        top, bottom = int(match.group(1)), int(match.group(2))
        if bottom == 4 and 1 <= top <= 7:
            return cls(beats_per_bar=top)
        if bottom == 8 and top in (6, 9, 12):
            return cls(beats_per_bar=top // 3, subdivision=3, compound=True)
        if bottom == 2 and top in (2, 3):
            return cls(beats_per_bar=top * 2, alla_breve=top == 2)
        raise ValueError(f"размер {top}/{bottom} не поддерживается")


_STEP_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_STEPS_RU = {"C": "до", "D": "ре", "E": "ми", "F": "фа", "G": "соль", "A": "ля", "B": "си"}
_FIFTHS_STEPS = "FCGDAEB"
"""Ступени по квинтовому кругу: позиция на линии квинт F = −1, C = 0, … B = 5."""


@dataclass(frozen=True)
class Key:
    """Тональность.

    Attributes:
        tonic: Класс высоты тоники, 0 (до) … 11 (си).
        mode: «major» или «minor».
        fifths: Ключевые знаки: число диезов (+) или бемолей (−).
    """

    tonic: int
    mode: str
    fifths: int

    def __post_init__(self) -> None:
        if not 0 <= self.tonic <= 11:
            raise ValueError(f"tonic={self.tonic} вне 0..11")
        if self.mode not in ("major", "minor"):
            raise ValueError(f"mode={self.mode}: допустимо major или minor")
        if not -7 <= self.fifths <= 7:
            raise ValueError(f"fifths={self.fifths} вне −7..7")

    @property
    def tonic_position(self) -> int:
        """Тоника на линии квинт: C = 0, G = 1, F = −1, C♯ = 7."""
        return self.fifths + (3 if self.mode == "minor" else 0)

    @property
    def tonic_name(self) -> str:
        """Тоника латиницей: C#, Bb."""
        return spell_position(self.tonic_position)

    def name(self) -> str:
        """Название латиницей: «C# minor»."""
        return f"{self.tonic_name} {self.mode}"

    def name_ru(self) -> str:
        """Название по-русски: «до-диез минор»."""
        name = self.tonic_name
        base = _STEPS_RU[name[0]]
        suffix = {"#": "-диез", "##": "-дубль-диез", "b": "-бемоль", "bb": "-дубль-бемоль"}
        mode = "мажор" if self.mode == "major" else "минор"
        return f"{base}{suffix.get(name[1:], '')} {mode}"

    def signature_ru(self) -> str:
        """Ключевые знаки словами: «4 диеза», «без знаков»."""
        count = abs(self.fifths)
        if count == 0:
            return "без знаков"
        sign = "диез" if self.fifths > 0 else "бемол"
        if count == 1:
            ending = "" if self.fifths > 0 else "ь"
        elif count < 5:
            ending = "а" if self.fifths > 0 else "я"
        else:
            ending = "ов" if self.fifths > 0 else "ей"
        return f"{count} {sign}{ending}"

    @classmethod
    def from_tonic(cls, tonic: int, mode: str) -> Key:
        """Тональность по тонике: ключевые знаки выбираются в пределах ±6.

        Из двух равноправных записей (фа-диез мажор и соль-бемоль мажор)
        мажор берётся с диезами, минор — с бемолями (ми-бемоль минор
        употребительнее ре-диез минора).
        """
        position = (7 * tonic) % 12  # тоника на линии квинт, 0..11
        if mode == "minor":
            position -= 3  # знаки минора — как у параллельного мажора
        candidates = [position + shift for shift in (-12, 0, 12) if -6 <= position + shift <= 6]
        if len(candidates) > 1:
            fifths = max(candidates) if mode == "major" else min(candidates)
        else:
            fifths = candidates[0]
        return cls(tonic=tonic, mode=mode, fifths=fifths)

    @classmethod
    def parse(cls, text: str) -> Key:
        """Тональность из строки: «C# minor», «c#m», «Eb major», «F».

        Raises:
            ValueError: Тональность не распознана.
        """
        match = re.fullmatch(
            r"\s*([A-Ga-g])([#b]?)\s*(major|minor|maj|min|m|dur|moll)?\s*", text, re.IGNORECASE
        )
        if not match:
            raise ValueError(f"тональность «{text}» не распознана: ожидается вид «C# minor»")
        step, accidental, mode_text = match.group(1), match.group(2), (match.group(3) or "")
        tonic = (_STEP_PITCH_CLASS[step.upper()] + {"#": 1, "b": -1, "": 0}[accidental]) % 12
        mode_text = mode_text.lower()
        if mode_text in ("minor", "min", "m", "moll"):
            mode = "minor"
        elif mode_text in ("major", "maj", "dur"):
            mode = "major"
        else:
            mode = "minor" if step.islower() else "major"
        key = cls.from_tonic(tonic, mode)
        # Тоника задана явно: если её запись расходится с выбранной (D# vs Eb),
        # знаки берутся от заданной записи.
        wanted = step.upper() + accidental
        if key.tonic_name != wanted:
            position = _FIFTHS_STEPS.index(step.upper()) - 1
            position += 7 * {"#": 1, "b": -1, "": 0}[accidental]
            fifths = position - (3 if mode == "minor" else 0)
            if -7 <= fifths <= 7:
                key = cls(tonic=tonic, mode=mode, fifths=fifths)
        return key


def spell_position(position: int) -> str:
    """Позиция на линии квинт → название: 0 → C, 7 → C#, −2 → Bb."""
    step = _FIFTHS_STEPS[(position + 1) % 7]
    alter = (position + 1) // 7
    return step + ("#" * alter if alter > 0 else "b" * -alter)


@dataclass(frozen=True)
class QNote:
    """Нота, уложенная в сетку долей.

    Attributes:
        pitch: MIDI-номер.
        start: Начало, доли от первой сильной доли сетки.
        end: Конец, доли.
        staff: Стан: `UPPER` или `LOWER`.
        velocity: Громкость MIDI.
        source: Исходное событие — для отладки и отчёта.
        role: `FREE`, `MELODY` или `ACCOMPANIMENT`: мелодия и аккомпанемент
            заранее разведены по голосам и квантуются каждый на своей сетке.
    """

    pitch: int
    start: Fraction
    end: Fraction
    staff: int
    velocity: int
    source: NoteEvent | None = None
    role: int = FREE

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"нота {self.pitch}: конец {self.end} не позже начала {self.start}")


@dataclass
class Element:
    """Один знак в такте: нота, аккорд или пауза одной записываемой длительности.

    Attributes:
        offset: Начало от начала такта, четверти.
        duration: Длительность, четверти: одна из записываемых —
            целая, половинная, …, с точкой или триольная.
        pitches: Высоты аккорда; пусто — пауза.
        tie_start: Лига к следующему знаку той же высоты.
        tie_stop: Лига от предыдущего знака.
        velocity: Громкость — для MIDI и подбора оттенков.
        full_measure: Пауза на весь такт.
    """

    offset: Fraction
    duration: Fraction
    pitches: tuple[int, ...] = ()
    tie_start: bool = False
    tie_stop: bool = False
    velocity: int = 64
    full_measure: bool = False

    @property
    def is_rest(self) -> bool:
        """Пауза."""
        return not self.pitches

    @property
    def end(self) -> Fraction:
        """Конец знака от начала такта."""
        return self.offset + self.duration


@dataclass
class Measure:
    """Такт.

    Attributes:
        number: Номер; у затакта — 0.
        start: Начало, четверти от начала записи.
        length: Длительность, четверти. У затакта меньше полного такта.
        start_time: Начало в секундах ролика — чтобы найти место в видео.
        voices: Знаки по голосам: ключ — (стан, голос), голос 1 или 2.
        dynamics: Оттенки: (смещение в четвертях, обозначение «p», «mf»…).
        pickup: Неполный первый такт.
    """

    number: int
    start: Fraction
    length: Fraction
    start_time: float = 0.0
    voices: dict[tuple[int, int], list[Element]] = field(default_factory=dict)
    dynamics: list[tuple[Fraction, str]] = field(default_factory=list)
    pickup: bool = False

    def staff_voices(self, staff: int) -> list[int]:
        """Номера голосов на стане по порядку."""
        return sorted(voice for st, voice in self.voices if st == staff)


@dataclass(frozen=True)
class NotatedNote:
    """Нота итоговой записи целиком, без деления на такты и лиги.

    Нужна для нотного MIDI: там нота — одно событие, как бы её ни
    разрезали тактовые черты.

    Attributes:
        pitch: MIDI-номер.
        start: Начало, четверти от начала записи.
        end: Конец, четверти.
        staff: Стан.
        voice: Голос на стане.
        velocity: Громкость.
    """

    pitch: int
    start: Fraction
    end: Fraction
    staff: int
    voice: int
    velocity: int


@dataclass
class Score:
    """Нотный текст: результат этапа 5, вход экспорта.

    Attributes:
        key: Тональность.
        meter: Размер.
        beat_bpm: Темп: долей такта в минуту.
        measures: Такты по порядку.
        notes: Ноты целиком — для нотного MIDI.
        key_alternatives: Другие тональности с оценкой — для интерфейса.
        meter_alternatives: Другие размеры с оценкой.
        hands_from_video: Станы взяты из цвета блоков, а не по высоте.
        title: Название для заголовка.
        warnings: Предупреждения для пользователя.
    """

    key: Key
    meter: Meter
    beat_bpm: float
    measures: list[Measure]
    notes: list[NotatedNote] = field(default_factory=list)
    key_alternatives: list[tuple[Key, float]] = field(default_factory=list)
    meter_alternatives: list[tuple[Meter, float]] = field(default_factory=list)
    key_confidence: float = 0.0
    meter_confidence: float = 0.0
    hands_from_video: bool = False
    title: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def quarter_bpm(self) -> float:
        """Темп в четвертях в минуту — для MIDI."""
        return self.beat_bpm * float(self.meter.beat_ql)
