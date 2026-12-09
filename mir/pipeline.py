"""Конвейер целиком: ссылка или файл → ноты (F-29, F-32).

Этапы связаны здесь, а не в интерфейсе: приложение на Qt (`app/`) и
командная строка вызывают одно и то же, и порядок этапов, запасные пути
и предупреждения не расходятся.

Два вызова, и это требование интерфейса, а не удобство:

* `Pipeline.run` — полный разбор: загрузка, видеоряд, звук, сверка
  каналов, нотный текст, файлы. Минуты.
* `Pipeline.rebuild` — нотный текст и файлы из уже разобранного ролика с
  новыми настройками: темп, тональность, размер, жёсткость квантизации.
  Секунды (NF-03): ноты каналов и сетка долей лежат в памяти.

Прогресс приходит колбэком «этап, доля 0..1» (`Stage`). Отмена — функцией
опроса: она проверяется при каждом сообщении о прогрессе, и обработка
прерывается исключением `CancelledError` на ближайшем шаге. Прервать поток
силой нельзя — интерпретатор остался бы в неопределённом состоянии.

Example:
    >>> from pathlib import Path
    >>> pipeline = Pipeline(Path("output"))  # doctest: +SKIP
    >>> result = pipeline.run("https://youtu.be/...")  # doctest: +SKIP
    >>> result.files["pdf"]  # doctest: +SKIP
    >>> result = pipeline.rebuild(Options(key="C# minor"))  # doctest: +SKIP
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from mir.common.enums import Stage
from mir.common.errors import (
    CancelledError,
    ConfigError,
    KeyboardNotFoundError,
    MirError,
    TranscriptionError,
)
from mir.common.logging import get_logger
from mir.common.types import MediaBundle, NoteEvent, ProgressCallback, QualityReport, TempoMap
from mir.config import MirConfig, load_config
from mir.fusion import FusionResult, fuse
from mir.notation import Key, Meter, Score, build_score

__all__ = [
    "AUDIO_SUFFIXES",
    "Analysis",
    "CancelCheck",
    "Options",
    "Pipeline",
    "PipelineResult",
    "Stages",
    "key_choices",
    "meter_choices",
    "tool_status",
]

_log = get_logger(__name__)

CancelCheck = Callable[[], bool]
"""Опрос отмены: `True` — пользователь нажал «Отменить»."""

AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"})
"""Звуковые файлы: у них нет видеоряда, ноты — только по звуку."""

_METERS = ("2/4", "3/4", "4/4", "2/2", "3/8", "6/8", "9/8", "12/8", "5/4", "6/4")
"""Размеры для выбора в интерфейсе — употребительные в фортепианной музыке."""


@dataclass(frozen=True)
class Options:
    """Настройки, которые пользователь меняет в окне программы.

    `None` — «автоматически» или «как в конфигурации». Музыкальные поля
    (`bpm`, `key`, `meter`, `quantize_strength`) учитывает и пересборка;
    остальные нужны только полному разбору.

    Attributes:
        bpm: Темп в долях в минуту (F-31).
        key: Тональность латиницей: «C# minor», «Eb major».
        meter: Размер: «4/4», «6/8».
        quantize_strength: Жёсткость квантизации 0..1 (F-17).
        proxy_mode: Соединение: `auto`, `none`, `manual`.
        proxy: Адрес прокси для `manual`.
        device: Где считать нейросеть: `auto`, `cpu`, `cuda`.
        cache_dir: Каталог кэша скачанных роликов и весов модели.
        musescore: Путь к MuseScore, если он не нашёлся сам.
        pdf: Верстать PDF.
        title: Название для заголовка нот; пусто — из ролика.
    """

    bpm: float | None = None
    key: str | None = None
    meter: str | None = None
    quantize_strength: float | None = None
    proxy_mode: str | None = None
    proxy: str | None = None
    device: str | None = None
    cache_dir: str | None = None
    musescore: str | None = None
    pdf: bool = True
    title: str = ""

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Options:
        """Настройки из словаря — так их передаёт приложение на C++.

        Пустые строки и нули темпа означают «автоматически».

        Raises:
            ConfigError: Неизвестный ключ или значение не того типа.
        """
        names = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ConfigError(
                f"неизвестные настройки: {', '.join(unknown)}",
                "Приложение передало неизвестные настройки — обновите программу",
            )
        values: dict[str, Any] = {}
        for name, value in data.items():
            if isinstance(value, str):
                value = value.strip()
                if not value and name not in ("title",):
                    value = None
            values[name] = value
        try:
            if values.get("bpm") is not None:
                values["bpm"] = float(values["bpm"]) or None
            if values.get("quantize_strength") is not None:
                values["quantize_strength"] = float(values["quantize_strength"])
            if "pdf" in values:
                values["pdf"] = bool(values["pdf"])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"настройки не того типа: {exc}", "Настройки заданы неверно") from exc
        return cls(**values)

    def overrides(self) -> dict[str, dict[str, Any]]:
        """Поправки к конфигурации (`load_config(overrides=...)`)."""
        result: dict[str, dict[str, Any]] = {}

        def put(section: str, key: str, value: Any) -> None:
            if value is not None:
                result.setdefault(section, {})[key] = value

        put("notation", "quantize_strength", self.quantize_strength)
        put("ingest", "proxy_mode", self.proxy_mode)
        put("ingest", "proxy", self.proxy)
        put("ingest", "cache_dir", self.cache_dir)
        put("audio", "device", self.device)
        return result

    def parsed_meter(self) -> Meter | None:
        """Размер из строки.

        Raises:
            ConfigError: Размер не распознан.
        """
        if not self.meter:
            return None
        try:
            return Meter.parse(self.meter)
        except ValueError as exc:
            raise ConfigError(str(exc), f"Размер «{self.meter}» не распознан") from exc

    def parsed_key(self) -> Key | None:
        """Тональность из строки.

        Raises:
            ConfigError: Тональность не распознана.
        """
        if not self.key:
            return None
        try:
            return Key.parse(self.key)
        except ValueError as exc:
            raise ConfigError(str(exc), f"Тональность «{self.key}» не распознана") from exc


@dataclass
class Analysis:
    """Разобранный ролик: всё, из чего пересобираются ноты.

    Attributes:
        source: Что указал пользователь: ссылка или путь.
        title: Название произведения.
        source_url: Ссылка, если ролик скачан.
        video_path: Видео на диске; `None` для звукового файла.
        audio_path: Звук: WAV из ролика или исходный файл.
        duration: Длительность, с.
        fusion: Итог сверки каналов — ноты и решения по каждой.
        tempo: Сетки долей по заданному темпу; `None` — найденная сама.
        report: Достоверность: клавиатура, согласие каналов.
        warnings: Предупреждения этапов разбора.
        timings: Время этапов, с.
    """

    source: str
    title: str
    source_url: str | None
    video_path: Path | None
    audio_path: Path
    duration: float
    fusion: FusionResult
    tempo: dict[float | None, TempoMap]
    report: QualityReport
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def notes(self) -> list[NoteEvent]:
        """Итоговые ноты сверки каналов."""
        return self.fusion.notes


@dataclass
class PipelineResult:
    """Ноты и файлы одной сборки.

    Attributes:
        score: Нотный текст.
        files: Готовые файлы: `midi`, `musicxml` и `pdf`, если MuseScore есть.
        analysis: Разобранный ролик, из которого собраны ноты.
        tempo: Сетка долей этой сборки.
        warnings: Все предупреждения: разбора и сборки.
        timings: Время этапов, с.
    """

    score: Score
    files: dict[str, Path]
    analysis: Analysis
    tempo: TempoMap | None = None
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Итог для интерфейса — только строки, числа и списки.

        Приложение на C++ читает словарь, не зная типов `mir`; строки уже
        по-русски (F-28).
        """
        score, report, tempo = self.score, self.analysis.report, self.tempo
        return {
            "title": score.title,
            "source": self.analysis.source,
            "source_url": self.analysis.source_url or "",
            "key": score.key.name(),
            "key_ru": score.key.name_ru(),
            "key_signature_ru": score.key.signature_ru(),
            "key_alternatives": [
                {"key": key.name(), "key_ru": key.name_ru(), "score": round(value, 3)}
                for key, value in score.key_alternatives[:3]
            ],
            "meter": str(score.meter),
            "meter_alternatives": [str(meter) for meter, _ in score.meter_alternatives[:3]],
            "bpm": round(score.beat_bpm, 1),
            "compound": score.meter.compound,
            "beat_ru": "четверть с точкой" if score.meter.compound else "четверть",
            "tempo_confidence": round(tempo.confidence, 3) if tempo is not None else 0.0,
            "measures": sum(1 for m in score.measures if not m.pickup),
            "notes": len(score.notes),
            "duration": round(self.analysis.duration, 1),
            "agreement": round(report.agreement_rate, 3),
            "notes_confirmed": report.notes_confirmed,
            "notes_video_only": report.notes_from_video_only,
            "notes_audio_only": report.notes_from_audio_only,
            "av_offset_ms": round(report.av_offset_ms, 1),
            "keyboard_cropped": report.keyboard_cropped,
            "hands_from_video": score.hands_from_video,
            "has_video": self.analysis.video_path is not None,
            "warnings": list(self.warnings),
            "files": {kind: str(path) for kind, path in self.files.items()},
            "timings": {stage: round(seconds, 2) for stage, seconds in self.timings.items()},
        }


def _ingest(*args: Any, **kwargs: Any) -> MediaBundle:
    from mir.ingest import ingest

    return ingest(*args, **kwargs)


def _vision(*args: Any, **kwargs: Any) -> Any:
    from mir.vision.analyzer import analyze_video

    return analyze_video(*args, **kwargs)


def _audio(*args: Any, **kwargs: Any) -> Any:
    from mir.audio import analyze_audio

    return analyze_audio(*args, **kwargs)


def _load_model(*args: Any, **kwargs: Any) -> Any:
    from mir.audio.analyzer import load_model

    return load_model(*args, **kwargs)


def _transcription_problem() -> str | None:
    from mir.audio.models import backend_status

    return backend_status()


@dataclass
class Stages:
    """Функции этапов. Подменяются в тестах, чтобы не разбирать настоящий ролик.

    Модули этапов импортируются при первом вызове: так `import mir.pipeline`
    не тянет OpenCV и librosa, пока интерфейс только открылся.
    """

    ingest: Callable[..., MediaBundle] = _ingest
    vision: Callable[..., Any] = _vision
    audio: Callable[..., Any] = _audio
    load_model: Callable[..., Any] = _load_model
    transcription_problem: Callable[[], str | None] = _transcription_problem


class _Progress:
    """Колбэк прогресса с проверкой отмены и замером времени этапов."""

    def __init__(self, callback: ProgressCallback | None, cancel: CancelCheck | None) -> None:
        self._callback = callback
        self._cancel = cancel
        self.timings: dict[str, float] = {}
        self._stage: Stage | None = None
        self._started = time.perf_counter()

    def __call__(self, stage: Stage, fraction: float) -> None:
        self.check()
        if stage is not self._stage:
            self._switch(stage)
        if self._callback is not None:
            self._callback(stage, min(max(float(fraction), 0.0), 1.0))

    def check(self) -> None:
        """Прервать обработку, если пользователь её отменил.

        Raises:
            CancelledError: Отмена.
        """
        if self._cancel is not None and self._cancel():
            raise CancelledError("обработка отменена пользователем")

    def is_cancelled(self) -> bool:
        """Для этапов, которые опрашивают отмену сами."""
        return self._cancel is not None and self._cancel()

    def finish(self) -> None:
        """Закрыть отсчёт последнего этапа."""
        self._switch(None)

    def _switch(self, stage: Stage | None) -> None:
        now = time.perf_counter()
        if self._stage is not None:
            key = str(self._stage)
            self.timings[key] = self.timings.get(key, 0.0) + now - self._started
        self._stage, self._started = stage, now


class Pipeline:
    """Разбор ролика и сборка нот.

    Один объект — один открытый ролик: после `run` его разбор хранится в
    памяти, и `rebuild` пересобирает ноты без повторного разбора. Модель
    распознавания звука тоже загружается один раз на объект: веса читаются
    несколько секунд.

    Args:
        output_dir: Куда класть промежуточные файлы и готовые ноты. Каждая
            сборка — в свою папку: предпросмотр PDF держит открытым файл
            прошлой сборки, и на Windows его нельзя перезаписать.
        config_path: Конфигурация вместо `config/default.toml`.
        stages: Подмена этапов (для тестов).
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        config_path: Path | None = None,
        stages: Stages | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.config_path = config_path
        self.analysis: Analysis | None = None
        self._stages = stages or Stages()
        self._model: Any = None
        self._model_device: str | None = None
        self._builds = 0

    # ----------------------------------------------------------- полный разбор

    def run(
        self,
        source: str | Path,
        options: Options | None = None,
        progress: ProgressCallback | None = None,
        cancel: CancelCheck | None = None,
    ) -> PipelineResult:
        """Полный цикл: от ссылки или файла до нот.

        Args:
            source: Ссылка на ролик, видеофайл или звуковой файл.
            options: Настройки окна программы.
            progress: Колбэк «этап, доля».
            cancel: Опрос отмены.

        Raises:
            MirError: Любая ошибка этапа; `user_message` — по-русски.
            CancelledError: Пользователь отменил обработку.
        """
        options = options or Options()
        config = self._config(options)
        tracker = _Progress(progress, cancel)
        self.analysis = None
        self.output_dir.mkdir(parents=True, exist_ok=True)

        source_text = str(source).strip()
        if not source_text:
            raise MirError("пустой источник", "Укажите ссылку на ролик или выберите файл")
        warnings: list[str] = []
        bundle, audio_only = self._prepare(source_text, config, tracker)
        title = options.title or bundle.title or _stem_title(source_text)

        vision = None
        if not audio_only:
            vision = self._vision(bundle, config, tracker, warnings)
        audio = self._audio(
            bundle.audio_path, config, options.bpm, tracker, warnings, need_notes=vision is None
        )

        tracker(Stage.FUSION, 0.0)
        report = QualityReport()
        video_notes: list[NoteEvent] = []
        candidates: list[NoteEvent] = []
        layout = None
        reliable = True
        if vision is not None:
            video_notes, candidates, layout = vision.notes, vision.unconfirmed, vision.layout
            reliable = vision.source == "blocks"
            if layout is not None:
                report.keyboard_confidence = float(layout.confidence)
                report.keyboard_cropped = bool(layout.is_cropped)
            warnings.extend(vision.warnings)
        fusion = fuse(
            video_notes,
            audio.notes,
            config.fusion,
            candidates=candidates,
            layout=layout,
            video_reliable=reliable,
        )
        fusion.quality_report(report)
        warnings.extend(fusion.warnings)
        if not fusion.notes:
            raise MirError(
                "ни один канал не дал нот",
                "В ролике не распознано ни одной ноты. Программа работает с роликами "
                "формата piano visualizer: клавиатура и падающие блоки",
            )
        tracker(Stage.FUSION, 1.0)

        self.analysis = Analysis(
            source=source_text,
            title=title,
            source_url=bundle.source_url,
            video_path=None if audio_only else bundle.video_path,
            audio_path=bundle.audio_path,
            duration=bundle.duration,
            fusion=fusion,
            tempo={options.bpm: audio.tempo},
            report=report,
            warnings=_unique(warnings + list(audio.warnings)),
        )
        result = self._build(self.analysis, options, config, tracker)
        result.timings = dict(tracker.timings)
        self.analysis.timings = {
            stage: seconds for stage, seconds in tracker.timings.items() if stage in _ANALYSIS
        }
        return result

    # -------------------------------------------------------------- пересборка

    def rebuild(
        self,
        options: Options | None = None,
        progress: ProgressCallback | None = None,
        cancel: CancelCheck | None = None,
    ) -> PipelineResult:
        """Пересобрать ноты разобранного ролика с новыми настройками (F-32).

        Темп, отличный от прошлых сборок, требует новой сетки долей: она
        считается по атакам звука без нейросети — секунды.

        Raises:
            MirError: Ролик ещё не разобран или сборка не удалась.
        """
        if self.analysis is None:
            raise MirError("пересборка без разбора", "Сначала распознайте ролик")
        options = options or Options()
        config = self._config(options)
        tracker = _Progress(progress, cancel)
        result = self._build(self.analysis, options, config, tracker)
        result.timings = dict(tracker.timings)
        return result

    # ------------------------------------------------------------------ этапы

    def _config(self, options: Options) -> MirConfig:
        return load_config(self.config_path, overrides=options.overrides())

    def _prepare(
        self, source: str, config: MirConfig, tracker: _Progress
    ) -> tuple[MediaBundle, bool]:
        """Ссылка или файл → видео и звук. Второе значение — «только звук»."""
        from mir.ingest.sources import is_url

        work = self._new_dir("media")
        if not is_url(source):
            path = Path(source).expanduser()
            if path.suffix.lower() in AUDIO_SUFFIXES:
                if not path.is_file():
                    raise MirError(f"{path} не найден", f"Файл не найден: {path}")
                tracker(Stage.DEMUX, 1.0)
                bundle = MediaBundle(
                    video_path=path,
                    audio_path=path,
                    fps=0.0,
                    duration=_audio_duration(path),
                    width=0,
                    height=0,
                    title=None,
                )
                return bundle, True
        try:
            bundle = self._stages.ingest(source, config, work_dir=work, progress=tracker)
        except MirError as exc:
            # Отмену, нажатую во время загрузки, сеть может «перебить» своей
            # ошибкой. Человек просил остановить — показывать ему сбой YouTube
            # после этого незачем.
            if not isinstance(exc, CancelledError) and tracker.is_cancelled():
                raise CancelledError("обработка отменена пользователем") from exc
            raise
        tracker(Stage.DEMUX, 1.0)
        return bundle, False

    def _vision(
        self, bundle: MediaBundle, config: MirConfig, tracker: _Progress, warnings: list[str]
    ) -> Any:
        """Разбор видеоряда; без клавиатуры в кадре — `None` и ноты по звуку."""
        tracker(Stage.VISION, 0.0)
        try:
            result = self._stages.vision(bundle, config, tracker)
        except KeyboardNotFoundError as exc:
            if self._transcription_problem() is not None:
                raise
            _log.warning("клавиатура не найдена, ноты будут только по звуку: %s", exc)
            warnings.append(
                "В кадре не найдена клавиатура: ноты распознаны только по звуку, "
                "руки разделены по высоте"
            )
            return None
        tracker(Stage.VISION, 1.0)
        return result

    def _audio(
        self,
        audio_path: Path,
        config: MirConfig,
        bpm: float | None,
        tracker: _Progress,
        warnings: list[str],
        *,
        need_notes: bool,
    ) -> Any:
        """Разбор звука: ноты нейросетью и сетка долей.

        Без нейросети (не установлена, веса не скачались) ноты берутся только
        из видео, а сетка долей — по атакам: она нейросети не требует.
        """
        analyze = self._stages.audio
        tracker(Stage.AUDIO, 0.0)
        problem = self._transcription_problem()
        if problem is None:
            try:
                model = self._load_model(config, tracker)
                return analyze(
                    audio_path,
                    config,
                    force_bpm=bpm,
                    progress=tracker,
                    cancel=tracker.is_cancelled,
                    model=model,
                )
            except CancelledError:
                raise
            except TranscriptionError as exc:
                if need_notes:
                    raise
                problem = exc.user_message
                _log.warning("распознавание звука не удалось: %s", exc)
        elif need_notes:
            raise TranscriptionError("нет нейросети для звукового файла", problem)
        warnings.append(
            "Звук не распознан нейросетью — ноты только по видео, без сверки каналов. "
            + _first_line(problem)
        )
        return analyze(audio_path, config, transcribe=False, force_bpm=bpm, progress=tracker)

    def _transcription_problem(self) -> str | None:
        return self._stages.transcription_problem()

    def _load_model(self, config: MirConfig, tracker: _Progress) -> Any:
        """Модель звука — одна на объект, пока не сменилось устройство."""
        if self._model is not None and self._model_device == config.audio.device:
            return self._model
        load = self._stages.load_model
        # Загрузка весов — первые проценты этапа звука, как в analyze_audio.
        model, model_warnings = load(
            config, lambda fraction: tracker(Stage.AUDIO, 0.1 * fraction), tracker.is_cancelled
        )
        for warning in model_warnings:
            _log.warning("%s", warning)
        self._model, self._model_device = model, config.audio.device
        return model

    def _tempo(
        self, analysis: Analysis, bpm: float | None, config: MirConfig, tracker: _Progress
    ) -> TempoMap:
        """Сетка долей для темпа: из кэша или заново по атакам звука."""
        if bpm in analysis.tempo:
            return analysis.tempo[bpm]

        def scaled(_stage: Stage, fraction: float) -> None:
            tracker(Stage.NOTATION, 0.5 * fraction)

        result = self._stages.audio(
            analysis.audio_path, config, transcribe=False, force_bpm=bpm, progress=scaled
        )
        tempo: TempoMap = result.tempo
        analysis.tempo[bpm] = tempo
        return tempo

    def _build(
        self, analysis: Analysis, options: Options, config: MirConfig, tracker: _Progress
    ) -> PipelineResult:
        """Нотный текст и файлы."""
        from mir.export import find_musescore, render_pdf, write_musicxml, write_score_midi

        tracker(Stage.NOTATION, 0.0)
        meter, key = options.parsed_meter(), options.parsed_key()
        tempo = self._tempo(analysis, options.bpm, config, tracker)
        title = options.title or analysis.title
        score = build_score(
            analysis.notes, tempo, config.notation, meter=meter, key=key, title=title
        )
        tracker(Stage.NOTATION, 1.0)

        tracker(Stage.EXPORT, 0.0)
        folder = self._new_dir("build")
        name = _file_name(title)
        files: dict[str, Path] = {}
        files["musicxml"] = write_musicxml(score, folder / f"{name}.musicxml")
        files["midi"] = write_score_midi(score, folder / f"{name}.mid", config.export.ppq)
        tracker(Stage.EXPORT, 0.3)
        warnings = list(analysis.warnings) + list(score.warnings)
        if options.pdf:
            engine = Path(options.musescore) if options.musescore else find_musescore()
            if engine is None or not engine.exists():
                warnings.append(
                    "MuseScore не найден — PDF не сверстан. MIDI и MusicXML готовы; "
                    "путь к MuseScore можно указать в настройках"
                )
            else:
                try:
                    files["pdf"] = render_pdf(
                        files["musicxml"], folder / f"{name}.pdf", engine=engine
                    )
                except MirError as exc:
                    _log.warning("PDF не сверстан: %s", exc)
                    warnings.append(f"{exc.user_message}. Причина: {exc.technical}")
        tracker(Stage.EXPORT, 1.0)
        tracker.finish()
        return PipelineResult(
            score=score, files=files, analysis=analysis, tempo=tempo, warnings=_unique(warnings)
        )

    def _new_dir(self, kind: str) -> Path:
        self._builds += 1
        stamp = time.strftime("%Y%m%d-%H%M%S")
        folder = self.output_dir / f"{kind}-{stamp}-{self._builds}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder


_ANALYSIS = {str(Stage.DOWNLOAD), str(Stage.DEMUX), str(Stage.VISION), str(Stage.AUDIO)}


def key_choices() -> list[dict[str, str]]:
    """24 тональности для выбора в интерфейсе: по кругу квинт, мажоры, затем миноры."""
    keys = [Key.from_tonic(tonic, mode) for mode in ("major", "minor") for tonic in range(12)]
    keys.sort(key=lambda k: (k.mode != "major", k.fifths))
    return [
        {"key": k.name(), "key_ru": k.name_ru(), "signature_ru": k.signature_ru()} for k in keys
    ]


def meter_choices() -> list[str]:
    """Размеры для выбора в интерфейсе."""
    return list(_METERS)


def tool_status(options: Options | None = None) -> dict[str, Any]:
    """Что установлено из внешних программ — для окна настроек и первого запуска.

    Returns:
        `ffmpeg` и `musescore` — найденный путь или пустая строка;
        `transcription` — пустая строка, если нейросеть готова, иначе
        объяснение; `model` — скачаны ли веса; `youtube` — пустая строка,
        если загрузчик готов к YouTube, иначе что поставить; `yt_dlp` —
        его версия; `js_runtime` — найденный движок JavaScript.
    """
    import importlib

    from mir.audio.models import ModelRegistry, backend_status
    from mir.export import find_musescore
    from mir.ingest.demuxer import find_ffmpeg
    from mir.ingest.jsruntime import find_js_runtimes, youtube_problem, ytdlp_version

    # Библиотеки могли поставить только что, из окна программы (#45): без
    # сброса кэша путей импорта новые пакеты были бы не видны до перезапуска.
    importlib.invalidate_caches()
    options = options or Options()
    try:
        ffmpeg = str(find_ffmpeg()[0])
    except MirError:
        ffmpeg = ""
    if options.musescore:
        musescore = options.musescore if Path(options.musescore).exists() else ""
    else:
        found = find_musescore()
        musescore = str(found) if found else ""
    try:
        config = load_config(overrides=options.overrides())
        located = ModelRegistry(config.ingest.cache_path, config.audio.model_path).locate()
    except MirError:
        located = None
    runtimes = find_js_runtimes()
    return {
        "ffmpeg": ffmpeg,
        "musescore": musescore,
        "transcription": backend_status() or "",
        "model": located is not None,
        "youtube": youtube_problem(),
        "yt_dlp": ytdlp_version(),
        "js_runtime": next(iter(runtimes.values()))["path"] if runtimes else "",
    }


def _unique(items: list[str]) -> list[str]:
    """Без повторов, в прежнем порядке: одно предупреждение приходит от разных этапов."""
    return list(dict.fromkeys(items))


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _stem_title(source: str) -> str:
    from mir.ingest.sources import is_url

    return "" if is_url(source) else Path(source).stem


def _file_name(title: str) -> str:
    """Имя файла из названия: без символов, запрещённых в Windows."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", title).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:80] or "ноты"


def _audio_duration(path: Path) -> float:
    try:
        import soundfile

        return float(soundfile.info(str(path)).duration)
    except Exception:  # длительность только для сводки: mp3 soundfile читает не везде
        return 0.0
