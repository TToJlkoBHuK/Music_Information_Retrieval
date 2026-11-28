"""Загрузка и валидация конфигурации (NF-18).

Приоритет источников, от низшего к высшему:

1. `config/default.toml` в репозитории;
2. пользовательский файл `~/.mir/config.toml`;
3. переменные окружения `MIR_<СЕКЦИЯ>_<КЛЮЧ>`;
4. явные значения, переданные из интерфейса или CLI.

Валидация выполняется при загрузке: понятная ошибка сразу лучше,
чем падение в глубине конвейера через десять минут обработки.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_origin, get_type_hints

from mir.common.errors import ConfigError
from mir.common.logging import get_logger

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - ветка зависит от версии интерпретатора
    import tomli as tomllib

__all__ = [
    "AudioConfig",
    "ExportConfig",
    "FusionConfig",
    "IngestConfig",
    "MirConfig",
    "NotationConfig",
    "SensorConfig",
    "VisionConfig",
    "load_config",
]

_log = get_logger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "default.toml"
USER_CONFIG_PATH = Path.home() / ".mir" / "config.toml"
ENV_PREFIX = "MIR_"

T = TypeVar("T")


@dataclass(frozen=True)
class IngestConfig:
    """Параметры загрузки и подготовки материала.

    Режимы `proxy_mode`:

    * `auto` — сначала прямое соединение (при включённом VPN в режиме TUN
      этого достаточно), при неудаче адрес прокси подбирается автоматически.
      Пользователю настраивать нечего;
    * `none` — только прямое соединение;
    * `manual` — использовать адрес из `proxy` и не искать альтернатив.
    """

    max_height: int = 1080
    prefer_fps: int = 60
    timeout_sec: int = 300
    cache_dir: str = "~/.mir_cache"
    cache_max_gb: float = 20.0
    proxy: str = ""
    proxy_mode: str = "auto"
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    retries: int = 3

    @property
    def cache_path(self) -> Path:
        """Каталог кэша с раскрытым `~`."""
        return Path(self.cache_dir).expanduser()


@dataclass(frozen=True)
class KeyboardConfig:
    """Детекция клавиатуры в кадре."""

    sample_frames: int = 90
    min_key_width_px: float = 4.0
    black_key_height_ratio: float = 0.6


@dataclass(frozen=True)
class TrackerConfig:
    """Отслеживание подсветки клавиш.

    `off_threshold` ниже `on_threshold` — это гистерезис против дребезга.
    """

    on_threshold: float = 0.25
    off_threshold: float = 0.15
    min_frames_on: int = 2
    velocity_gamma: float = 0.7
    min_note_duration: float = 0.06


@dataclass(frozen=True)
class SensorConfig:
    """Линия-датчик над клавиатурой: ноты по падающим блокам.

    Положения полос — доли расстояния от верха кадра до клавиатуры: так они
    не зависят ни от разрешения, ни от того, где визуализатор рисует
    клавиатуру.
    """

    high_offset: float = 0.37
    low_offset: float = 0.20
    band_height: float = 0.01
    solid_levels: tuple[float, ...] = (0.6, 0.5, 0.4)
    """Кандидаты порога «сплошного» столбца — доли яркости блока.

    Датчик проходит ролик со всеми сразу и оставляет тот, при котором
    отсеяно меньше всего событий: слишком высокий порог искажает тусклые
    блоки, слишком низкий пропускает дым — и то и другое видно по отсеву.
    """
    min_block_width: float = 0.4
    confirm_coverage: float = 0.5
    min_block_contrast: float = 40.0
    max_delay: float = 2.0


@dataclass(frozen=True)
class VisionConfig:
    """Параметры анализа видеоряда."""

    keyboard: KeyboardConfig = field(default_factory=KeyboardConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)


@dataclass(frozen=True)
class AudioConfig:
    """Параметры анализа звука: транскрипция, атаки, темп.

    Обоснование каждого значения — в `config/README.md`.
    """

    device: str = "auto"
    batch_size: int = 1
    model_path: str = ""
    onset_threshold: float = 0.3
    offset_threshold: float = 0.3
    frame_threshold: float = 0.1
    pedal_offset_threshold: float = 0.2
    hop_length: int = 128
    onset_n_fft: int = 1024
    onset_delta: float = 0.07
    onset_wait: float = 0.03
    refine_max_shift: float = 0.05
    min_bpm: float = 40.0
    max_bpm: float = 220.0
    beat_tightness: float = 50.0
    beat_match_tolerance: float = 0.07
    min_tempo_confidence: float = 0.5
    tempo_ioi_min_beats: float = 0.25
    tempo_ioi_max_beats: float = 1.0
    chord_window: float = 0.03
    default_beats_per_bar: int = 4


@dataclass(frozen=True)
class FusionConfig:
    """Параметры слияния видео- и аудиоканалов.

    Обоснование каждого значения — в `config/README.md`.
    """

    onset_tolerance: float = 0.08
    loose_onset_tolerance: float = 0.2
    max_av_offset: float = 1.0
    min_offset_confidence: float = 0.3
    offset_resolution: float = 0.002
    offset_smoothing: float = 0.015
    min_offset_pairs: int = 8
    offset_window: float = 30.0
    max_offset_drift: float = 0.25
    min_channel_trust: float = 0.5
    audio_confidence_quantile: float = 0.1
    split_gap: float = 0.35
    split_piece_share: float = 0.25
    video_short_quantile: float = 0.05
    same_attack: float = 0.03
    ring_time: float = 1.0
    resonance_min_trust: float = 0.8


@dataclass(frozen=True)
class NotationConfig:
    """Параметры построения нотного текста (этап 5).

    Обоснование каждого числа — в `config/README.md`, теория —
    в разделе «Теория → Нотный текст» документации.
    """

    quantize_strength: float = 0.7
    max_subdivision: int = 16
    allow_triplets: bool = True
    min_duration_beats: float = 0.0625
    grid_tolerance_beats: float = 0.1
    triplet_switch_cost: float = 3.0
    min_beat_seconds: float = 0.2
    max_beat_seconds: float = 2.0
    max_bar_seconds: float = 8.0
    compound_max_binary_share: float = 0.05
    hand_split_pitch: int = 60
    hand_span: int = 14
    hand_max_notes: int = 5
    hand_move_cost: float = 0.05
    chord_end_tolerance_beats: float = 0.25
    close_gaps_beats: float = 0.5
    legato_overlap_beats: float = 0.34
    melody_velocity_margin: float = 8.0
    melody_window_beats: float = 2.0
    dynamics_window_beats: float = 4.0
    dynamics_levels: tuple[int, ...] = (40, 55, 70, 85, 100)


@dataclass(frozen=True)
class ExportConfig:
    """Параметры выгрузки MIDI, MusicXML и PDF."""

    ppq: int = 480
    page_size: str = "A4"
    staff_size_mm: float = 7.0
    show_measure_numbers: bool = True


@dataclass(frozen=True)
class MirConfig:
    """Полная конфигурация проекта."""

    ingest: IngestConfig = field(default_factory=IngestConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    notation: NotationConfig = field(default_factory=NotationConfig)
    export: ExportConfig = field(default_factory=ExportConfig)


def _build(cls: type[T], data: Mapping[str, Any], path: str = "") -> T:
    """Собрать датакласс из словаря, отвергая неизвестные ключи.

    Типы полей разрешаются через `get_type_hints`: из-за
    `from __future__ import annotations` аннотации хранятся строками,
    и вложенные секции иначе не распознаются.
    """
    assert is_dataclass(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        where = f" в секции [{path}]" if path else ""
        raise ConfigError(
            f"неизвестные параметры{where}: {', '.join(sorted(unknown))}",
            f"В настройках указаны неизвестные параметры: {', '.join(sorted(unknown))}",
        )

    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name in known:
        if name not in data:
            continue
        value = data[name]
        field_type = hints.get(name)
        if isinstance(field_type, type) and is_dataclass(field_type) and isinstance(value, Mapping):
            nested = f"{path}.{name}" if path else name
            kwargs[name] = _build(field_type, value, nested)
        elif get_origin(field_type) is tuple and isinstance(value, list):
            # В TOML это массив, а замороженному датаклассу нужен кортеж.
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            data: dict[str, Any] = tomllib.load(fh)
        return data
    except OSError as exc:
        raise ConfigError(f"не удалось прочитать {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"синтаксическая ошибка в {path}: {exc}",
            f"Файл настроек {path.name} повреждён",
        ) from exc


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            result[key] = _deep_merge(current, value)
        else:
            result[key] = value
    return result


def _coerce(raw: str) -> Any:
    """Привести значение переменной окружения к типу Python."""
    low = raw.lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _env_overrides() -> dict[str, Any]:
    """Собрать переопределения из `MIR_<СЕКЦИЯ>_<КЛЮЧ>`.

    Example:
        `MIR_INGEST_PROXY=socks5://localhost:1080` переопределяет `ingest.proxy`.
    """
    known_sections = {f.name for f in fields(MirConfig)}
    out: dict[str, Any] = {}
    for env_key, raw in os.environ.items():
        if not env_key.startswith(ENV_PREFIX):
            continue
        _, _, rest = env_key.partition(ENV_PREFIX)
        section, _, key = rest.lower().partition("_")
        if section in known_sections and key:
            out.setdefault(section, {})[key] = _coerce(raw)
    return out


def _validate_sensor(sensor: SensorConfig) -> list[str]:
    problems: list[str] = []
    if not 0 < sensor.low_offset < sensor.high_offset < 1:
        problems.append(
            "vision.sensor: нужно 0 < low_offset < high_offset < 1 — нижняя полоса "
            "ближе к клавиатуре, чем верхняя"
        )
    if not 0 < sensor.band_height < 0.1:
        problems.append("vision.sensor.band_height: доля высоты кадра от 0 до 0.1")
    if not 0 < sensor.confirm_coverage <= 1:
        problems.append("vision.sensor.confirm_coverage должен лежать в диапазоне (0, 1]")
    if not sensor.solid_levels or not all(0 < level <= 1 for level in sensor.solid_levels):
        problems.append(
            "vision.sensor.solid_levels: нужен хотя бы один порог, каждый в диапазоне (0, 1]"
        )
    if sensor.min_block_width <= 0 or sensor.max_delay <= 0:
        problems.append("vision.sensor: min_block_width и max_delay должны быть положительными")
    return problems


def _validate_audio(audio: AudioConfig) -> list[str]:
    problems: list[str] = []
    if audio.device not in ("auto", "cpu", "cuda"):
        problems.append("audio.device: допустимы значения auto, cpu, cuda")
    if audio.batch_size < 1:
        problems.append("audio.batch_size должен быть не меньше 1")
    for name in (
        "onset_threshold",
        "offset_threshold",
        "frame_threshold",
        "pedal_offset_threshold",
    ):
        if not 0.0 < getattr(audio, name) < 1.0:
            problems.append(f"audio.{name} должен лежать строго между 0 и 1")
    if audio.hop_length < 1 or audio.hop_length > audio.onset_n_fft:
        problems.append("audio.hop_length должен быть положительным и не больше onset_n_fft")
    if not 0 < audio.min_bpm < audio.max_bpm:
        problems.append("audio.min_bpm должен быть положительным и меньше max_bpm")
    # Удвоение и деление темпа пополам должны оставаться в пределах:
    # иначе исправление ошибки вдвое просто некуда применить.
    if audio.max_bpm < 2 * audio.min_bpm:
        problems.append("audio.max_bpm должен быть хотя бы вдвое больше min_bpm")
    if not 0 < audio.tempo_ioi_min_beats < audio.tempo_ioi_max_beats:
        problems.append("audio.tempo_ioi_min_beats должен быть меньше tempo_ioi_max_beats")
    if audio.tempo_ioi_max_beats < 2 * audio.tempo_ioi_min_beats:
        problems.append(
            "audio.tempo_ioi_max_beats должен быть хотя бы вдвое больше tempo_ioi_min_beats, "
            "иначе при некоторых темпах ни одно прочтение не попадёт в диапазон"
        )
    for name in ("refine_max_shift", "beat_match_tolerance", "chord_window", "onset_wait"):
        if getattr(audio, name) <= 0:
            problems.append(f"audio.{name} должен быть положительным")
    if audio.default_beats_per_bar < 1:
        problems.append("audio.default_beats_per_bar должен быть положительным")
    return problems


def _validate_fusion(fusion: FusionConfig) -> list[str]:
    problems: list[str] = []
    if fusion.max_av_offset <= 0:
        problems.append("fusion.max_av_offset должен быть положительным")
    if not 0 < fusion.offset_resolution < fusion.offset_smoothing:
        problems.append(
            "fusion.offset_resolution должен быть положительным и меньше offset_smoothing, "
            "иначе пик взаимной корреляции не разрешается"
        )
    if fusion.min_offset_pairs < 1:
        problems.append("fusion.min_offset_pairs должен быть не меньше 1")
    if not 0.0 <= fusion.min_offset_confidence <= 1.0:
        problems.append("fusion.min_offset_confidence должен лежать в диапазоне 0..1")
    if not 0 < fusion.onset_tolerance <= fusion.loose_onset_tolerance:
        problems.append(
            "fusion: нужно 0 < onset_tolerance <= loose_onset_tolerance — второй проход "
            "сопоставления шире первого"
        )
    if fusion.offset_window <= 0 or fusion.max_offset_drift <= 0:
        problems.append("fusion: offset_window и max_offset_drift должны быть положительными")
    for name in ("min_channel_trust", "audio_confidence_quantile"):
        if not 0.0 <= getattr(fusion, name) <= 1.0:
            problems.append(f"fusion.{name} должен лежать в диапазоне 0..1")
    if fusion.split_gap < fusion.onset_tolerance:
        problems.append(
            "fusion.split_gap должен быть не меньше onset_tolerance: разрыв блока "
            "шире допуска сопоставления, иначе правило ничего не добавляет"
        )
    for name in ("same_attack", "ring_time"):
        if getattr(fusion, name) < 0:
            problems.append(f"fusion.{name} не может быть отрицательным")
    for name in ("split_piece_share", "video_short_quantile", "resonance_min_trust"):
        if not 0.0 <= getattr(fusion, name) <= 1.0:
            problems.append(f"fusion.{name} должен лежать в диапазоне 0..1")
    if fusion.same_attack > fusion.onset_tolerance:
        problems.append(
            "fusion.same_attack должен быть не больше onset_tolerance: это допуск "
            "для одной и той же атаки, он строже сопоставления каналов"
        )
    return problems


def _validate_notation(notation: NotationConfig) -> list[str]:
    problems: list[str] = []
    if not 0.0 <= notation.quantize_strength <= 1.0:
        problems.append("notation.quantize_strength должен лежать в диапазоне 0..1")
    if notation.max_subdivision not in (8, 16, 32):
        problems.append("notation.max_subdivision: допустимы 8, 16, 32")
    if not 21 <= notation.hand_split_pitch <= 108:
        problems.append("notation.hand_split_pitch вне диапазона фортепиано 21..108")
    if not 0.0 < notation.grid_tolerance_beats < 0.5:
        problems.append("notation.grid_tolerance_beats должен лежать в диапазоне 0..0.5")
    if not 0.0 < notation.min_beat_seconds < notation.max_beat_seconds < notation.max_bar_seconds:
        problems.append("notation: нужно 0 < min_beat_seconds < max_beat_seconds < max_bar_seconds")
    if not 0.0 <= notation.compound_max_binary_share <= 1.0:
        problems.append("notation.compound_max_binary_share должен лежать в диапазоне 0..1")
    if not 5 <= notation.hand_span <= 24:
        problems.append("notation.hand_span: разумный охват руки — от 5 до 24 полутонов")
    if notation.chord_end_tolerance_beats < 0 or notation.close_gaps_beats < 0:
        problems.append(
            "notation: chord_end_tolerance_beats и close_gaps_beats не могут быть отрицательными"
        )
    if notation.hand_max_notes < 1:
        problems.append("notation.hand_max_notes должен быть не меньше 1")
    if not 0 < notation.melody_velocity_margin < 64:
        problems.append("notation.melody_velocity_margin: от 0 до 64 единиц громкости MIDI")
    if notation.melody_window_beats <= 0:
        problems.append("notation.melody_window_beats должен быть положительным")
    levels = notation.dynamics_levels
    if len(levels) != 5 or list(levels) != sorted(levels) or not 0 < levels[0] <= levels[-1] < 128:
        problems.append(
            "notation.dynamics_levels: пять возрастающих границ громкости между pp, p, mp, "
            "mf, f и ff в шкале MIDI 1..127"
        )
    return problems


def validate(config: MirConfig) -> list[str]:
    """Проверить инварианты, невыразимые типами.

    Returns:
        Список описаний проблем. Пустой список — конфигурация корректна.
    """
    problems: list[str] = []
    tracker = config.vision.tracker
    if tracker.off_threshold >= tracker.on_threshold:
        problems.append(
            "vision.tracker.off_threshold должен быть меньше on_threshold, "
            "иначе гистерезис не работает и подсветка будет дребезжать"
        )
    problems.extend(_validate_sensor(config.vision.sensor))
    problems.extend(_validate_audio(config.audio))
    problems.extend(_validate_fusion(config.fusion))
    problems.extend(_validate_notation(config.notation))
    if config.ingest.max_height < 240:
        problems.append("ingest.max_height ниже 240 — распознавание невозможно")
    if config.ingest.audio_sample_rate not in (16000, 22050, 44100, 48000):
        problems.append("ingest.audio_sample_rate: допустимы 16000, 22050, 44100, 48000")
    if config.export.ppq % 12 != 0:
        problems.append("export.ppq должен делиться на 12, иначе триоли округляются")
    if config.ingest.proxy_mode not in ("auto", "none", "manual"):
        problems.append("ingest.proxy_mode: допустимы значения auto, none, manual")
    if config.vision.tracker.min_note_duration <= 0:
        problems.append("vision.tracker.min_note_duration должен быть положительным")
    if config.ingest.proxy_mode == "manual" and not config.ingest.proxy:
        problems.append("ingest.proxy_mode=manual требует заполненного ingest.proxy")
    return problems


def load_config(
    path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    use_env: bool = True,
    use_user_config: bool = True,
) -> MirConfig:
    """Загрузить конфигурацию с учётом всех источников.

    Args:
        path: Файл вместо `config/default.toml`.
        overrides: Значения высшего приоритета: `{"ingest": {"proxy": "..."}}`.
        use_env: Учитывать переменные окружения `MIR_*`.
        use_user_config: Учитывать `~/.mir/config.toml`.

    Raises:
        ConfigError: Неизвестный параметр или нарушенный инвариант.
    """
    base_path = path or DEFAULT_CONFIG_PATH
    data: dict[str, Any] = _read_toml(base_path) if base_path.exists() else {}
    if not data:
        _log.warning("файл конфигурации %s не найден, взяты значения по умолчанию", base_path)

    if use_user_config and USER_CONFIG_PATH.exists():
        data = _deep_merge(data, _read_toml(USER_CONFIG_PATH))
        _log.debug("применены пользовательские настройки из %s", USER_CONFIG_PATH)

    if use_env:
        data = _deep_merge(data, _env_overrides())

    if overrides:
        data = _deep_merge(data, overrides)

    config = _build(MirConfig, data)

    problems = validate(config)
    if problems:
        raise ConfigError(
            "конфигурация некорректна: " + "; ".join(problems),
            "Настройки заданы неверно:\n" + "\n".join(f"• {p}" for p in problems),
        )
    return config
