"""Загрузка и валидация конфигурации."""

from __future__ import annotations

from pathlib import Path

import pytest

from mir.common.errors import ConfigError
from mir.config import MirConfig, load_config, validate


@pytest.fixture
def clean_load():
    """Загрузка без пользовательского файла и переменных окружения."""

    def _load(**kwargs: object) -> MirConfig:
        kwargs.setdefault("use_user_config", False)
        kwargs.setdefault("use_env", False)
        return load_config(**kwargs)  # type: ignore[arg-type]

    return _load


class TestDefaults:
    def test_loads(self, clean_load) -> None:
        config = clean_load()
        assert config.ingest.max_height == 1080
        assert config.export.ppq == 480

    def test_defaults_are_valid(self, clean_load) -> None:
        assert validate(clean_load()) == []

    def test_cache_path_expands_home(self, clean_load) -> None:
        assert "~" not in str(clean_load().ingest.cache_path)


class TestOverrides:
    def test_override_applies(self, clean_load) -> None:
        config = clean_load(overrides={"ingest": {"proxy": "socks5://127.0.0.1:1080"}})
        assert config.ingest.proxy == "socks5://127.0.0.1:1080"

    def test_nested_override(self, clean_load) -> None:
        config = clean_load(overrides={"vision": {"tracker": {"min_frames_on": 5}}})
        assert config.vision.tracker.min_frames_on == 5
        assert config.vision.tracker.on_threshold == 0.25  # соседи не затёрты

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MIR_INGEST_MAX_HEIGHT", "720")
        config = load_config(use_user_config=False)
        assert config.ingest.max_height == 720

    def test_env_types_coerced(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MIR_NOTATION_ALLOW_TRIPLETS", "false")
        monkeypatch.setenv("MIR_NOTATION_QUANTIZE_STRENGTH", "0.5")
        config = load_config(use_user_config=False)
        assert config.notation.allow_triplets is False
        assert config.notation.quantize_strength == 0.5

    def test_explicit_beats_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MIR_INGEST_MAX_HEIGHT", "720")
        config = load_config(overrides={"ingest": {"max_height": 480}}, use_user_config=False)
        assert config.ingest.max_height == 480


class TestValidation:
    def test_unknown_key_rejected(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="неизвестные параметры"):
            clean_load(overrides={"ingest": {"nonexistent": 1}})

    def test_hysteresis_enforced(self, clean_load) -> None:
        """off_threshold >= on_threshold ломает антидребезг."""
        with pytest.raises(ConfigError, match="гистерезис"):
            clean_load(overrides={"vision": {"tracker": {"off_threshold": 0.9}}})

    def test_sensor_levels_list_becomes_tuple(self, clean_load) -> None:
        """В TOML пороги — массив, а замороженному датаклассу нужен кортеж."""
        config = clean_load(overrides={"vision": {"sensor": {"solid_levels": [0.7, 0.5]}}})
        assert config.vision.sensor.solid_levels == (0.7, 0.5)
        hash(config)  # со списком внутри замороженный датакласс не хэшируется

    def test_sensor_levels_must_not_be_empty(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="solid_levels"):
            clean_load(overrides={"vision": {"sensor": {"solid_levels": []}}})

    def test_loose_matching_pass_is_wider_than_tight(self, clean_load) -> None:
        """Второй проход сопоставления подбирает то, что не вошло в первый."""
        with pytest.raises(ConfigError, match="loose_onset_tolerance"):
            clean_load(overrides={"fusion": {"loose_onset_tolerance": 0.05}})

    def test_fusion_shares_in_unit_range(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="audio_confidence_quantile"):
            clean_load(overrides={"fusion": {"audio_confidence_quantile": 1.5}})
        with pytest.raises(ConfigError, match="min_channel_trust"):
            clean_load(overrides={"fusion": {"min_channel_trust": -0.1}})

    def test_bpm_range_ordered(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="min_bpm"):
            clean_load(overrides={"audio": {"min_bpm": 300.0}})

    def test_bpm_range_fits_octave_correction(self, clean_load) -> None:
        """Исправлению ошибки вдвое нужен диапазон хотя бы в октаву."""
        with pytest.raises(ConfigError, match="вдвое"):
            clean_load(overrides={"audio": {"min_bpm": 100.0, "max_bpm": 150.0}})

    def test_unknown_device_rejected(self, clean_load) -> None:
        with pytest.raises(ConfigError, match=r"audio\.device"):
            clean_load(overrides={"audio": {"device": "tpu"}})

    def test_model_thresholds_in_unit_range(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="frame_threshold"):
            clean_load(overrides={"audio": {"frame_threshold": 1.5}})

    def test_offset_resolution_below_smoothing(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="offset_resolution"):
            clean_load(overrides={"fusion": {"offset_resolution": 0.05}})

    def test_quantize_range(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="quantize_strength"):
            clean_load(overrides={"notation": {"quantize_strength": 1.5}})

    def test_hand_split_within_piano(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="hand_split_pitch"):
            clean_load(overrides={"notation": {"hand_split_pitch": 200}})

    def test_dynamics_levels_ordered(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="dynamics_levels"):
            clean_load(overrides={"notation": {"dynamics_levels": [40, 30, 70, 85, 100]}})

    def test_beat_limits_ordered(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="max_bar_seconds"):
            clean_load(overrides={"notation": {"max_beat_seconds": 9.0}})

    def test_ppq_divisible_by_12(self, clean_load) -> None:
        """Иначе триоли не выражаются целым числом тиков."""
        with pytest.raises(ConfigError, match="ppq"):
            clean_load(overrides={"export": {"ppq": 100}})

    def test_sample_rate_whitelist(self, clean_load) -> None:
        with pytest.raises(ConfigError, match="audio_sample_rate"):
            clean_load(overrides={"ingest": {"audio_sample_rate": 12345}})

    def test_error_has_user_message(self, clean_load) -> None:
        with pytest.raises(ConfigError) as info:
            clean_load(overrides={"export": {"ppq": 100}})
        assert info.value.user_message != info.value.technical


class TestFileLoading:
    def test_custom_file(self, tmp_path: Path) -> None:
        path = tmp_path / "custom.toml"
        path.write_text("[ingest]\nmax_height = 480\n", encoding="utf-8")
        config = load_config(path=path, use_user_config=False, use_env=False)
        assert config.ingest.max_height == 480
        assert config.export.ppq == 480  # остальное — из значений по умолчанию

    def test_broken_toml(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.toml"
        path.write_text("[ingest\nmax_height =", encoding="utf-8")
        with pytest.raises(ConfigError, match="синтаксическая ошибка"):
            load_config(path=path, use_user_config=False, use_env=False)
