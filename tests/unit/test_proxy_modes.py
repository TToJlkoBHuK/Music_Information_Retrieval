"""Режимы работы с прокси (F-03).

Главное требование: пользователь ничего не настраивает. Включил VPN —
программа работает. Прокси подбирается сама и только при необходимости.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from mir.common.enums import Platform
from mir.common.errors import ConfigError
from mir.config import load_config
from mir.ingest.cache import MediaCache
from mir.ingest.downloader import Downloader, _explain


def _config(mode: str, proxy: str = "") -> Any:
    overrides: dict[str, dict[str, object]] = {"ingest": {"proxy_mode": mode}}
    if proxy:
        overrides["ingest"]["proxy"] = proxy
    return load_config(overrides=overrides, use_user_config=False, use_env=False)


@pytest.fixture
def cache(tmp_path: Any) -> MediaCache:
    return MediaCache(tmp_path / "cache")


def _counting_probe(calls: dict[str, int]) -> Callable[[], str]:
    """Заглушка автопоиска прокси, считающая обращения к себе."""

    def probe() -> str:
        calls["count"] += 1
        return "socks5://x:1"

    return probe


class TestFirstAttempt:
    def test_auto_starts_direct(self, cache: MediaCache) -> None:
        """При VPN в режиме TUN прямого соединения достаточно."""
        downloader = Downloader(_config("auto").ingest, cache)
        assert downloader._active_proxy is None

    def test_none_stays_direct(self, cache: MediaCache) -> None:
        downloader = Downloader(_config("none").ingest, cache)
        assert downloader._active_proxy is None

    def test_manual_uses_given_address(self, cache: MediaCache) -> None:
        config = _config("manual", "socks5://127.0.0.1:10808")
        downloader = Downloader(config.ingest, cache)
        assert downloader._active_proxy == "socks5://127.0.0.1:10808"


class TestAutodetect:
    def test_auto_retries_after_network_error(
        self, cache: MediaCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Прямое соединение не прошло — прокси подбирается автоматически."""
        monkeypatch.setattr(
            "mir.ingest.proxycheck.autodetect_proxy", lambda: "socks5://127.0.0.1:10808"
        )
        downloader = Downloader(_config("auto").ingest, cache)

        attempts: list[str | None] = []

        def action() -> str:
            attempts.append(downloader._active_proxy)
            if len(attempts) == 1:
                raise OSError("Failed to establish a new connection: Connection refused")
            return "ok"

        assert downloader._run_with_fallback(action) == "ok"
        assert attempts == [None, "socks5://127.0.0.1:10808"]

    def test_none_mode_does_not_retry(
        self, cache: MediaCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "mir.ingest.proxycheck.autodetect_proxy", lambda: "socks5://127.0.0.1:10808"
        )
        downloader = Downloader(_config("none").ingest, cache)

        def action() -> str:
            raise OSError("Connection refused")

        with pytest.raises(OSError):
            downloader._run_with_fallback(action)

    def test_no_proxy_found_reraises(
        self, cache: MediaCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("mir.ingest.proxycheck.autodetect_proxy", lambda: None)
        downloader = Downloader(_config("auto").ingest, cache)

        def action() -> str:
            raise OSError("Connection refused")

        with pytest.raises(OSError):
            downloader._run_with_fallback(action)

    def test_non_network_error_not_retried(
        self, cache: MediaCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Приватное видео через прокси не откроется — повтор бессмыслен."""
        calls = {"count": 0}
        monkeypatch.setattr(
            "mir.ingest.proxycheck.autodetect_proxy",
            _counting_probe(calls),
        )
        downloader = Downloader(_config("auto").ingest, cache)

        def action() -> str:
            raise ValueError("Private video. Sign in if you've been granted access")

        with pytest.raises(ValueError):
            downloader._run_with_fallback(action)
        assert calls["count"] == 0

    def test_autodetect_runs_once(self, cache: MediaCache, monkeypatch: pytest.MonkeyPatch) -> None:
        """Повторный поиск при каждой ошибке только тормозил бы работу."""
        monkeypatch.setattr("mir.ingest.proxycheck.autodetect_proxy", lambda: "socks5://x:1")
        downloader = Downloader(_config("auto").ingest, cache)
        assert downloader._try_autodetect() is True
        assert downloader._try_autodetect() is False


class TestValidation:
    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ConfigError, match="proxy_mode"):
            _config("magic")

    def test_manual_requires_address(self) -> None:
        with pytest.raises(ConfigError, match="manual"):
            _config("manual")


class TestExternalToolHints:
    """Отсутствие внешней программы не должно выглядеть как сбой сети."""

    def test_missing_ffmpeg_is_named(self):
        hint = _explain(
            "ERROR: You have requested merging of multiple formats "
            "but ffmpeg is not installed. Aborting",
            Platform.YOUTUBE,
            "",
        )

        assert "FFmpeg" in hint
        assert "VPN" not in hint

    def test_missing_js_runtime_is_named(self):
        hint = _explain(
            "WARNING: [youtube] No supported JavaScript runtime could be found",
            Platform.YOUTUBE,
            "",
        )

        assert "JavaScript" in hint

    def test_network_failure_still_suggests_vpn(self):
        hint = _explain("Unable to download webpage: getaddrinfo failed", Platform.YOUTUBE, "")

        assert "VPN" in hint

    def test_blocked_tls_is_a_network_failure(self):
        """Блокировка без VPN на Windows: TLS обрывается, слова connection нет."""
        hint = _explain(
            "[youtube] EOF occurred in violation of protocol (_ssl.c:1002)", Platform.YOUTUBE, ""
        )

        assert "VPN" in hint

    def test_bot_check_is_not_a_private_video(self):
        """«Sign in to confirm you're not a bot» — проверка на робота, а не закрытое видео."""
        hint = _explain(
            "ERROR: [youtube] F7hmMGjUYyQ: Sign in to confirm you\u2019re not a bot. "
            "Use --cookies-from-browser or --cookies for the authentication.",
            Platform.YOUTUBE,
            "",
        )

        assert "робот" in hint
        assert "закрыто" not in hint

    @pytest.mark.parametrize(
        "message",
        [
            "ERROR: [youtube] F7hmMGjUYyQ: The page needs to be reloaded.",
            "WARNING: [youtube] abc: Signature extraction failed: Some formats may be missing",
            "WARNING: [youtube] nsig extraction failed: You may experience throttling",
        ],
    )
    def test_outdated_loader_is_named(self, message: str):
        """Сайт изменился, загрузчик устарел — совет про VPN тут только уводит в сторону."""
        hint = _explain(message, Platform.YOUTUBE, "")

        assert "yt-dlp" in hint
        assert "VPN" not in hint

    def test_update_command_names_this_python(self, monkeypatch: pytest.MonkeyPatch):
        """`python` в консоли бывает другим Python, чем у программы: 3.14 вместо 3.11."""
        monkeypatch.setattr(
            "mir.ingest.jsruntime.sys.executable",
            r"C:\Users\me\AppData\Local\Programs\Python\Python311\python.exe",
        )
        error = "ERROR: [youtube] abc: The page needs to be reloaded."
        hint = _explain(error, Platform.YOUTUBE, "")

        assert r'Python311\python.exe -m pip install -U "yt-dlp[default]" deno' in hint
        assert "{pip" not in hint


class TestCancellation:
    """Отмена, пока yt-dlp ходит по страницам и повторяет попытки (#41)."""

    def test_logger_polls_cancel(self) -> None:
        from mir.common.errors import CancelledError
        from mir.ingest.downloader import _YtdlpLogger

        def poll() -> None:
            raise CancelledError("отмена")

        logger = _YtdlpLogger(poll)
        with pytest.raises(CancelledError):
            logger.warning("[youtube] EOF occurred in violation of protocol. Retrying (1/3)...")
        with pytest.raises(CancelledError):
            logger.debug("[youtube] abc: Downloading webpage")

    def test_probe_stops_on_cancel(self, cache: MediaCache, monkeypatch: Any) -> None:
        """Отмена прерывает пробу на ближайшем сообщении, а не после всех повторов."""
        yt_dlp = pytest.importorskip("yt_dlp")
        from mir.common.enums import Stage
        from mir.common.errors import CancelledError

        attempts: list[str] = []

        class FakeYoutubeDL:
            def __init__(self, params: dict[str, Any]) -> None:
                self.params = params

            def __enter__(self) -> FakeYoutubeDL:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def extract_info(self, url: str, download: bool = False) -> Any:
                for attempt in range(1, 4):
                    attempts.append(url)
                    self.params["logger"].warning(
                        f"[youtube] EOF occurred. Retrying ({attempt}/3)..."
                    )
                raise RuntimeError("Unable to download webpage")

        monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYoutubeDL)
        cancelled: list[bool] = []

        def progress(stage: Stage, fraction: float) -> None:
            if cancelled:
                raise CancelledError("обработка отменена пользователем")

        downloader = Downloader(_config("none").ingest, cache)
        cancelled.append(True)
        with pytest.raises(CancelledError):
            downloader.probe("https://www.youtube.com/watch?v=dQw4w9WgXcQ", progress=progress)
        assert len(attempts) == 1
        assert downloader._poll is None


class TestProbeFailure:
    """Отказ пробы названия — сразу ошибка, без второго круга повторов."""

    @staticmethod
    def _ingest(monkeypatch: Any, tmp_path: Any, probe_error: str) -> list[str]:
        import mir.ingest as ingest_module
        from mir.common.errors import DownloadError

        calls: list[str] = []

        def probe(self: Downloader, source: str, progress: Any = None) -> Any:
            calls.append("probe")
            raise DownloadError(f"probe не удался: {probe_error}", "Не удалось загрузить видео")

        def fetch(
            self: Downloader, source: str, progress: Any = None, use_cache: bool = True
        ) -> Any:
            calls.append("fetch")
            raise DownloadError("скачивание не удалось", "Не удалось загрузить видео")

        monkeypatch.setattr(ingest_module, "find_ffmpeg", lambda: None)
        monkeypatch.setattr(Downloader, "probe", probe)
        monkeypatch.setattr(Downloader, "fetch", fetch)
        config = load_config(
            overrides={"ingest": {"cache_dir": str(tmp_path / "cache")}},
            use_user_config=False,
            use_env=False,
        )
        with pytest.raises(DownloadError):
            ingest_module.ingest(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ", config=config, work_dir=tmp_path
            )
        return calls

    def test_network_failure_is_not_retried_by_download(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        calls = self._ingest(monkeypatch, tmp_path, "Sign in to confirm you're not a bot")
        assert calls == ["probe"]

    def test_format_problem_leaves_it_to_download(self, monkeypatch: Any, tmp_path: Any) -> None:
        calls = self._ingest(monkeypatch, tmp_path, "Requested format is not available")
        assert calls == ["probe", "fetch"]


class TestFormatChoice:
    """Какой поток YouTube выбирается — настоящим выбором yt-dlp на поддельном списке."""

    @staticmethod
    def _choose(downloader: Downloader, video: list[tuple[str, int, int, str]]) -> str:
        import yt_dlp

        formats: list[dict[str, Any]] = [
            {
                "format_id": format_id,
                "height": height,
                "width": height * 16 // 9,
                "fps": fps,
                "vcodec": codec,
                "acodec": "none",
                "ext": "webm" if codec == "vp9" else "mp4",
                "url": f"https://example.com/{format_id}",
                "protocol": "https",
            }
            for format_id, height, fps, codec in video
        ]
        formats.append(
            {
                "format_id": "251",
                "vcodec": "none",
                "acodec": "opus",
                "ext": "webm",
                "url": "https://example.com/251",
                "protocol": "https",
                "abr": 130,
            }
        )
        info = {
            "id": "abc",
            "title": "ролик",
            "formats": formats,
            "extractor": "youtube",
            "extractor_key": "Youtube",
            "webpage_url": "https://www.youtube.com/watch?v=abc",
        }
        options = {**downloader._format_options(), "quiet": True, "simulate": True}
        with yt_dlp.YoutubeDL(options) as ydl:
            return str(ydl.process_ie_result(info, download=False)["format_id"])

    def test_h264_rather_than_av1(self, cache: MediaCache) -> None:
        """Как у ролика из журнала: yt-dlp сам взял бы AV1 (399) — по нему кадры ищутся медленно."""
        downloader = Downloader(_config("none").ingest, cache)
        chosen = self._choose(
            downloader,
            [
                ("399", 1080, 60, "av01.0.09M.08"),
                ("303", 1080, 60, "vp9"),
                ("299", 1080, 60, "avc1.64002a"),
                ("298", 720, 60, "avc1.4d4020"),
                ("137", 1080, 30, "avc1.640028"),
            ],
        )
        assert chosen == "299+251"

    def test_resolution_and_fps_still_come_first(self, cache: MediaCache) -> None:
        """H.264 только в 720p — лучше 1080p60 в VP9, чем потерять разрешение."""
        downloader = Downloader(_config("none").ingest, cache)
        chosen = self._choose(
            downloader,
            [
                ("399", 1080, 60, "av01.0.09M.08"),
                ("303", 1080, 60, "vp9"),
                ("298", 720, 60, "avc1.4d4020"),
            ],
        )
        assert chosen == "303+251"
