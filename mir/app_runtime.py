"""Окружение Python внутри настольного приложения (`app/`, этап 7).

Приложение на C++ поднимает интерпретатор само (pybind11 embed) и до
первого разбора вызывает `prepare`. Здесь — всё, что отличает работу
внутри окна от работы в консоли:

* у оконного приложения Windows нет консоли: `sys.stdout` и `sys.stderr`
  равны `None`, и библиотека, пишущая в них, упала бы. Потоки уводятся в
  файл журнала;
* каждый вызов FFmpeg или MuseScore из оконного приложения открывал бы
  на миг чёрное окно консоли. Дочерние процессы запускаются без окна;
* журнал (NF-19) идёт и в файл — полностью, и в окно программы — с
  уровня INFO, через `CallbackHandler`.

Остальное — мелкие запросы окна настроек: очистка кэша и самопроверка
установленного дистрибутива (`MIR.exe --self-test`).
"""

from __future__ import annotations

import importlib
import logging
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mir.common.logging import CallbackHandler, setup_logging

__all__ = ["clear_cache", "prepare", "self_test", "shutdown"]

_CREATE_NO_WINDOW = 0x08000000
"""Флаг `subprocess.CREATE_NO_WINDOW`; задан числом, чтобы модуль читался и не на Windows."""

_prepared = False


def prepare(log_dir: str, log_callback: Callable[[str], None] | None = None) -> Path:
    """Подготовить интерпретатор к работе внутри окна.

    Args:
        log_dir: Каталог журнала приложения.
        log_callback: Куда передавать сообщения для панели журнала в окне.

    Returns:
        Путь к файлу журнала.
    """
    global _prepared
    folder = Path(log_dir)
    folder.mkdir(parents=True, exist_ok=True)
    log_file = folder / "mir.log"
    if sys.stdout is None or sys.stderr is None:
        stream = open(folder / "python-output.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    setup_logging(logging.WARNING, log_file=log_file)
    if log_callback is not None:
        logging.getLogger().addHandler(CallbackHandler(log_callback, logging.INFO))
    if sys.platform == "win32" and not _prepared:
        _hide_console_windows()
    _prepared = True
    logging.getLogger(__name__).info("Python %s, журнал: %s", platform.python_version(), log_file)
    return log_file


def shutdown() -> None:
    """Отключить обработчики журнала, ведущие в окно.

    Вызывается приложением перед остановкой интерпретатора: обработчик
    держит функцию C++, а окна, куда она пишет, к этому моменту уже нет.
    """
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, CallbackHandler):
            root.removeHandler(handler)
    for handler in root.handlers:
        handler.flush()


def _hide_console_windows() -> None:
    """Запускать дочерние процессы без окна консоли.

    Подмена `Popen` глобальна, но безопасна: флаг лишь не создаёт окно, а
    вывод процессов по-прежнему читается через каналы.
    """
    original = subprocess.Popen

    class _Quiet(original):  # type: ignore[valid-type,misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | _CREATE_NO_WINDOW
            super().__init__(*args, **kwargs)

    subprocess.Popen = _Quiet  # type: ignore[misc]


def clear_cache(cache_dir: str = "") -> int:
    """Удалить скачанные ролики. Веса модели остаются: их качать дольше всего.

    Returns:
        Освобождено байт.
    """
    from mir.config import load_config
    from mir.ingest.cache import MediaCache

    overrides = {"ingest": {"cache_dir": cache_dir}} if cache_dir else None
    config = load_config(overrides=overrides).ingest
    return MediaCache(config.cache_path, config.cache_max_gb).clear()


_REQUIRED = ("numpy", "cv2", "scipy", "librosa", "soundfile", "music21", "yt_dlp")


def self_test() -> dict[str, Any]:
    """Проверить установленную программу: всё ли импортируется и найдено.

    Нужна для проверки дистрибутива на чистой системе (#45): запуск
    `MIR.exe --self-test отчёт.txt` пишет этот словарь в файл.

    Returns:
        `ok` — можно разбирать ролики; `modules` — версии библиотек или
        текст ошибки импорта; `tools` — `mir.pipeline.tool_status()`.
    """
    from mir.pipeline import tool_status
    from mir.vision import accel

    modules: dict[str, str] = {}
    ok = True
    for name in _REQUIRED:
        try:
            module = importlib.import_module(name)
            modules[name] = str(getattr(module, "__version__", "есть"))
        except Exception as exc:  # отчёт должен собраться при любой поломке
            modules[name] = f"ошибка: {exc}"
            ok = False
    tools = tool_status()
    ok = ok and bool(tools["ffmpeg"])
    return {
        "ok": ok,
        "python": platform.python_version(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "native_core": accel.backend_name(),
        "modules": modules,
        "tools": tools,
    }
