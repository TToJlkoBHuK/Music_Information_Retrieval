"""Движок JavaScript для YouTube.

С версии 2025.11.12 yt-dlp разбирает защиту ссылок YouTube («n challenge»
и подпись) не своим встроенным интерпретатором, а внешним движком
JavaScript (Deno, Node, Bun, QuickJS) и пакетом скриптов `yt-dlp-ejs`.
Без них YouTube отдаёт только часть форматов или не отдаёт ничего:
«nsig extraction failed», «The page needs to be reloaded».

Модуль находит движок там, где его оставляют установщики, и передаёт
путь yt-dlp явно: winget меняет PATH только новым процессам, и программа,
запущенная из старого окна терминала, Deno иначе не увидела бы. Deno
можно поставить и как пакет Python (`pip install deno`) — так его ставит
кнопка обновления в окне программы.

Команды в подсказках пишутся с полным путём к интерпретатору, в котором
работает программа: на компьютере бывает несколько Python, и
`python -m pip` в консоли легко обновит не тот.

Example:
    >>> from mir.ingest.jsruntime import youtube_problem
    >>> youtube_problem() in ("", youtube_problem())  # doctest: +SKIP
    True
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path

MIN_YTDLP = (2025, 11, 12)
"""Первая версия yt-dlp с внешним движком JavaScript."""

RUNTIMES = ("deno", "node", "bun")
"""Порядок предпочтения — как у yt-dlp: Deno запускает скрипты в песочнице."""

UPDATE_PACKAGES = ("yt-dlp[default]", "deno")
"""Что ставит кнопка «Обновить загрузчик»: yt-dlp со скриптами и Deno."""


def python_command() -> str:
    """Интерпретатор этой программы — для команд в подсказках."""
    executable = sys.executable or "python"
    return f'"{executable}"' if " " in executable else executable


def pip_command(*packages: str) -> str:
    """Команда обновления пакетов именно в этом Python."""
    quoted = " ".join(f'"{package}"' if "[" in package else package for package in packages)
    return f"{python_command()} -m pip install -U {quoted}"


def _search_dirs() -> list[Path]:
    """Папки, куда движки ставятся, даже если их нет в PATH этого процесса."""
    dirs = [Path.home() / ".deno" / "bin"]  # официальный скрипт установки Deno
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "WinGet" / "Links")  # winget
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(variable)
        if root:
            dirs.append(Path(root) / "nodejs")
    return dirs


def _which(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    executable = f"{name}.exe" if os.name == "nt" else name
    for folder in _search_dirs():
        candidate = folder / executable
        if candidate.is_file():
            return candidate
    return None


def _pip_deno() -> Path | None:
    """Deno из пакета Python `deno` — в папке Scripts этого интерпретатора."""
    if importlib.util.find_spec("deno") is None:
        return None
    try:
        from deno import find_deno_bin  # type: ignore[import-not-found]

        return Path(find_deno_bin())
    except Exception:  # пакет есть, а файла нет — как будто нет движка
        return None


def find_js_runtimes() -> dict[str, dict[str, str]]:
    """Найденные движки в формате параметра yt-dlp `js_runtimes`.

    Deno ищется в PATH, затем в пакете Python (так он встроен в
    дистрибутив и так его ставит кнопка обновления), затем в папках
    установщиков: свой проверенный движок важнее случайно найденного.

    Returns:
        `{"deno": {"path": "..."}, ...}`; пустой словарь — движка нет.
    """
    runtimes: dict[str, dict[str, str]] = {}
    for name in RUNTIMES:
        found = shutil.which(name)
        path = Path(found) if found else None
        if path is None and name == "deno":
            path = _pip_deno()
        if path is None:
            path = _which(name)
        if path is not None:
            runtimes[name] = {"path": str(path)}
    return runtimes


def ytdlp_version() -> str:
    """Версия установленного yt-dlp или пустая строка.

    Читается с диска, а не из загруженного модуля: после обновления
    кнопкой версия видна сразу, хотя сам yt-dlp сменится лишь после
    перезапуска программы.
    """
    try:
        return importlib.metadata.version("yt-dlp")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        from yt_dlp.version import __version__
    except Exception:  # yt-dlp не установлен или повреждён
        return ""
    return str(__version__)


def _parse(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:3])


def has_ejs() -> bool:
    """Установлены ли скрипты `yt-dlp-ejs` (ставятся с `yt-dlp[default]`)."""
    return importlib.util.find_spec("yt_dlp_ejs") is not None


def youtube_problem() -> str:
    """Почему YouTube может не работать; пустая строка — всё на месте."""
    version = ytdlp_version()
    if not version:
        return f"Загрузчик роликов yt-dlp не установлен: {pip_command('yt-dlp[default]')}"
    if _parse(version) < MIN_YTDLP:
        return (
            f"Загрузчик роликов yt-dlp {version} устарел: YouTube с ним больше не работает. "
            f"Обновите его: {pip_command('yt-dlp[default]')}"
        )
    if not find_js_runtimes():
        return (
            "Для YouTube нужен движок JavaScript Deno: winget install DenoLand.Deno "
            f"или {pip_command('deno')}"
        )
    return ""


def ytdlp_options() -> dict[str, object]:
    """Параметры yt-dlp для YouTube: найденные движки и, если нужно, скрипты.

    Если пакета `yt-dlp-ejs` нет, yt-dlp разрешается взять те же скрипты
    из репозитория yt-dlp на GitHub — это его штатный запасной путь.
    Старые версии yt-dlp незнакомые параметры просто не читают.
    """
    options: dict[str, object] = {}
    runtimes = find_js_runtimes()
    if runtimes:
        options["js_runtimes"] = runtimes
    if not has_ejs():
        options["remote_components"] = ["ejs:github"]
    return options
