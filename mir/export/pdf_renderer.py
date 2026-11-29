"""MusicXML → PDF через MuseScore (#38, F-24).

Вёрстку нот делает MuseScore: это бесплатный редактор, и у него есть
режим командной строки. Здесь — только поиск программы и вызов.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from mir.common.errors import MirError

__all__ = ["find_musescore", "render_pdf"]

_NAMES = ("MuseScore4", "MuseScore3", "mscore4", "mscore", "mscore3", "musescore")

_WINDOWS_PATHS = (
    r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
    r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe",
    r"C:\Program Files (x86)\MuseScore 3\bin\MuseScore3.exe",
)

_MAC_PATHS = (
    "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
    "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
)


def find_musescore() -> Path | None:
    """Путь к MuseScore: переменная MIR_MUSESCORE, PATH или обычное место установки."""
    explicit = os.environ.get("MIR_MUSESCORE")
    if explicit and Path(explicit).exists():
        return Path(explicit)
    for name in _NAMES:
        found = shutil.which(name)
        if found:
            return Path(found)
    for candidate in (*_WINDOWS_PATHS, *_MAC_PATHS):
        if Path(candidate).exists():
            return Path(candidate)
    return None


def render_pdf(
    musicxml: Path, pdf: Path, timeout: float = 180.0, engine: Path | None = None
) -> Path:
    """Сверстать MusicXML в PDF.

    Args:
        musicxml: Исходный файл.
        pdf: Куда сохранить.
        timeout: Сколько ждать MuseScore, с.
        engine: Путь к MuseScore из настроек приложения; без него программа
            ищется сама (`find_musescore`).

    Raises:
        MirError: MuseScore не найден или завершился с ошибкой.
    """
    if engine is not None and not engine.exists():
        raise MirError(
            f"MuseScore по пути {engine} не найден",
            f"MuseScore не найден по пути из настроек: {engine}",
        )
    engine = engine or find_musescore()
    if engine is None:
        raise MirError(
            "MuseScore не найден",
            "Для PDF нужен MuseScore (бесплатно: musescore.org). Если он установлен "
            "не в обычное место, укажите путь в переменной MIR_MUSESCORE. "
            "MusicXML можно открыть в MuseScore и сохранить в PDF вручную",
        )
    pdf = pdf.resolve()  # абсолютные пути: так MuseScore не зависит от своей рабочей папки
    musicxml = musicxml.resolve()
    pdf.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    if os.name != "nt":
        environment.setdefault("QT_QPA_PLATFORM", "offscreen")  # без экрана, на сервере
    try:
        completed = subprocess.run(
            [str(engine), "-o", str(pdf), str(musicxml)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",  # консоль Windows отвечает в своей кодировке
            timeout=timeout,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MirError(
            f"MuseScore не запустился: {exc}", "MuseScore не смог сверстать ноты"
        ) from exc
    if completed.returncode != 0 or not pdf.exists():
        tail = (completed.stderr or completed.stdout).strip().splitlines()[-3:]
        raise MirError(
            f"MuseScore вернул {completed.returncode}: {' / '.join(tail)}",
            "MuseScore не смог сверстать ноты — откройте MusicXML в MuseScore вручную",
        )
    return pdf
