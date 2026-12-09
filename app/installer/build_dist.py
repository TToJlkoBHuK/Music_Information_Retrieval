"""Сборка дистрибутива под Windows (#45, NF-13, NF-14).

Музыкант не будет ставить Python и собирать C++, поэтому программа
уезжает к нему целиком: окно на Qt, встроенный Python со всеми
библиотеками, пакет mir и FFmpeg. Запуск — `run app-dist` (run.cmd)
после `run app-build`.

Что входит в дистрибутив, а что скачивается потом:

| Компонент | Где | Почему |
|---|---|---|
| Окно (Qt, QtPdf) | в дистрибутиве | без него ничего не работает |
| Python 3.x (embeddable с python.org) | в дистрибутиве | NF-13: без установки Python |
| numpy, OpenCV, librosa, music21, yt-dlp | в дистрибутиве | основной разбор |
| Deno (движок JavaScript, пакет `deno`) | в дистрибутиве | без него YouTube не отдаёт ролики |
| pip | в дистрибутиве | ставит распознавание звука из окна |
| FFmpeg | в дистрибутиве | загрузка и извлечение звука нужны всегда |
| PyTorch и модель ByteDance | из окна, по кнопке | ~1 ГБ на диске; без неё ноты по видео |
| Веса модели (172 МБ) | при первом разборе | скачиваются сами, со сверкой MD5 |
| MuseScore | ставит пользователь | свой установщик, GPL, ~150 МБ |

Раскладка:

    MIR/
      MIR.exe, python3XX.dll, Qt6*.dll, platforms/, translations/ ...
      python/            встраиваемый Python: python3XX.zip, *.pyd, Lib/site-packages
                         (Deno — Lib/site-packages/bin/deno.exe)
      lib/mir, lib/config
      tools/ffmpeg/bin   ffmpeg.exe, ffprobe.exe

Проверка — `MIR.exe --self-test`: дистрибутив запускается изолированно,
без Python и FFmpeg системы, и пишет, всё ли импортировалось. Установщик
собирается Inno Setup (`mir.iss`), если он установлен; иначе — zip.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
MARKER = ".mir-dist"
"""Файл-метка: папку с ним скрипт вправе удалить перед сборкой."""

LAST_BINARY_RELEASE = {
    (3, 10): "3.10.11",
    (3, 11): "3.11.9",
    (3, 12): "3.12.10",
}
"""Последние выпуски с готовыми сборками для Windows.

Дальше ветка получает только исправления безопасности в исходниках, без
встраиваемого архива. Внутри одной ветки ABI не меняется: программа,
собранная с 3.11.13, работает со встраиваемым 3.11.9.
"""

VC_RUNTIME = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "concrt140.dll",
)
"""Библиотеки MSVC: Qt и программе они нужны, а на чистой системе их нет."""


BUNDLED = ("deno",)
"""Пакеты дистрибутива сверх зависимостей проекта.

Deno нужен yt-dlp с версии 2025.11.12, чтобы разобрать защиту ссылок
YouTube. Разработчику его ставит winget, а у музыканта его нет — без
встроенного YouTube при первом же запуске был бы помечен красным.
"""

KEEP_SCRIPTS = frozenset({"deno", "deno.exe"})
"""Что оставить из папок со скриптами pip: остальное там — лаунчеры
консольных команд, которые в дистрибутиве не нужны."""


def log(message: str) -> None:
    """Сообщение о ходе сборки."""
    print(f"[dist] {message}", flush=True)


def runtime_dependencies(pyproject: Path) -> list[str]:
    """Зависимости проекта из pyproject.toml — то, что ставится в дистрибутив."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]

    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return [str(item) for item in data["project"]["dependencies"]]


def dist_packages(pyproject: Path) -> list[str]:
    """Что ставится во встроенный Python: зависимости, Deno и pip."""
    return [*runtime_dependencies(pyproject), *BUNDLED, "pip"]


def prune_scripts(site_packages: Path) -> None:
    """Убрать лаунчеры команд pip (`bin/`, `Scripts/`), кроме Deno.

    `pip install --target` кладёт исполняемые файлы пакетов в `bin/`;
    пакет `deno` ищет свой `deno.exe` именно там.
    """
    for folder in (site_packages / "bin", site_packages / "Scripts"):
        if not folder.exists():
            continue
        for item in folder.iterdir():
            if item.name.lower() in KEEP_SCRIPTS:
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        if not any(folder.iterdir()):
            folder.rmdir()


def inside(path: str, folder: Path) -> bool:
    """Лежит ли файл внутри папки — для проверки, что движок свой."""
    if not path:
        return False
    try:
        Path(path).resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


def embed_candidates(version: tuple[int, int, int]) -> list[str]:
    """Версии встраиваемого Python, которые стоит попробовать скачать."""
    exact = ".".join(str(part) for part in version)
    candidates = [exact]
    fallback = LAST_BINARY_RELEASE.get(version[:2])
    if fallback and fallback != exact:
        candidates.append(fallback)
    return candidates


def embed_url(version: str) -> str:
    """Адрес встраиваемого Python на python.org."""
    return f"https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip"


def pth_lines(version: tuple[int, int, int]) -> list[str]:
    """Пути python.exe дистрибутива (python3XX._pth).

    Нужны самому python.exe — им окно ставит PyTorch через pip. Программа
    задаёт те же пути сама (PythonRuntime), файл она не читает.
    """
    major, minor = version[:2]
    return [f"python{major}{minor}.zip", ".", "Lib\\site-packages", "..\\lib", "import site"]


def copy_tree(source: Path, target: Path) -> None:
    """Копия пакета без байт-кода: он пересоздастся у пользователя."""
    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".mypy_cache"),
    )


def folder_size(path: Path) -> int:
    """Объём папки в байтах."""
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def real_ffmpeg_dir() -> Path:
    """Папка настоящего ffmpeg.exe, а не ярлыка на него.

    winget кладёт в PATH символьную ссылку, Chocolatey — программу-прокладку
    (shim) с абсолютным путём внутри: скопированная в дистрибутив, она на
    другой машине никуда не ведёт.
    """
    sys.path.insert(0, str(ROOT))
    from mir.ingest.demuxer import find_ffmpeg

    found = find_ffmpeg()[0].resolve()
    if "chocolatey" in str(found).lower() and found.parent.name.lower() == "bin":
        lib = found.parent.parent / "lib"
        for candidate in sorted(lib.glob("ffmpeg*/tools/**/bin/ffmpeg.exe")):
            return candidate.parent
    return found.parent


class Builder:
    """Сборка по шагам; каждый шаг — метод, порядок — в `run`."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.build = Path(args.build).resolve()
        self.qt = Path(args.qt).resolve() if args.qt else None
        self.out = Path(args.out).resolve()
        self.embed = Path(args.embed).resolve() if args.embed else None
        self.ffmpeg = Path(args.ffmpeg).resolve() if args.ffmpeg else None
        info = sys.version_info
        self.version: tuple[int, int, int] = (info.major, info.minor, info.micro)
        self.dist = self.out / "MIR"

    def run(self, installer: bool, self_test: bool) -> Path:
        """Собрать дистрибутив и, если просили, установщик."""
        self.prepare()
        self.copy_program()
        self.deploy_qt()
        self.copy_vc_runtime()
        self.install_python()
        self.install_packages()
        self.copy_project()
        self.copy_ffmpeg()
        self.write_readme()
        if self_test:
            self.check()
        size = folder_size(self.dist)
        log(f"дистрибутив: {self.dist} — {size / 1024**2:.0f} МБ на диске")
        if installer:
            return self.package()
        return self.dist

    def prepare(self) -> None:
        """Чистая папка дистрибутива с меткой."""
        if self.dist.exists():
            if not (self.dist / MARKER).exists():
                raise SystemExit(f"{self.dist} существует и это не дистрибутив — удалите вручную")
            shutil.rmtree(self.dist)
        self.dist.mkdir(parents=True)
        (self.dist / MARKER).write_text("собрано app/installer/build_dist.py\n", encoding="utf-8")

    def program(self) -> Path:
        """Собранная программа: у Visual Studio — в Release/."""
        for candidate in (self.build / "Release" / "MIR.exe", self.build / "MIR.exe"):
            if candidate.exists():
                return candidate
        raise SystemExit(f"MIR.exe не найден в {self.build}: сначала run app-build")

    def copy_program(self) -> None:
        """MIR.exe — в корень дистрибутива."""
        program = self.program()
        shutil.copy2(program, self.dist / "MIR.exe")
        log(f"программа: {program}")

    def deploy_qt(self) -> None:
        """Библиотеки и модули Qt рядом с программой (windeployqt)."""
        tool = shutil.which("windeployqt")
        if self.qt is not None:
            for candidate in (self.qt / "bin" / "windeployqt.exe", self.qt / "windeployqt.exe"):
                if candidate.exists():
                    tool = str(candidate)
        if tool is None:
            raise SystemExit("windeployqt не найден: укажите --qt путь\\к\\Qt\\6.x\\msvc2022_64")
        log("библиотеки Qt (windeployqt)")
        subprocess.run(
            [tool, "--release", "--no-compiler-runtime", "--no-opengl-sw",
             "--no-system-d3d-compiler", "--translations", "ru,en", str(self.dist / "MIR.exe")],
            check=True,
        )  # fmt: skip

    def copy_vc_runtime(self) -> None:
        """Библиотеки MSVC из системы разработчика — на чистой их нет."""
        system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
        copied = []
        for name in VC_RUNTIME:
            source = system / name
            if source.exists() and not (self.dist / name).exists():
                shutil.copy2(source, self.dist / name)
                copied.append(name)
        log(f"библиотеки MSVC: {', '.join(copied) or 'уже на месте'}")

    def embed_archive(self) -> Path:
        """Архив встраиваемого Python: указанный или скачанный."""
        if self.embed is not None:
            return self.embed
        cache = self.out / "downloads"
        cache.mkdir(parents=True, exist_ok=True)
        for version in embed_candidates(self.version):
            target = cache / f"python-{version}-embed-amd64.zip"
            if target.exists():
                return target
            url = embed_url(version)
            try:
                log(f"скачиваю {url}")
                with urllib.request.urlopen(url, timeout=120) as response:
                    target.write_bytes(response.read())
                return target
            except OSError as exc:
                log(f"  не вышло: {exc}")
        raise SystemExit("встраиваемый Python не скачался — укажите архив: --embed путь.zip")

    def install_python(self) -> None:
        """Встраиваемый Python в python/, его библиотека — рядом с MIR.exe."""
        python = self.dist / "python"
        with zipfile.ZipFile(self.embed_archive()) as archive:
            archive.extractall(python)
        major, minor = self.version[:2]
        for pth in python.glob("python*._pth"):
            pth.unlink()
        (python / f"python{major}{minor}._pth").write_text(
            "\n".join(pth_lines(self.version)) + "\n", encoding="utf-8"
        )
        (python / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
        # Библиотека Python — рядом с MIR.exe: её грузит сама программа.
        for dll in (f"python{major}{minor}.dll", "python3.dll"):
            shutil.copy2(python / dll, self.dist / dll)
        log(f"встроенный Python {major}.{minor}: {python}")

    def install_packages(self) -> None:
        """Зависимости проекта и pip — в site-packages встроенного Python."""
        target = self.dist / "python" / "Lib" / "site-packages"
        packages = dist_packages(ROOT / "pyproject.toml")
        log(f"библиотеки: {', '.join(packages)}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", str(target),
             "--prefer-binary", "--no-warn-script-location", "--disable-pip-version-check",
             *packages],
            check=True,
        )  # fmt: skip
        prune_scripts(target)
        if not (target / "bin" / "deno.exe").is_file():
            raise SystemExit(f"Deno не попал в дистрибутив: нет {target / 'bin' / 'deno.exe'}")

    def copy_project(self) -> None:
        """Пакет mir и конфигурация — в lib/."""
        lib = self.dist / "lib"
        copy_tree(ROOT / "mir", lib / "mir")
        copy_tree(ROOT / "config", lib / "config")
        native = list((lib / "mir" / "vision").glob("mir_core*.pyd"))
        if native:
            log(f"нативное ядро: {native[0].name}")
        else:
            log("ВНИМАНИЕ: нативного ядра нет (run build) — будет запасная реализация на numpy")

    def copy_ffmpeg(self) -> None:
        """FFmpeg — в tools/ffmpeg/bin: его там ищет программа."""
        source = self.ffmpeg or real_ffmpeg_dir()
        target = self.dist / "tools" / "ffmpeg" / "bin"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            if not (source / name).exists():
                raise SystemExit(f"{name} не найден в {source}: укажите --ffmpeg папка\\bin")
            shutil.copy2(source / name, target / name)
        for dll in source.glob("*.dll"):  # «shared»-сборки FFmpeg
            shutil.copy2(dll, target / dll.name)
        log(f"FFmpeg: {source}")

    def write_readme(self) -> None:
        """Краткая инструкция; Inno Setup показывает её в конце установки."""
        text = (APP / "installer" / "README-dist.txt").read_text(encoding="utf-8")
        (self.dist / "README.txt").write_text(text, encoding="utf-8-sig")

    def check(self) -> None:
        """Самопроверка дистрибутива без Python и FFmpeg системы.

        Raises:
            SystemExit: Самопроверка не прошла.
        """
        report = self.out / "self-test.json"
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().startswith(("PYTHON", "MIR_", "QT_PLUGIN"))
        }
        # Как на чистой системе: ни Python, ни FFmpeg из PATH.
        system_root = environment.get("SYSTEMROOT", r"C:\Windows")
        environment["PATH"] = str(Path(system_root) / "System32")
        completed = subprocess.run(
            [str(self.dist / "MIR.exe"), "--self-test", str(report)],
            env=environment,
            check=False,
            timeout=300,
        )
        data = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
        log("самопроверка:\n" + json.dumps(data, ensure_ascii=False, indent=2))
        if completed.returncode != 0 or not data.get("ok"):
            raise SystemExit("самопроверка дистрибутива не прошла")
        # Свой Deno, а не тот, что стоит у разработчика: иначе на чужой
        # машине YouTube не заработает, а здесь этого не будет видно.
        runtime = str(data.get("tools", {}).get("js_runtime", ""))
        if not inside(runtime, self.dist):
            raise SystemExit(f"самопроверка: YouTube взял бы не встроенный Deno, а «{runtime}»")

    def package(self) -> Path:
        """Установщик Inno Setup или, без него, zip."""
        version = (APP / "CMakeLists.txt").read_text(encoding="utf-8")
        app_version = version.split("project(mir_app VERSION ", 1)[1].split()[0]
        places = [
            Path(os.environ.get(variable, "")) / folder / "Inno Setup 6" / "ISCC.exe"
            for variable, folder in (
                ("PROGRAMFILES(X86)", ""),
                ("PROGRAMFILES", ""),
                ("LOCALAPPDATA", "Programs"),
            )
        ]
        iscc = shutil.which("iscc") or next((str(p) for p in places if p.exists()), None)
        if iscc:
            log("установщик (Inno Setup)")
            subprocess.run(
                [str(iscc), f"/DSourceDir={self.dist}", f"/DAppVersion={app_version}",
                 f"/O{self.out}", str(APP / "installer" / "mir.iss")],
                check=True,
            )  # fmt: skip
            result = self.out / f"MIR-setup-{app_version}.exe"
        else:
            log("Inno Setup не найден — собираю zip (winget install JRSoftware.InnoSetup)")
            result = self.out / f"MIR-{app_version}-win64.zip"
            shutil.make_archive(str(result.with_suffix("")), "zip", self.out, "MIR")
        log(f"готово: {result} — {result.stat().st_size / 1024**2:.0f} МБ (NF-14: не больше 500)")
        return result


def utf8_console() -> None:
    """Вывод в UTF-8 при любой кодировке консоли.

    В CI и при перенаправлении вывода Python пишет в кодировке системы
    (cp1252 на GitHub Actions, cp1251 на русской Windows), и первая же
    русская строка роняла бы сборку с UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """Разобрать аргументы и собрать."""
    utf8_console()
    parser = argparse.ArgumentParser(description="Дистрибутив MIR под Windows")
    parser.add_argument("--build", default=str(APP / "build"), help="папка сборки app (CMake)")
    parser.add_argument("--qt", help="папка Qt: …\\6.8.3\\msvc2022_64")
    parser.add_argument("--out", default=str(ROOT / "dist"), help="куда собрать")
    parser.add_argument("--embed", help="архив встраиваемого Python, если не качать")
    parser.add_argument("--ffmpeg", help="папка bin с ffmpeg.exe и ffprobe.exe")
    parser.add_argument("--no-installer", action="store_true", help="только папка, без установщика")
    parser.add_argument("--no-self-test", action="store_true", help="не запускать самопроверку")
    args = parser.parse_args(argv)
    if os.name != "nt":
        print("Дистрибутив собирается на Windows: windeployqt и встраиваемый Python — оттуда.")
        return 1
    Builder(args).run(installer=not args.no_installer, self_test=not args.no_self_test)
    return 0


if __name__ == "__main__":
    sys.exit(main())
