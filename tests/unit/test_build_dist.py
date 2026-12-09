"""Сборка дистрибутива (#45): то, что проверяется и не на Windows.

Сама сборка — windeployqt, встраиваемый Python, установщик — идёт только
на Windows (задача CI «Приложение и установщик»). Здесь — решения, от
которых зависит, запустится ли дистрибутив на чужой машине.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "app" / "installer" / "build_dist.py"


@pytest.fixture(scope="module")
def dist() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_dist", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dependencies_come_from_pyproject(dist: ModuleType) -> None:
    packages = dist.runtime_dependencies(SCRIPT.parents[2] / "pyproject.toml")
    names = {package.split(">")[0].split(";")[0].split("[")[0].strip() for package in packages}
    assert {"numpy", "opencv-python-headless", "librosa", "music21", "yt-dlp"} <= names
    # yt-dlp — со скриптами для YouTube (yt-dlp-ejs), иначе ролики не скачиваются.
    assert any(package.startswith("yt-dlp[default]") for package in packages)
    # PyTorch в дистрибутив не входит: ставится из окна по кнопке.
    assert not any(name.startswith("torch") for name in names)


def test_deno_goes_into_the_distribution(dist: ModuleType) -> None:
    """Без Deno YouTube у музыканта не заработает: у него нет winget-установки."""
    packages = dist.dist_packages(SCRIPT.parents[2] / "pyproject.toml")
    assert "deno" in packages
    assert packages[-1] == "pip"


def test_command_launchers_are_removed_but_deno_stays(dist: ModuleType, tmp_path: Path) -> None:
    site = tmp_path / "site-packages"
    for name in ("bin/deno.exe", "bin/websockets.exe", "bin/mid3v2.exe", "Scripts/pip.exe"):
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).touch()
    dist.prune_scripts(site)
    assert sorted(p.relative_to(site).as_posix() for p in site.rglob("*")) == [
        "bin",
        "bin/deno.exe",
    ]


def test_self_test_wants_the_bundled_engine(dist: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "dist" / "MIR"
    bundled = folder / "python" / "Lib" / "site-packages" / "bin" / "deno.exe"
    assert dist.inside(str(bundled), folder)
    assert not dist.inside(str(tmp_path / "WinGet" / "Links" / "deno.exe"), folder)
    assert not dist.inside("", folder)


def test_embedded_python_of_the_same_branch(dist: ModuleType) -> None:
    # Ветка без готовых сборок: берётся последний выпуск с ними, ABI тот же.
    assert dist.embed_candidates((3, 11, 13)) == ["3.11.13", "3.11.9"]
    assert dist.embed_candidates((3, 11, 9)) == ["3.11.9"]
    assert dist.embed_candidates((3, 14, 2)) == ["3.14.2"]
    assert dist.embed_url("3.11.9").endswith("/3.11.9/python-3.11.9-embed-amd64.zip")


def test_pth_for_pip_inside_the_distribution(dist: ModuleType) -> None:
    lines = dist.pth_lines((3, 11, 9))
    assert lines[0] == "python311.zip"
    assert "Lib\\site-packages" in lines  # сюда pip ставит PyTorch
    assert "..\\lib" in lines  # пакет mir
    assert lines[-1] == "import site"


def test_chocolatey_shim_is_not_copied(
    dist: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim = tmp_path / "chocolatey" / "bin" / "ffmpeg.exe"
    real = tmp_path / "chocolatey" / "lib" / "ffmpeg" / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
    for path in (shim, real):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
    monkeypatch.setattr("mir.ingest.demuxer.find_ffmpeg", lambda: (shim, shim))
    assert dist.real_ffmpeg_dir() == real.parent


def test_russian_output_on_a_latin_console() -> None:
    # Консоль CI на Windows — cp1252: русский текст ронял сборку.
    import subprocess
    import sys

    code = (
        "import importlib.util as u; "
        f"s = u.spec_from_file_location('b', r'{SCRIPT}'); m = u.module_from_spec(s); "
        "s.loader.exec_module(m); m.utf8_console(); m.log('программа собрана')"
    )
    environment = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, check=False
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    assert "программа собрана" in completed.stdout.decode("utf-8")


@pytest.mark.skipif(os.name == "nt", reason="на Windows сборка запустилась бы по-настоящему")
def test_refuses_outside_windows(dist: ModuleType) -> None:
    assert dist.main(["--no-installer"]) == 1
