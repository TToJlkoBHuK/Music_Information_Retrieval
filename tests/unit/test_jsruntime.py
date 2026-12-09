"""Движок JavaScript для YouTube: поиск, диагноз, параметры yt-dlp."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from mir.ingest import jsruntime


@pytest.fixture
def no_runtimes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Ни одного движка ни в PATH, ни в известных папках."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(jsruntime, "_search_dirs", lambda: [tmp_path])
    return tmp_path


def test_runtime_outside_path_is_found(no_runtimes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deno поставили через winget, а программа запущена из старого терминала."""
    name = "deno.exe" if os.name == "nt" else "deno"
    (no_runtimes / name).touch()
    assert jsruntime.find_js_runtimes() == {"deno": {"path": str(no_runtimes / name)}}


def test_old_ytdlp_is_named_first(no_runtimes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jsruntime, "ytdlp_version", lambda: "2025.06.30")
    problem = jsruntime.youtube_problem()
    assert "2025.06.30" in problem
    assert "yt-dlp[default]" in problem


def test_missing_runtime_is_named(no_runtimes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jsruntime, "ytdlp_version", lambda: "2026.11.23")
    assert "Deno" in jsruntime.youtube_problem()


def test_everything_in_place(no_runtimes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jsruntime, "ytdlp_version", lambda: "2026.11.23.120000")
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name == "node" else None
    )
    assert jsruntime.youtube_problem() == ""


def test_options_pass_runtime_and_fallback_scripts(
    no_runtimes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: "/opt/deno" if name == "deno" else None)
    monkeypatch.setattr(jsruntime, "has_ejs", lambda: False)
    options = jsruntime.ytdlp_options()
    assert options["js_runtimes"] == {"deno": {"path": str(Path("/opt/deno"))}}
    assert options["remote_components"] == ["ejs:github"]


def test_options_without_runtime_stay_quiet(
    no_runtimes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jsruntime, "has_ejs", lambda: True)
    assert jsruntime.ytdlp_options() == {}


def test_deno_from_pip_package(no_runtimes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Кнопка обновления ставит Deno пакетом Python — в Scripts этого интерпретатора."""
    deno = no_runtimes / "Scripts" / "deno.exe"
    monkeypatch.setattr(jsruntime, "_pip_deno", lambda: deno)
    assert jsruntime.find_js_runtimes() == {"deno": {"path": str(deno)}}


def test_own_deno_before_installer_folders(
    no_runtimes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Встроенный в дистрибутив Deno важнее того, что поставил winget."""
    name = "deno.exe" if os.name == "nt" else "deno"
    (no_runtimes / name).touch()
    bundled = no_runtimes / "MIR" / "python" / "Lib" / "site-packages" / "bin" / name
    monkeypatch.setattr(jsruntime, "_pip_deno", lambda: bundled)
    assert jsruntime.find_js_runtimes()["deno"] == {"path": str(bundled)}


def test_commands_quote_paths_with_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", r"C:\Users\Анна Петрова\MIR\python\python.exe")
    assert jsruntime.pip_command("yt-dlp[default]", "deno") == (
        r'"C:\Users\Анна Петрова\MIR\python\python.exe" -m pip install -U "yt-dlp[default]" deno'
    )
