"""Перевод интерфейса приложения (#44): каждая строка окна переведена.

Строки в коде приложения — по-английски в `tr()`, русский перевод — в
`app/i18n/mir_ru.ts`. Тест не требует Qt: он читает исходники и файл
перевода и ловит две ошибки — строку, добавленную в код, но не в перевод
(окно показало бы её по-английски), и недописанный перевод.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
TS = APP / "i18n" / "mir_ru.ts"

_LITERAL = r'"(?:[^"\\]|\\.)*"'
_CALL = re.compile(
    r'\b(?:tr|QCoreApplication::translate\(\s*"[^"]*"\s*,)\s*\(?\s*((?:' + _LITERAL + r"\s*)+)"
)


def _unescape(literal: str) -> str:
    return literal[1:-1].replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")


def source_strings() -> set[str]:
    """Строки из `tr("...")` и `translate("контекст", "...")` в исходниках окна."""
    found: set[str] = set()
    for path in sorted((APP / "src").glob("*.cpp")):
        text = path.read_text(encoding="utf-8")
        for match in _CALL.finditer(text):
            parts = re.findall(_LITERAL, match.group(1))
            found.add("".join(_unescape(part) for part in parts))
    return found


def messages() -> list[ET.Element]:
    return list(ET.parse(TS).getroot().iter("message"))


@pytest.mark.skipif(not TS.exists(), reason="нет app/i18n/mir_ru.ts")
def test_every_window_string_is_in_the_translation() -> None:
    translated = {message.findtext("source") for message in messages()}
    missing = sorted(source_strings() - translated)
    assert not missing, "нет в mir_ru.ts (запустите цель mir_app_lupdate):\n" + "\n".join(missing)


@pytest.mark.skipif(not TS.exists(), reason="нет app/i18n/mir_ru.ts")
def test_every_translation_is_finished() -> None:
    problems = []
    for message in messages():
        source = message.findtext("source") or ""
        translation = message.find("translation")
        assert translation is not None
        if translation.get("type") in ("unfinished", "vanished", "obsolete"):
            problems.append(source)
        elif message.get("numerus") == "yes":
            forms = [form.text for form in translation.findall("numerusform")]
            # В русском три формы: страница, страницы, страниц.
            if len(forms) != 3 or not all(forms):
                problems.append(source)
        elif not (translation.text or "").strip():
            problems.append(source)
    assert not problems, "без перевода:\n" + "\n".join(problems)


@pytest.mark.skipif(not TS.exists(), reason="нет app/i18n/mir_ru.ts")
def test_placeholders_survive_translation() -> None:
    for message in messages():
        source = message.findtext("source") or ""
        translation = message.find("translation")
        assert translation is not None
        texts = [form.text or "" for form in translation.findall("numerusform")] or [
            translation.text or ""
        ]
        for text in texts:
            for placeholder in set(re.findall(r"%\d|%n", source)):
                assert placeholder in text, f"{placeholder} потерян: {source!r} → {text!r}"
