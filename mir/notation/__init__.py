"""Восстановление нотного текста: размер, квантизация, тональность, станы, паузы.

То, на чём останавливаются открытые аналоги: из списка нот в секундах —
такты, длительности, ключевые знаки и два стана.

```python
from mir.notation import build_score, format_measures

score = build_score(fused.notes, audio.tempo, config.notation)
print(format_measures(score, 1, 4))
```

Подробное описание устройства — в README.md рядом с этим файлом, теория —
в разделе «Теория → Нотный текст» документации.
"""

from __future__ import annotations

from mir.notation.builder import build_score
from mir.notation.key_detector import KeyEstimate, detect_key, spell
from mir.notation.listing import describe_score, format_measures, pitch_name
from mir.notation.meter import MeterEstimate, detect_meter
from mir.notation.model import LOWER, UPPER, Element, Key, Measure, Meter, NotatedNote, Score

__all__ = [
    "LOWER",
    "UPPER",
    "Element",
    "Key",
    "KeyEstimate",
    "Measure",
    "Meter",
    "MeterEstimate",
    "NotatedNote",
    "Score",
    "build_score",
    "describe_score",
    "detect_key",
    "detect_meter",
    "format_measures",
    "pitch_name",
    "spell",
]
