# Запуск и проверка

Проект собирается по этапам, поэтому запускать можно то, что уже готово. Сейчас это **этап 2 — модуль загрузки**: ссылка или файл превращаются в подготовленный видеоряд и аудиодорожку.

!!! warning "Windows: команды пишутся в одну строку"
    Примеры ниже даны в одну строку намеренно. В Windows CMD обратный слеш `\` **не переносит команду** на следующую строку — он будет воспринят как аргумент, и команда отработает неправильно, не сообщив об ошибке.

    Перенос строки: в CMD — `^`, в PowerShell — обратная кавычка `` ` ``. Проще писать одной строкой.

    Пути и ссылки **всегда в кавычках**: без них имя файла с пробелами разобьётся на несколько аргументов.

## Вариант 1: Docker (ничего не нужно устанавливать)

Единственная зависимость — Docker. FFmpeg, Python и библиотеки уже внутри образа.

```bash
git clone https://github.com/TToJlkoBHuK/Music_Information_Retrieval.git
cd Music_Information_Retrieval

docker compose build
docker compose run --rm mir pytest tests
```

Подробнее о просмотре результатов — в разделе [Как смотреть тесты](testing.md).

### Разбор ссылки без обращения к сети

```bash
docker compose run --rm mir python -m scripts.ingest_cli url "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc&t=42"
```

```
Площадка:    youtube
Нормализация:https://www.youtube.com/watch?v=dQw4w9WgXcQ
Ключ кэша:   0424974c68530290
```

Трекинг-параметры и метка времени отброшены — иначе кэш скачал бы один ролик дважды.

### Подготовка локального файла

Положите видео в папку `data/videos/`, она примонтирована в контейнер. **Имя файла с пробелами обязательно в кавычках:**

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "data/videos/Geometry Dash 2025.07.30.mp4" -o data/output
```

```
Подготовка данных      [##############################] 100.0%

Видео:       data/videos/Geometry Dash 2025.07.30.mp4
Аудио:       data/output/Geometry Dash 2025.07.30.wav
Длительность:  184.32 с
Кадры:       1920x1080 @ 29.970 fps
Всего кадров:    5524
```

Чтобы не мучиться с пробелами, файл проще переименовать: `sample.mp4`.

### Скачивание по ссылке

YouTube из России требует прокси. Ссылка должна быть настоящей — `VIDEO_ID` в примере надо заменить:

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "https://youtu.be/dQw4w9WgXcQ" -o data/output --proxy socks5://host.docker.internal:1080
```

Флаг `--proxy` надёжнее переменной окружения: в Windows CMD синтаксис `VAR=value команда` не работает, переменную пришлось бы задавать отдельной командой `set`.

Для VK Видео и Rutube прокси не нужен:

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "https://rutube.ru/video/VIDEO_ID/" -o data/output
```

## VPN

**В готовом приложении настраивать нечего.** Оно запускается обычным процессом Windows, поэтому режим TUN у VPN-клиента (перехват всего системного трафика) покрывает его автоматически: включили VPN — программа скачивает.

Если клиент работает в режиме Proxy, а не TUN, программа сама переберёт типичные порты локальных клиентов и повторит попытку. Это поведение по умолчанию — `proxy_mode = "auto"`.

### Особый случай: Docker

Docker Desktop на Windows работает поверх WSL2, у которого **собственный сетевой стек**. Туннель, поднятый на сетевом интерфейсе Windows, до контейнера не достаёт — контейнер ходит в интернет напрямую, мимо VPN. Это ограничение среды разработки, к готовому приложению отношения не имеющее.

Поэтому при работе через Docker нужен режим **Proxy** у VPN-клиента (в Happ — кнопка рядом с TUN). Дальше автоподбор сработает сам:

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "https://youtu.be/VIDEO_ID" -o data/output
```

В логе с `-v` будет видно, что произошло:

```
прямое соединение не удалось, ищу локальный прокси
найден локальный прокси: socks5://host.docker.internal:10808 (Happ, v2rayN, Xray — SOCKS5)
повторная попытка через socks5://host.docker.internal:10808
```

### Если автоподбор не сработал

Посмотреть, что доступно:

```bash
docker compose run --rm mir python -m scripts.ingest_cli check-proxy
```

Проверяются порты: 10808/10809 (Happ, v2rayN, Xray), 2080/2081 (Nekoray), 7890/7891 (Clash), 12334/12335 (Hiddify), 1080, 9050 (Tor).

Нестандартный порт задаётся явно:

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "https://youtu.be/ID" -o data/output --proxy socks5://host.docker.internal:PORT
```

### Самый простой путь для Docker

Скачать ролик любым способом, положить в `data/videos/` и обработать как локальный файл — сеть не нужна вовсе:

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "data/videos/ролик.mp4" -o data/output
```

## Если команда «зависла»

При скачивании без работающего прокси yt-dlp будет молча ждать таймаута (по умолчанию 300 секунд). Прервать — `Ctrl+C`, программа корректно завершится с сообщением «Прервано пользователем».

Чтобы увидеть, что происходит, добавьте `-v`:

```bash
docker compose run --rm mir python -m scripts.ingest_cli fetch "https://youtu.be/ID" -o data/output -v
```

## Если YouTube не скачивается

Сообщения yt-dlp «nsig extraction failed», «Falling back to generic n function search», «The page needs to be reloaded», «Signature extraction failed» не связаны ни с VPN, ни с длиной ролика: YouTube регулярно меняет защиту ссылок, и старые версии yt-dlp её больше не разбирают. С версии 2025.11.12 yt-dlp для этого нужен движок JavaScript.

Проще всего — из окна программы: ⚙ → «Компоненты» → «Обновить загрузчик YouTube…». Кнопка ставит свежий `yt-dlp[default]` (со скриптами `yt-dlp-ejs`) и Deno пакетом Python именно в тот Python, на котором работает программа, — в том числе во встроенный Python дистрибутива. После обновления программу нужно перезапустить.

Из консоли — обязательно тем же Python, что и программа. На компьютере их бывает несколько: `python` может оказаться 3.14, а `run` выбирает первый из `py -3.12`, `py -3.11`, … , где есть OpenCV (`run which` покажет какой). Обновить `python -m pip` не тот Python — частая ловушка: yt-dlp свежий, а программа видит старый.

```powershell
run which                                   # какой Python у программы
py -3.11 -m pip install -U "yt-dlp[default]"
py -3.11 -m yt_dlp --version                # 2025.11.12 или новее
winget install DenoLand.Deno
```

Сообщения об ошибке программы пишут команду уже с полным путём к нужному Python. Deno программа находит сама, даже если терминал открыт до установки. Что найдено — в окне: ⚙ → «Компоненты» → строка YouTube.

## Вариант 2: локальная установка

Нужны Python 3.10+ и FFmpeg в `PATH`; для роликов с YouTube — ещё движок JavaScript Deno (или Node.js 20+).

=== "Windows"

    ```powershell
    winget install Gyan.FFmpeg
    winget install DenoLand.Deno
    python -m venv .venv
    .venv\Scripts\activate
    pip install -e ".[dev,docs]"
    ```

=== "Linux"

    ```bash
    sudo apt install ffmpeg python3-venv
    curl -fsSL https://deno.land/install.sh | sh
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev,docs]"
    ```

Проверка:

```bash
pytest tests -q
python -m scripts.ingest_cli url "https://youtu.be/dQw4w9WgXcQ?t=42"
python -m scripts.ingest_cli fetch ./video.mp4 -o ./output
```

## Команды CLI

| Команда | Что делает |
|---|---|
| `url <ссылка>` | Разбор ссылки: площадка, нормализация, ключ кэша. Без сети |
| `probe <источник>` | Название, длительность, разрешение. Без скачивания |
| `fetch <источник>` | Скачать и подготовить видео с аудиодорожкой |
| `cache` | Показать состояние кэша |
| `cache --clear` | Очистить кэш |

Общие флаги: `-v` — подробный лог, `-q` — без прогресса, `--proxy` — прокси, `--no-cache` — игнорировать кэш.

## Настройка

Три способа, по возрастанию приоритета:

```bash
# 1. Файл ~/.mir/config.toml
[ingest]
proxy = "socks5://127.0.0.1:1080"
max_height = 720

# 2. Переменные окружения
export MIR_INGEST_PROXY="socks5://127.0.0.1:1080"

# 3. Аргументы командной строки
python -m scripts.ingest_cli fetch ... --proxy socks5://127.0.0.1:1080
```

Все параметры и обоснование значений — в разделе [Конфигурация](modules/config.md).

## Этап 3: разбор видеоряда

### Самопроверка без единого файла

```bash
python scripts/vision_cli.py demo
```

Собирает синтетический ролик из заранее известного списка нот, разбирает его и печатает метрики. Эталон точен по построению — ролик рисуется из него же.

В `build/vision_demo/` появятся две картинки: найденная клавиатура поверх кадра и сравнение эталона с результатом.

Условия варьируются: `--scheme dark`, `--scheme mono`, `--noise 6 --glow`, `--width 854 --height 480`, `--watermark "PIANO TUTORIAL"`.

### Разбор своего ролика

```bash
python scripts/vision_cli.py analyze video.mp4 --overlay layout.png --roll roll.png
python scripts/vision_cli.py analyze video.mp4 --csv notes.csv
```

Если разметка на `layout.png` съехала, дальше смотреть незачем — проблема в детекции клавиатуры, а не в трекинге.

### Нативное ядро (необязательно)

Проект работает и без него, только медленнее: `mir.vision.accel` переключается на numpy. Сборка ускоряет покадровый разбор в 27 раз.

```bash
run build
```

Команда сама найдёт нужный интерпретатор, поставит pybind11 и соберёт модуль. Вручную придётся указывать интерпретатор явно ключом `-DPython3_EXECUTABLE`, иначе CMake возьмёт первый Python из PATH и соберёт модуль, который не загрузится.

Ожидаемый ответ — `mir_core (C++)`. Если `numpy`, ядро не собралось или не найдено.

```bash
./core/build/mir_core_tests      # 16 проверок ядра
python scripts/bench_core.py     # таблица сравнения с numpy
```

## Этап 4: анализ звука

После обновления ветки один раз доустановите зависимости — добавились `librosa` и `soundfile`:

```bash
run python -m pip install -e ".[dev]"
```

### Самопроверка без единого файла

```bash
run audio demo
```

Собирает звук из известного списка нот и печатает ошибку темпа, точность атак и оценку рассинхрона двумя способами. Файл `build/audio_demo/beats.wav` — тот же звук со щелчками на найденных долях: послушайте его, это самая быстрая проверка темпа.

### Свой ролик без нейросети

```bash
run audio analyze video.mp4 --no-transcribe --clicks beats.wav
```

Атаки и темп за секунды. Щелчки в `beats.wav` должны идти вместе с музыкой, высокий — на сильную долю.

### Нейросетевая транскрипция

```bash
run audio-setup                  # PyTorch для процессора, библиотека, веса 172 МБ
run audio-setup cuda             # то же для видеокарты NVIDIA
run audio doctor                 # что установлено и на чём будет считать
run audio analyze video.mp4 --seconds 30 --csv audio_notes.csv
```

### Ролик по ссылке

Все команды этапов 3 и 4 принимают ссылку вместо файла. Ролик скачивается один раз в кэш, дальше берётся оттуда:

```bash
run audio analyze "https://youtu.be/ID" --no-transcribe --clicks beats.wav
run audio analyze "https://youtu.be/ID" --csv audio_notes.csv
run analyze "https://youtu.be/ID" --csv video_notes.csv
run audio sync "https://youtu.be/ID" --video-csv video_notes.csv --audio-csv audio_notes.csv
```

### Рассинхрон звука и картинки

```bash
run analyze video.mp4 --csv video_notes.csv
run audio sync video.mp4 --video-csv video_notes.csv --audio-csv audio_notes.csv
```

## Этап 5: слияние каналов

Из нот видео и нот звука собирается один список; по каждой ноте записано, почему она принята или отброшена. Подробно — `mir/fusion/README.md`.

### Самопроверка без единого файла

```bash
run ablation
```

Семь сценариев с известным ответом: каналы испорчены ошибками тех видов, что найдены на настоящих роликах. В каждом F1 слияния не ниже лучшего из каналов (NF-10).

### Свой ролик

```bash
run analyze video.mp4 --csv video_notes.csv
run audio analyze video.mp4 --csv audio_notes.csv
run fuse --video-csv video_notes.csv --audio-csv audio_notes.csv --midi fused.mid --roll fused.png
```

Или одной командой — каналы, для которых файла ещё нет, будут разобраны и сохранены:

```bash
run fuse video.mp4 --video-csv video_notes.csv --audio-csv audio_notes.csv --midi fused.mid
```

Что проверять:

* в сводке — «звук подтверждает … нот видео»: на исправном ролике больше 90 %;
* `fused.mid` — открыть любым плеером и сравнить с роликом на слух. Это исполнительский MIDI: ноты как сыграны, без тактов;
* `fused.png` — зелёным ноты, подтверждённые обоими каналами; синим — только видео; оранжевым — принятые из звука; серым — отброшенные.

## Этап 7: приложение

Окно на Qt с тем же конвейером внутри (устройство — `app/README.md`, экраны — [«Интерфейс приложения»](ui.md)).

### Сборка и запуск (Windows)

Один раз — Qt (около 1 ГБ, в папку `.qt` проекта, без учётной записи Qt):

```bash
run app-setup
```

Затем сборка и запуск:

```bash
run app-build
run app
run app "https://www.youtube.com/watch?v=4Tr0otuiQuU"
```

Нужна Visual Studio 2022 с компонентом C++ — та же, что для `run build`.

### Без окна

```bash
run transcribe "https://www.youtube.com/watch?v=4Tr0otuiQuU" --out output
```

Весь конвейер в консоли: прогресс по этапам, сводка и файлы в `output`.

### Дистрибутив

```bash
run app-dist
```

Папка `dist\MIR` с программой, встроенным Python и FFmpeg; с Inno Setup 6.3+ (`winget install JRSoftware.InnoSetup`) — ещё и установщик `dist\MIR-setup-0.7.1.exe`. После сборки дистрибутив сам проверяется в окружении без Python и FFmpeg системы.

## Проверка качества кода

```bash
ruff check mir tests scripts     # линтер
ruff format mir tests scripts    # форматирование
mypy mir scripts tests           # типизация в строгом режиме (NF-16)
pytest --cov=mir                 # покрытие тестами (NF-17)
```

Эти же проверки выполняет GitHub Actions при каждом коммите.

## Сборка документации

```bash
mkdocs serve     # локальный просмотр на http://127.0.0.1:8000
mkdocs build     # статический сайт в site/
```

Справочник API генерируется из docstrings при каждой сборке, поэтому не может разойтись с кодом.

## Что проверять при приёмке этапа 2

| Требование | Как проверить |
|---|---|
| F-01 загрузка по ссылке YouTube | `fetch "https://youtu.be/ID" --proxy ...` |
| F-02 локальный файл | `fetch ./video.mp4` |
| F-03 прокси | `--proxy socks5://...` или `MIR_INGEST_PROXY` |
| F-04 VK Видео и Rutube | `fetch "https://rutube.ru/video/ID/"` |
| F-05 кэш | Повторный `fetch` той же ссылки идёт мгновенно |
| F-35 понятные ошибки | `fetch ./missing.mp4` → «Файл не найден», без traceback |
| NF-16 типизация | `mypy mir` → «Success» |
| NF-18 без магических чисел | Все пороги в `config/default.toml` |
| NF-19 логирование | `-v` показывает лог, `print` в модулях не используется |

## Что проверять при приёмке этапа 3

| Требование | Как проверить |
|---|---|
| F-06 автодетекция клавиатуры | `vision_cli.py demo` → диапазон 36..96 без настройки |
| F-07 обрезанная клавиатура | `test_cropped_keyboard_keeps_absolute_pitch`: диапазон 53..72 восстановлен точно |
| F-08 трекинг нот | `vision_cli.py demo` → F1 = 1.000 |
| NF-09 разделение рук | тот же вывод, строка «рука 16/16» |
| F-12 автокалибровка | `demo --scheme dark` и `--scheme mono` работают без правки настроек |
| NF-01 скорость | `bench_core.py`: 0.8 с против 21.2 с на четырёхминутном ролике |
| NF-16 типизация | `mypy mir scripts tests` → «Success» |
| NF-18 без магических чисел | Пороги трекинга в `config/default.toml`, пояснения — рядом |

## Что проверять при приёмке этапа 4

| Требование | Как проверить |
|---|---|
| F-09 распознавание по звуку | `run audio analyze video.mp4` → ноты с `source=AUDIO`; механика — `test_streaming_matches_original_library` |
| F-11 рассинхрон | `run audio demo` → сдвиг найден; `test_av_sync.py` на собранном ролике mp4/AAC |
| F-13 педаль | строка «педаль N раз» в выводе `analyze` |
| F-14 темп | `run audio demo` → ошибка в пределах NF-08 |
| F-31 ручной темп | `analyze --bpm 72` → ровно 72.0 BPM |
| F-35 понятные ошибки | `analyze` без PyTorch → инструкция по установке, без traceback |
| NF-02 скорость на CPU | строка «× реального времени» в выводе `analyze` |
| NF-08 ошибка темпа ≤ 2 % | `test_metronome_exact`, `test_music_within_nf08` |
| NF-12 без GPU | `run audio doctor` → `cpu` |
| NF-14 веса отдельно | веса в `~/.mir_cache/models`, в репозитории и дистрибутиве их нет |
| NF-18 без магических чисел | `[audio]` и `[fusion]` в `config/default.toml`, обоснования — в `config/README.md` |

## Что проверять при приёмке этапа 5 (слияние, #30)

| Требование | Как проверить |
|---|---|
| F-10 слияние с взаимной проверкой | `run fuse …` → сводка: оба канала, только видео, только звук, отброшено — с причинами |
| F-11 рассинхрон по ходу ролика | строка «рассинхрон … по ходу ролика от … до …»; `test_slow_drift_is_tracked`, `test_step_is_tracked` |
| NF-10 не хуже лучшего канала | `run ablation` → «NF-10 выполнено»; `test_fusion_ablation.py` |
| обрезанная клавиатура: октава по звуку | `test_octave_error_of_cropped_keyboard_is_corrected` |
| ненадёжное видео не портит звук | `test_unreliable_video_gives_way_to_audio` |
| NF-03 пересборка ≤ 5 с | слияние ролика на 2700 нот — 0.1 с |
| NF-18 без магических чисел | `[fusion]` в `config/default.toml`, обоснования с замерами — в `config/README.md` |

## Что проверять при приёмке этапа 7 (приложение, #40–#45)

| Требование | Как проверить |
|---|---|
| F-29 сценарий в три шага | `run app` → вставить ссылку → «Распознать ноты» → ноты в окне; `test_main_window` |
| F-30 прогресс по этапам | четыре строки прогресса во время разбора; `test_stage_panel` |
| F-31, F-32 поправки и пересборка | справа: темп, тональность, размер, квантизация → «Пересобрать ноты» за секунды; `test_pipeline.py`, `test_main_window` |
| F-33 предпросмотр | страницы PDF в окне, масштаб, «По ширине»; `test_pdf_preview` |
| F-34 достоверность | «Совпадение каналов» с цветом в правой панели |
| F-35 понятные ошибки | неверная ссылка → плашка с объяснением, подробности — в журнале; `test_python_bridge` |
| F-27, F-28 русский интерфейс и терминология | ⚙ → язык и названия нот; `test_app_translations.py`, `test_terminology` |
| NF-13 без Python и компилятора | `run app-dist` → самопроверка дистрибутива; установщик — в артефактах CI |

## Известные ограничения

- Прямые трансляции не поддерживаются — нужна опубликованная запись.
- Видео без звуковой дорожки отклоняется: аудиоканал обязателен для сверки.
- Плейлисты не разворачиваются: нужна ссылка на конкретный ролик.
- Съёмка клавиатуры под углом не компенсируется: детектор откажется работать, а не выдаст мусор.
- При сильно обрезанной клавиатуре октава по видео определяется неоднозначно — её исправляет слияние со звуком.
- Точность итога слияния на настоящих роликах не измерена: для этого нужны ролики с эталоном (`docs/known-issues.md`, Д-04).
- Одноцветная схема не позволяет разделить руки; ноты при этом находятся полностью.
