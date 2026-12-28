# stemscribe

mp3/wav → стемы → MIDI на каждый стем + `meta.json` с BPM, сеткой долей, размером и тональностью.

Windows-приложение для локальной работы: без облака, без загрузки треков куда-либо.
Ядро — Python + PyTorch, GUI — PySide6. Полный план и обоснования решений: [PLAN.md](PLAN.md).

Главная ценность не в «ещё одном audio-to-MIDI», а в **честной velocity** и в **отсутствии лишних нот**:
velocity считается по энергии в момент атаки в полосе инструмента и калибруется по перцентилям песни,
а дубли между стемами и гармонические призраки отбрасываются с записанной причиной.

## Статус

| Этап | Что делает | Состояние |
|---|---|---|
| M0 | каркас: пакет, CLI, конфиг, тесты | ✅ готово |
| M1 | разделение микса (demucs) | ✅ готово |
| M2 | BPM, сетка, downbeats, тональность | ✅ готово |
| M3 | барабаны → MIDI | ✅ готово |
| M4 | мелодические стемы → MIDI | ⬜ заглушка |
| M5 | velocity, конфликты, гармоники | ⬜ заглушка |
| M6 | экспорт `song.mid` + `meta.json` | ⬜ заглушка |
| M7 | GUI (PySide6) | ⬜ не начато |
| M8 | сборка PyInstaller | ⬜ не начато |
| M9 | тест-набор и метрики | ⬜ не начато |

M0–M3 готовы: `stemscribe stems` реально разделяет микс через `demucs.api` и кэширует
результат по sha256 файла, `stemscribe analyze` считает темп, сетку долей, размер и
тональность по полному миксу (`beat_this final0` с `dbn=False` + `chroma_cens` и профили
Крумхансля) и пишет `meta.json` с длительностью и sha256 входа, а `stemscribe drums`
разбирает drums-стем на удары и пишет `midi/drums.mid`: onset-детекция
(`librosa.onset.onset_detect` с `backtrack`), классификация kick/snare/hihat по энергии в
полосах и спектральному центроиду, velocity из пика атаки по перцентилям песни, GM-карта
36/38/42. Модели дробления барабанов не используются — обоснование в
`docs/model-notes.md` §6, алгоритм и замеры в `docs/drums.md`. Остальные шаги (M4–M6)
пока поднимают `NotImplementedStep`: `stemscribe run` доводит работу до стемов, анализа и
барабанов, печатает их и называет этап, на котором появится следующий шаг, завершаясь
кодом `3`.

## Установка

Ядро (CLI, конфиг) не требует зависимостей и запускается на голом Python 3.12+:

```bash
python -m stemscribe --help          # из корня репозитория
```

Полная установка (когда понадобятся модели):

```bash
python -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -e ".[dev]"              # только разработка
pip install -e ".[all]"              # torch, demucs, basic-pitch, librosa, PySide6
```

Python 3.12 (или 3.13). Python 3.14 не использовать: колёса torch под него могут отсутствовать.
`ffmpeg` нужен для декодирования mp3; в поставку для Windows кладётся бинарником.

## Использование

```bash
stemscribe run song.mp3 --out out --device cpu --jobs 4   # весь пайплайн
stemscribe analyze song.wav                              # BPM, сетка, тональность
stemscribe stems song.mp3 --force                        # только разделение
stemscribe drums song.mp3                                # барабаны → midi/drums.mid
stemscribe midi song.mp3                                 # стемы + MIDI + meta.json
```

Общие опции (для всех подкоманд):

| Опция | Значение |
|---|---|
| `--out DIR` | каталог результатов, по умолчанию `./out` |
| `--device {auto,cpu,cuda,mps}` | устройство вычислений, по умолчанию `auto` |
| `--jobs N` | число параллельных задач, по умолчанию `1` |
| `--model {htdemucs,htdemucs_ft,htdemucs_6s}` | модель разделения, по умолчанию `htdemucs_ft` |
| `--segment SEC` | длина фрагмента demucs; меньше — меньше пик RAM при ошибке памяти |
| `--force` | игнорировать кэш и пересчитать шаги |
| `-v`, `-vv` | подробный вывод, `-v` печатает итоговые настройки |

Структура результата на песню:

```
out/<song>/
├── stems/<model>/    drums.wav, bass.wav, other.wav, vocals.wav
│                     + instrumental.wav (всё, кроме vocals — минусовка)
│                     + manifest.json (sha256 входа, модель, samplerate, размеры)
├── midi/             song.mid (multitrack) и <stem>.mid
└── meta.json         BPM, beat grid, downbeats, размер, тональность, confidence нот
```

Стемы кэшируются по sha256 входного файла и имени модели: повторный запуск той же
песни с той же моделью не считает ничего и возвращает файлы из кэша (~1 с).
`instrumental.wav` — сумма всех стемов, кроме `vocals`; пишется тем же прогоном.

Коды возврата: `0` — успех, `1` — ошибка выполнения, `2` — ошибка аргументов,
`3` — шаг ещё не реализован, `130` — прерывание с клавиатуры.

## Структура

```
stemscribe/
├── __init__.py         версия пакета
├── __main__.py         вход для `python -m stemscribe`
├── cli.py              argparse: analyze / stems / drums / midi / run
├── config.py           dataclass Settings: модели, пороги velocity, параметры барабанов
├── pipeline.py         оркестратор: порядок шагов, прогресс, отчёт
├── separation.py       M1: demucs → стемы (+ хук на дробление барабанов)
├── rhythm.py           M2: BPM, beat grid, downbeats, тональность
├── drums.py            M3: drums-стем → удары kick/snare/hihat → drums.mid
├── transcription.py    M3/M4: диспетчер по стемам, стемы → NoteEvent
├── velocity.py         M5: velocity по перцентилям, конфликты, гармоники
├── export.py           M6: MIDI + meta.json
└── errors.py           StemscribeError / NotImplementedStep
tests/
├── conftest.py         делает пакет импортируемым без установки
├── test_cli.py         справка, разбор аргументов, коды возврата
├── test_config.py      настройки, пути, meta.json, версия
├── test_drums.py       M3: классификация, velocity, синтетические удары, MIDI
├── test_rhythm.py      M2: темп, размер, тональность, meta.json (мок beat_this)
└── test_separation.py  M1: стемы, кэш, прогресс, ошибки (мок demucs)
```

Раскладка плоская (`stemscribe/` в корне), а не `src/`, чтобы `python -m stemscribe --help`
работал сразу после клонирования, без установки пакета.

Тяжёлые импорты (`torch`, `demucs`, `librosa`) допускаются только **внутри функций** —
модульный импорт должен оставаться дешёвым, иначе ломается справка и быстрый старт GUI.

## Разработка

```bash
pytest                    # тесты не требуют torch и ffmpeg
ruff check . && ruff format --check .
```

## Лицензия

MIT, см. [LICENSE](LICENSE). Copyright (c) 2026 Ilia.
