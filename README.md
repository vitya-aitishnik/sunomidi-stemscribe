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
| M4 | мелодические стемы → MIDI | ✅ готово |
| M5 | velocity, конфликты, гармоники | ✅ готово |
| M6 | экспорт `song.mid` + `meta.json` | ✅ готово |
| M7 | GUI (PySide6) | ⬜ не начато |
| M8 | сборка PyInstaller | ⬜ не начато |
| M9 | тест-набор и метрики | ⬜ не начато |

M0–M6 готовы: `stemscribe stems` реально разделяет микс через `demucs.api` и кэширует
результат по sha256 файла, `stemscribe analyze` считает темп, сетку долей, размер и
тональность по полному миксу (`beat_this final0` с `dbn=False` + `chroma_cens` и профили
Крумхансля) и пишет `meta.json` с длительностью и sha256 входа, а `stemscribe drums`
разбирает drums-стем на удары и пишет `midi/drums.mid`: onset-детекция
(`librosa.onset.onset_detect` с `backtrack`), классификация kick/snare/hihat по энергии в
полосах и спектральному центроиду, velocity из пика атаки по перцентилям песни, GM-карта
36/38/42. Модели дробления барабанов не используются — обоснование в
`docs/model-notes.md` §6, алгоритм и замеры в `docs/drums.md`. `stemscribe melodic`
транскрибирует мелодические стемы через basic-pitch (ONNX) и пишет `midi/<stem>.mid`:
бас — одной линией (не более одной ноты одновременно, регистр E1–C4, ноты выше C4
помечаются флагом, а не удаляются), other/piano/guitar — полифонически, velocity из
амплитуды модели по перцентилям песни, ноты короче 50 мс отбрасываются. Стем, в котором
нет музыки (RMS < −45 дБ или пик < 0.02 — пороги `Settings.gate`), пропускается до
запуска модели: 6-источниковая модель всегда отдаёт `piano` и `guitar`, и в миксе без
пианино `piano` приходит цифровой тишиной. Причина пропуска пишется в `skipped_stems`
sidecar'ов, пустая MIDI-дорожка не создаётся. **Вокал не
транскрибируется** — владелец поёт сам. Рядом с каждым `.mid` лежит `<stem>.notes.json`
с флагами, confidence и сырой амплитудой нот; алгоритм и замеры — `docs/melodic.md`.
`stemscribe refine` — этап M5: энергия в полосе каждой ноты измеряется по аудио стема
(FFT 8192 в окне 50 мс после атаки), ноты без энергии в своём стеме, дубли между стемами
и гармонические призраки отбрасываются с причиной, velocity калибруется по перцентилям
песни отдельно для каждого стема, confidence пишется в sidecar. Счёт «до/после» —
в `midi/refine.json`; алгоритм и замеры — `docs/velocity.md`.
`stemscribe midi` и `stemscribe run` доводят работу до одного файла: все стемы
собираются в multitrack `midi/<song>.mid` — бас на канале 1 с program 33 (Electric Bass
finger), guitar — program 27 (Electric Guitar clean), piano — 0 (Acoustic Grand),
прочие мелодические стемы на следующих свободных каналах со своими
GM-программами, барабаны на канале 10 с GM-картой; имя дорожки = имя стема, velocity —
как её посчитал M5 (без пересчёта), длительности нот из транскрипции, темп и размер из
анализа. `meta.json` не пересоздаётся: к полезной нагрузке M2 (`analysis_payload`)
добавляется блок `export` с путём файла, списком дорожек и числом нот по стемам, а
отдельные `<stem>.mid` остаются на месте. По флагу `--markers` в файл пишется по маркеру
на первую долю каждого такта. Замер на `testdata/sample.mp3` (2:43, 88.24 BPM, 4/4):
60 с прогона, 2254 ноты на 3 дорожках — bass 198 нот E1–C4 (velocity 30/99/127),
other 1701, drums 355; файл 14 КБ.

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

`basic-pitch` на Python 3.12 ставится только в обход метаданных: он требует
`tensorflow<2.15.1`, а колёс под cp312 нет. Рабочая команда — модель поедет на ONNX:

```bash
pip install basic-pitch --no-deps && pip install onnxruntime resampy mir_eval scikit-learn
```

## Использование

```bash
stemscribe run song.mp3 --out out --device cpu --jobs 4   # весь пайплайн
stemscribe analyze song.wav                              # BPM, сетка, тональность
stemscribe stems song.mp3 --force                        # только разделение
stemscribe drums song.mp3                                # барабаны → midi/drums.mid
stemscribe melodic song.mp3                              # бас и other → midi/<stem>.mid
stemscribe refine song.mp3                               # M5: velocity, дубли, гармоники
stemscribe midi song.mp3                                 # стемы + multitrack MIDI + meta.json
stemscribe run song.mp3 --markers                       # то же + маркер на каждый такт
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
│                     + <stem>.notes.json (флаги, confidence, energy и причина каждой ноты)
│                     + refine.json (счёт M5: сколько нот до и после, по каким причинам)
└── meta.json         BPM, beat grid, downbeats, размер, тональность, confidence нот
```

### Пресеты (`--preset {full,simple,two}`, по умолчанию `full`)

Готовая комбинация настроек, чтобы не собирать её из трёх флагов каждый раз:

| Пресет | Что делает | Дорожек |
|---|---|---|
| `full` | текущее поведение: `other` делится по весам на `chords`/`lead`/`pad` | 6–9 |
| `simple` | four-track: деление выключено у всех стемов (как `--split-basis off`), политики на стем остаются включёнными | 4 |
| `two` | five-track: `other` ровно двумя дорожками по медианной длине (`other.long`/`other.short`), обе — самый строгий фильтр; `guitar` строже; `bass` и `drums` как в таблице | 5 |

`simple` — проверенная вручную комбинация владельца: `other` идёт одной дорожкой со
строгим профилем, `guitar` мягко, `bass` средне, `drums` без политик. Пресет **не
трогает** `--play-speed`, `--drop-short`, `--key-filter` и квантование — только
выключает деление. `--preset simple --split-basis weights` (и `--split-duration`) —
ошибка аргументов с подсказкой.

`two` — второй заход владельца по слуху: «для гитары чуть строже, а для other ровно
2 дорожки: одна строжайшая и длинные ноты, вторая короткие ноты и тоже строгая». Он
переписывает две строки таблицы политик (`config.preset_stem_policies`):

| Стем при `two` | play_speed | drop_short | key_filter | split_basis |
|---|---|---|---|---|
| `other` | `2.0` | `strict` | `strict` | `median` |
| `guitar` | `1.5` | `strict` | `strict` | — |
| `bass`, `piano`, `drums` | как обычной таблицей | | | |

`median` — новое значение `--split-basis`: k-means не запускается вообще, порог —
**медиана длительности нот стема после нормализации, но до удаления коротких**, выше
порога — `<стем>.long`, ниже — `<стем>.short`. Короткая половина растягивается до
минимальной длительности стема +20 % (`split_short_min_share`), но не выше 250 мс
(`split_short_min_max_s`): обрубок становится нотой, а не исчезает, и ничего не
удаляется (в плотном пассаже нота сохраняет сыгранную длину — общее правило MIN_DUR).
Порог, число нот в каждой половине, медианы половин и применённые настройки — в блоке
`split` файла `midi/humanize.json`. Выбранный пресет пишется блоком `preset` в
`meta.json` и `midi/humanize.json`.

`simple` и `two` несовместимы с `--split-basis` и `--split-duration` — это ошибка
аргументов с подсказкой; явные `--play-speed`/`--drop-short`/`--key-filter` сильнее
пресета.

### Политики на стем (`--stem-policies`, по умолчанию `on`)

Одна настройка на всю песню неверна: `other` — это пэды, и всё, что там не читается
как длинная чистая нота, — мусор модели, а гитара играет мелизмы нарочно. Поэтому у
каждого инструмента своя политика четырёх настроек (`config.DEFAULT_STEM_POLICIES`),
каждое поле опционально, `None` = взять глобальное значение:

| Стем | play_speed | drop_short | key_filter | split_basis |
|---|---|---|---|---|
| `other`, `other.pad`, `pad` | `2.0` (самый широкий кламп) | `strict` | `strict` | `weights` |
| `guitar` | `normal` | `safe` | `safe` | — |
| `piano` | `normal` | `safe` | `safe` | — |
| `bass` | `slow` | `safe` | `strict` | — |
| `drums` | — | — | — | — (политик нет) |

Пятое поле политики — `pitch_range`: физический регистр инструмента в MIDI, а не
настройка строгости. `guitar` — E2–E6 (40–88), `bass` — E1–C4 (28–60), `piano` —
A0–C8 (21–108), `other` — без ограничения (синт может быть любым). Нота вне
диапазона — это гармоника, которую basic-pitch принял за основную (E7 на гитаре =
2637 Гц, на грифе недостижимо), поэтому стадия помечает её `rejected` с причиной
`out_of_range` и не экспортирует; счёт и список — блок `pitch_range` в
`midi/humanize.json` (`ranges` по стемам, `removed_total`, `per_stem`, `removed`).
Фильтр работает во всех пресетах, потому что это физика инструмента, а не строгость.

Политика применяется к стему по точному имени, затем по базе (`guitar.lead` →
`guitar`). Явный флаг (`--play-speed`, `--drop-short`, `--key-filter`,
`--split-basis`) сильнее политики. `--stem-policies off` возвращает один глобальный
набор настроек на все стемы. Эффективные настройки каждого стема — блок
`stem_policies` в `midi/humanize.json`: имя политики, четыре настройки, получившиеся
из них миллисекунды и пометка `overridden` / `overridden_fields`, если поле забрал
флаг.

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
├── cli.py              argparse: analyze / stems / drums / melodic / refine / midi / run
├── config.py           dataclass Settings: модели, пороги velocity, параметры барабанов
├── pipeline.py         оркестратор: порядок шагов, прогресс, отчёт
├── separation.py       M1: demucs → стемы (+ хук на дробление барабанов)
├── rhythm.py           M2: BPM, beat grid, downbeats, тональность
├── drums.py            M3: drums-стем → удары kick/snare/hihat → drums.mid
├── melodic.py          M4: melodic-стемы → basic-pitch → правила → <stem>.mid
├── transcription.py    M3/M4: диспетчер по стемам, стемы → NoteEvent
├── velocity.py         M5: energy в полосе, дубли, гармоники, velocity, confidence
├── export.py           M6: MIDI + meta.json
└── errors.py           StemscribeError / NotImplementedStep
tests/
├── conftest.py         делает пакет импортируемым без установки
├── test_cli.py         справка, разбор аргументов, коды возврата
├── test_config.py      настройки, пути, meta.json, версия
├── test_drums.py       M3: классификация, velocity, синтетические удары, MIDI
├── test_export.py      M6: каналы, программы, темп, размер, маркеры, meta.json, перезапись
├── test_melodic.py     M4: короткие ноты, регистр, монофония, velocity, MIDI, sidecar
├── test_rhythm.py      M2: темп, размер, тональность, meta.json (мок beat_this)
├── test_separation.py  M1: стемы, кэш, прогресс, ошибки (мок demucs)
└── test_velocity.py    M5: энергия в полосе, кривая velocity, дубли, призраки, confidence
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
