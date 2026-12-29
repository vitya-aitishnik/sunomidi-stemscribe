# Состояние на 29.12.2026, 12:30 — точка возобновления

## Где остановились
M0–M6 + пост-процессинг закрыты. Последний коммит `14885d3`, дерево чистое, **413 тестов** проходят.
Проверено на двух треках: `testdata/sample.mp3` (88.24 BPM, C major, инструментал) и `testdata/track2.mp3`
(96.77 BPM, G# minor, с вокалом). Оба в git не попадают.

## Что работает
- `stemscribe stems FILE` — 4 стема + `instrumental.wav` (минусовка), кэш по sha256, повтор — 1 с.
- `stemscribe analyze FILE` — BPM (медиана и среднее), размер, тональность Krumhansl, `meta.json`.
- `stemscribe midi FILE` / `run FILE` — multitrack `.mid`: bass (канал 1, program 33), other (канал 2, program 25),
  drums (канал 10, GM 36/38/42), **карта темпа** (set_tempo на каждый такт), `--markers` (маркер на такт).
- Потоки ограничены двумя (`STEMSCRIBE_THREADS`), чтобы ноутбук не грелся.

## Пост-процессинг (главная ценность, все пороги зависят от BPM)
Порядок стадий: MERGE → MIN_GAP+MOTOR → KEY FILTER → DEBRIS → LEGATO → MIN_DUR → ALIGN → QUANTIZE → LEGATO-TOUCH.
- **Потолок моторики 125 мс**: две атаки одной высоты ближе — склейка безусловно (человек так не играет);
  исключение — тремоло (серия 3+ с шагом ±10 мс).
- **Склейка по velocity**: |Δvel| ≤ 12 — разрыв модели, склеиваем; ≥ 28 — реальный повтор, оставляем.
- **Профиль игры** `--play-speed {slow,normal,fast|<число>}`: множитель 1.25 / 1.0 / 0.8 к min_duration,
  legato и merge. min_gap и motor_floor НЕ масштабируются (физика рук).
- **Перкуссия** `--quantize-percussion {kick_snare,all,off}` (по умолчанию kick_snare): бочка и снейр к сетке,
  хэты и тарелки не трогаются — они несут грув (медиана +19.9…30.4 мс от сетки).
- **Key filter** `--key-filter {off,safe,strict}`: safe убирает только короткие и тихие ноты вне лада
  (гамма расширена блюзовыми ступенями), при confidence < 0.6 не фильтрует.
- **Политики на стем** `--stem-policies {on,off}` (по умолчанию on): у каждого инструмента свои
  play_speed/drop_short/key_filter/split_basis (`config.DEFAULT_STEM_POLICIES`; None = глобальное значение).
  other/other.pad/pad — 2.0/strict/strict/weights, guitar и piano — normal/safe/safe, bass — slow/safe/strict,
  drums — без политик. Явный флаг сильнее политики; эффективные настройки каждого стема — блок
  `stem_policies` в `midi/humanize.json`.
- **Аккорды НЕ выравниваются** по длительности: разная длина нот внутри аккорда — живая деталь (решение владельца).

## Результаты на треках (профиль slow)
| трек | нот | рваных пар | короче 1/16 | дрейф сетки (медиана/макс) |
|---|---|---|---|---|
| track2 | 1518 | 0.1 % | 18.5 % | 5 / 25 мс |
| sample | 1368 | 0.0 % | 8.3 % | 5 / 20 мс |

## Что дальше
- **Разделение other** на guitar/piano через `htdemucs_6s` — чтобы не было «в акустике всё собралось».
- **M7 GUI** (PySide6, ~200 МБ — нужно согласование владельца).
- **M8 сборка** PyInstaller + тест на чистой Windows.
- **M9 тест-набор**: больше песен, метрики.

## Ограничения
- Вокал не транскрибируется (владелец поёт сам), используется только как «то, что вычитаем».
- Анализ не кэшируется (45–50 с на прогон).
- Модуляции тональности не сегментируются — один ответ на трек.
- Первая сильная доля не на tick 0: сдвиг 45 мс (sample) / 157 мс (track2), в DAW лечится стартовым маркером.

## Среда
venv: `/opt/data/venvs/stemscribe/bin/python` (Python 3.12.16, torch 2.9.1+cpu, demucs, librosa,
beat-this, basic-pitch через ONNX, pretty_midi, mido, pytest, onnxruntime, mir_eval, resampy).
Кэш uv: `/opt/data/cache/uv-cache` (дефолтный принадлежал root — не использовать).
Тестовое аудио: `testdata/sample.mp3`, `testdata/track2.mp3` (в .gitignore, в репозиторий не попадают).
