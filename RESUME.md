# Состояние на 29.12.2026 — точка возобновления

## Где остановились
Последний коммит `12a9d3e`, поверх него — **`--preset two`** (не закоммичено), **571 тест** проходит.
Проверено на `testdata/track2.mp3` (96.77 BPM, G# minor, с вокалом) и `testdata/sample.mp3` (88.24 BPM, C major, инструментал).
Оба файла в `.gitignore`.

## Что работает
- `stemscribe stems FILE` — 4 или 6 стемов (модели `htdemucs` / `htdemucs_ft` / `htdemucs_6s`) + `instrumental.wav`, кэш по sha256.
- `stemscribe analyze FILE` — BPM (медиана и среднее), размер, тональность Krumhansl, `meta.json`.
- `stemscribe midi FILE` / `run FILE` — multitrack `.mid`, **карта темпа** по тактам (дрейф сетки 5 мс вместо 876), `--markers`.
- Потоки: по умолчанию все ядра; ограничить — `STEMSCRIBE_THREADS=2`.

## Пресеты (главное для продолжения)
- `--preset full` (по умолчанию) — other делится k-means на chords/lead/pad.
- `--preset simple` — other одной дорожкой, 4 дорожки в файле.
- `--preset two` — other ровно на две дорожки по медианной длительности (other.long / other.short), обе с максимальной чисткой (2.0 / strict / strict), k-means не запускается; гитара строже (play_speed 1.5, drop_short strict, лад strict) и **делится по вертикали** на `guitar.rhythm` / `guitar.lead`; bass и drums как в таблице. 6 дорожек (5, если у гитары нашёлся один источник). Диапазон инструмента (`pitch_range` политики) режет гармоники во всех пресетах: guitar E2–E6, bass E1–C4, piano A0–C8, other без ограничения.
  Порог = медиана длительности other после нормализации, но до удаления коротких (`median_s` меряется перед DROP-SHORT); короткая половина растягивается до минимальной ноты +20 %, не выше 250 мс.
  Деление гитары по вертикали: аккорд = пересечение интервалов звучания + длительности в пределах ±35 % от короткой (`GuitarSplitSettings.duration_tolerance`); совпадение атак ±30 мс — только сила связи. Сглаживание ±0.75 с по доле нот, под которыми звучит другая нота в момент атаки (≥70 % → всё окно в ритм). Исключение — верхний голос стека, если он длиннее медианы стема ×1.5. Обе дорожки — политика гитары как есть и GM 27; блок `guitar_split` в `humanize.json`.

## Пост-процессинг
Порядок: MERGE → MIN_GAP+MOTOR → KEY FILTER → DEBRIS → LEGATO → MIN_DUR → DROP-SHORT → SPLIT → ALIGN → QUANTIZE → LEGATO-TOUCH.
- Потолок моторики 125 мс (склейка безусловно), защита тремоло (3+ с шагом ±10 мс).
- Склейка по velocity: |Δvel| ≤ 12 — разрыв модели; ≥ 28 — реальный повтор.
- Политики на стем (`config.DEFAULT_STEM_POLICIES`): other/pad — 2.0/strict/strict, guitar и piano — normal/safe/safe, bass — slow/safe/strict, drums — без политик.
- Аккорды НЕ выравниваются по длительности (живая деталь, решение владельца).
- `--drop-short {off,safe,strict}` (по умолчанию safe): удаление коротких с защитой перкуссии, тремоло и аккордов.

## Результаты на track2 (6s, разные режимы)
| режим | дорожек | нот | что получилось |
|---|---|---|---|
| full (weights) | 6 | 1543 | other → chords 314 / lead 130 / pad 200; pad 100% ≥ 250 мс |
| simple | 4 | 1590 | other одной дорожкой 679, guitar 225, bass 148, drums 538 |
| two | 5 | 1529 | other → long 361 / short 283 (порог 306.57 мс), guitar 219, bass 145, drums 521 |

## Что дальше (после перезагрузки)
1. Отдать `out_preset_two/track2/midi/track2.mid` владельцу на слух (5 дорожек: bass, other.long, other.short, guitar, drums).
2. Проверить `--split-basis median` на других стемах (piano в 4-стемовой модели) и решить, нужен ли пресету `three`.
3. **M7 GUI** (PySide6, ~200 МБ — нужно согласование).
4. **M8 сборка** PyInstaller + тест на чистой Windows.
5. **M9 тест-набор**: больше песен, метрики.

## Ограничения
- Вокал не транскрибируется (владелец поёт сам).
- Анализ не кэшируется (45–50 с).
- Модуляции тональности не сегментируются.
- Первая сильная доля не на tick 0 (45 мс sample / 157 мс track2) — в DAW лечится стартовым маркером.
- **htdemucs_6s на CPU не бит-репродуцируем**: два одинаковых прогона дают разные стемы (пиано −48.8 против −53.9 дБ). Сравнивать конфигурации только на одних и тех же стемах.
- Рекурсивное разделение остатка не работает (проверено: второй проход даёт drums −69 дБ, bass −80 дБ, только шум).

## Среда
venv: `/opt/data/venvs/stemscribe/bin/python` (Python 3.12.16, torch 2.9.1+cpu, demucs 4.1.0, librosa, beat-this,
basic-pitch через ONNX, transkun 2.0.1, pretty_midi, mido, pytest, onnxruntime, mir_eval, resampy).
Кэш uv: `/opt/data/cache/uv-cache`. Веса demucs: HF-кэш, `htdemucs_ft` 336 МБ скачан.
