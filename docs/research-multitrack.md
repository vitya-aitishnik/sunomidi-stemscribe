# Multitrack transcription: что есть в 2024–2026 и что реально на CPU

Исследование от 29.12.2026. Только веб-источники (GitHub API, HF API, arXiv, README/код).
Ничего не устанавливалось и не скачивалось. Где данных нет — написано «не нашёл».
Все цифры ниже — из первоисточников; мои оценки помечены «оценка».

Связанные документы: `docs/problem-statement.md`, `docs/model-notes.md` (там уже зафиксированы лицензии demucs/basic-pitch/YourMT3 — здесь не дублирую, только то, что нужно для решений).

---

## 1. YourMT3 / YourMT3+

| | |
|---|---|
| Репозиторий | https://github.com/mimbres/YourMT3 (код), https://huggingface.co/spaces/mimbres/YourMT3 (веса + инференс) |
| Статус | **не активен с 2024-11-29** (последний push; `archived: false`, 267★). README новости обрываются на 2024.11 («YouTube is blocked again»). Кода в GitHub-репо практически нет — только README/LICENSE, вся реализация в HF Space |
| Лицензия | **код GPL-3.0** (GitHub API, файл LICENSE 35 149 байт); веса на HF — тег `apache-2.0` в карточке спейса. Расхождение остаётся блокером для закрытого продукта |
| Параметры | YPTF.MoE+Multi — **45.8M** (enc 20.3M / dec 25.7M), YPTF+Single — 29.9M (Table 7 статьи) |
| Веса | 5 чекпоинтов: **361 / 542 / 543 / 562 / 759 МБ**, сумма **2.77 ГБ** (HF API, размеры файлов). Дефолт в демо — `YPTF.MoE+Multi (noPS)`, `last.ckpt` **561.5 МБ** |
| Multi-instrument за один проход | **Да.** Мультиканальный декодер, до **13 каналов-программ** (`mc13_full_plus_256`), каждый канал — свой инструментальный класс, все декодируются параллельно (N_multi = 256 токенов на канал) |
| CPU | **Официальный CPU-вариант существует**: https://huggingface.co/spaces/mimbres/YourMT3-cpu (создан 2024-08-21) |
| RTF | GPU: T4, fp32 — 6 мин фортепиано за **40 с** (≈9× реального времени); fp16 — **10 с** (36×) — статья, §A. **CPU-бенчмарков не опубликовано — не нашёл** |

### Что именно отличается в CPU-сборке (проверено по файлам спейса)

Разница с GPU-версией — три строки, это и есть «инструкция для CPU»:

```python
precision = '16' if torch.cuda.is_available() else '32'   # fp16 на CPU = катастрофа
model = load_model_checkpoint(args=args)                   # device='cpu' по умолчанию
# и НЕ вызывать model.to("cuda")                            # это единственная строка, ломающая CPU в GPU-спейсе
```

Внутри `model_helper.transcribe()` устройство выбирается само: `torch.device("cuda" if torch.cuda.is_available() else "cpu")`, `bsz=8`, сегменты по `input_frames=32767` кадров @16 кГц ≈ **2.05 с**.

### Грабли при портировании на torch 2.9.1 (наш стек)

- В CPU-спейсе `torch.load(dir_info["last_ckpt_path"], map_location=device)` — **без `weights_only=False`**. Начиная с torch 2.6 дефолт `weights_only=True`, значит на 2.9.1 загрузка упадёт. В GPU-версии `model_helper.py` параметр уже проставлен — надо взять оттуда.
- `requirements.txt` спейса: `lightning>=2.2.1`, `transformers==4.45.1`, `numpy==1.26.4`, `mido`, `librosa`, `einops`, `mir_eval` c git, `deprecated`. Пин `transformers==4.45.1` — вынужденный (issue #15: на новых версиях падает, автор сам это подтвердил).
- Зависимости от GPU в коде нет, кроме `app.py`.

### Производительность: чего ждать

- Декодер **авторегрессионный**: время ∝ числу токенов, а не длительности. Автор в issue #17: «The main factor affecting inference time is the number of tokens… known drawback of autoregressive decoders». Пример из issue: 245 с плотной полифонии — 50 с на GPU (fp16), 488 с разреженной арфы — 4.6 с. То есть **плотный аккомпанемент стоит в 10 раз дороже, чем длительность**.
- Оценка (не измерение): при 15× RT на RTX 4090 (см. mt3-infer) CPU-класс i7 обычно даёт в 20–60 раз медленнее → **~0.25–0.75× реального времени**, т.е. 4-минутный трек ≈ 5–15 мин. Цифру надо мерить, а не принимать на веру.

### Потолок качества на реальных миксах (важнее скорости)

- Slakh (синтетика): YPTF.MoE+Multi — onset F1 **84.56**, multi-F1 **74.84** (Table 2/3 статьи).
- **RWC-Pop (коммерческие записи)**: «our final model achieved 50 to 90% performance for most instruments… However, it significantly underperformed on commercial pop music. **Particularly for non-main instruments (excluding piano, bass, vocals, and drums), our models performed below 10%**». Это прямой ответ на вопрос «какой потолок на реальном миксе»: гитара в поп-миксе — как раз «non-main instrument».
- 2025 AMT Challenge (8 команд, новый тестовый сет из 76 пьес): YourMT3-YPTF-MoE-M — **F1 0.5938**, MT3 baseline — 0.3932, победитель MIROS — 0.5998 (arXiv 2603.27528). Реалистичный потолок мультиинструментальной транскрипции сегодня — **~0.6 instrument-agnostic F1**, а не 0.85 со Slakh.

### Структурное ограничение, важное для нашей задачи

Мультиканальный декодер различает **классы инструментов**, а не экземпляры. Две гитары в одном миксе — это один канал `guitar`, а не два. То есть YourMT3+ **не решает** нашу проблему «ритм + соло в одном стеме» архитектурно, независимо от качества.

---

## 2. MT3 / «MT3v2» (Google Magenta)

| | |
|---|---|
| Репозиторий | https://github.com/magenta/mt3, paper ICLR 2022 — https://arxiv.org/abs/2111.03017 |
| Статус | 1791★, не заархивирован, но коммиты 2025–2026 — только авто-поддержка («Suppress pyrefly errors under NumPy 2.6», «gsutil → gcloud storage»). Развития нет |
| Лицензия | **Apache-2.0** (код и чекпоинты в бакете Google) |
| Вес | `gs://mt3/checkpoints/mt3/` — **296 файлов, 171 МБ** (Orbax/zarr-шарды; посчитал по листингу бакета). Рядом лежат `ismir2021` (пиано), `ismir2022_base`, `ismir2022_small` |
| Требования | **JAX/Flax + t5x + seqio + tensorflow + gin + note-seq + tfds**, всё частично с git. Это не библиотека инференса, а тренировочный код Google Research. На CPU технически запускается (jax CPU), но воспроизвести окружение на Python 3.12 без боли — сомнительно; официальных CPU-инструкций **нет** |
| Работает без GPU | Прямых запретов нет, но: демо требует GPU-рантайм, зависимости — JAX-стек. Практических сообщений «запустил MT3 на CPU» **не нашёл** |

**Про «MT3v2»: такого продукта у Google/Magenta нет — не нашёл.** В бакете чекпоинтов нет ничего с именем v2 (есть `mt3`, `ismir2021`, `ismir2022_base`, `ismir2022_small`). Единственный «MT3v2» в вебе — https://github.com/JulianoLagana/MT3v2, и это **multi-object tracking** (arXiv 2202.07909), к музыке отношения не имеет. Название, судя по всему, попало в постановку из смешения источников.

### PyTorch-потомки MT3 (вот здесь практический интерес)

| Проект | Лицензия | Вес | Скорость (RTX 4090) | Комментарий |
|---|---|---|---|---|
| **MR-MT3** https://github.com/gudgud96/MR-MT3, arXiv 2403.10024 | **MIT** | 176 МБ | **57× RT** | «Memory retaining» — специально против **instrument leakage** (утечки одного инструмента в партию другого). Активен (2025-06) |
| **MT3-PyTorch** https://github.com/kunato/mt3-pytorch | **нет лицензии** | 176 МБ | 12× RT | Использовать нельзя (all rights reserved по умолчанию) |
| **mt3-infer** https://github.com/openmirlab/mt3-infer | **MIT** (обёртка) | — | см. ниже | Единый `load_model()/transcribe()`, `device="cpu"`, автоскачивание чекпоинтов, CLI. Активен (2026-11) |

`mt3-infer` — самая удобная точка входа: чистый PyTorch, `pip install "mt3-infer @ git+…"`, `--device cpu`, три бэкенда (MR-MT3 / MT3-PyTorch / YourMT3). Заявленные скорости (README, «Performance benchmarks from NVIDIA RTX 4090»): MR-MT3 57×, MT3-PyTorch 12×, YourMT3 **~15×**, чекпоинт YourMT3 536 МБ.

Две оговорки, которые надо держать в голове:
1. mt3-infer называет вендоренный YourMT3 «Apache-2.0», а в репозитории mimbres лежит **GPL-3.0**. Юридически это не снимает GPL.
2. MT3-PyTorch вендорен «byte-for-byte» **без лицензии upstream** — авторы mt3-infer сами это признают. В продукт такой бэкенд не годится.

---

## 3. Специализированная гитара: даёт ли что-то ДВЕ партии из смешанного стема?

Короткий ответ: **готовой модели «смешанный гитарный стем → ритм + соло» не существует.** Ближайшее — академический прототип для классических дуэтов.

| Работа | Что делает | Год | Ограничение |
|---|---|---|---|
| **GuitarDuets** — Classical Guitar Duet Separation, arXiv https://arxiv.org/abs/2507.01172, код https://github.com/mariosgly/guitarduets, данные Zenodo 12802440 | **Моно-тембральное разделение**: Demucs, адаптированный под 2 источника (`guitar1`, `guitar2`) с time/freq-conditioning, + совместная permutation-invariant транскрипция и разделение | ISMIR 2024 | Классические акустические дуэты, **~3 ч** данных, 4 инструмента; не поп/рок, не перегруз, не барабаны. **В репозитории нет файла LICENSE** → all rights reserved |
| **FretNet** https://arxiv.org/abs/2212.03023, код https://github.com/cwitkowitz/guitar-transcription-continuous | Полифоническая табулатура, непрерывные питч-контуры | 2023 | Одна гитара (GuitarSet, hex-pickup) |
| **Riley & Dixon** — High Resolution Guitar Transcription via Domain Adaptation, https://arxiv.org/abs/2402.15258 | Пиано-модель → гитарная через domain adaptation; SOTA zero-shot на GuitarSet | ICASSP 2024 | Одна гитара, сухой сигнал |
| **GOAT** https://arxiv.org/abs/2509.22655 | Датасет: 5.9 ч DI-электрогитары + табулатуры, 29.5 ч с усилителями | 2025 | Датасет, не модель «две партии» |
| **TART** https://arxiv.org/abs/2510.02597 | Technique-aware audio→tab (bends, slides и т.п.) | 2025 | Одна гитара |
| **Playability-Aware Audio-to-Tablature via Diffusion** https://arxiv.org/abs/2608.30854 | Диффузия + штраф за «неиграбельность» | 2026 | Одна гитара |
| **Count The Notes (CountEM)** https://arxiv.org/abs/2511.14250 | Слабая разметка через гистограммы нотных событий; пиано, гитара, мультиинструмент | 2025 | Не про две партии; полезно как идея «считать, а не выравнивать» |

Вывод по пункту: **TabCNN и родня работают на соло-гитаре** (GuitarSet — hex-pickup, по струнам), на смеси из микса они не обучены. GuitarDuets — единственный найденный прецедент «две гитары из одного микса», и он (а) классика, (б) сначала разделение, потом транскрипция, (в) без лицензии на код.

Что из этого следует для нас: наш критерий ёмкости — это, по сути, **детектор того, что в стеме больше одного источника**, и он уже работает. Модели, которая после этого детектора реально разделит две гитары, в открытом доступе нет.

---

## 4. Критерий ёмкости (capacity-based source counting)

**Прямых публикаций не нашёл.** Запросы по arXiv (`"source counting"`, `"polyphony estimation"`, `"instrument capacity"`, `"number of voices"`) музыки не дают: `"polyphony estimation"` — 0 результатов в метаданных arXiv; «source counting» — это акустика/речь/астрофизика.

Что есть ближайшего по смыслу (и это стоит знать, чтобы не изобретать заново формулировку):

1. **Ограничения играбельности как априорное знание** — это тот же физический предел, но применённый не к счёту источников, а к фильтрации нот:
   - «A Data-Driven Methodology for Considering Feasibility and Pairwise Likelihood in DL Based Guitar Tablature Transcription», https://arxiv.org/abs/2204.08094 (2022) — inhibition loss, штрафующий одновременное звучание «неиграбельных» пар нот; прямо «naturally enforces playability constraints for guitar».
   - TART (2510.02597) и playability-aware diffusion (2608.30854) — то же в 2025–2026.
2. **Разделение при неизвестном числе источников** (не музыка, но методология):
   - MuS3D — Music Source Separation via Stem Discovery, https://arxiv.org/abs/2609.30912 (2026): итеративно «открывает» активные источники в миксе по аудио-запросам.
   - Для одноканальной акустики: фиксированное максимальное число выходных каналов + «mute channel» для лишних, https://arxiv.org/abs/2207.11749 (2022) — ровно та идея, что ёмкость задаёт верхнюю границу числа источников.
3. **Разделение голосов в символьном домене** — формальный аналог «один источник = одна траектория»: Musical Voice Separation as Link Prediction, https://arxiv.org/abs/2304.14848 (2023). Ограничение «не более одного входа/выхода на ноту» — это и есть ёмкость, но для монофонического голоса.

**Вывод:** наш критерий (нот/с и одновременных голосов против физического предела инструмента) в литературе как отдельный метод не описан. Это не значит, что он слабый — это значит, что (а) его нельзя подкрепить ссылкой при защите, (б) он и есть потенциальная новизна проекта. Ближайший академический язык для него: *playability/feasibility constraints* + *unknown-N source separation*.

---

## 5. Метрики без ground truth

Есть рабочий ответ, и он недавний.

1. **CLEWS** — Serrà et al., 2025. Код **MIT**: https://github.com/sony/clews; статья: Supervised Contrastive Learning from Weakly-Labeled Audio…, https://arxiv.org/abs/2502.16936; чекпоинты: https://zenodo.org/records/15045900.
   Как работает: MIDI рендерится в аудио, затем сравниваются эмбеддинги рендера и оригинала. Эталонный MIDI **не нужен** — нужен только исходный аудиофайл.
   Валидация: «A Dual Evaluation for Music Transcription», https://arxiv.org/abs/2608.04511 (2026), слушательский тест на 106 участниках / 3 180 парных сравнений — **CLEWS даёт наибольшее согласие с человеческими оценками среди всех автоматических playback-метрик и одновременно самая дешёвая из обученных** ($0.37 за 1 000 сравнений против $2.80 у CLaMP 3; DTW $0.61, TWED-MFCC $1.76).
2. **Playback similarity без обучения вообще** — DTW/TWED по MFCC/хромаграммам между оригиналом и рендером MIDI. Тот же arXiv 2608.04511: коррелирует с людьми хуже CLEWS, но не требует ни весов, ни GPU, только FluidSynth + звуковой шрифт. Для нас это самый дешёвый способ сравнивать варианты постобработки между собой.
3. **Перцептивная мера через ресинтез** — A Perceptual Measure for Evaluating the Resynthesis of AMT, https://arxiv.org/abs/2202.12257 (2022). Главный вывод статьи важен как предупреждение: **«usual objective evaluation measures based on MIDI data present low correlations with the average subjective evaluation»** — то есть MIDI-метрики (F1 по нотам) плохо предсказывают, «звучит ли похоже».
4. **Музыкально-осмысленные метрики** — Towards Musically Informed Evaluation of Piano Transcription, https://arxiv.org/abs/2406.08454 (2024): артикуляция, динамика, ритмическая точность отдельно; показывает, что IR-метрики не объясняют ошибки вне распределения.

Чего **не нашёл**: метрики, которая оценивает именно «играбельность для любителя» (наш критерий приёмки). Ничего ближе CLEWS/ресинтеза нет.

---

## 6. Главный вывод: что реально на CPU, а что нет

### Реалистично в ближайшие дни

- **Запустить YourMT3+ CPU на 30–60-секундных фрагментах и померить RTF и RSS.** Это не спекуляция: официальный CPU-спейс — рабочая референсная сборка, отличается тремя строками, весит 543 МБ, модель 45.8M параметров. Вопрос только в скорости, а её никто не публиковал — значит, её надо измерить самим.
- **MR-MT3 (MIT, 176 МБ, 57× RT на 4090)** как быстрый вариант и как «второе мнение» по инструментам: он специально сделан против instrument leakage — то есть против той самой болезни, из-за которой гитара «размазывается» по стемам.
- **Оценка через ресинтез** (DTW/хрома + при желании CLEWS): даёт числовой ранжирующий сигнал для вариантов постобработки вместо прослушивания каждого прогона.

### Нереалистично

- **Ожидать от end-to-end качества на гитаре в поп-миксе.** Первоисточник прямо пишет: неосновные инструменты на коммерческой поп-музыке — **ниже 10%**. Никакая модель этого не обходит; 2025 AMT Challenge это подтверждает (лучший F1 ≈ 0.59 на общем счёте).
- **Получить две гитарные партии из одного стема.** GuitarDuets — единственный прецедент, и он про классические дуэты, без лицензии на код, с обязательным предварительным разделением.
- **MT3 (JAX/t5x) на нашей машине.** 171 МБ весов — это не проблема; проблема — стек t5x/seqio/tensorflow на Python 3.12 и отсутствие CPU-инструкций. Если MT3 нужен — только через PyTorch-порт (MR-MT3 / mt3-infer), и это уже не «MT3 от Google».
- **Тренировать/дообучать что-либо.**

### Что даст больше всего при минимальных затратах

1. **Один замер вместо десяти обсуждений: RTF YourMT3+ на CPU на 60-секундном фрагменте.** Если выходит ≤1× реального времени — end-to-end становится рабочей веткой; если 5–10× — он остаётся офлайн-инструментом «на ночь» и каскад с basic-pitch остаётся основным. Это развилка, которая определяет всё остальное, и она стоит одного прогона.
2. **Критерий ёмкости оставить и оформить как свою фичу.** В литературе его нет (проверено), он у нас уже единственный работающий, и он же — то, чего нет в готовых инструментах (совпадает с заявленной ценностью проекта). Формализовать: сырые ноты → (нот/с, одновременных голосов, пик) → порог по инструменту → «в стеме N источников».
3. **Ввести метрику без эталона до того, как крутить пороги.** Иначе сравнение вариантов `humanize.py` останется вкусовым. Минимум — ресинтез + DTW по хромаграмме (0 весов, работает локально); максимум — CLEWS (MIT-код, чекпоинты на Zenodo, лучшая корреляция с людьми по 2608.04511).

---

## Источники

**YourMT3**
- YourMT3+ paper (MLSP 2024), arXiv 2407.04822 — https://arxiv.org/abs/2407.04822 (параметры, RTF на T4, результаты по pop-музыке)
- Код/лицензия GPL-3.0 — https://github.com/mimbres/YourMT3
- HF Space с весами — https://huggingface.co/spaces/mimbres/YourMT3
- HF Space CPU-вариант — https://huggingface.co/spaces/mimbres/YourMT3-cpu
- Issue #17 (время инференса ∝ числу токенов) — https://github.com/mimbres/YourMT3/issues/17

**MT3 и родня**
- MT3 paper, ICLR 2022 — https://arxiv.org/abs/2111.03017; код Apache-2.0 — https://github.com/magenta/mt3
- MR-MT3 (MIT) — https://github.com/gudgud96/MR-MT3, paper https://arxiv.org/abs/2403.10024
- mt3-infer (MIT, CPU-поддержка) — https://github.com/openmirlab/mt3-infer
- «MT3v2» — это multi-object tracking, не музыка: https://github.com/JulianoLagana/MT3v2, arXiv 2202.07909

**Гитара**
- GuitarDuets — https://arxiv.org/abs/2507.01172, код https://github.com/mariosgly/guitarduets, данные https://zenodo.org/records/12802440
- FretNet — https://arxiv.org/abs/2212.03023
- Riley & Dixon, domain adaptation — https://arxiv.org/abs/2402.15258
- GOAT dataset — https://arxiv.org/abs/2509.22655
- TART — https://arxiv.org/abs/2510.02597
- Playability-aware diffusion — https://arxiv.org/abs/2608.30854
- Feasibility/pairwise likelihood (inhibition loss) — https://arxiv.org/abs/2204.08094
- Count The Notes (CountEM) — https://arxiv.org/abs/2511.14250

**Число источников / разделение**
- MuS3D, stem discovery — https://arxiv.org/abs/2609.30912
- Unknown-number separation, mute channels — https://arxiv.org/abs/2207.11749
- Musical voice separation as link prediction — https://arxiv.org/abs/2304.14848

**Оценка качества**
- A Dual Evaluation for Music Transcription — https://arxiv.org/abs/2608.04511 (CLEWS — лучшая корреляция с людьми и дешевле всех обученных)
- CLEWS: код MIT — https://github.com/sony/clews; статья https://arxiv.org/abs/2502.16936; чекпоинты https://zenodo.org/records/15045900
- Perceptual measure via resynthesis — https://arxiv.org/abs/2202.12257
- Musically informed evaluation — https://arxiv.org/abs/2406.08454

**Общее состояние области**
- 2025 AMT Challenge results — https://arxiv.org/abs/2603.27528 (YourMT3 F1 0.594, MT3 0.393, победитель 0.600)
