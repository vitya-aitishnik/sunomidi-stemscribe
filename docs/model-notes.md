# Модели и API — проверенные факты

Проверено 28.12.2026. Источники: GitHub API (`/repos/.../license`), файлы `LICENSE` через raw.githubusercontent.com, PyPI JSON, HuggingFace API (`?blobs=true`), README репозиториев. Где источники расходятся — указано, что именно написано в файле.

## Сводка

| Компонент | Код | Веса | Вердикт |
|---|---|---|---|
| demucs 4.1.0 htdemucs_ft | MIT | MIT (репозиторий), веса без отдельной лицензии на HF | **берём** |
| beat_this 1.1.0 | MIT | MIT (явно в README) | **берём** |
| basic-pitch 0.4.0 | Apache-2.0 | Apache-2.0 (в репозитории) | **берём** (через ONNX) |
| YourMT3+ | **GPL-3.0** | Apache-2.0 на HF | **не берём** |
| Transkun v2 2.0.1 | MIT | MIT (в репозитории) | берём как опцию «solo piano» |
| LarsNet | нет лицензии вообще | **CC BY-NC 4.0** | **не берём** |
| drumsep | MIT | не указана | не берём как есть (нет hi-hat) |
| madmom key detector | BSD (2 пункта) | **CC BY-NC-SA 4.0** | **не берём** |
| librosa + Krumhansl | ISC | — | **берём** |
| MuScriptor | MIT | **CC BY-NC 4.0** | **не берём** в продукт |

---

## 1. demucs

- **Лицензия и версия.** `LICENSE` в adefossez/demucs: «MIT License, Copyright (c) Meta Platforms, Inc. и affiliates». PyPI `demucs` **4.1.0** (2026-07-11), требует Python **>=3.10**. Репозиторий facebookresearch/demucs **заархивирован** (последний push 2024-04-24); живой — **adefossez/demucs** (push 2026-10-26), README называет его «официально поддерживаемым».
- **API из Python (не CLI).** Высокоуровневый `demucs.api.Separator` (см. `docs/api.md`): `sep = demucs.api.Separator(model="htdemucs_ft", device="cpu")` → `origin, separated = sep.separate_audio_file("song.mp3")`, где `separated` — dict `{stem: tensor}`; сохранение — `demucs.api.save_audio(source, path, samplerate=sep.samplerate)`. Есть `separate_tensor(audio)`, `update_parameter(segment=...)` (понижает RAM при OOM) и `callback` для прогресс-бара в GUI. В 4.1.0 веса тянутся с HuggingFace (`adefossez/HTDemucs*`, кэш HF), для оффлайна нужен `--repo` / локальная папка.
- **Точные подписи 4.1.0 (проверено на установленном пакете).** `Separator.__init__(model="htdemucs", repo=None, device="cpu", shifts=1, overlap=0.25, split=True, segment=None, jobs=0, progress=False, callback=None, callback_arg=None)`, `separate_audio_file(file)` принимает **только путь** — callback в него не передаётся: он задаётся в конструкторе или в `update_parameter(callback=...)`. Callback получает dict с ключами `model_idx_in_bag`, `shift_idx`, `segment_offset`, `audio_length`, `state` (`start`/`end`), `models`; `audio_length` и `segment_offset` — в кадрах, поэтому процент = `(model_idx_in_bag + segment_offset/audio_length) / models`. `jobs` — это `num_workers` для `apply_model` (потоки только на CPU, 0 = без пула). `sep.samplerate` у HT-моделей 44100, вход ресемплится через `convert_audio`.
- **Модели и размер весов** (HF API, суммы по файлам): `htdemucs` 84 МБ, `htdemucs_ft` **336 МБ** (4 модели × 84), `htdemucs_6s` 55 МБ, `hdemucs_mmi` 167 МБ, `mdx_extra` 669 МБ. `htdemucs_6s` = 4 стема + `guitar` и `piano`; в README прямо сказано: гитара «okay quality», пиано — «a lot of bleeding and artifacts».
- **Качество (SDR, MUSDB-HQ test, README).** `htdemucs` 9.00 дБ, `htdemucs_ft` — строка таблицы «HT Demucs f.t.» = **9.0 дБ**; заявленные 9.20 дБ относятся к sparse-attention версии, которая **не выпущена** («requires custom CUDA code that is not ready for release»).
- **RAM и скорость на CPU.** README: «processing time should be roughly equal to **1.5 times the duration** of the track» → 4-минутная песня ≈ **6 минут** на CPU (ускорение — флаг `-j N`, но RAM растёт). Явных цифр RAM для CPU в документации нет; документировано только GPU: минимум 3 ГБ VRAM, **7 ГБ** с дефолтными аргументами, `--segment` уменьшает. Для HT-моделей максимум сегмента — **7.8 с**.
- **Вывод: берём.** MIT на код, SDR 9.0, API-класс вместо subprocess, CPU-путь реален (~1.5× длительности). В поставку: `htdemucs_ft` (336 МБ) как «качество», `htdemucs` (84 МБ) как быстрый режим для M1.

## 2. beat_this

- **Пакет и версия.** PyPI **`beat-this` 1.1.0** (2026-04-14), импорт `beat_this`. Репозиторий CPJKU/beat_this, 545 звёзд, push 2026-05-28.
- **Лицензия.** `LICENSE`: «MIT License, Copyright (c) 2024 Institute of Computational Perception, JKU Linz». README §License: «The code **and the published model weights** are released under the MIT license» — то есть MIT покрывает и веса. Оговорка там же: часть тренировочных файлов под копирайтом/ограниченными CC, ответственность на пользователе.
- **API.** `from beat_this.inference import File2Beats; f2b = File2Beats(checkpoint_path="final0", device="cpu", dbn=False); beats, downbeats = f2b("song.mp3")` — два numpy-массива секунд. Для тензора — `Audio2Beats(audio, sample_rate, ...)`. Есть `save_beat_tsv(beats, downbeats, path)`. `dbn=True` **требует madmom** (и его NC-веса) — не включать.
- **Размер весов.** `final0/final1/final2` — **78 МБ** каждая, `small0..2` — **8.1 МБ**. Зависимости: torch>=2.0 + `tqdm einops soxr rotary-embedding-torch`, для не-wav нужен ffmpeg.
- **Качество.** Абстракт статьи (arXiv 2407.21658): «surpasses the current state of the art in F1 score **despite using no DBN**»; trained на нескольких датасетах, включая смену размера и классику с рубато.
- **Вывод: берём** `final0` (78 МБ) с `dbn=False`, `device="cpu"`. Это единственный компонент, где веса явно MIT без оговорок.

## 3. basic-pitch

- **Пакет и лицензия.** PyPI **`basic-pitch` 0.4.0** (2024-08-16), репозиторий spotify/basic-pitch, `LICENSE` = Apache-2.0 (11.4 КБ, полный текст), README §Copyright and License подтверждает Apache-2.0 (с патентной оговоркой).
- **API.** `from basic_pitch.inference import predict, predict_and_save; from basic_pitch import ICASSP_2022_MODEL_PATH` → `model_output, midi_data, note_events = predict(audio_path, model_or_model_path)`. `midi_data` — объект **pretty_midi.PrettyMIDI**; `note_events` — список кортежей `(start_s, end_s, pitch_midi, amplitude, pitch_bends)`. `model_output` — dict с ключами `note` / `onset` / `contour`. `predict_and_save(...)` сам пишет `.mid`, опционально CSV нот-событий и NPZ сырых выходов.
- **Формат входа.** 22050 Гц моно, окна по 2 с, 88 полутонов от 27.5 Гц (A0) до C8 — диапазон фортепиано, не «любой инструмент».
- **Зависимости — важное.** TensorFlow **не обязателен**: модель есть в 4 сериализациях (TF, CoreML, TFLite, ONNX), выбор по приоритету. Размеры моделей в репозитории: `nmp.onnx` **230 КБ**, `nmp.tflite` 204 КБ, TF saved_model ~1.3 МБ — то есть веса практически ничего не весят.
- **Ловушка установки.** В метаданных PyPI прописан жёсткий `tensorflow<2.15.1,>=2.4.1` для `platform_system != "Darwin" and python_version >= "3.11"`. По данным PyPI, у tensorflow 2.15.0/2.15.1 колёса под Windows есть только для cp39/cp310/cp311 → **на Python 3.12/3.13 `pip install basic-pitch` не разрешится**. Обход: `pip install basic-pitch --no-deps` + `onnxruntime`, `librosa`, `pretty_midi`, `resampy<0.4.3`, `scipy`, `mir-eval`, `scikit-learn` и принудительно ONNX-модель.
- **Velocity.** В `note_creation.py`: `velocity = int(round(127 * amplitude))` — ровно то «громкость вместо силы удара», о котором говорит п.2 плана; наша калибровка по перцентилям обязательна.
- **Вывод: берём** (Apache-2.0, веса <1 МБ, есть pitch bend), но ставим по ONNX-пути и не тащим TensorFlow.

## 4. YourMT3+ — лицензия действительно GPL-3.0

- **Что в файле LICENSE.** `https://api.github.com/repos/mimbres/YourMT3/license` → `spdx_id: GPL-3.0`, файл `LICENSE` 35 149 байт, первые строки: «GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007». Никакого Apache в репозитории кода нет.
- **Откуда берётся «Apache-2.0».** Веса выложены отдельно на HF `mimbres/YourMT3`, и в карточке фронт-маттер `license: apache-2.0` (5 чекпоинтов, 2.77 ГБ суммарно). Gradio-спейс `spaces/mimbres/YourMT3` тоже заявляет `license: apache-2.0` в метаданных. То есть **код — GPL-3.0, веса — Apache-2.0**; «расхождение источников» именно из этого.
- **Почему это всё равно блокер.** GPL-3.0 на код означает, что импорт/линковка в закрытое приложение требует раскрытия исходников всего продукта. Apache-2.0 на веса без кода бесполезен (инференс-код в GPL-репозитории/спейсе), а apache-2.0 в метаданных спейса — не юридический документ, а тег карточки; файла Apache-2.0 в репозитории нет.
- **Как запускается инференс.** Официального pip-пакета нет; PyPI `yourmt3` 0.1.4 — сторонняя обёртка (`dummyjenil`), без лицензии, не использовать. Официально: `git lfs install && git clone https://huggingface.co/spaces/mimbres/YourMT3`, `pip install -r requirements.txt` (torch, torchaudio, `lightning>=2.2.1`, `transformers==4.45.1`, `numpy==1.26.4`, librosa, mido, mir_eval), затем `load_model_checkpoint(args=args, device="cpu")` + `transcribe(model, audio_info)` — как в `app.py`. В `app.py` модель жёстко уводится на GPU (`.to("cuda")`), для CPU-сборки файл надо патчить.
- **Размер моделей.** Чекпоинты 361 МБ … 759 МБ каждый, все пять — **2.77 ГБ**; GitHub-репозиторий кода сейчас содержит только README и LICENSE (сам код — в спейсе).
- **Вывод: не берём.** GPL-3.0 код + отсутствие пакета/API + 2.77 ГБ весов + жёсткий GPU-путь в демо-коде. Полифонию закрываем basic-pitch (Apache-2.0), при желании — MuScriptor только как offline-эксперимент.

## 5. Transkun v2

- **Лицензия и версия.** `Yujia-Yan/Transkun`, `LICENSE` 1066 байт = «MIT License»; PyPI **`transkun` 2.0.1**. Веса лежат прямо в пакете: `transkun/pretrained/2.0.pt` — **56.4 МБ** (+ `2.0.conf`).
- **API.** Высокоуровневой функции нет: `transcribe.py` — только `argparse`+`main()`, поэтому из Python либо `subprocess` на `python -m transkun.transcribe in.mp3 out.mid --device cpu`, либо вручную собирать модель через `moduleconf` (`ModelTransformer` + `torch.load`). Конфиг: `fs = 44100`, `f_max = 8000`, `n_mels = 229`, сегмент **16 с**, хоп **8 с**.
- **Качество (model card, Maestro V3).** onset F1 **0.9956**, note onset+offset F1 **0.9832**, +velocity F1 **0.9296** — но на MAPS (реальные записи) падает до 0.8849 / 0.6461 / 0.4446, то есть домен «чистое фортепиано» критичен.
- **Ограничения.** Только соло-пиано (обучен на Maestro, f_max 8 кГц): на пиано-стеме из `htdemucs_6s` (где, по README demucs, много bleed) качество будет непредсказуемым; на бас/гитару/вокал не применять. Зависимости: `sox` (pysox → нужен бинарник libsox в поставке Windows), `pydub` (→ ffmpeg), `ncls`, `moduleconf`.
- **Вывод: берём как опцию «solo piano»** (MIT, 56 МБ, velocity — сильная сторона), но не как обязательный компонент пайплайна и только при уверенности, что стем действительно пиано.

## 6. Барабаны: LarsNet и drumsep

- **LarsNet (polimi-ispl/larsnet).** Файла `LICENSE` в репозитории **нет вообще** (GitHub API: `license: null`) → код по умолчанию all rights reserved. Веса: **562 МБ, CC BY-NC 4.0** (README, прямая цитата). Делит стерео-микс барабанов на **5 стемов**: kick, snare, toms, hi-hat, cymbals. Запуск: скачать веса с Google Drive, распаковать в папку проекта, `python separate.py -i in_dir -o out_dir [-w 1.0] [-d cpu|cuda:0]`; в статье — «faster than real-time».
- **drumsep (inagoy/drumsep).** Код **MIT** (`LICENSE` 1073 байта), но это bash-обёртка: `demucs --repo "model" -o OUT -n 49469ca8 file` — то есть чекпоинт Hybrid Demucs, скачанный `gdown` с Google Drive (id `1-Dm666ScPkg8Gt2-lK3Ua0xOudWHZBGC`). Стемы — **4**: kick, snare, cymbals, toms; **hi-hat отсутствует**, а он нам нужен. Лицензия самих весов в репозитории не указана.
- **Вывод: оба не берём в продукт.** LarsNet — NC-веса плюс отсутствие лицензии на код (двойной блокер). drumsep — нет hi-hat и неясная лицензия весов. Рабочий путь: `htdemucs_6s`/`htdemucs` даёт drums-стем, дальше своя onset-детекция + классификация по 4 полосам (это и так в M3), либо обучение своей модели на **StemGMD** (1224 часа, **CC-BY 4.0**, Zenodo 7860223) — лицензионно чистый вариант.

## 7. Тональность: librosa vs madmom

- **librosa — готового детектора тональности нет.** В `librosa.feature` только `chroma_cqt/chroma_cens/chroma_stft/chroma_vqt`, `tonnetz`, `tempo`; функции `key*` отсутствуют (проверено по `librosa/feature/__init__.pyi`). Значит Krumhansl пишем сами: `chroma_cens` → корреляция с 24 профилями Krumhansl–Kessler → argmax; для модуляций — окна 8–16 с с медианным сглаживанием. Лицензия librosa — **ISC** (`LICENSE.md`, 766 байт), зависимостей от NC нет, работает на CPU за секунды.
- **madmom — точнее, но NC-веса.** `CNNKeyRecognitionProcessor()` + `key_prediction_to_label(pred)` → строка из 24 классов (`KEY_LABELS`), ансамбль CNN, 44.1 кГц, fps 5. **Лицензия в `LICENSE` (3103 байта) разделена:** «Source code files … published under this license» с двумя условиями (BSD-2-Clause, без пункта про endorsement), а «Data/model files … **Creative Commons Attribution-NonCommercial-ShareAlike 4.0**», с прямой фразой: «If you want to include any of these files … in a commercial product, please contact Gerhard Widmer». Pickled-модели явно отнесены к этой категории.
- **Плюс техническая проблема.** PyPI `madmom` **0.16.1** загружен 2018-11-14, classifiers до Python 3.7; README beat_this прямо пишет: «the current version on PyPI only supports Python<3.10 and numpy<1.20» и советует ставить с git. На нашем Python 3.12 это отдельный риск сборки Cython-расширений.
- **Вывод: madmom не берём** (NC-SA на веса = запрет коммерческого продукта, плюс не ставится на 3.12). Берём **librosa + собственная реализация Krumhansl** (ISC, без зависимостей); при желании сравнить точность — прогнать madmom локально как research-бенчмарк, в поставку не включать.

## 8. MuScriptor — подтверждено CC BY-NC 4.0 на весах

- **Код vs веса.** Репозиторий muscriptor/muscriptor: `LICENSE` = «MIT License, Copyright (c) 2026 Kyutai x Mirelo». README §License: «The code in this repository is released under the MIT license. The model weights … are released under the **CC BY-NC 4.0 license** (non-commercial use)».
- **Подтверждение на HF.** HF API: `MuScriptor/muscriptor-small|medium|large` — тег `license:cc-by-nc-4.0`; модели **gated** (скачивание требует логина HF и принятия лицензии; прямой GET README отдаёт 401). Карточка `muscriptor-large` добавляет: «provided primarily for research purposes under the CC BY-NC 4.0 licence supplemented by the below specific conditions of use» — то есть условий даже больше, чем в чистом CC BY-NC.
- **Размеры.** small 103M параметров, medium 307M (по умолчанию), large 1.4B; вход — аудио, выход — MIDI/MusicXML, детекция темпа и такта встроена.
- **Вывод: в продукт нельзя.** NC прямо запрещает commercial use; к тому же gated-доступ и дополнительные «specific conditions» делают автодокачку весов в поставке невозможной. Допустимо только как локальный research-бенчмарк для сравнения качества (запускается вручную, веса не в поставке).

---

## Что меняется в PLAN.md

1. **YourMT3+ вычеркнуть** из стека: код GPL-3.0 (LICENSE в репозитории), Apache-2.0 только на веса. Полифония — basic-pitch, при необходимости добавить второй проход по стемам.
2. **madmom вычеркнуть**: веса CC BY-NC-SA 4.0 + не устанавливается на Python 3.12. Тональность — Krumhansl на librosa (ISC).
3. **LarsNet и drumsep вычеркнуть**: LarsNet — нет LICENSE на код + веса CC BY-NC 4.0; drumsep — нет hi-hat и неизвестная лицензия весов. Барабаны — onset/классификация на drums-стеме, обучение (если понадобится) на StemGMD CC-BY 4.0.
4. **Python 3.12 конфликтует с basic-pitch по метаданным** (`tensorflow<2.15.1` без колёс под cp312/cp313) — ставить `--no-deps` + ONNX-рантайм; это надо зафиксировать в pyproject как optional-dependency, а не как обычную зависимость.
5. **Transkun только как опция «solo piano»** (MIT, 56 МБ): MIT-код, но домен узкий, а pysox/libsox усложняет сборку под Windows.
6. **Цифра «MuScriptor 48.2 vs YourMT3+ 21.9 Multi-F1» не подтверждена** первоисточником: в README MuScriptor сравнительной таблицы нет, есть только «most accurate open-source transcription model». Если цифра нужна в тексте — брать из таблиц статьи arXiv 2607.08168, а не из плана.
7. **Итоговый вес весов в поставке** (без YourMT3+ и LarsNet): htdemucs_ft 336 МБ + htdemucs 84 МБ + beat_this 78 МБ + basic-pitch <1 МБ + Transkun 56 МБ ≈ **555 МБ** вместо 1.5–3 ГБ (п.6 рисков плана можно смягчить).
