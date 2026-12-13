# Avito NDCG@10: Colab-пайплайн (этапы A, B и C)

Цель: добавить к XENDCG-модели (платформенный скор до семантики **0.29855365**)
семантические признаки и cross-encoder-переранжирование top-50. Локально
нет CUDA, поэтому эмбеддинги и нейросети считаются в бесплатном Colab (T4).

Текущий сабмит не трогаем: `submissions/submission-top10.txt` остается запасным
вариантом до тех пор, пока кандидат не пройдёт локальный гейт.

---

## 0. Что уже готово

В корне проекта:

| Файл | Назначение |
|---|---|
| `avito_colab_bundle.zip` | бандл для Colab, 260 МБ |
| `colab/01_embeddings_features.ipynb` | этап A: эмбеддинги + kNN + head |
| `colab/02_crossencoder_rerank.ipynb` | этап B: cross-encoder |
| `colab/03_biencoder_mnr.ipynb` | этап C: би-энкодер e5-small + MNR |
| `colab/04_biencoder_hn.ipynb` | этап C2: би-энкодер + hard negatives |
| `colab/prepare_bundle.py` | сборка бандла (уже запущен) |
| `colab/validate_bundle.py` | проверка бандла (уже пройдена) |
| `colab/check_outputs.py` | проверка скачанных результатов |
| `experiments/phase8.py` | локальный ретрейн XENDCG с sem-признаками |
| `experiments/phase8_rerank.py` | локальное смешивание base + CE и гейт |

В бандле: тексты запросов/заголовков, все train/test-пары, hard negatives
по фолдам, top-50 кандидатов для d2/d3/d4/test и код (`semantic_lib.py`,
`ndcg.py`).

---

## 1. Загрузить бандл в Google Drive

1. Откройте [drive.google.com](https://drive.google.com).
2. Создайте папку `avito_rank` в `My Drive`.
3. Загрузите туда `avito_colab_bundle.zip` из корня проекта.

Должно получиться:

```
My Drive/
  avito_rank/
    avito_colab_bundle.zip
    out/            <- создастся автоматически
```

`out/` — сюда ноутбуки пишут результаты и чекпоинты. При обрыве сессии
всё, что уже посчитано, переиспользуется.

---

## 2. Ноутбук 01: семантические признаки (этап A)

Откройте `colab/01_embeddings_features.ipynb` в Colab
(File → Upload notebook).

**Перед запуском:** Runtime → Change runtime type → **T4 GPU**.

Запускайте ячейки сверху вниз. Что происходит:

1. Монтируется Drive, проверяется GPU.
2. Ставятся `sentence-transformers`, `transformers`, `pyarrow`.
3. Распаковывается бандл в `/content/work`.
4. Считаются эмбеддинги `intfloat/multilingual-e5-small`:
   - запросы: ~44 тыс. текстов;
   - заголовки: ~2.17 млн текстов.
   Эмбеддинги кэшируются в `out/emb_queries.npy`, `out/emb_titles.npy`.
5. Обучаются 4 supervised-head (folds 2, 3, 4, 9) на замороженных
   эмбеддингах. Чекпоинты: `out/head_fold*.pt`.
6. Считаются признаки по дням (`out/sem_day0..4.parquet`) и для test
   (`out/sem_features_test.parquet`).
7. Собирается `out/sem_features_train.parquet` и `out/metrics_pilot.json`.

Ориентировочное время на T4: **60–120 минут** (в основном эмбеддинги).
При обрыве сессии просто запустите ноутбук заново: готовые файлы с Drive
загрузятся, недостающие досчитаются.

**Что скачать после этапа A** (в локальную папку
`artifacts/colab/`):

```
sem_features_train.parquet
sem_features_test.parquet
metrics_pilot.json
```

Быстрый взгляд на `metrics_pilot.json`:

- `auc_all_sem_qt_cos` и `auc_all_sem_head_score` — насколько семантика
  отличает клик от неклика. Если AUC близок к 0.5, сигнала почти нет.
- `corr_cos_ccos` — корреляция с уже существующим `ccos`. Если > 0.9,
  признак почти дублирует текущий.

Даже при слабом AUC этап A может дать немного, но главная ставка — этап B.

---

## 3. Ноутбук 02: cross-encoder (этап B, v2)

> **Важно про v1.** Первый прогон обучался на `hard_negatives`, отобранных
> по `0.5*pctr + 0.5*ccos`. Такие негативы оказались семантически ближе к
> запросу (`ccos ≈ 0.63`), чем реальные клики (`≈ 0.48`), и CE выучил
> «похоже → не клик» (AUC 0.47). Эти `ce_scores_*` использовать нельзя.

Откройте `colab/02_crossencoder_rerank.ipynb` в Colab, runtime **T4 GPU**.

Что делает v2:

1. Монтирует Drive и распаковывает тот же бандл.
2. Строит негативы из непрокликанных top-50 кандидатов прошлых дней:
   для fold 4 — `d2`/`d3`, fold 3 — `d2`, fold 9 — `d2`/`d3`/`d4`;
   для fold 2 — равномерные непрокликанные пары (кандидатов ещё нет).
   До 8 негативов на запрос (`ccos ≈ 0.35` против `0.45` у позитивов).
3. Обучает `cointegrated/rubert-tiny2` (3 эпохи, lr 3e-5) **сначала только
   fold 4** и считает AUC + NDCG@10 на d4. Гейт двойной: AUC >= 0.52 и
   прирост NDCG@10 >= +0.001. Иначе ноутбук останавливается, чтобы не
   тратить GPU. Причина: локальный контроль на TF-IDF дал AUC ≈ 0.53,
   но NDCG@10 падал при любом alpha, поэтому одного AUC недостаточно.
4. Если гейт пройден, обучает фолды 2, 3, 9 и скорирует top-50:
   `out/ce_scores_d2.parquet`, `ce_scores_d3.parquet`,
   `ce_scores_d4.parquet`, `ce_scores_test.parquet`.

Ориентировочное время на T4: **30–50 минут на fold 4**, плюс **1–1.5 часа**
на остальные фолды. Если гейт не пройден, весь прогон — это только fold 4.
Чекпоинты `out/ce2_fold*` сохраняются на Drive, поэтому перезапуск
продолжает с места обрыва. Старые `ce_fold*` от v1 не
переиспользуются. Скоринг помечается файлами `out/ce_scores_v2_*.done`;
чтобы пересчитать заново, удалите их.

**Что скачать после этапа B** в `artifacts/colab/`:

```
ce_scores_d2.parquet
ce_scores_d3.parquet
ce_scores_d4.parquet
ce_scores_test.parquet
```

Если v2 даёт сигнал (AUC на d4 заметно выше 0.5 и NDCG растёт), можно позже
повторить этап B с `CE_MODEL = 'intfloat/multilingual-e5-small'`
(в ячейке настроек) — это сильнее, но заметно дольше. Перед сменой модели
удалите на Drive `out/ce2_fold*` и маркеры `out/ce_scores_v2_*.done`,
иначе ноутбук переиспользует старые чекпоинты и скоры.

---

## 4. Ноутбук 03: би-энкодер e5-small + MNR (этап C)

Откройте `colab/03_biencoder_mnr.ipynb` в Colab, runtime **T4 GPU**. Это
альтернативный нейросетевой рычаг, если этап B (CE) не прошёл гейт.

Что делает:

1. Монтирует Drive и распаковывает тот же бандл.
2. Обучает `intfloat/multilingual-e5-small` функцией
   `MultipleNegativesRankingLoss` (in-batch negatives) на уникальных
   позитивных парах `(query, title)` — сначала **только fold 3** (дни < 3).
   Явных негативов нет: это защищает от инверсии v1.
3. Считает cosine query-title для кандидатов `cand_d3` и быстрый гейт
   (`AUC >= 0.55` и прирост NDCG@10 на d3 `>= +0.0015`) — как индикатор
   качества энкодера.
4. **Независимо от гейта** кодирует fold-3 энкодером дни 0-3
   (`be_cos_train.parquet`) и полный test (`be_cos_test.parquet`, 979 632
   пары из `test_pairs`) — это нужно для variant A (be_cos как признак
   XENDCG) и для сборки сабмита. Fold 4/9 не обучаются.

Чекпоинты `out/be3_fold*`, эмбеддинги `out/be_emb_*.npy` и `be_cos_*`
сохраняются на Drive — перезапуск продолжает с места обрыва.

Ориентировочное время на T4: **~15–30 минут на fold 3**, плюс по **~20–30
минут** на кодирование train и test каждым следующим энкодером.

**Что скачать после fold-3** в `artifacts/colab/`:

- `be_cos_train.parquet` — дни 0-3 через fold-3 энкодер (уже скачан).
- `be_cos_d4.parquet` — день 4 через fold-3 энкодер (для гейта variant A).
- `be_cos_test.parquet` — полное покрытие 979 632 пар test из `test_pairs`
  (кодируется безусловно, независимо от blend-гейта).

```
be_cos_train.parquet
be_cos_d4.parquet
be_cos_test.parquet
```

Затем локально:

1. `experiments/phase14_becos_feature.py --day 4 --be-file artifacts/colab/be_cos_d4.parquet` — variant A на d4.
2. `python experiments/phase14_rel.py` и `experiments/phase14_combo.py` — относительные семантические признаки и ансамбли.
3. `python experiments/phase15_semantic_submit.py` — сборка сабмита (6 моделей: raw+gpct+rel × 2 сида) в `submissions/submission-sem.csv` / `submissions/submission-sem-top10.txt`.

## 4a. Вариант 1: fold-4 гейт и fold-9 финал

Две последние ячейки ноутбука 03:

1. **Fold-4 энкодер** (ячейка «honest d4 check», отключена флагом
   `RUN_FOLD4 = False`): учится на днях 0-3 — ровно тех, на которых обучается
   XENDCG в fold-4. Кодирует дни 0-4 в `be_cos_f4_train.parquet`. День 4
   out-of-sample → честная структура «train in-sample / test out-of-sample».
   Включать только для локальной диагностики: контрольный прогон показал, что
   этот гейт консервативен и не воспроизводит платформенный эффект.
2. **Fold-9 энкодер** (ячейка «final test encoder»): учится на всех днях 0-4,
   кодирует train (`be_cos_f9_train.parquet`) и test (`be_cos_f9_test.parquet`).
   Это целевая ячейка, fold-4 для неё не обязателен.

Память: кодирование идёт чанками по 200k в `np.memmap` (float16), поэтому
пик ОЗУ ~1–2 ГБ вместо ~6 ГБ. Эмбеддинги кэшируются в `out/be_emb_*`, а
`be_cos_*.parquet` пишутся через `.tmp` и переименование — оборванный файл
не будет принят за готовый (проверяется число строк). При падении рантайма
перезапустите и выполните ячейки заново: готовые шаги пропустятся.

Локально после скачивания:

```powershell
python experiments/phase16_fold4_gate.py --be-file artifacts/colab/be_cos_f4_train.parquet   # только если RUN_FOLD4=True
python experiments/phase15_semantic_submit.py --be-train artifacts/colab/be_cos_f9_train.parquet --be-test artifacts/colab/be_cos_f9_test.parquet --tag f9 --out submissions/submission-f9.csv
python tools/verify_submission.py submissions/submission-f9.csv submissions/submission-f9-top10.txt
```

`experiments/phase16_fold4_gate.py` прогоняет ровно deploy-рецепт (6 моделей, фиксированные
итерации) и требует на d4 `delta >= +0.0015` с `CI_lo > 0`. Контрольный
запуск на fold-3 файлах дал combo6 ≈ 0 на d4, поэтому гейт считается
вспомогательным, а не арбитром.

## 4b. Ноутбук 04: hard negatives для би-энкодера

`colab/03_biencoder_mnr.ipynb` учился на in-batch негативах (случайные
позитивы других запросов). Ноутбук 04 добавляет явные hard negatives из
реальных выдач: `MultipleNegativesRankingLoss` принимает триплет
`(query, clicked_title, hard_negative_title)`.

Файл негативов собирается локально:

```powershell
python experiments/phase17_hard_negs.py
```

Результат — `colab_bundle/hard_negs_mnr.parquet` (~3.6 МБ). Его нужно
положить в `MyDrive/avito_rank/hard_negs_mnr.parquet` (рядом с zip-бандлом).

Три варианта отбора негатива (все в одном файле):

| variant | правило | зачем |
|---|---|---|
| `cosmax` | самый близкий не-клик по `ccos` | контроль: в v1 такой отбор дал инверсию (негативы ближе кликов, AUC 0.47) |
| `guard00` | самый близкий не-клик с `ccos_neg <= ccos_pos` | hard, но не «ближе клика» |
| `guard03` | то же с запасом 0.03 | консервативный вариант |

Дополнительно выброшены ложные негативы: пары `(qid, tid)`, которые были
кликом для этого же запроса где-либо внутри fold-а (10% кандидатов).

Ноутбук: fold 3 (дни < 3) → AUC на d3 для всех трёх вариантов. v1 = 0.579.
Если лучший вариант даёт `AUC >= 0.60` и прирост NDCG@10 `>= +0.0015`,
ноутбук сам обучает fold 9 (все дни) и кодирует train+test. Иначе
останавливается, и платформенная попытка не тратится.

Скачать в `artifacts/colab/`:

```
be_cos_hn_<variant>_f9_train.parquet
be_cos_hn_<variant>_f9_test.parquet
```

Сборка (не перезаписывает текущие лучшие сабмиты):

```powershell
python experiments/phase15_semantic_submit.py --be-train artifacts/colab/be_cos_hn_<variant>_f9_train.parquet --be-test artifacts/colab/be_cos_hn_<variant>_f9_test.parquet --tag hn --out submissions/submission-hn.csv
python tools/verify_submission.py submissions/submission-hn.csv submissions/submission-hn-top10.txt
```

---

## 5. Локальная проверка скачанных файлов

Скопируйте скачанные parquet/json в:

```
C:\Users\pader\PycharmProjects\avito_rank\artifacts\colab\
```

Затем:

```powershell
cd C:\Users\pader\PycharmProjects\avito_rank
python colab/check_outputs.py --dir artifacts/colab --bundle colab_bundle
```

Скрипт проверит размеры, ключи, порядок строк, отсутствие NaN в CE-скорах
и напечатает pilot-метрики. Если есть ошибки — исправляем до обучения.

---

## 5. Локальный этап A: XENDCG + семантика

```powershell
python experiments/phase8.py --days 4 2 3
```

Скрипт:

- присоединяет 22 sem-признака к v1-кэшу (135 признаков всего);
- обучает два seed'а XENDCG на `day < d`;
- сравнивает с текущими OOF-предсказаниями (`artifacts/phase5/xendcg*.npy`);
- считает парный bootstrap и пишет `artifacts/phase8/results.csv`,
  `artifacts/phase8/sem_d{2,3,4}.npy`, `artifacts/phase8/gate.json`.

Гейт этапа A:

| День | Требование |
|---|---|
| d4 | `delta >= +0.002` |
| d2 | `delta >= 0` |
| d3 | `delta >= -0.002` (sanity) |

Если полный набор признаков не помогает, можно прогнать более узкие
варианты (без повторного Colab):

```powershell
python experiments/phase8.py --days 4 2 3 --sem-mode cos
python experiments/phase8.py --days 4 2 3 --sem-mode head
python experiments/phase8.py --days 4 2 3 --sem-mode knn
```

`cos` — только cosine query-title; `head` — cosine + supervised head;
`knn`/`full` — все 22 признака. Результаты по каждому режиму пишутся в
`artifacts/phase8/results.csv` с разными `config`.
Файлы `sem_d*.npy` и `gate.json` относятся к **последнему** запуску;
`--sem-base` в `experiments/phase8_rerank.py` использует именно их.

Если этап A сам по себе не проходит — это ещё не приговор: CE может дать
больше. Но если d4 сильно отрицательный, этап B вряд ли спасёт.

---

## 6. Локальный этап B: смешивание с cross-encoder

```powershell
python experiments/phase8_rerank.py --days 4 2 3 --alphas 0.1 0.2 0.3 0.4 0.5
```

Смешиваются внутривыдачные перцентили:

```
final = (1 - alpha) * pct(base) + alpha * pct(ce)
```

`base` — текущие OOF-предсказания. Скрипт выбирает `alpha`, максимизируя
`min(d4, d2)`, и пишет `artifacts/phase8_rerank/results.csv`,
`gate.json`. Гейт тот же: d4 ≥ +0.002, d2 ≥ 0, d3 ≥ −0.002.

Можно попробовать смешать CE поверх **sem-базы** (если этап A прошёл):

```powershell
python experiments/phase8_rerank.py --days 4 2 3 --sem-base --alphas 0.1 0.2 0.3 0.4 0.5
```

### Сборка сабмита (только если гейт PASS)

```powershell
python experiments/phase8_rerank.py --days 4 2 3 --make-submission \
    --out submissions/submission_rerank.csv
```

или с sem-базой (сначала нужен `submissions/submission_sem.csv` из
`python experiments/phase8.py --days 4 2 3 --submit`; при `--sem-base` скрипт сам берет
его как base для test):

```powershell
python experiments/phase8_rerank.py --days 4 2 3 --sem-base --make-submission \
    --out submissions/submission_rerank.csv
```

Скрипт сам проверит гейт и не будет собирать сабмит при FAIL. После сборки
проверяем:

- `submissions/submission_rerank-top10.txt` - 979 632 строки, LF, только
  `search_id,item_id,score`;
- SHA-256 и размер;
- при желании - сравнение top-10 с текущим сабмитом.

Только после этого загружаем на платформу. Текущий `submissions/submission-top10.txt`
не перезаписываем.

---

## 7. Порядок действий и попытки

Осталось 2 попытки; платформа учитывает лучший результат.

1. Этап A → локальный `experiments/phase8.py`. Если d4 ≥ +0.002 и d2 ≥ 0 — можно
   рассмотреть отдельный сабмит (консервативно).
2. Этап B (`rubert-tiny2`) → `experiments/phase8_rerank.py`. Если гейт PASS — сабмит.
3. Если сигнал есть, но слабый — повторить этап B с
   `intfloat/multilingual-e5-small` и сравнить.
4. Если оба нейросетевых этапа провалились — не тратим попытки, оставляем
   текущий лучший результат.

---

## 8. Частые проблемы

**«CUDA is not available».** Runtime → Change runtime type → T4 GPU.
В бесплатном Colab GPU иногда не выдаётся — попробуйте позже.

**Ошибка импорта после `pip install`.** Runtime → Restart runtime, затем
запустите ячейки начиная с импортов (кэши на Drive сохранятся).

**Долго считаются эмбеддинги.** Это нормально: 2.17 млн заголовков.
Не закрывайте вкладку; кэш пишется в `out/emb_titles.npy`.

**Сессия оборвалась.** Переподключитесь, Runtime → Run all. Готовые
файлы с Drive переиспользуются.

**Мало места на Drive.** Нужно ~1.5–2 ГБ: эмбеддинги (~1.7 ГБ
float16), признаки (~0.5 ГБ), CE-скоры (~0.1 ГБ), чекпоинты (~0.5 ГБ).
При нехватке можно удалить `emb_*.npy` после этапа A (но тогда повторный
запуск пересчитает эмбеддинги).

**Хочу только CE, без семантики.** Это разрешено: этап B не зависит от
этапа A. Достаточно скачать `ce_scores_*` и запустить
`experiments/phase8_rerank.py` без `--sem-base`.

---

## 9. Что прислать обратно

Минимум для продолжения:

- `metrics_pilot.json`;
- `sem_features_train.parquet`, `sem_features_test.parquet`;
- `ce_scores_d2.parquet`, `ce_scores_d3.parquet`, `ce_scores_d4.parquet`,
  `ce_scores_test.parquet`.

Этого достаточно, чтобы локально прогнать оба гейта и собрать сабмит.
