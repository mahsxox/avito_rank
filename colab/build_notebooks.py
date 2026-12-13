"""Сгенерировать два Colab-ноутбука. Запуск: python colab/build_notebooks.py"""
from pathlib import Path

import nbformat as nbf


def md(src):
    return nbf.v4.new_markdown_cell(src)


def code(src):
    return nbf.v4.new_code_cell(src)


def notebook(cells, path: Path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    }
    nbf.write(nb, str(path))
    print(f"written {path}")


def build_features_nb():
    cells = [
        md("""# Avito: семантические признаки (этап A)

Ноутбук считает эмбеддинги `e5-small`, cosine query-title, item-kNN,
pair-kNN и supervised head. Всё time-aware: для дня `d` история только из дней `< d`.

**Перед запуском:** Runtime → Change runtime type → T4 GPU.
Bundle лежит в `MyDrive/avito_rank/avito_colab_bundle.zip`.
"""),
        code("""from google.colab import drive
drive.mount('/content/drive')

import torch
print('cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), "Включите T4 GPU: Runtime -> Change runtime type -> T4 GPU"
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
"""),
        code("""!pip -q install "sentence-transformers==3.4.1" "transformers==4.57.6" "pyarrow>=15"
"""),
        code("""!mkdir -p /content/work
!cd /content/work && unzip -o /content/drive/MyDrive/avito_rank/avito_colab_bundle.zip
"""),
        code("""import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BUNDLE = Path('/content/work')
OUT = Path('/content/drive/MyDrive/avito_rank/out')
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE / 'code'))

MODEL_NAME = 'intfloat/multilingual-e5-small'   # fallback: 'cointegrated/rubert-tiny2'
PREFIX_Q = 'query: '
PREFIX_T = 'passage: '
BATCH = 256
MAX_LEN = 64
KNN_K = 20
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from semantic_lib import (SEM_FEATURES, build_features_for_frame, encode_texts,
                          log, pair_cosine, pilot_metrics, prepare_head_data,
                          train_pair_head, PairHead)
from ndcg import ndcg_at
print('device', DEVICE)
"""),
        code("""q = pd.read_parquet(BUNDLE / 'queries.parquet')
t = pd.read_parquet(BUNDLE / 'titles.parquet')
train = pd.read_parquet(BUNDLE / 'train_pairs.parquet')
test = pd.read_parquet(BUNDLE / 'test_pairs.parquet')
hard = pd.read_parquet(BUNDLE / 'hard_negatives.parquet')
manifest = json.loads((BUNDLE / 'manifest.json').read_text())
print('train', len(train), 'test', len(test), 'queries', len(q), 'titles', len(t))
assert len(train) == manifest['n_train'] and len(test) == manifest['n_test']
assert q['qid'].is_monotonic_increasing and (q['qid'].to_numpy() == np.arange(len(q))).all()
assert t['tid'].is_monotonic_increasing and (t['tid'].to_numpy() == np.arange(len(t))).all()
print('positive by day', manifest['pos_by_day'])
"""),
        md("""## 1. Эмбеддинги

Кэш пишется в Drive. Если файлы уже есть — они просто загрузятся.
"""),
        code("""from sentence_transformers import SentenceTransformer

cache_q = OUT / 'emb_queries.npy'
cache_t = OUT / 'emb_titles.npy'
if cache_q.exists() and cache_t.exists():
    Q = np.load(cache_q)
    T = np.load(cache_t)
    print('loaded cache', Q.shape, T.shape)
else:
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    Q = encode_texts(model, q['query'].tolist(), prefix=PREFIX_Q, batch_size=BATCH,
                     max_length=MAX_LEN, device=DEVICE, save_path=cache_q)
    T = encode_texts(model, t['title'].tolist(), prefix=PREFIX_T, batch_size=BATCH,
                     max_length=MAX_LEN, device=DEVICE, save_path=cache_t)
    del model
    torch.cuda.empty_cache()
print(Q.dtype, T.dtype, Q.shape, T.shape)
assert Q.shape[0] == len(q) and T.shape[0] == len(t)
assert Q.shape[1] == T.shape[1]
"""),
        md("""## 2. Supervised head на замороженных эмбеддингах

Для fold `2/3/4` — только дни `< fold`; fold `9` — весь train (для test).
Для дня 0/1 head не обучается (мало истории), вместо него используется cosine.
"""),
        code("""DIM = int(Q.shape[1])
head_models = {}
for fold in (2, 3, 4, 9):
    path = OUT / f'head_fold{fold}.pt'
    qid, tid, y, w = prepare_head_data(train, hard, fold)
    model = PairHead(DIM).to(DEVICE)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        print('loaded', path, 'pairs', len(qid))
    else:
        model = train_pair_head(Q, T, qid, tid, y, w, DIM, device=DEVICE,
                                epochs=2, batch=4096, lr=1e-3, seed=fold)
        torch.save(model.state_dict(), path)
        print('saved', path, 'pairs', len(qid))
    head_models[fold] = model
"""),
        md("""## 3. Признаки train

Для каждого дня пул истории строится по `day < d`. День 0 — без kNN (NaN),
день 1 — без head (cosine).
"""),
        code("""parts = []
for d in range(5):
    idx = train.index[train['day'] == d]
    cache = OUT / f'sem_day{d}.parquet'
    if cache.exists():
        part = pd.read_parquet(cache)
        log(f'day {d}: cached rows={len(part)}')
    else:
        part = build_features_for_frame(
            train.loc[idx], Q, T, train, day_limit=d, current_day=d,
            head_fold=d,
            head_models=head_models, device=DEVICE, k=KNN_K, has_pool=(d > 0))
        part.to_parquet(cache, index=False)
        log(f'day {d}: rows={len(part)} -> {cache.name}')
    assert len(part) == len(idx), (d, len(part), len(idx))
    part.index = idx
    parts.append(part)
train_feats = pd.concat(parts).sort_index()
assert train_feats.index.equals(train.index)
assert len(train_feats) == len(train)
train_feats.to_parquet(OUT / 'sem_features_train.parquet', index=False)
log(f'saved sem_features_train.parquet {train_feats.shape}')
print(train_feats.head(3).to_string())
"""),
        md("""## 4. Признаки test

Для test пул — весь train, head — fold 9.
"""),
        code("""cache = OUT / 'sem_features_test.parquet'
if cache.exists():
    test_feats = pd.read_parquet(cache)
    log(f'test: cached rows={len(test_feats)}')
else:
    test_feats = build_features_for_frame(
        test, Q, T, train, day_limit=99, current_day=5, head_fold=9,
        head_models=head_models, device=DEVICE, k=KNN_K, has_pool=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    test_feats.to_parquet(cache, index=False)
    log(f'saved sem_features_test.parquet {test_feats.shape}')
assert len(test_feats) == len(test)
print(test_feats.head(3).to_string())
"""),
        md("""## 5. Pilot-отчёт

AUC «позитив vs негатив» и корреляция cosine с `ccos`. Если AUC ≈ 0.5,
а корреляция > 0.9 — сигнала нет, к этапу B можно не переходить.
"""),
        code("""cands = {d: pd.read_parquet(BUNDLE / 'candidates' / f'cand_d{d}.parquet') for d in (3, 4)}
met = pilot_metrics(train_feats, train, cands)
(OUT / 'metrics_pilot.json').write_text(json.dumps(met, ensure_ascii=False, indent=1))
print(json.dumps(met, ensure_ascii=False, indent=1))
"""),
        md("""Готово. Скачайте из `out/`: `sem_features_train.parquet`,
`sem_features_test.parquet`, `metrics_pilot.json`.
Эмбеддинги и head-чекпоинты остаются на Drive.
"""),
    ]
    notebook(cells, Path(__file__).resolve().parent / "01_embeddings_features.ipynb")


def build_ce_nb():
    cells = [
        md("""# Avito: cross-encoder reranker (этап B, v2)

Дообучаем cross-encoder и переранжируем top-50 кандидатов.
Fold `2/3/4` — обучение на днях `< fold`, fold `9` — весь train для test.

**Что изменено относительно v1.** Негативы больше не отбираются по `ccos`
(в v1 они оказались семантически ближе к запросу, чем реальные клики, и
модель выучила «похоже → не клик»). Теперь негативы — непрокликанные
top-50 кандидаты прошлых дней (`ccos ≈ 0.40` против `0.476` у позитивов),
плюс равномерный fallback для fold 2.

Сначала быстрый вариант `cointegrated/rubert-tiny2` и проверка только на
fold 4. Если AUC на d4 ниже порога — остальные фолды не обучаются.
"""),
        code("""from google.colab import drive
drive.mount('/content/drive')

import torch
print('cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), "Включите T4 GPU: Runtime -> Change runtime type -> T4 GPU"
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
"""),
        code("""!pip -q install "sentence-transformers==3.4.1" "transformers==4.57.6" "pyarrow>=15"
"""),
        code("""!mkdir -p /content/work
!cd /content/work && unzip -o /content/drive/MyDrive/avito_rank/avito_colab_bundle.zip
"""),
        code("""import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from sklearn.metrics import roc_auc_score

BUNDLE = Path('/content/work')
OUT = Path('/content/drive/MyDrive/avito_rank/out')
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE / 'code'))

CE_MODEL = 'cointegrated/rubert-tiny2'   # потом можно 'intfloat/multilingual-e5-small'
QP = 'query: ' if 'e5' in CE_MODEL else ''
TP = 'passage: ' if 'e5' in CE_MODEL else ''
MAX_LEN = 64
BATCH = 128
EPOCHS = 3
LR = 3e-5
NEG_PER_QUERY = 8        # сколько непрокликанных кандидатов брать на запрос
FOLD4_MIN_AUC = 0.52     # ниже этого fold 4 считаем провалом и не тратим GPU
MIN_NDCG_GAIN = 0.001    # лучший прирост NDCG@10 на d4, иначе останавливаемся
CKPT_PREFIX = 'ce2_fold'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from semantic_lib import log
from ndcg import ndcg_at
print('device', DEVICE)
"""),
        code("""q = pd.read_parquet(BUNDLE / 'queries.parquet')
t = pd.read_parquet(BUNDLE / 'titles.parquet')
train = pd.read_parquet(BUNDLE / 'train_pairs.parquet')
test = pd.read_parquet(BUNDLE / 'test_pairs.parquet')
qtext = dict(zip(q['qid'].to_numpy(), q['query']))
ttext = dict(zip(t['tid'].to_numpy(), t['title']))
print('train', len(train), 'test', len(test), 'queries', len(q), 'titles', len(t))
"""),
        md("""## 1. Данные: несмещённые негативы

Позитивы — `target > 0` из дней `< fold` (для fold 9 — весь train).
Негативы — непрокликанные (`target == 0`) кандидаты из top-50 **прошлых**
дней: для fold 4 это `d2`/`d3`, для fold 3 — `d2`, для fold 9 — `d2`/`d3`/`d4`.
Для fold 2 прошлых кандидатов нет, поэтому там равномерные непрокликанные
пары из `train`. На запрос берётся до `NEG_PER_QUERY` негативов.
`target = 3` дублируется как более сильный позитив.
"""),
        code("""def sample_negatives(fold: int, pos: pd.DataFrame) -> pd.DataFrame:
    src = train if fold == 9 else train[train['day'] < fold]
    pos_q = pd.Index(pos['qid'].unique())
    neg_days = [d for d in (2, 3, 4) if (fold == 9 or d < fold)]
    parts = []
    for d in neg_days:
        c = pd.read_parquet(BUNDLE / 'candidates' / f'cand_d{d}.parquet',
                            columns=['qid', 'tid', 'target'])
        c = c[(c['target'] == 0) & c['qid'].isin(pos_q)][['qid', 'tid']]
        parts.append(c)
    if parts:
        neg = pd.concat(parts, ignore_index=True).drop_duplicates(['qid', 'tid'])
        src_name = f'candidate days {neg_days}'
    else:
        neg = pd.DataFrame(columns=['qid', 'tid'])
        src_name = 'uniform'
    neg = neg.sample(frac=1.0, random_state=fold)
    neg['_c'] = neg.groupby('qid', sort=False).cumcount()
    neg = neg[neg['_c'] < NEG_PER_QUERY][['qid', 'tid']]
    # добираем равномерными непрокликанными парами, если кандидатов не хватило
    have = neg.groupby('qid', sort=False).size()
    gap = (NEG_PER_QUERY - have.reindex(pos_q).fillna(0)).clip(lower=0)
    gap = gap[gap > 0]
    if len(gap):
        uni = src[(src['target'] == 0) & src['qid'].isin(gap.index)][['qid', 'tid']].drop_duplicates()
        uni = uni.sample(frac=1.0, random_state=fold + 1)
        uni['_c'] = uni.groupby('qid', sort=False).cumcount()
        uni = uni[uni['_c'] < uni['qid'].map(gap)]
        neg = pd.concat([neg, uni[['qid', 'tid']]], ignore_index=True)
        src_name += f' + uniform top-up'
    log(f'fold {fold}: negatives from {src_name}')
    # страховка: известный клик не должен попасть в негативы
    neg = neg.merge(pos[['qid', 'tid']].assign(_p=1), on=['qid', 'tid'], how='left')
    return neg[neg['_p'].isna()][['qid', 'tid']].drop_duplicates(['qid', 'tid'])


def build_examples(fold: int):
    src = train if fold == 9 else train[train['day'] < fold]
    pos = src[src['target'] > 0][['qid', 'tid', 'target']].copy()
    pos = pos.sort_values('target', ascending=False).drop_duplicates(['qid', 'tid'])
    neg = sample_negatives(fold, pos)
    qp = pos['qid'].to_numpy(np.int64)
    tp = pos['tid'].to_numpy(np.int64)
    high = pos['target'].to_numpy() >= 3
    qid = np.concatenate([qp, qp[high], neg['qid'].to_numpy(np.int64)])
    tid = np.concatenate([tp, tp[high], neg['tid'].to_numpy(np.int64)])
    y = np.concatenate([np.ones(len(pos), np.float32),
                        np.ones(int(high.sum()), np.float32),
                        np.zeros(len(neg), np.float32)])
    examples = [InputExample(texts=[QP + qtext[qi], TP + ttext[ti]], label=float(yi))
                for qi, ti, yi in zip(qid.tolist(), tid.tolist(), y.tolist())]
    return examples, int(y.sum()), int((y == 0).sum())

for fold in (2, 3, 4, 9):
    ex, npos, nneg = build_examples(fold)
    print(f'fold {fold}: total={npos + nneg:,} pos={npos:,} neg={nneg:,}')
    del ex
"""),
        md("""## 2. Обучение и скоринг

Чекпоинты пишутся в `out/ce2_fold*` (старые `ce_fold*` от v1 не
переиспользуются). Скоринг помечается файлом `.done`, поэтому повторный
запуск переиспользует уже посчитанные `ce_scores_*` v2, но перезапишет
старые v1.
"""),
        code("""def fit_fold(fold: int):
    path = OUT / f'{CKPT_PREFIX}{fold}'
    if path.exists():
        log(f'fold {fold}: load {path}')
        return CrossEncoder(str(path), device=DEVICE)
    examples, npos, nneg = build_examples(fold)
    log(f'fold {fold}: train pos={npos:,} neg={nneg:,}')
    model = CrossEncoder(CE_MODEL, num_labels=1, max_length=MAX_LEN, device=DEVICE)
    loader = DataLoader(examples, batch_size=BATCH, shuffle=True)
    model.fit(
        train_dataloader=loader,
        epochs=EPOCHS,
        warmup_steps=max(100, int(0.1 * len(loader) * EPOCHS)),
        optimizer_params={'lr': LR},
        show_progress_bar=True,
    )
    model.save(str(path))
    log(f'fold {fold}: saved {path}')
    return model


def score_candidates(model, name: str):
    out_path = OUT / f'ce_scores_{name}.parquet'
    done = OUT / f'ce_scores_v2_{name}.done'
    if out_path.exists() and done.exists():
        log(f'{name}: v2 scores exist, skip')
        return
    cand = pd.read_parquet(BUNDLE / 'candidates' / f'cand_{name}.parquet')
    pairs = [(QP + qtext[int(qi)], TP + ttext[int(ti)]) for qi, ti in zip(cand['qid'], cand['tid'])]
    sc = model.predict(pairs, batch_size=256, show_progress_bar=True)
    out = cand[['search_id', 'item_id']].copy()
    out['ce_score'] = np.asarray(sc, dtype=np.float32)
    out.to_parquet(out_path, index=False)
    done.write_text('ok')
    log(f'{name}: {len(out):,} scores -> {out_path.name}')


def quick_check(day: int, alphas=(0.05, 0.1, 0.2, 0.3)):
    cand = pd.read_parquet(BUNDLE / 'candidates' / f'cand_d{day}.parquet')
    ce = pd.read_parquet(OUT / f'ce_scores_d{day}.parquet')
    d = cand.merge(ce, on=['search_id', 'item_id'], how='left', validate='one_to_one')
    ce_pct = d.groupby('search_id')['ce_score'].rank(pct=True).fillna(0.0)
    base = d.groupby('search_id')['base_score'].rank(pct=True).to_numpy()
    y = (d['target'].to_numpy() > 0).astype(int)
    ok = np.isfinite(d['ce_score'].to_numpy())
    auc = roc_auc_score(y[ok], d['ce_score'].to_numpy()[ok])
    nd0 = ndcg_at(d[['search_id', 'item_id', 'target']], base)
    best = (-1.0, float('nan'))
    for a in alphas:
        sc = (1 - a) * base + a * ce_pct.to_numpy()
        nd = ndcg_at(d[['search_id', 'item_id', 'target']], sc)
        print(f'd{day} a={a:.2f}: ndcg={nd:.4f} delta={nd - nd0:+.4f}')
        if nd - nd0 > best[0]:
            best = (nd - nd0, a)
    print(f'd{day}: auc={auc:.4f} base_ndcg={nd0:.4f} best_delta={best[0]:+.4f} (a={best[1]:.2f})')
    return float(auc), float(best[0]), float(best[1])
"""),
        md("""## 3. Поэтапный запуск: сначала только fold 4

Гейт двойной: AUC должен быть `>= FOLD4_MIN_AUC` **и** лучший NDCG@10 по
d4 должен быть `>= MIN_NDCG_GAIN` выше базы. Одного AUC мало: локальный
контроль на TF-IDF дал AUC ≈ 0.53 при отрицательном NDCG. Если гейт не
пройден — остальные фолды не обучаются.
"""),
        code("""log('=== fold 4 (быстрый контроль) ===')
model4 = fit_fold(4)
score_candidates(model4, 'd4')
auc4, gain4, alpha4 = quick_check(4)

if auc4 < FOLD4_MIN_AUC or gain4 < MIN_NDCG_GAIN:
    log(f'STOP: fold4 auc={auc4:.4f} (min {FOLD4_MIN_AUC}), '
        f'best ndcg gain={gain4:+.4f} (min {MIN_NDCG_GAIN:+.4f})')
    log('CE не даёт прироста: остальные фолды не обучаю, сабмит не меняю.')
else:
    log(f'fold4 OK: auc={auc4:.4f}, ndcg gain={gain4:+.4f} at a={alpha4:.2f}')
    for fold, name in ((2, 'd2'), (3, 'd3'), (9, 'test')):
        m = fit_fold(fold)
        score_candidates(m, name)
    for day in (2, 3):
        quick_check(day)
    log('ALL DONE: скачайте ce_scores_d2/d3/d4/test.parquet')
"""),
        md("""## 4. Что скачать

`out/ce_scores_d2.parquet`, `ce_scores_d3.parquet`, `ce_scores_d4.parquet`,
`ce_scores_test.parquet` → в локальную `artifacts/colab/`.

Точный гейт считается локально в `phase8_rerank.py`. Чекпоинты `ce2_fold*`
остаются на Drive. Чтобы переобучить с нуля, удалите их и `.done`-маркеры.
"""),
    ]
    notebook(cells, Path(__file__).resolve().parent / "02_crossencoder_rerank.ipynb")


def build_biencoder_nb():
    cells = [
        md("""# Avito: би-энкодерный реранкер (этап C, e5-small + MNR)

Дообучаем би-энкодер `intfloat/multilingual-e5-small` функцией
`MultipleNegativesRankingLoss` (in-batch negatives) на позитивных парах
(query, title) и скор候-кандидатов через cosine query-title.

**Порядок запуска:** сначала fold 3 (дни < 3) + быстрый гейт на d3.
Гейт: `AUC >= BE_GATE_AUC` **и** лучший прирост NDCG@10 на d3
`>= BE_MIN_NDCG_GAIN`. Если гейт не пройден — fold 4 и test не обучаются,
сабмит не меняю.

**Перед запуском:** Runtime → Change runtime type → T4 GPU.
Bundle лежит в `MyDrive/avito_rank/avito_colab_bundle.zip`.
"""),
        code("""from google.colab import drive
drive.mount('/content/drive')

import torch
print('cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), "Включите T4 GPU: Runtime -> Change runtime type -> T4 GPU"
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
"""),
        code("""!pip -q install "sentence-transformers==3.4.1" "transformers==4.57.6" "pyarrow>=15"
"""),
        code("""!mkdir -p /content/work
!cd /content/work && unzip -o /content/drive/MyDrive/avito_rank/avito_colab_bundle.zip
"""),
        code("""import json, gc, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sklearn.metrics import roc_auc_score

BUNDLE = Path('/content/work')
OUT = Path('/content/drive/MyDrive/avito_rank/out')
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE / 'code'))

MODEL_NAME = 'intfloat/multilingual-e5-small'
PREFIX_Q = 'query: '
PREFIX_T = 'passage: '
MAX_LEN = 64
BATCH = 128
EVAL_BATCH = 256
EPOCHS = 3
LR = 2e-5
WARMUP = 0.1
FOLDS = (3, 4, 9)
CKPT_PREFIX = 'be3_fold'
BE_GATE_AUC = 0.55
BE_MIN_NDCG_GAIN = 0.0015
BLEND_ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
RUN_FOLD4 = False   # True — честный d4-гейт (fold-4 энкодер), занимает ~30 мин
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from semantic_lib import log
from ndcg import ndcg_at
print('device', DEVICE)
"""),
        code("""q = pd.read_parquet(BUNDLE / 'queries.parquet')
t = pd.read_parquet(BUNDLE / 'titles.parquet')
train = pd.read_parquet(BUNDLE / 'train_pairs.parquet')
test = pd.read_parquet(BUNDLE / 'test_pairs.parquet')
qtext = dict(zip(q['qid'].to_numpy(), q['query']))
ttext = dict(zip(t['tid'].to_numpy(), t['title']))
print('train', len(train), 'test', len(test), 'queries', len(q), 'titles', len(t))
print('positive by day', train.groupby('day')['target'].apply(lambda s: (s > 0).sum()).to_dict())
"""),
        md("""## 1. Данные для MNR

Позитивы — уникальные `(qid, tid)` с `target > 0` из дней `< fold`
(для fold 9 — весь train). MultipleNegativesRankingLoss использует
другие позитивы батча в качестве негативов (in-batch negatives), поэтому
явные негативы не нужны — это защищает от инверсии v1 (ccos-hard негативы).
"""),
        code("""def build_mnr_examples(fold: int):
    src = train if fold == 9 else train[train['day'] < fold]
    pos = src[src['target'] > 0][['qid', 'tid', 'target']].copy()
    pos = pos.sort_values('target', ascending=False).drop_duplicates(['qid', 'tid'])
    examples = [
        InputExample(texts=[PREFIX_Q + qtext[int(qi)], PREFIX_T + ttext[int(ti)]])
        for qi, ti in zip(pos['qid'].to_numpy(), pos['tid'].to_numpy())
    ]
    return examples, len(pos)


for fold in FOLDS:
    ex, n = build_mnr_examples(fold)
    print(f'fold {fold}: MNR pairs={n:,}')
    del ex
"""),
        md("""## 2. Обучение и скоринг

Чекпоинты пишутся в `out/be3_fold*`. Скоринг помечается `.done`-маркером,
поэтому повторный запуск переиспользует уже посчитанные `be_cos_*`.
"""),
        code("""def fit_fold(fold: int):
    path = OUT / f'{CKPT_PREFIX}{fold}'
    if path.exists():
        log(f'fold {fold}: load {path}')
        return SentenceTransformer(str(path), device=DEVICE)
    examples, n = build_mnr_examples(fold)
    log(f'fold {fold}: MNR pairs={n:,}')
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    loader = DataLoader(examples, batch_size=BATCH, shuffle=True)
    model.fit(
        train_objectives=[(loader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=int(WARMUP * len(loader) * EPOCHS),
        optimizer_params={'lr': LR},
        show_progress_bar=True,
    )
    model.save(str(path))
    log(f'fold {fold}: saved {path}')
    return model


def encode_unique(model, ids, prefix: str, name: str, text_map: dict,
                  chunk: int = 200_000):
    # Чанковое кодирование в memmap: не держим в RAM ни 1.7M строк, ни
    # float32-конкатенацию на ~2.5 ГБ (иначе T4 падает по ОЗУ).
    model.max_seq_length = MAX_LEN
    cache = OUT / f'be_emb_{name}.npy'
    key_cache = OUT / f'be_emb_{name}_keys.npy'
    if cache.exists() and key_cache.exists():
        emb = np.load(cache, mmap_mode='r')
        keys = np.load(key_cache)
        log(f'{name}: loaded embeddings {emb.shape}')
        return emb, keys
    n = len(ids)
    tmp = OUT / f'be_emb_{name}.tmp.npy'
    emb = None
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        texts = [prefix + str(text_map[int(x)]) for x in ids[s:e]]
        vec = model.encode(
            texts,
            batch_size=EVAL_BATCH,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
            device=DEVICE,
        )
        if emb is None:
            emb = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16,
                                            shape=(n, vec.shape[1]))
        emb[s:e] = vec.astype(np.float16)
        del vec, texts
        log(f'{name}: encoded {e:,}/{n:,}')
    emb.flush()
    del emb
    tmp.replace(cache)
    keys = np.asarray(ids, dtype=np.int32)
    np.save(key_cache, keys)
    log(f'{name}: saved embeddings {n:,} -> {cache.name}')
    return np.load(cache, mmap_mode='r'), keys


def pair_cosine_chunked(qemb: np.ndarray, temb: np.ndarray, qi: np.ndarray,
                        ti: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    # Cosine for pairs of indices (qi, ti) without huge temporary arrays.
    # qemb/temb are float16 matrices (already L2-normalized). We process rows
    # in chunks to avoid copying the whole selection (the OOM killer with
    # fancy-index on millions of rows).
    out = np.empty(len(qi), dtype=np.float32)
    qf = qemb.astype(np.float32)     # few queries — can be float32 entirely
    for s in range(0, len(qi), chunk):
        e = min(s + chunk, len(qi))
        qi_c = qi[s:e]
        ti_c = ti[s:e]
        qc = qf[qi_c]                                 # chunk x 384 float32
        tc = temb[ti_c].astype(np.float32)            # chunk x 384 float32
        out[s:e] = np.einsum('ij,ij->i', qc, tc)
    return out


def score_candidates(model, name: str):
    out_path = OUT / f'be_cos_{name}.parquet'
    done = OUT / f'be_cos_v1_{name}.done'
    if out_path.exists() and done.exists():
        log(f'{name}: be_cos exists, skip')
        return
    cand = pd.read_parquet(BUNDLE / 'candidates' / f'cand_{name}.parquet')
    uq = np.unique(cand['qid'].to_numpy())
    ut = np.unique(cand['tid'].to_numpy())
    qemb, qkeys = encode_unique(model, uq, PREFIX_Q, f'q_{name}', qtext)
    temb, tkeys = encode_unique(model, ut, PREFIX_T, f't_{name}', ttext)
    # keys отсортированы (np.unique) -> позиции через searchsorted, без словарей
    qi = np.searchsorted(qkeys, cand['qid'].to_numpy())
    ti = np.searchsorted(tkeys, cand['tid'].to_numpy())
    assert np.array_equal(qkeys[qi], cand['qid'].to_numpy())
    assert np.array_equal(tkeys[ti], cand['tid'].to_numpy())
    # chunked cosine: не создаём две матрицы 2.6Mx384float32 (=8 ГБ пик)
    be_cos = pair_cosine_chunked(qemb, temb, qi, ti).astype(np.float32)
    del qemb, temb, qi, ti
    out = cand[['search_id', 'item_id']].copy()
    out['be_cos'] = be_cos
    out.to_parquet(out_path, index=False)
    done.write_text('ok')
    log(f'{name}: {len(out):,} be_cos -> {out_path.name}')


def quick_check(day: int, alphas=BLEND_ALPHAS):
    cand = pd.read_parquet(BUNDLE / 'candidates' / f'cand_d{day}.parquet')
    be = pd.read_parquet(OUT / f'be_cos_d{day}.parquet')
    d = cand.merge(be, on=['search_id', 'item_id'], how='left', validate='one_to_one')
    d['be_pct'] = d.groupby('search_id')['be_cos'].rank(pct=True).fillna(0.0).to_numpy(np.float32)
    base = d.groupby('search_id')['base_score'].rank(pct=True).to_numpy(np.float64)
    y = (d['target'].to_numpy() > 0).astype(int)
    ok = np.isfinite(d['be_cos'].to_numpy())
    auc = float(roc_auc_score(y[ok], d['be_cos'].to_numpy()[ok]))
    nd0 = float(ndcg_at(d[['search_id', 'item_id', 'target']], base))
    best = (-1.0, float('nan'))
    for a in alphas:
        sc = (1 - a) * base + a * d['be_pct'].to_numpy(np.float64)
        nd = float(ndcg_at(d[['search_id', 'item_id', 'target']], sc))
        print(f'd{day} a={a:.2f}: ndcg={nd:.4f} delta={nd - nd0:+.4f}')
        if nd - nd0 > best[0]:
            best = (nd - nd0, a)
    print(f'd{day}: auc={auc:.4f} base_ndcg={nd0:.4f} best_delta={best[0]:+.4f} (a={best[1]:.2f})')
    return auc, best[0], best[1]
"""),
        md("""## 3. Поэтапный запуск: сначала fold 3 + гейт на d3

Если гейт не пройден — останавливаемся, fold 4 и test не обучаем.
"""),
        code("""log('=== fold 3 (быстрый контроль) ===')
model3 = fit_fold(3)
score_candidates(model3, 'd3')
auc3, gain3, alpha3 = quick_check(3)

blend_ok = auc3 >= BE_GATE_AUC and gain3 >= BE_MIN_NDCG_GAIN
if blend_ok:
    log(f'fold3 OK: auc={auc3:.4f}, ndcg gain={gain3:+.4f} at a={alpha3:.2f}')
    for fold, name in ((4, 'd4'), (9, 'test')):
        m = fit_fold(fold)
        score_candidates(m, name)
    for day in (2, 3, 4):
        quick_check(day)
    log('ALL DONE: скачайте be_cos_d2/d3/d4/test.parquet из out/')
else:
    log(f'STOP: blend gate failed auc={auc3:.4f} (min {BE_GATE_AUC}), '
        f'best ndcg gain={gain3:+.4f} (min {BE_MIN_NDCG_GAIN:+.4f})')
    log('Blend-бранч не прошёл гейт. Продолжаем variant A: be_cos как признак XENDCG.')

# be_cos для произвольного набора пар через fold-3 энкодер (variant A: be_cos
# как признак XENDCG). Пишем search_id,item_id[,day],be_cos. Кэш по name.
def encode_pairs_be(model, src, name: str):
    out_path = OUT / f'be_cos_{name}.parquet'
    if out_path.exists():
        import pyarrow.parquet as pq
        n_out = pq.ParquetFile(out_path).metadata.num_rows
        if n_out == len(src):
            log(f'{name}: be_cos exists ({n_out:,}), skip')
            return
        log(f'{name}: неполный файл {n_out:,}/{len(src):,} — пересчитываем')
    uq = np.unique(src['qid'].to_numpy())
    ut = np.unique(src['tid'].to_numpy())
    qemb, qkeys = encode_unique(model, uq, PREFIX_Q, f'q_{name}', qtext)
    temb, tkeys = encode_unique(model, ut, PREFIX_T, f't_{name}', ttext)
    qi = np.searchsorted(qkeys, src['qid'].to_numpy())
    ti = np.searchsorted(tkeys, src['tid'].to_numpy())
    assert np.array_equal(qkeys[qi], src['qid'].to_numpy())
    assert np.array_equal(tkeys[ti], src['tid'].to_numpy())
    # chunked cosine (float16 memmap): пик ~0.4 ГБ на чанк, не 8 ГБ
    be_cos = pair_cosine_chunked(qemb, temb, qi, ti).astype(np.float32)
    del qemb, temb, qi, ti, uq, ut
    cols = ['search_id', 'item_id'] + (['day'] if 'day' in src.columns else [])
    out = src[cols].copy()
    out['be_cos'] = be_cos
    tmp_path = OUT / f'be_cos_{name}.tmp.parquet'
    out.to_parquet(tmp_path, index=False)
    tmp_path.replace(out_path)
    log(f'{name}: {len(out):,} be_cos -> {out_path.name}')

log('=== encode train days 0-3 with fold-3 encoder (variant A) ===')
_tr = pd.read_parquet(BUNDLE / 'train_pairs.parquet',
                      columns=['search_id', 'item_id', 'qid', 'tid', 'day'])
encode_pairs_be(model3, _tr[_tr['day'] < 4].copy(), 'train')
del _tr

# test-пары: полное покрытие 979,632 (не только cand_test), иначе сабмит
# не соберётся. День test — out-of-sample для fold-3 энкодера.
log('=== encode test pairs with fold-3 encoder (submission) ===')
_te = pd.read_parquet(BUNDLE / 'test_pairs.parquet',
                      columns=['search_id', 'item_id', 'qid', 'tid'])
encode_pairs_be(model3, _te, 'test')
del _te
"""),
        md("""## 4. Что скачать после fold-3

`out/be_cos_d4.parquet` и `out/be_cos_test.parquet` → в локальную
`artifacts/colab/`. `be_cos_train.parquet` (дни 0-3) уже скачан.

`be_cos_test.parquet` (fold-3 энкодер) — рабочая версия: на ней уже собран
`submission-sem-top10.txt`. Дальше — вариант 1: честная проверка d4 и
финальный энкодер.

## 5. Fold-4 энкодер: честная проверка d4 (опционально)

По умолчанию `RUN_FOLD4 = False` и эта ячейка пропускается. Включите, если
хотите локальную диагностику: энкодер учится на днях 0-3 — ровно тех, на
которых обучается XENDCG в fold-4, день 4 остаётся out-of-sample.

Скачайте `out/be_cos_f4_train.parquet` (дни 0-4) и запустите локально
`python phase16_fold4_gate.py --be-file artifacts/colab/be_cos_f4_train.parquet`.
""" ),
        code("""if RUN_FOLD4:
    log('=== fold 4 encoder: honest d4 check ===')
    model4 = fit_fold(4)
    _tr = pd.read_parquet(BUNDLE / 'train_pairs.parquet',
                          columns=['search_id', 'item_id', 'qid', 'tid', 'day'])
    encode_pairs_be(model4, _tr, 'f4_train')   # 0-3 in-sample, 4 honest
    del _tr
    gc.collect()
    log('DONE fold4: скачайте out/be_cos_f4_train.parquet')
else:
    log('fold4 пропущен (RUN_FOLD4=False)')
"""),
        md("""## 6. Fold-9 энкодер: финальная заявка

Энкодер учится на всех train-днях 0-4, кодирует их (in-sample) и test
(out-of-sample) — структура деплоя. Это целевая ячейка: fold-4 для неё не
обязателен.

Скачайте `out/be_cos_f9_train.parquet` и `out/be_cos_f9_test.parquet`, затем
локально: `python phase15_semantic_submit.py --be-train
artifacts/colab/be_cos_f9_train.parquet --be-test
artifacts/colab/be_cos_f9_test.parquet --tag f9 --out submission-f9.csv`.
""" ),
        code("""log('=== fold 9 encoder: final test encoder ===')
model9 = fit_fold(9)
# train/test фреймы из ячейки 5 больше не нужны — освобождаем ОЗУ
del train, test
gc.collect()

_tr = pd.read_parquet(BUNDLE / 'train_pairs.parquet',
                      columns=['search_id', 'item_id', 'qid', 'tid', 'day'])
encode_pairs_be(model9, _tr, 'f9_train')
del _tr
gc.collect()

_te = pd.read_parquet(BUNDLE / 'test_pairs.parquet',
                      columns=['search_id', 'item_id', 'qid', 'tid'])
encode_pairs_be(model9, _te, 'f9_test')
del _te
gc.collect()
log('DONE fold9: скачайте out/be_cos_f9_train.parquet и out/be_cos_f9_test.parquet')
"""),
    ]
    notebook(cells, Path(__file__).resolve().parent / "03_biencoder_mnr.ipynb")


def build_biencoder_hn_nb():
    cells = [
        md("""# Avito: би-энкодер v2 — hard negatives (этап C2)

Тот же `intfloat/multilingual-e5-small`, но вместо чисто in-batch негативов —
триплеты `(query, clicked_title, hard_negative_title)` из
`MultipleNegativesRankingLoss`. MNR поддерживает третий текст как явный
hard negative, остальные позитивы батча остаются in-batch негативами.

**Файл:** `MyDrive/avito_rank/hard_negs_mnr.parquet` (3.6 МБ, собран локально
`phase17_hard_negs.py`). Положите его рядом с `avito_colab_bundle.zip`.

Варианты отбора негатива:
- `cosmax` — самый близкий по `ccos` не-клик (контроль). В v1 такой отбор
  инвертировал модель: негативы были ближе к запросу, чем клики
  (`ccos 0.63` vs `0.48`), AUC падал до 0.47.
- `guard00` — самый близкий не-клик при условии `ccos_neg <= ccos_pos`.
- `guard03` — то же, но негатив заведомо лексически слабее клика на 0.03.

**Порядок:** fold 3 (дни < 3) → AUC на d3 для всех трёх вариантов. Если
лучший `AUC >= HN_MIN_AUC_TO_CONTINUE` (0.60) и прирост NDCG@10
`>= +0.0015` — fold 9 (все дни) и кодирование train+test. Иначе стоп,
платформенную попытку не тратим.

**Перед запуском:** Runtime → Change runtime type → T4 GPU.
"""),
        code("""from google.colab import drive
drive.mount('/content/drive')

import torch
print('cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), "Включите T4 GPU: Runtime -> Change runtime type -> T4 GPU"
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
"""),
        code("""!pip -q install "sentence-transformers==3.4.1" "transformers==4.57.6" "pyarrow>=15"
"""),
        code("""!mkdir -p /content/work
!cd /content/work && unzip -o /content/drive/MyDrive/avito_rank/avito_colab_bundle.zip
"""),
        code("""import gc, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sklearn.metrics import roc_auc_score

BUNDLE = Path('/content/work')
OUT = Path('/content/drive/MyDrive/avito_rank/out')
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE / 'code'))

HN_PATH = Path('/content/drive/MyDrive/avito_rank/hard_negs_mnr.parquet')
assert HN_PATH.exists(), f'Загрузите {HN_PATH.name} в MyDrive/avito_rank/'

MODEL_NAME = 'intfloat/multilingual-e5-small'
PREFIX_Q = 'query: '
PREFIX_T = 'passage: '
MAX_LEN = 64
BATCH = 128
EVAL_BATCH = 256
EPOCHS = 3
LR = 2e-5
WARMUP = 0.1
VARIANTS = ('cosmax', 'guard00', 'guard03')
CKPT_PREFIX = 'be3hn_'
V1_AUC = 0.579                 # MNR без явных негативов, fold-3, d3
HN_TARGET_AUC = 0.61           # цель из плана
HN_MIN_AUC_TO_CONTINUE = 0.60  # ниже — fold 9 не обучаем
HN_MIN_NDCG_GAIN = 0.0015
BLEND_ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from semantic_lib import log
from ndcg import ndcg_at
print('device', DEVICE)
"""),
        code("""q = pd.read_parquet(BUNDLE / 'queries.parquet')
t = pd.read_parquet(BUNDLE / 'titles.parquet')
train = pd.read_parquet(BUNDLE / 'train_pairs.parquet')
test = pd.read_parquet(BUNDLE / 'test_pairs.parquet')
hn = pd.read_parquet(HN_PATH)
qtext = dict(zip(q['qid'].to_numpy(), q['query']))
ttext = dict(zip(t['tid'].to_numpy(), t['title']))
print('train', len(train), 'test', len(test), 'queries', len(q), 'titles', len(t))
print('hard negatives:', len(hn))
print(hn.groupby(['variant', 'fold']).size().to_string())
assert set(VARIANTS) <= set(hn['variant'].unique()), hn['variant'].unique()
assert (hn['tid_pos'] != hn['tid_neg']).all()
# fold 3 не должен видеть будущие дни, guard — не ближе клика
_h3 = hn[hn['fold'] == 3]
assert _h3['day'].max() <= 2, _h3['day'].max()
for _v in VARIANTS:
    _d = _h3[_h3['variant'] == _v]
    _gap = _d['ccos_pos'] - _d['ccos_neg']
    print(f'fold 3 / {_v}: gap_p50={_gap.median():+.3f} '
          f'neg<=pos={100 * (_gap >= 0).mean():.1f}%')
    assert len(_d) > 10_000, ( _v, len(_d))
print(hn.head(3).to_string())
"""),
        md("""## 1. Триплеты

Один триплет на уникальную пару `(qid, tid_pos)`; `tid_neg` — негатив из той
же выдачи, исключены пары, которые были кликом для этого запроса где-либо в
пределах fold-а. Для fold 3 используются только дни < 3, для fold 9 — все.
"""),
        code("""def build_hn_examples(fold: int, variant: str):
    d = hn[(hn['fold'] == fold) & (hn['variant'] == variant)]
    examples = [
        InputExample(texts=[
            PREFIX_Q + qtext[int(qi)],
            PREFIX_T + ttext[int(tp)],
            PREFIX_T + ttext[int(tn)],
        ])
        for qi, tp, tn in zip(d['qid'].to_numpy(),
                             d['tid_pos'].to_numpy(),
                             d['tid_neg'].to_numpy())
    ]
    return examples, len(d)


for v in VARIANTS:
    ex, n = build_hn_examples(3, v)
    print(f'fold 3 / {v}: triplets={n:,}')
    del ex
"""),
        md("""## 2. Обучение, кодирование и гейт

Чекпоинты `out/be3hn_<variant>_fold*`, эмбеддинги `out/be_emb_*` и скоры
`be_cos_hn_*` кэшируются на Drive: повторный запуск продолжает с места обрыва.
"""),
        code("""def fit_fold_hn(fold: int, variant: str):
    path = OUT / f'{CKPT_PREFIX}{variant}_fold{fold}'
    if path.exists():
        log(f'{variant} fold {fold}: load {path}')
        return SentenceTransformer(str(path), device=DEVICE)
    examples, n = build_hn_examples(fold, variant)
    log(f'{variant} fold {fold}: triplets={n:,}')
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    loader = DataLoader(examples, batch_size=BATCH, shuffle=True)
    model.fit(
        train_objectives=[(loader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=int(WARMUP * len(loader) * EPOCHS),
        optimizer_params={'lr': LR},
        show_progress_bar=True,
    )
    model.save(str(path))
    log(f'{variant} fold {fold}: saved {path}')
    return model


def encode_unique(model, ids, prefix: str, name: str, text_map: dict,
                  chunk: int = 200_000):
    # Чанковое кодирование в memmap: не держим в RAM ни 1.7M строк, ни
    # float32-конкатенацию на ~2.5 ГБ (иначе T4 падает по ОЗУ).
    model.max_seq_length = MAX_LEN
    cache = OUT / f'be_emb_{name}.npy'
    key_cache = OUT / f'be_emb_{name}_keys.npy'
    if cache.exists() and key_cache.exists():
        emb = np.load(cache, mmap_mode='r')
        keys = np.load(key_cache)
        log(f'{name}: loaded embeddings {emb.shape}')
        return emb, keys
    n = len(ids)
    tmp = OUT / f'be_emb_{name}.tmp.npy'
    emb = None
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        texts = [prefix + str(text_map[int(x)]) for x in ids[s:e]]
        vec = model.encode(
            texts,
            batch_size=EVAL_BATCH,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
            device=DEVICE,
        )
        if emb is None:
            emb = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16,
                                            shape=(n, vec.shape[1]))
        emb[s:e] = vec.astype(np.float16)
        del vec, texts
        log(f'{name}: encoded {e:,}/{n:,}')
    emb.flush()
    del emb
    tmp.replace(cache)
    keys = np.asarray(ids, dtype=np.int32)
    np.save(key_cache, keys)
    log(f'{name}: saved embeddings {n:,} -> {cache.name}')
    return np.load(cache, mmap_mode='r'), keys


def pair_cosine_chunked(qemb: np.ndarray, temb: np.ndarray, qi: np.ndarray,
                        ti: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    # Cosine для пар индексов без огромных временных матриц.
    out = np.empty(len(qi), dtype=np.float32)
    qf = qemb.astype(np.float32)     # запросов мало — можно целиком float32
    for s in range(0, len(qi), chunk):
        e = min(s + chunk, len(qi))
        qc = qf[qi[s:e]]                                 # chunk x 384 float32
        tc = temb[ti[s:e]].astype(np.float32)            # chunk x 384 float32
        out[s:e] = np.einsum('ij,ij->i', qc, tc)
    return out


def encode_pairs_be(model, src, name: str):
    out_path = OUT / f'be_cos_hn_{name}.parquet'
    if out_path.exists():
        import pyarrow.parquet as pq
        n_out = pq.ParquetFile(out_path).metadata.num_rows
        if n_out == len(src):
            log(f'{name}: be_cos exists ({n_out:,}), skip')
            return
        log(f'{name}: неполный файл {n_out:,}/{len(src):,} — пересчитываем')
    uq = np.unique(src['qid'].to_numpy())
    ut = np.unique(src['tid'].to_numpy())
    qemb, qkeys = encode_unique(model, uq, PREFIX_Q, f'hn_{name}_q', qtext)
    temb, tkeys = encode_unique(model, ut, PREFIX_T, f'hn_{name}_t', ttext)
    qi = np.searchsorted(qkeys, src['qid'].to_numpy())
    ti = np.searchsorted(tkeys, src['tid'].to_numpy())
    assert np.array_equal(qkeys[qi], src['qid'].to_numpy())
    assert np.array_equal(tkeys[ti], src['tid'].to_numpy())
    be_cos = pair_cosine_chunked(qemb, temb, qi, ti).astype(np.float32)
    del qemb, temb, qi, ti, uq, ut
    cols = ['search_id', 'item_id'] + (['day'] if 'day' in src.columns else [])
    out = src[cols].copy()
    out['be_cos'] = be_cos
    tmp_path = OUT / f'be_cos_hn_{name}.tmp.parquet'
    out.to_parquet(tmp_path, index=False)
    tmp_path.replace(out_path)
    log(f'{name}: {len(out):,} be_cos -> {out_path.name}')


def score_candidates(model, variant: str, name: str):
    out_path = OUT / f'be_cos_hn_{variant}_{name}.parquet'
    done = OUT / f'be_cos_hn_{variant}_{name}.done'
    if out_path.exists() and done.exists():
        log(f'{variant} {name}: be_cos exists, skip')
        return
    cand = pd.read_parquet(BUNDLE / 'candidates' / f'cand_{name}.parquet')
    uq = np.unique(cand['qid'].to_numpy())
    ut = np.unique(cand['tid'].to_numpy())
    qemb, qkeys = encode_unique(model, uq, PREFIX_Q, f'hn_{variant}_{name}_q', qtext)
    temb, tkeys = encode_unique(model, ut, PREFIX_T, f'hn_{variant}_{name}_t', ttext)
    qi = np.searchsorted(qkeys, cand['qid'].to_numpy())
    ti = np.searchsorted(tkeys, cand['tid'].to_numpy())
    assert np.array_equal(qkeys[qi], cand['qid'].to_numpy())
    assert np.array_equal(tkeys[ti], cand['tid'].to_numpy())
    be_cos = pair_cosine_chunked(qemb, temb, qi, ti).astype(np.float32)
    del qemb, temb, qi, ti
    out = cand[['search_id', 'item_id']].copy()
    out['be_cos'] = be_cos
    out.to_parquet(out_path, index=False)
    done.write_text('ok')
    log(f'{variant} {name}: {len(out):,} be_cos -> {out_path.name}')


def quick_check(day: int, variant: str, alphas=BLEND_ALPHAS):
    cand = pd.read_parquet(BUNDLE / 'candidates' / f'cand_d{day}.parquet')
    be = pd.read_parquet(OUT / f'be_cos_hn_{variant}_d{day}.parquet')
    d = cand.merge(be, on=['search_id', 'item_id'], how='left', validate='one_to_one')
    d['be_pct'] = d.groupby('search_id')['be_cos'].rank(pct=True).fillna(0.0).to_numpy(np.float32)
    base = d.groupby('search_id')['base_score'].rank(pct=True).to_numpy(np.float64)
    y = (d['target'].to_numpy() > 0).astype(int)
    ok = np.isfinite(d['be_cos'].to_numpy())
    auc = float(roc_auc_score(y[ok], d['be_cos'].to_numpy()[ok]))
    nd0 = float(ndcg_at(d[['search_id', 'item_id', 'target']], base))
    best = (-1.0, float('nan'))
    for a in alphas:
        sc = (1 - a) * base + a * d['be_pct'].to_numpy(np.float64)
        nd = float(ndcg_at(d[['search_id', 'item_id', 'target']], sc))
        print(f'd{day} a={a:.2f}: ndcg={nd:.4f} delta={nd - nd0:+.4f}')
        if nd - nd0 > best[0]:
            best = (nd - nd0, a)
    print(f'd{day} / {variant}: auc={auc:.4f} base_ndcg={nd0:.4f} '
          f'best_delta={best[0]:+.4f} (a={best[1]:.2f})')
    return auc, best[0], best[1]
"""),
        md("""## 3. Гейт на fold 3 (три варианта негативов)

Сравниваем с v1: `AUC = 0.579` на тех же кандидатах d3.
"""),
        code("""# живой baseline v1: если на Drive остался be_cos_d3 от fold-3 энкодера,
# считаем AUC на тех же кандидатах, а не доверяем константе
_v1 = OUT / 'be_cos_d3.parquet'
if _v1.exists():
    _c = pd.read_parquet(BUNDLE / 'candidates' / 'cand_d3.parquet')
    _b = pd.read_parquet(_v1)
    _d = _c.merge(_b, on=['search_id', 'item_id'], how='left', validate='one_to_one')
    _y = (_d['target'].to_numpy() > 0).astype(int)
    _ok = np.isfinite(_d['be_cos'].to_numpy())
    V1_AUC = float(roc_auc_score(_y[_ok], _d['be_cos'].to_numpy()[_ok]))
    log(f'v1 baseline (be_cos_d3 на Drive): AUC={V1_AUC:.4f}')
else:
    log(f'v1 baseline: be_cos_d3 нет, берём константу AUC={V1_AUC:.4f}')

results = {}
for v in VARIANTS:
    model = fit_fold_hn(3, v)
    score_candidates(model, v, 'd3')
    auc, gain, alpha = quick_check(3, v)
    results[v] = (auc, gain, alpha)
    del model
    gc.collect()
    torch.cuda.empty_cache()

print('\\n=== fold-3 summary ===')
print(f'v1 (no hard negatives): AUC={V1_AUC:.4f}')
for v, (auc, gain, alpha) in sorted(results.items(), key=lambda x: -x[1][0]):
    print(f'{v:8s}: AUC={auc:.4f} ({auc - V1_AUC:+.4f} vs v1), '
          f'best d3 delta={gain:+.4f} (a={alpha:.2f})')
"""),
        md("""## 4. Fold 9 и финальные эмбеддинги

Обучаем лучший вариант на всех днях 0-4 и кодируем train (in-sample) и test
(out-of-sample) — структура деплоя. Если порог не пройден, ячейка ничего не
делает.
"""),
        code("""best_v = max(results, key=lambda k: results[k][0])
best_auc, best_gain, _ = results[best_v]
log(f'best variant: {best_v} auc={best_auc:.4f} gain={best_gain:+.4f}')

go = best_auc >= HN_MIN_AUC_TO_CONTINUE and best_gain >= HN_MIN_NDCG_GAIN
if not go:
    log(f'STOP: fold 9 не обучаем. Нужно AUC>={HN_MIN_AUC_TO_CONTINUE} '
        f'и gain>={HN_MIN_NDCG_GAIN}; получено AUC={best_auc:.4f}, '
        f'gain={best_gain:+.4f}')
else:
    if best_auc < HN_TARGET_AUC:
        log(f'WARNING: AUC={best_auc:.4f} < target {HN_TARGET_AUC}. '
            f'Решение о платформенной попытке — после локальной сборки.')
    model9 = fit_fold_hn(9, best_v)
    del train, test
    gc.collect()
    torch.cuda.empty_cache()

    _tr = pd.read_parquet(BUNDLE / 'train_pairs.parquet',
                          columns=['search_id', 'item_id', 'qid', 'tid', 'day'])
    encode_pairs_be(model9, _tr, f'{best_v}_f9_train')
    del _tr
    gc.collect()

    _te = pd.read_parquet(BUNDLE / 'test_pairs.parquet',
                          columns=['search_id', 'item_id', 'qid', 'tid'])
    encode_pairs_be(model9, _te, f'{best_v}_f9_test')
    del _te
    gc.collect()
    log(f'DONE: скачайте be_cos_hn_{best_v}_f9_train.parquet '
        f'и be_cos_hn_{best_v}_f9_test.parquet из out/')
"""),
        md("""## 5. Что скачать и как собрать сабмит

Из `out/` скачайте в локальную `artifacts/colab/`:

```
be_cos_hn_<variant>_f9_train.parquet
be_cos_hn_<variant>_f9_test.parquet
```

Локально (подставьте `<variant>`):

```powershell
python phase15_semantic_submit.py --be-train artifacts/colab/be_cos_hn_<variant>_f9_train.parquet --be-test artifacts/colab/be_cos_hn_<variant>_f9_test.parquet --tag hn --out submission-hn.csv
python verify_submission.py submission-hn.csv submission-hn-top10.txt
```

Сабмит отправляем только если fold-3 AUC заметно выше v1 (0.579) и локальная
сборка combo6 не хуже текущего лучшего. `submission-f9-top10.txt` и
`submission-sem-top10.txt` не перезаписываются.
"""),
    ]
    notebook(cells, Path(__file__).resolve().parent / "04_biencoder_hn.ipynb")


if __name__ == "__main__":
    build_features_nb()
    build_ce_nb()
    build_biencoder_nb()
    build_biencoder_hn_nb()
