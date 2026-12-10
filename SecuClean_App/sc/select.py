"""Train 전용 피처 선택. Validation/Test는 전혀 사용하지 않는다.

1) Train을 수집 그룹 기준으로 내부 학습(80%) / 내부 검증(20%)으로 나눈다 (같은 누수 방지 규칙, 3가지 seed).
2) 첫 내부 학습 표본에서 상호정보량(MI) 순위를 계산하고, 상관이 매우 높은(|ρ| ≥ 0.95) 중복 피처는 제외한다.
3) 상위 k개(4, 8, 12, 16, 24, 32, 48, ...)로 빠른 모델을 학습해 3개 내부 검증 점수의 평균을 본다.
4) 평균 점수가 최고치의 99% 이상인 가장 작은 k를 '축약 피처'로 정한다.
같은 데이터·같은 설정이면 결과가 같고(seed 고정), 데이터가 바뀌면 다시 계산된다.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from threadpoolctl import threadpool_limits

from . import capture
from .data import WINDOW
from .evaluate import window_macro_f1

SEED = 42
GRID = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]


def sample(x, n, seed=SEED, by=None):
    """window × 클래스 층화 표본. 작은 층도 최소 1행은 남긴다."""
    if len(x) <= n:
        return x
    by = by or ([WINDOW, '_label'] if WINDOW in x else ['_label'])
    rng = np.random.default_rng(seed)
    key = x.groupby(by, observed=True).ngroup().to_numpy()
    sizes = np.bincount(key)
    quota = np.maximum(1, np.round(sizes * n / len(x))).astype(int)
    r = rng.random(len(x))
    order = np.lexsort((r, key))
    rank = np.empty(len(x), int)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    rank[order] = np.arange(len(x)) - np.repeat(starts, sizes)
    return x[rank < quota[key]]


def inner_split(train, classes, seed=SEED):
    if capture.has_time(train):
        r = capture.split(train, classes, ratios=(0.8, 0.2, 0.0), seed=seed, embargo_sec=0)
        s = r['split']
    else:
        s = capture.stratified_random(train, (0.8, 0.2, 0.0), seed)
    return train[s.eq('train')], train[s.eq('val')]


def run(x, info, classes, n_rank=20000, n_fit=40000, n_eval=20000, corr=0.95, folds=3, progress=None, n_jobs=4):
    cand = list(info['candidates'])
    tr = x[x['split'].eq('train')]
    splits = [inner_split(tr, classes, SEED + i) for i in range(folds)]
    itr, iva = splits[0]
    if progress:
        progress(.05, f'내부 분할: 학습 {len(itr):,}행 / 검증 {len(iva):,}행')
    s = sample(itr, n_rank)
    X = s[cand].to_numpy(dtype='float32')
    keep_var = X.std(axis=0) > 0
    mi = np.zeros(len(cand))
    if keep_var.any():
        mi[keep_var] = mutual_info_classif(X[:, keep_var], s['y'].to_numpy(), discrete_features=False,
                                           n_neighbors=3, random_state=SEED)
    rank = pd.DataFrame({'feature': cand, 'mi': mi, 'constant': ~keep_var}).sort_values(
        ['mi', 'feature'], ascending=[False, True]).reset_index(drop=True)
    if progress:
        progress(.3, '상관 중복 확인')
    ranks = pd.DataFrame(X, columns=cand).rank().corr().abs().fillna(0)
    chosen, dropped = [], {}
    for f in rank.feature:
        if rank.set_index('feature').loc[f, 'constant']:
            dropped[f] = '값이 하나뿐'
            continue
        hit = next((c for c in chosen if ranks.loc[f, c] >= corr), None)
        if hit:
            dropped[f] = f'{hit}와 상관 {ranks.loc[f, hit]:.2f}'
        else:
            chosen.append(f)
    if info['use_window'] and WINDOW in chosen:
        chosen.remove(WINDOW)
        chosen.insert(0, WINDOW)
    elif info['use_window']:
        chosen.insert(0, WINDOW)
    rank['order'] = rank.feature.map({f: i + 1 for i, f in enumerate(chosen)})
    rank['note'] = rank.feature.map(dropped).fillna('')
    ks = sorted({k for k in GRID if k < len(chosen)} | {len(chosen)})
    data_f = [(sample(a, n_fit), sample(b, n_eval)) for a, b in splits]
    curve = []
    step, total = 0, len(ks) * folds
    for k in ks:
        feats = chosen[:k]
        scores = []
        for fit, ev in data_f:
            if progress:
                progress(.35 + .6 * step / total, f'상위 {k}개 평가 중 (내부 분할 {len(scores) + 1}/{folds})')
            step += 1
            m = HistGradientBoostingClassifier(max_iter=100, random_state=SEED)
            with threadpool_limits(limits=n_jobs):
                m.fit(fit[feats].to_numpy(dtype='float32'), fit['y'].to_numpy())
                pred = m.predict(ev[feats].to_numpy(dtype='float32'))
            scores.append(window_macro_f1(ev, pred, len(classes)))
        curve.append(dict(k=k, score=float(np.mean(scores)), std=float(np.std(scores)),
                          **{f'split_{i + 1}': v for i, v in enumerate(scores)}))
    curve = pd.DataFrame(curve)
    best = curve.score.max()
    k = int(curve[curve.score >= .99 * best].k.min())
    if progress:
        progress(1., '완료')
    return dict(ranking=rank, curve=curve, k=k, compact=chosen[:k], all=cand, kept=chosen,
                settings=dict(inner_train=len(itr), inner_val=len(iva), folds=folds, n_rank=len(s), corr=corr,
                              rule='내부 검증 평균 점수가 최고치의 99% 이상인 최소 k'))
