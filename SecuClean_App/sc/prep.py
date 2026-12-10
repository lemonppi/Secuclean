"""전처리 (데이터셋 일반형). 통계는 Train에서만 계산하고 Validation/Test에는 같은 변환만 적용한다.

- rate 피처: 개수형 피처를 window 길이로 나눈 초당 값을 '추가'한다 (원본 유지). window가 2종 이상일 때만.
- 결측·무한대: Train 중앙값으로 대체 (값은 모델 파일에 저장되어 탐지 때도 같은 값 사용).
"""
import numpy as np
import pandas as pd

from .data import WINDOW


def multi_window(d):
    return WINDOW in d and d[WINDOW].nunique() > 1


def add_rates(d, sources):
    if not sources or WINDOW not in d:
        return []
    w = d[WINDOW].to_numpy(dtype='float64')
    w = np.where(w > 0, w, np.nan)
    out = []
    for src in sources:
        name = f'{src}_per_sec'
        d[name] = (d[src].to_numpy(dtype='float64') / w).astype('float32')
        out.append(name)
    return out


def fill_nonfinite(x, cols, medians=None):
    if medians is None:
        tr = x.loc[x['split'].eq('train'), cols].replace([np.inf, -np.inf], np.nan)
        medians = tr.median().fillna(0).astype(float).to_dict()
    for c in cols:
        v = np.array(x[c].to_numpy(), copy=True)
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = medians.get(c, 0.0)
            x[c] = v
    return medians


def prepare(d, split_result, spec, classes):
    keep = split_result['split'].notna().to_numpy()
    x = d.loc[keep].copy()
    x['split'] = split_result['split'][keep].astype(str).to_numpy()
    x['capture_id'] = split_result['capture_id'][keep].to_numpy()
    use_rate = multi_window(x)
    rates = add_rates(x, spec.get('rate_sources', [])) if use_rate else []
    base = [f for f in spec['features'] if f in x]
    candidates = base + ([WINDOW] if use_rate else []) + rates
    nonfinite = int((~np.isfinite(x[candidates].to_numpy(dtype='float32'))).any(axis=1).sum())
    medians = fill_nonfinite(x, candidates)
    x['y'] = x['_label'].astype(str).map({c: i for i, c in enumerate(classes)}).astype('int16')
    x = x.reset_index(drop=True)
    info = dict(base=base, rates=rates, rate_sources=spec.get('rate_sources', []) if use_rate else [],
                candidates=candidates, use_window=use_rate, medians=medians, nonfinite_rows=nonfinite)
    return x, info


def window_weights(train):
    counts = train[WINDOW].value_counts().sort_index()
    w = len(train) / (len(counts) * counts)
    t = pd.DataFrame({'train_rows': counts, 'weight': w})
    t['weighted_rows'] = t.train_rows * t.weight
    return t.rename_axis(WINDOW).reset_index()


def rate_preview(train, source, classes, top=4):
    keep = [c for c in classes[:top]]
    t = train[train['_label'].astype(str).isin(keep)]
    g = t.groupby([WINDOW, t['_label'].astype(str)], observed=True)
    return pd.DataFrame({'count': g[source].median(), 'per_sec': g[f'{source}_per_sec'].median()}).reset_index() \
        .rename(columns={'_label': 'class'})


def zero_table(d, features, classes):
    z = (np.nan_to_num(d[features].to_numpy(dtype='float32')) == 0).all(axis=1)
    by = [d[WINDOW]] if WINDOW in d else [np.zeros(len(d))]
    t = pd.Series(z, index=d.index).groupby(by + [d['_label'].astype(str)], observed=True).mean().mul(100).unstack()
    return t.reindex(columns=classes)
