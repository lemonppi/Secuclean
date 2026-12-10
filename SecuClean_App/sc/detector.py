"""CSV 탐지기. 학습 때와 같은 컬럼 매핑·rate 계산·결측 대체를 적용해 판정한다.
입력 CSV에는 모델이 쓰는 원본 피처와 window 정보(window_sec 컬럼, 매핑된 window 컬럼, 시작·종료 시각, 파일명 중 하나)가 필요하다.
라벨 컬럼이 있으면 무시한다 (판정에 쓰지 않음)."""
import numpy as np
import pandas as pd

from . import data, prep
from .data import WINDOW


def validate_bundle(b):
    need = {'model', 'features', 'classes', 'spec', 'rate_sources', 'medians'}
    if not isinstance(b, dict) or not need <= set(b):
        raise ValueError('SecuClean v2.1 이후에 저장한 모델 파일이 아닙니다.')
    return b


def required_columns(bundle):
    spec = bundle['spec']
    rates = {f'{s}_per_sec': s for s in bundle['rate_sources']}
    cols = []
    for f in bundle['features']:
        src = rates.get(f, f)
        if src != WINDOW and src not in cols:
            cols.append(src)
    win = {'column': f"{spec.get('window_column')} 또는 {WINDOW}", 'duration': f"{spec['start']} + {spec['end']} 또는 {WINDOW}",
           'filename': f'{WINDOW} 또는 파일명의 window 길이', 'none': None}[spec['window']]
    return cols, win


def transform(bundle, df, name='input.csv', window_value=None):
    spec = dict(bundle['spec'])
    feats = [f for f in spec['features'] if f in df.columns]
    missing = [c for c in required_columns(bundle)[0] if c not in df.columns]
    if missing:
        raise ValueError(f'필수 컬럼 누락 {len(missing)}개: {missing[:8]}')
    spec['features'] = feats
    x = data.standardize(df, spec, name, require_label=False, window_value=window_value)
    prep.add_rates(x, bundle['rate_sources'])
    X = np.array(x.reindex(columns=bundle['features']).to_numpy(dtype='float64'), copy=True)
    valid = np.ones(len(x), bool)
    if WINDOW in bundle['features']:
        valid &= np.isfinite(x[WINDOW].to_numpy()) & (x[WINDOW].to_numpy() > 0)
    med = np.array([bundle['medians'].get(f, 0.0) for f in bundle['features']])
    bad = ~np.isfinite(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    return X.astype('float32'), valid, x


def predict(bundle, df, name='input.csv', window_value=None, batch=50000):
    validate_bundle(bundle)
    X, valid, x = transform(bundle, df, name, window_value)
    classes = np.asarray(bundle['classes'], dtype=object)
    out = pd.DataFrame({'prediction': np.full(len(df), 'INVALID_INPUT', dtype=object),
                        'confidence': np.nan, 'attack_score': np.nan})
    normal = bundle['spec'].get('normal')
    nidx = list(classes).index(normal) if normal in list(classes) else None
    idx = np.flatnonzero(valid)
    model = bundle['model']
    cls = [int(c) for c in getattr(model, 'classes_', range(len(classes)))]
    for s in range(0, len(idx), batch):
        ix = idx[s:s + batch]
        p = np.zeros((len(ix), len(classes)))
        p[:, cls] = np.asarray(model.predict_proba(X[ix]))
        out.loc[ix, 'prediction'] = classes[p.argmax(axis=1)]
        out.loc[ix, 'confidence'] = p.max(axis=1)
        if nidx is not None:
            out.loc[ix, 'attack_score'] = 1 - p[:, nidx]
    if WINDOW in x:
        out.insert(0, WINDOW, x[WINDOW].to_numpy())
    if 'sample_id' in df:
        out.insert(0, 'sample_id', df['sample_id'].to_numpy())
    return out
