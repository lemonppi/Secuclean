"""모델 비교: 선택한 모델 종류 × 피처 세트를 Train으로 학습하고 Validation으로 평가한다.
추천은 이 Validation 결과만 사용한다 (Test는 사용하지 않음)."""
import io

import joblib
import pandas as pd

from . import evaluate, models
from .select import sample


def run(x, feature_sets, model_names, classes, normal, n_train=None, progress=None, n_jobs=4):
    tr = x[x['split'].eq('train')]
    if n_train:
        tr = sample(tr, n_train)
    va = x[x['split'].eq('val')]
    jobs = [(m, f) for f in feature_sets for m in model_names]
    summary, per_class, fitted = [], [], {}
    for i, (m, fs) in enumerate(jobs):
        feats = feature_sets[fs]
        if progress:
            progress(i / len(jobs), f'{m} · {fs} 학습 중 ({i + 1}/{len(jobs)})')
        model, sec, warn = models.fit(m, tr[feats].to_numpy(dtype='float32'), tr['y'].to_numpy(), len(classes),
                                      n_jobs=n_jobs)
        s, pc, wc, cm, *_ = evaluate.evaluate(model, va, feats, classes, normal, n_jobs)
        buf = io.BytesIO()
        joblib.dump(model, buf, compress=0)
        summary.append(dict(model=m, feature_set=fs, fit_sec=sec, model_mib=buf.tell() / 2 ** 20,
                            convergence_warning='converge' in warn.lower() or 'iteration' in warn.lower(), **s))
        per_class.append(pc.assign(model=m, feature_set=fs))
        fitted[(m, fs)] = dict(model=model, features=feats, fit_sec=sec, warnings=warn, summary=s, per_class=pc,
                               window=wc, cm=cm, train_rows=len(tr))
    if progress:
        progress(1., '완료')
    return dict(summary=pd.DataFrame(summary), per_class=pd.concat(per_class, ignore_index=True), fitted=fitted,
                train_rows=len(tr), val_rows=len(va), quick=bool(n_train))
