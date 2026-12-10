"""누수 영향 실험: 같은 모델·같은 피처·같은 표본 크기로 '행 무작위 분할'과 '누수 방지 분할'의
Validation 점수를 비교한다. 무작위 분할은 같은 수집 그룹·같은 시각이 학습과 평가에 함께 들어가 점수가 부풀려진다."""
import pandas as pd

from . import capture, evaluate, models
from .select import sample

RANDOM = '행 무작위 분할 (누수 있음)'
SAFE = '누수 방지 분할 (SecuClean)'


def run(x, features, classes, normal, model_name='XGB', n_train=40000, n_val=20000, seed=42, n_jobs=4, progress=None):
    rand = capture.random_split(x, (.70, .15, .15), seed)
    # 시간순으로 의도적으로 나눈 클래스(그룹이 여러 split에 걸침)는 공유 그룹 계산에서 제외
    span = x.groupby('capture_id')['split'].nunique()
    timecut = set(x.loc[x.capture_id.isin(span.index[span > 1]), '_label'].astype(str))
    grouped = ~x['_label'].astype(str).isin(timecut)
    rows, per = [], []
    for i, (name, s) in enumerate([(RANDOM, rand), (SAFE, x['split'])]):
        if progress:
            progress(i / 2, f'{name} 학습 중')
        tr, va = sample(x[s.eq('train')], n_train, seed), sample(x[s.eq('val')], n_val, seed)
        g_tr, g_va = tr[grouped[tr.index]], va[grouped[va.index]]
        shared = len(set(g_tr.capture_id) & set(g_va.capture_id)) if capture.has_time(x) else None
        model, sec, _ = models.fit(model_name, tr[features].to_numpy(dtype='float32'), tr['y'].to_numpy(),
                                   len(classes), n_jobs=n_jobs)
        sm, pc, *_ = evaluate.evaluate(model, va, features, classes, normal, n_jobs)
        rows.append(dict(scenario=name, train_rows=len(tr), val_rows=len(va), shared_groups=shared,
                         equal_window_f1=sm['equal_window_f1'], macro_f1=sm['macro_f1'],
                         macro_recall=sm['macro_recall'], fit_sec=sec))
        per.append(pc[['class', 'equal_window_recall', 'equal_window_f1']].assign(scenario=name))
    if progress:
        progress(1., '완료')
    return pd.DataFrame(rows), pd.concat(per, ignore_index=True)
