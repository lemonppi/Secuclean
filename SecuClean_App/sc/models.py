"""모델 레지스트리. 사용자는 '모델 종류'만 고른다. 하이퍼파라미터는 팀 실험에서 검증한 값으로 고정한다."""
import importlib.util
import time
import warnings

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


SEED = 42

INFO = {
    'LR': ('Logistic Regression', '선형 모델. 학습·추론이 빠르고 가볍지만 비선형 패턴 표현이 약함', 'sklearn'),
    'DT': ('Decision Tree', '단일 트리. 규칙 해석이 쉽지만 과적합되기 쉬움', 'sklearn'),
    'RF': ('Random Forest', '트리 배깅 앙상블. 안정적이지만 모델 파일이 큼', 'sklearn'),
    'ET': ('Extra Trees', '분할 기준까지 무작위인 트리 앙상블. 분산이 작고 학습이 빠름', 'sklearn'),
    'XGB': ('XGBoost', '그래디언트 부스팅. 표 형식 데이터에서 성능이 높고 파일이 작음', 'xgboost'),
    'LGBM': ('LightGBM', '잎 단위 부스팅. 잎 최소 100행·L2 규제로 과적합 억제', 'lightgbm'),
    'CatBoost': ('CatBoost', '대칭 트리 부스팅. 추론이 매우 빠르고 파일이 작음', 'catboost'),
    'MLP': ('MLP (64-32)', '얕은 신경망. 표준화 후 학습, 반복 횟수가 많아 느림', 'sklearn'),
}
TRAINABLE = ['LR', 'DT', 'RF', 'ET', 'XGB', 'LGBM', 'CatBoost', 'MLP']


def available(name):
    lib = INFO[name][2]
    return lib == 'sklearn' or importlib.util.find_spec(lib) is not None


def make(name, n_classes, n_jobs=4):
    k = n_classes
    if name == 'LR':
        return Pipeline([('scale', StandardScaler()),
                         ('clf', LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))])
    if name == 'DT':
        return DecisionTreeClassifier(max_depth=24, random_state=SEED)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=120, max_depth=24, n_jobs=n_jobs, random_state=SEED)
    if name == 'ET':
        return ExtraTreesClassifier(n_estimators=120, max_depth=24, n_jobs=n_jobs, random_state=SEED)
    if name == 'XGB':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=.1, tree_method='hist', subsample=.85,
                             colsample_bytree=.85, objective='multi:softprob', num_class=k,
                             eval_metric='mlogloss', n_jobs=n_jobs, random_state=SEED)
    if name == 'LGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=100,
                              reg_lambda=1.0, objective='multiclass', n_jobs=n_jobs, random_state=SEED, verbosity=-1)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=200, depth=6, learning_rate=.1, loss_function='MultiClass',
                                  thread_count=n_jobs, random_seed=SEED, verbose=False, allow_writing_files=False)
    if name == 'MLP':
        return Pipeline([('scale', StandardScaler()),
                         ('clf', MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=512, max_iter=200,
                                               early_stopping=False, random_state=SEED))])
    raise ValueError(f'지원하지 않는 모델: {name}')


def params(name):
    m = make(name, 3, n_jobs=1)
    if isinstance(m, Pipeline):
        m = m.named_steps['clf']
    keys = ['n_estimators', 'max_depth', 'learning_rate', 'num_leaves', 'min_child_samples', 'reg_lambda',
            'iterations', 'depth', 'max_iter', 'C', 'hidden_layer_sizes', 'batch_size', 'subsample', 'colsample_bytree']
    p = m.get_params()
    return {k: p[k] for k in keys if k in p and p[k] is not None}


def fit(name, X, y, n_classes, sample_weight=None, n_jobs=4):
    model = make(name, n_classes, n_jobs)
    kw = {}
    if sample_weight is not None:
        kw = {'clf__sample_weight': sample_weight} if isinstance(model, Pipeline) else {'sample_weight': sample_weight}
    with threadpool_limits(limits=n_jobs), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t = time.perf_counter()
        model.fit(X, y, **kw)
        sec = time.perf_counter() - t
    msgs = ' | '.join(dict.fromkeys(str(w.message)[:200] for w in caught
                                    if 'feature names' not in str(w.message)))
    return model, sec, msgs
