"""모델 추천: 앱에서 직접 실행한 모델 비교(Validation) 결과로 순위를 매긴다.

규칙: 우선 지표 내림차순 → equal-window F1 → 피처 수 적은 순 → 모델명.
Speed는 F1 최고치의 99% 이상인 후보 중 추론 처리량이 가장 큰 모델.
"""
import numpy as np
import pandas as pd

from .models import INFO

PRIORITIES = {
    'Recall': '미탐 최소화 (공격을 놓치지 않기)',
    'Precision': '오탐 최소화 (경보의 정확도)',
    'F1': '균형 (Precision·Recall 조화평균)',
    'AP': '임계값과 무관한 분리 능력 (PR 곡선 면적)',
    'Speed': '처리 속도 (F1 최고치의 99% 이상 유지 후보 중)',
}
CLASS_METRIC = {'Recall': 'equal_window_recall', 'Precision': 'equal_window_precision',
                'F1': 'equal_window_f1', 'AP': 'ap', 'Speed': 'rows_per_sec'}
ALL = 'ALL'
MIN_CAPTURES = 3
LOW_SCORE = 0.5
TIE = 0.005


def all_metric(priority, has_normal):
    if has_normal:
        return {'Recall': 'binary_recall', 'Precision': 'binary_precision', 'F1': 'equal_window_f1',
                'AP': 'binary_ap', 'Speed': 'rows_per_sec'}[priority]
    return {'Recall': 'macro_recall', 'Precision': 'macro_precision', 'F1': 'equal_window_f1',
            'AP': 'equal_window_f1', 'Speed': 'rows_per_sec'}[priority]


def candidates(summary, per_class, target, feature_set=None):
    s = summary if not feature_set else summary[summary.feature_set.eq(feature_set)]
    keep = ['model', 'feature_set', 'n_features', 'rows_per_sec', 'model_mib', 'fit_sec', 'convergence_warning']
    if target == ALL:
        return s.copy().reset_index(drop=True)
    p = per_class[per_class['class'].eq(target)].drop(columns=['class'])
    p = p.rename(columns={'equal_window_f1': 'class_f1'})
    t = s[keep + ['equal_window_f1']].merge(p, on=['model', 'feature_set'], validate='one_to_one')
    return t.reset_index(drop=True)


def rank(table, target, priority, has_normal):
    metric = all_metric(priority, has_normal) if target == ALL else CLASS_METRIC[priority]
    if target != ALL and metric == 'equal_window_f1':
        metric = 'class_f1'
    f1 = 'equal_window_f1' if target == ALL else 'class_f1'
    h = table.copy()
    if priority == 'Speed':
        h = h[h[f1] >= .99 * table[f1].max()]
    cols = list(dict.fromkeys([metric, f1, 'n_features', 'model', 'feature_set']))
    asc = [c not in (metric, f1) for c in cols]
    h = h.sort_values(cols, ascending=asc, kind='stable').reset_index(drop=True)
    h.insert(0, 'rank', np.arange(1, len(h) + 1))
    h.insert(1, 'score', h[metric])
    return h, metric


def warnings_for(ranked, target, priority):
    out = []
    top = ranked.iloc[0]
    if target != ALL and 'captures' in top and pd.notna(top['captures']):
        n = int(top['captures'])
        if n < MIN_CAPTURES:
            out.append(('error' if n <= 1 else 'warning',
                        f'Validation에 이 공격의 독립 수집 그룹이 {n}개뿐입니다. 순위가 소수의 수집 사례에 좌우되므로 참고용입니다.'))
    if priority != 'Speed' and float(top['score']) < LOW_SCORE:
        out.append(('error', f'1위 모델도 {priority} {top["score"]:.1%}입니다. 어떤 모델로도 안정적으로 탐지하기 어렵습니다. '
                             '모델 선택보다 데이터(독립 수집 사례) 보강이 우선입니다.'))
    if len(ranked) > 1 and priority != 'Speed':
        gap = float(top['score'] - ranked.iloc[1]['score'])
        if gap < TIE:
            r2 = ranked.iloc[1]
            out.append(('info', f'2위({r2["model"]} · {r2["feature_set"]})와 차이가 {gap * 100:.2f}%p로 사실상 동률입니다. '
                                '속도·파일 크기도 함께 고려하세요.'))
    if bool(top.get('convergence_warning', False)):
        out.append(('info', '이 모델은 학습 중 수렴 경고가 있었습니다(고정 반복 횟수 도달).'))
    return out


def recommend(summary, per_class, target, priority, has_normal, feature_set=None):
    table = candidates(summary, per_class, target, feature_set)
    ranked, metric = rank(table, target, priority, has_normal)
    return dict(ranked=ranked, metric=metric, top=ranked.iloc[0], warnings=warnings_for(ranked, target, priority))


def matrix(summary, per_class, targets, has_normal, feature_set=None):
    rows = []
    for t in targets:
        for pr in PRIORITIES:
            r = recommend(summary, per_class, t, pr, has_normal, feature_set)
            lvl = max([{'info': 0, 'warning': 1, 'error': 2}[k] for k, _ in r['warnings']] or [-1])
            rows.append(dict(target=t, priority=pr, model=r['top'].model, feature_set=r['top'].feature_set,
                             score=float(r['top'].score), warn=lvl))
    return pd.DataFrame(rows)


def label(name):
    return INFO.get(name, (name,))[0]
