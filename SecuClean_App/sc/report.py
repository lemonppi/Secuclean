"""보고서: 세션 결과를 표 CSV + config.json + report.html로 묶어 ZIP 바이트로 반환."""
import html
import io
import json
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from . import capture, data


def _safe(k):
    return ''.join(ch if ch.isalnum() else '_' for ch in str(k)).strip('_')


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (tuple, set)):
        return list(v)
    return v


def collect(S):
    t = {}
    spec = S.get('spec') or {}
    cfg = {'생성 시각': datetime.now().isoformat(timespec='seconds'), '프로그램': 'SecuClean v2.1'}
    if spec:
        cfg['데이터'] = {'라벨 컬럼': spec.get('label'), '정상 클래스': spec.get('normal'), '시작 시각': spec.get('start'),
                       '종료 시각': spec.get('end'), 'window 기준': data.describe(spec) if spec.get('window') else None, 'window 컬럼': spec.get('window_column'),
                       '그룹(장치) 컬럼': spec.get('group'), '세부 라벨 컬럼': spec.get('detail'),
                       '피처 수': len(spec.get('features', [])), 'rate 원본 피처': spec.get('rate_sources', [])}
    if S.get('raw') is not None:
        cfg['데이터']['행 수'] = len(S['raw'])
        cfg['데이터']['클래스'] = S.get('classes')
    if S.get('diag'):
        g = S['diag']
        t['01_quality'] = g['quality']
        for k, n in [('mult', '02_time_redundancy'), ('cross', '03_cross_window_overlap'), ('gaps', '04_group_gap_sensitivity')]:
            if g.get(k) is not None and len(g[k]):
                t[n] = g[k]
    if S.get('split'):
        r = S['split']
        cls, win = capture.coverage(S['raw'], r['split'], S['classes'])
        t['05_split_class_counts'] = cls.reset_index(names='class')
        if win is not None:
            t['06_split_window_counts'] = win.reset_index(names='window')
        t['07_split_methods'] = r['methods']
        t['08_leakage_audit'] = r['audit']
        if r.get('audit_random') is not None:
            t['09_leakage_audit_random'] = r['audit_random']
        cfg['분할'] = {**r['config'], '그룹 공유 수': r.get('shared'), '무작위 분할 시 그룹 공유 수': r.get('shared_random')}
    if S.get('leak') is not None:
        t['10_leakage_effect'], t['11_leakage_effect_per_class'] = S['leak']
    if S.get('sel'):
        t['12_feature_selection_curve'] = S['sel']['curve']
        t['13_feature_ranking'] = S['sel']['ranking']
        cfg['피처 선택'] = {**S['sel']['settings'], '축약 피처 수': S['sel']['k']}
    if S.get('bench'):
        t['14_model_comparison_validation'] = S['bench']['summary']
        t['15_model_comparison_per_class'] = S['bench']['per_class']
    if S.get('trained'):
        rows = []
        for k, v in S['trained'].items():
            rows.append({'model': k, **v['summary']})
            t[f'20_val_per_class_{_safe(k)}'] = v['per_class']
        t['20_trained_models_validation'] = pd.DataFrame(rows)
        cfg['학습 모델'] = {k: v['bundle']['config'] for k, v in S['trained'].items()}
    if S.get('test_results'):
        rows = []
        for k, v in S['test_results'].items():
            rows.append({'model': k, **v['summary']})
            t[f'30_test_per_class_{_safe(k)}'] = v['per_class']
            t[f'31_test_confusion_{_safe(k)}'] = v['cm'].reset_index(names='actual')
        t['30_test_summary'] = pd.DataFrame(rows)
    if S.get('choice'):
        cfg['추천 선택'] = S['choice']
    return t, cfg


def flatten(cfg, prefix=''):
    rows = []
    for k, v in cfg.items():
        key = f'{prefix} › {k}' if prefix else str(k)
        if isinstance(v, dict):
            rows += flatten(v, key)
        else:
            v = _plain(v)
            if isinstance(v, list):
                v = ', '.join(map(str, v)) if v else '—'
            rows.append((key, '—' if v is None else str(v)))
    return rows


CSS = """
html,body{background:#ffffff}
body{font-family:'Segoe UI','Malgun Gothic',sans-serif;margin:32px auto;max-width:1200px;padding:0 24px;color:#0f172a}
h1{color:#0f766e}h2{margin-top:30px;border-bottom:2px solid #99f6e4;padding-bottom:4px;font-size:18px}
.wrap{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;font-size:12px;margin:8px 0}
td,th{border:1px solid #cbd5e1;padding:4px 8px;text-align:right;white-space:nowrap}
th{background:#f0fdfa}td:first-child,th:first-child{text-align:left}
table.cfg{width:100%;table-layout:fixed}
table.cfg td{text-align:left;white-space:normal;word-break:break-word;vertical-align:top}
table.cfg td:first-child{width:30%;font-weight:600;background:#f8fafc}
.note{color:#475569;font-size:13px}
"""


def _html(tables, cfg):
    p = ['<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">',
         f'<style>{CSS}</style><title>SecuClean 보고서</title></head><body>',
         '<h1>SecuClean 분석 보고서</h1>',
         f'<p class="note">생성: {html.escape(cfg["생성 시각"])} · 수집 그룹은 시간 기반 추정값입니다. '
         'Test는 같은 데이터셋 안의 holdout 평가이며 외부 환경 성능을 보장하지 않습니다.</p>',
         '<h2>설정</h2><table class="cfg">']
    for k, v in flatten(cfg):
        p.append(f'<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>')
    p.append('</table>')
    for name, df in tables.items():
        if name.startswith(('13_', '15_', '20_val_per_class', '30_test_per_class', '31_')):
            continue
        p.append(f'<h2>{html.escape(name)}</h2><div class="wrap">')
        p.append(df.head(60).to_html(index=False, float_format=lambda v: f'{v:,.4f}', border=0, na_rep='—'))
        p.append('</div>')
    p.append('</body></html>')
    return '\n'.join(p)


def build_zip(tables, cfg):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            z.writestr(f'tables/{name}.csv', df.to_csv(index=False).encode('utf-8-sig'))
        z.writestr('config.json', json.dumps(cfg, ensure_ascii=False, indent=2, default=_plain))
        z.writestr('config.csv', pd.DataFrame(flatten(cfg), columns=['항목', '값']).to_csv(index=False).encode('utf-8-sig'))
        z.writestr('report.html', _html(tables, cfg).encode('utf-8'))
    return buf.getvalue()
