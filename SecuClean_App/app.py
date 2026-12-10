"""SecuClean v2.1 — 보안 데이터 시간 중복 정제 · 누수 방지 분할 · 모델 비교/추천 · 탐지 프로그램.

시간 구간이 있는 보안 데이터(윈도우 집계, 플로우 등)를 대상으로 한다.
불러오기(컬럼 매핑) → 시간 중복 진단 → 누수 방지 분할 → 전처리·피처 선택 → 모델 비교·추천 → 학습·Test → 탐지
"""
import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sc import bench, capture, data, detector, evaluate, leakage, models, prep, recommend, report, select, ui
from sc.data import WINDOW

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='SecuClean', page_icon='🛡️', layout='wide')
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1500px}
[data-testid="stMetric"]{background:#132031}
[data-testid="stMetricValue"]{color:#5eead4}
.sc-card{border:1px solid #2DD4BF55;border-radius:14px;padding:18px 22px;background:#10202f;margin:6px 0 12px 0}
.sc-card h3{margin:0 0 4px 0;color:#5eead4}
.sc-step{border:1px solid #334155;border-radius:10px;padding:10px 12px;background:#132031;min-height:128px}
.sc-step b{color:#5eead4}
</style>""", unsafe_allow_html=True)

S = st.session_state
N_JOBS = 4
DOWNSTREAM = ['diag', 'split', 'prepared', 'info', 'sel', 'feature_sets', 'leak', 'bench', 'choice', 'trained',
              'test_results', 'predictions', 'report_zip']


def reset(keys):
    for k in keys:
        S.pop(k, None)


def need(key, msg):
    if S.get(key) is None:
        st.info(msg)
        st.stop()


def header(title, caption):
    st.title(title)
    st.caption(caption)


def classes():
    return S.get('classes', [])


def normal():
    return (S.get('spec') or {}).get('normal')


def targets():
    nm = normal()
    return [recommend.ALL] + [c for c in classes() if c != nm]


def tlabel(t):
    return '전체 공격 (종합)' if t == recommend.ALL and normal() else ('전체 클래스 (종합)' if t == recommend.ALL else t)


def wsort(values):
    return [capture.wlabel(w) for w in sorted(values)]


def feature_sets():
    fs = S.get('feature_sets')
    if fs:
        return fs
    if S.get('info'):
        return {'전체 피처': S.info['candidates']}
    return {}


def make_bundle(model, feats, mname, fsname, train_rows, quick):
    spec = dict(S.spec)
    return dict(model=model, features=list(feats), classes=classes(), spec=spec,
                rate_sources=S.info['rate_sources'], medians={f: S.info['medians'].get(f, 0.0) for f in feats},
                config=dict(family=mname, feature_set=fsname, n_features=len(feats), train_rows=train_rows, quick=quick,
                            params=models.params(mname), split=S.split['config'],
                            trained_at=datetime.now().isoformat(timespec='seconds')))


# ─────────────────────────── 대시보드 ───────────────────────────
def page_dashboard():
    header('SecuClean', '시간 구간 단위로 집계된 보안 데이터의 중복을 진단하고, 누수 없이 분할해, 목적에 맞는 탐지 모델을 추천·학습합니다.')
    steps = [('① 불러오기', '파일 스캔 → 컬럼 매핑 확인', 'raw'), ('② 시간 중복 진단', '같은 시간이 여러 행에 반복되는지', 'diag'),
             ('③ 누수 방지 분할', '수집 그룹 단위 / 시간순 분할', 'split'), ('④ 전처리·피처 선택', 'rate 피처, Train 전용 선택', 'sel'),
             ('⑤ 모델 비교·추천', '공격 유형 × 우선 지표', 'bench'), ('⑥ 학습·Test', '확정 모델 평가', 'test_results'),
             ('⑦ 탐지', 'CSV 입력 → 공격 유형 판정', 'predictions')]
    for c, (t, d, key) in zip(st.columns(len(steps)), steps):
        v = S.get(key)
        done = v is not None and not (isinstance(v, (dict, list)) and len(v) == 0)
        c.markdown(f'<div class="sc-step"><b>{t}</b><br><span style="font-size:.85rem">{d}</span><br>'
                   f'<span style="color:{"#5eead4" if done else "#94A3B8"}">{"● 완료" if done else "○ 대기"}</span></div>',
                   unsafe_allow_html=True)
    st.write('')
    if S.get('raw') is None:
        st.subheader('이 프로그램이 해결하는 문제')
        st.markdown("""
- **시간 중복**: 같은 트래픽을 여러 길이의 window로 집계하거나, window가 서로 겹치게 만들면 같은 시간이 여러 행에 반복해서 들어갑니다.
- **분할 누수**: 행 단위로 무작위 분할하면 같은 수집 세션, 같은 시각의 관측이 학습과 평가에 동시에 들어갑니다. 그러면 모델이 처음 보는 공격을 탐지하는 능력보다 점수가 높게 나옵니다.
- **정제**: 시간축에서 이어진 관측을 **수집 그룹**으로 묶고 그룹 단위로 분할합니다. 그룹이 하나뿐인 클래스는 시간순으로 자르고 경계를 비워둡니다. 이렇게 해서 분할 간 시간 겹침을 없앱니다.
- **추천**: 여러 모델을 같은 조건으로 학습해 Validation에서 비교합니다. 방어할 공격과 중요한 지표(미탐·오탐·균형·속도)에 맞는 모델을 추천합니다.

**02 데이터 불러오기**에서 CSV·ZIP 경로를 입력해 시작하세요.
""")
        return
    d = S.raw
    items = [('데이터', f'{len(d):,}행', f'클래스 {len(classes())}개 · 피처 {len(S.spec["features"])}개')]
    g = S.get('diag')
    if g and g.get('mult') is not None and len(g['mult']):
        m = g['mult'][g['mult'].scope.eq('전체 통합')]
        items.append(('같은 시간 반복 관측', f'{m.multiplicity.max():.1f}배', '관측 시간 합 ÷ 실제 관측 시간 (최대 범주)'))
    if S.get('split'):
        a = S.split['audit']
        items.append(('분할 간 시간 겹침', f"{int(a[['a_rows_overlapping_b', 'b_rows_overlapping_a']].sum().sum()):,}행"))
    if S.get('leak') is not None:
        r = S.leak[0]
        items.append(('누수로 부풀려진 점수', f"{(r.equal_window_f1.iloc[0] - r.equal_window_f1.iloc[1]) * 100:+.1f}%p",
                      '무작위 분할 vs 누수 방지 분할, 같은 모델의 Validation Macro-F1 차이'))
    if S.get('bench'):
        b = S.bench['summary'].sort_values('equal_window_f1', ascending=False).iloc[0]
        items.append(('비교 최고 F1', ui.pct(b.equal_window_f1), f'Validation · {b.model} · {b.feature_set}'))
    if S.get('test_results'):
        k, v = list(S.test_results.items())[-1]
        items.append(('최종 Test F1', ui.pct(v['summary']['equal_window_f1']), k))
    ui.metrics(items)
    st.subheader('현재 데이터의 핵심 발견')
    lines = []
    if g and g.get('mult') is not None and len(g['mult']):
        m = g['mult'][g['mult'].scope.eq('전체 통합')]
        lines.append('**시간 중복**: ' + ', '.join(f'{r.category} {r.multiplicity:.1f}배' for r in m.itertuples()) +
                     ' — 같은 시간이 평균 이만큼 반복해서 학습 데이터에 들어갑니다.')
    if g and g.get('cross') is not None and len(g['cross']):
        c = g['cross']
        lines.append(f"**window 간 겹침**: 가장 짧은 window({c.reference.iloc[0]}) 행의 {c.ref_overlap_pct.min():.1f}–"
                     f"{c.ref_overlap_pct.max():.1f}%가 다른 window와 같은 시간을 공유합니다.")
    if S.get('split'):
        r = S.split
        if r.get('audit_random') is not None:
            lines.append(f"**분할 누수**: 행 무작위 분할이었다면 Validation 행의 {r['audit_random'].b_overlap_pct.iloc[0]:.1f}%가 "
                         f"Train과 시간이 겹칩니다. 누수 방지 분할 후에는 0행입니다.")
    if S.get('leak') is not None:
        r = S.leak[0]
        lines.append(f"**점수 부풀림**: 같은 모델이 무작위 분할에서는 {ui.pct(r.equal_window_f1.iloc[0])}, "
                     f"누수 방지 분할에서는 {ui.pct(r.equal_window_f1.iloc[1])}를 기록했습니다.")
    if S.get('sel'):
        lines.append(f"**피처 선택**: Train 내부 검증으로 {len(S.sel['all'])}개 중 {S.sel['k']}개를 축약 피처로 골랐습니다.")
    if S.get('bench'):
        b = S.bench['summary'].sort_values('equal_window_f1', ascending=False).iloc[0]
        lines.append(f"**모델 비교**: {len(S.bench['summary'])}개 조합 중 {b.model} · {b.feature_set}의 Validation F1이 가장 높습니다.")
    st.markdown('\n'.join(f'- {l}' for l in lines) if lines else '분석 단계를 진행하면 이곳에 결과가 요약됩니다.')
    st.caption('수집 그룹은 시간 기반 추정값입니다. 같은 데이터셋 안의 holdout 평가이므로 외부 환경 일반화는 별도 검증이 필요합니다.')


# ─────────────────────────── 데이터 불러오기 ───────────────────────────
def page_data():
    header('데이터 불러오기', 'CSV 파일, 폴더, ZIP(내부 CSV·tar.xz 포함)을 읽습니다. 파일명 규칙은 필요 없습니다.')
    st.markdown('**1. 파일 스캔**')
    paths = st.text_area('파일 또는 폴더 경로 (한 줄에 하나)', S.get('paths_text', ''),
                         placeholder=r'C:\data\dataset.zip  또는  C:\data\csv_folder  또는  C:\data\flows.csv')
    up = st.file_uploader('또는 파일 업로드 (대용량은 경로 입력 권장)', type=['csv', 'zip'], accept_multiple_files=True)
    if st.button('스캔', type='primary'):
        try:
            if up:
                tmp = ROOT / '.upload'
                tmp.mkdir(exist_ok=True)
                lines = []
                for f in up:
                    p = tmp / f.name
                    p.write_bytes(f.getbuffer())
                    lines.append(str(p))
            else:
                lines = [l for l in paths.splitlines() if l.strip()]
                if not lines:
                    raise ValueError('경로를 입력하세요.')
            with st.spinner('파일 구성 확인 중'):
                sc_ = data.scan(lines)
            reset(DOWNSTREAM + ['raw', 'classes'])
            S.scan, S.paths_text, S.paths = sc_, paths, lines
            S.spec = data.guess(sc_)
            st.rerun()
        except Exception as e:
            st.error(f'스캔 실패: {e}')
    if S.get('scan') is None:
        st.stop()
    scn, spec = S.scan, S.spec
    files = scn['files']
    st.caption(f"파일 {len(files)}개 · 공통 컬럼 {len(scn['columns'])}개 · 표본 {len(scn['sample']):,}행")
    with st.expander('파일 목록'):
        ui.table(files.assign(columns=files['columns'].map(len)).rename(
            columns={'file': '파일', 'columns': '컬럼 수', 'window_from_name': '파일명의 window(초)'}))

    st.markdown('**2. 컬럼 매핑 확인** — 자동 추정 결과입니다. 데이터에 맞게 수정하세요.')
    cols = scn['columns']
    none = '(없음)'
    opt = [none] + cols
    s = scn['sample']
    c1, c2, c3 = st.columns(3)
    label = c1.selectbox('라벨(공격 유형) 컬럼', cols, index=cols.index(spec['label']) if spec['label'] in cols else 0)
    vals = s[label].dropna().astype(str).str.strip().value_counts()
    nopt = [none] + list(vals.index)
    nm = c2.selectbox('정상 클래스 값', nopt, index=nopt.index(spec['normal']) if spec['normal'] in nopt else 0,
                      help='정상 트래픽을 나타내는 라벨 값. 없으면 (없음) — 정상/공격 이진 지표가 빠집니다.')
    c3.caption('표본 라벨 값 (각 파일 앞부분, 전체 분포 아님)')
    c3.dataframe(vals.rename('표본 행').head(12), height=150)
    c1, c2, c3 = st.columns(3)
    start = c1.selectbox('시작 시각 컬럼', opt, index=opt.index(spec['start']) if spec['start'] in opt else 0)
    end = c2.selectbox('종료 시각 컬럼', opt, index=opt.index(spec['end']) if spec['end'] in opt else 0,
                       help='없으면 시작 시각 + window 길이로 계산합니다.')
    modes = {'column': 'window 길이 컬럼', 'duration': '종료 − 시작 시각', 'filename': '파일명 (예: _5sec, 10s)', 'none': '없음 (단일 관측 단위)'}
    mode = c3.selectbox('window 길이 기준', list(modes), index=list(modes).index(spec['window']), format_func=modes.get)
    wcol = None
    if mode == 'column':
        num = [c for c in cols if c != label]
        wcol = c3.selectbox('window 컬럼', num, index=num.index(spec['window_column']) if spec['window_column'] in num else 0)
    c1, c2 = st.columns(2)
    group = c1.selectbox('그룹 컬럼 (장치·호스트, 선택)', opt, index=opt.index(spec['group']) if spec['group'] in opt else 0,
                         help='시간 겹침을 같은 장치 안에서 계산할 때 씁니다.')
    detail = c2.selectbox('세부 라벨 컬럼 (선택)', opt, index=opt.index(spec['detail']) if spec['detail'] in opt else 0,
                          help='같은 공격 시나리오를 묶는 세부 라벨. 시간 중복 계산 단위에 씁니다.')
    meta = {label, start, end, wcol, group, detail} - {none, None}
    numeric = [c for c in cols if c not in meta and data._numeric_ratio(s[c]) > .99 and not data.ID_LIKE.search(c)]
    default_feats = [f for f in spec['features'] if f in numeric] or numeric
    pfx_of = {c: re.split(r'[_\-]', c, maxsplit=1)[0] if re.search(r'[_\-]', c) else '(기타)' for c in numeric}
    prefixes = pd.Series(list(pfx_of.values())).value_counts()
    if 2 <= int((prefixes[prefixes.index != '(기타)'] >= 3).sum()) <= 12:
        pfx = st.multiselect('피처 그룹 (접두사)', list(prefixes.index), default=list(prefixes.index),
                             format_func=lambda p: f'{p} ({prefixes[p]}개)',
                             help='예: 실시간 패킷만 쓸 환경이면 로그(log) 피처 그룹을 빼세요.')
        base_feats = [f for f in default_feats if pfx_of[f] in pfx]
    else:
        base_feats = default_feats
    with st.expander(f'학습 피처 {len(base_feats)}개 (숫자형 컬럼 자동 선택, 직접 수정 가능)'):
        feats = st.multiselect('학습 피처', numeric, default=base_feats, label_visibility='collapsed')
    draft = dict(label=label, normal=None if nm == none else nm, start=None if start == none else start,
                 end=None if end == none else end, window=mode, window_column=wcol,
                 group=None if group == none else group, detail=None if detail == none else detail, features=feats)
    rc = data.rate_candidates(draft, s)
    rates = st.multiselect('초당 값(rate)을 추가할 개수형 피처', [f for f in feats if f in numeric], default=rc,
                           help='window 길이가 여러 개일 때만 사용합니다. 개수 ÷ window 길이를 새 피처로 추가하고 원본은 유지합니다.',
                           disabled=mode == 'none')
    draft['rate_sources'] = rates if mode != 'none' else []
    if mode == 'filename' and files.window_from_name.isna().any():
        st.warning('파일명에서 window 길이를 찾지 못한 파일이 있습니다: ' + ', '.join(files.file[files.window_from_name.isna()].head(5)))

    st.markdown('**3. 불러오기**')
    if st.button('이 매핑으로 불러오기', type='primary', disabled=not feats):
        try:
            bar = st.progress(0., text='읽는 중')
            d = data.load(S.paths, draft, lambda i, n, name: bar.progress(i / n, text=f'{name} ({i}/{n})'))
            if WINDOW in d and d[WINDOW].nunique() > data.MAX_WINDOWS:
                raise ValueError(f'window 길이 종류가 {d[WINDOW].nunique()}개입니다. 연속값(플로우 지속시간 등)은 window가 아닙니다. '
                                 '"없음"을 선택하세요.')
            reset(DOWNSTREAM)
            S.spec, S.raw = draft, d
            S.classes = data.classes_of(d, draft['normal'])
            bar.progress(1., text='완료')
            st.rerun()
        except Exception as e:
            st.error(f'불러오기 실패: {e}')
    if S.get('raw') is None:
        st.stop()
    d = S.raw
    ws = capture.windows_of(d)
    ui.metrics([('행', f'{len(d):,}'), ('파일', d._file.nunique()), ('클래스', len(classes())),
                ('window', ', '.join(capture.wlabel(w) for w in ws[:6]) + (' …' if len(ws) > 6 else '') if ws else '단일'),
                ('시간 정보', '있음' if capture.has_time(d) else '없음')])
    cl_all = data.classes_of(d, None)
    nopts = ['(없음)'] + sorted(cl_all)
    cur = S.spec['normal'] if S.spec['normal'] in nopts else '(없음)'
    new_nm = st.selectbox('정상 클래스 (전체 클래스 기준)', nopts, index=nopts.index(cur),
                          help='표본에서 못 찾았거나 잘못 지정했다면 여기서 바꾸세요. 이후 단계는 다시 실행해야 합니다.')
    if new_nm != cur:
        S.spec = {**S.spec, 'normal': None if new_nm == '(없음)' else new_nm}
        S.classes = data.classes_of(d, S.spec['normal'])
        reset(DOWNSTREAM)
        st.rerun()
    if ws and len(ws) > 1:
        keep = st.multiselect('분석에 사용할 window', ws, default=ws, format_func=capture.wlabel)
        if set(keep) != set(ws) and st.button('선택한 window만 남기기'):
            S.raw = d[d[WINDOW].isin(keep)].reset_index(drop=True)
            reset(DOWNSTREAM)
            S.classes = data.classes_of(S.raw, S.spec['normal'])
            st.rerun()
    by = d[WINDOW].map(capture.wlabel) if WINDOW in d else pd.Series('전체', index=d.index)
    t = pd.crosstab(by, d._label.astype(str)).reindex(columns=classes(), fill_value=0)
    order = wsort(ws) if ws else ['전체']
    t = t.reindex(order)
    st.subheader('window × 클래스 행 수')
    long = t.reset_index(names='window').melt(id_vars='window', var_name='class', value_name='rows')
    pal = ui.palette(classes())
    ui.chart(alt.Chart(long).mark_bar().encode(
        x=alt.X('window:N', sort=order, title='window', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('rows:Q', title='행 수'),
        color=alt.Color('class:N', sort=classes(), scale=alt.Scale(domain=list(pal), range=list(pal.values()))),
        tooltip=['window', 'class', alt.Tooltip('rows:Q', format=',')]).properties(height=280))
    ui.table(t.reset_index(names='window'))
    st.caption('짧은 window일수록 같은 시간을 잘게 나눠 행이 많아집니다. 행이 많다고 독립 관측이 많은 것은 아닙니다.')


# ─────────────────────────── 품질 · 시간 중복 진단 ───────────────────────────
def page_diag():
    header('품질 · 시간 중복 진단', '원본을 수정하지 않고 품질과 시간 구조를 확인합니다.')
    need('raw', '데이터 불러오기를 먼저 실행하세요.')
    d = S.raw
    timed = capture.has_time(d)
    if not S.get('diag'):
        with st.spinner('시간 구조 분석 중'):
            q, invalid, dup = capture.quality(d, S.spec['features'])
            S.diag = dict(quality=q, invalid=int(invalid.sum()), duplicates=dup,
                          zero=prep.zero_table(d, S.spec['features'], classes()),
                          mult=capture.observation_multiplicity(d, normal()) if timed else None,
                          cross=capture.cross_window_overlap(d) if timed else None,
                          gaps=capture.gap_sensitivity(d) if timed else None)
    g = S.diag
    items = [('오류 행 (라벨·시간)', f"{g['invalid']:,}"), ('피처 값이 완전히 같은 행', f"{g['duplicates']:,}",
                                                      '삭제하지 않습니다. 같은 시간대의 빈 구간 등 실제 관측일 수 있습니다.')]
    if timed and len(g['mult']):
        m = g['mult'][g['mult'].scope.eq('전체 통합')]
        for r in m.itertuples():
            items.append((f'{r.category}: 같은 시간 반복', f'{r.multiplicity:.1f}배', '관측 시간 합 ÷ 실제 관측 시간(합집합)'))
        items.append(('추정 수집 그룹', f"{int(g['gaps'].iloc[0].groups):,}개", 'gap 0초 기준'))
    ui.metrics(items)
    if not timed:
        st.warning('시간 정보가 없어 시간 중복·수집 그룹 진단을 할 수 없습니다. 분할은 클래스 층화 무작위 분할로 대체되며 누수 방지를 보장하지 않습니다.')
    tabs = st.tabs(['시간 중복', 'window 간 겹침', '수집 그룹 추정', '품질 · All-zero'])
    with tabs[0]:
        if timed and len(g['mult']):
            v = g['mult'].copy()
            order = [s for s in dict.fromkeys(v.scope)]
            ui.chart(ui.bars(v, 'scope', 'multiplicity', color='category', title='관측 반복 배수 (1.0 = 중복 없음)', fmt='.2f',
                             sort=order, palette={'공격': ui.BAD, '정상': ui.MUTED, '전체': ui.ACCENT}))
            ui.table(v.round(2))
            st.caption('같은 window 길이 안에서 1보다 크면 window끼리 겹치게(stride < window) 만들어졌다는 뜻입니다. '
                       '"전체 통합"이 크면 같은 시간이 여러 window 파일에 반복 집계된 것입니다. 행을 지우지 않고, 같은 시간을 같은 split에 묶어 해결합니다.')
        else:
            st.info('시간 정보가 필요합니다.')
    with tabs[1]:
        c = g.get('cross')
        if c is not None and len(c):
            ui.chart(ui.bars(c, 'window', 'ref_overlap_pct', fmt='.2f', sort=list(c.window), domain=[0, 100],
                             title=f'{c.reference.iloc[0]} window 행 중 해당 window와 시간이 겹치는 비율 (%)'))
            ui.table(c.round(2))
            st.caption('파일은 서로 다르지만 같은 트래픽을 다른 길이로 자른 것입니다. 무작위로 나누면 같은 시간이 학습과 평가에 함께 들어갑니다.')
        else:
            st.info('window가 2종 이상이고 시간 정보가 있어야 비교할 수 있습니다.')
    with tabs[2]:
        if timed:
            ui.table(g['gaps'])
            st.caption('모든 행을 한 시간축에 놓고, 앞 구간들의 최대 종료 시각 이후에 시작하면 새 그룹으로 나눕니다. '
                       'gap을 바꿔도 그룹 수가 비슷하면 추정이 안정적입니다. 실제 실험 ID는 아닙니다.')
        else:
            st.info('시간 정보가 필요합니다.')
    with tabs[3]:
        ui.table(g['quality'])
        z = g['zero']
        if len(z):
            st.markdown('**피처가 모두 0인 행 비율 (%, 삭제하지 않고 표시만)**')
            zz = z.reset_index()
            zz.columns = ['window'] + list(zz.columns[1:])
            zz['window'] = zz['window'].map(capture.wlabel) if WINDOW in d else '전체'
            long = zz.melt(id_vars='window', var_name='class', value_name='pct')
            ui.chart(ui.heatmap(long, 'class', 'window', 'pct', domain=(0, max(1, float(np.nanmax(z.to_numpy())))),
                                fmt='.1f', x_sort=classes(), y_sort=list(zz.window)))
            st.caption('패킷이 없는 구간도 실제 관측이므로 삭제하지 않습니다.')


# ─────────────────────────── 누수 방지 분할 ───────────────────────────
def page_split():
    header('누수 방지 분할', '수집 그룹이 충분한 클래스는 그룹 통째로, 그룹이 부족한 클래스는 시간순으로 나누고 경계를 비웁니다.')
    need('raw', '데이터 불러오기를 먼저 실행하세요.')
    d = S.raw
    timed = capture.has_time(d)
    point = timed and float((d['_end'] > d['_start']).mean()) < .5
    if point:
        st.info('관측 구간의 길이가 0인 순간 이벤트 데이터입니다. 가까운 이벤트를 같은 수집 그룹으로 묶도록 gap 기본값을 60초로 둡니다.')
    with st.form('split_form'):
        c1, c2, c3, c4 = st.columns(4)
        ratio = c1.select_slider('Train / Validation / Test', ['60/20/20', '70/15/15', '80/10/10'], value='70/15/15')
        seed = c2.number_input('Random seed', 0, 99999, 42)
        emb = c3.number_input('시간순 분할 경계 embargo (초)', 0.0, 3600.0, 10.0, disabled=not timed)
        gap = c4.number_input('수집 그룹 연결 gap (초)', 0.0, 3600.0, 60.0 if point else 0.0, disabled=not timed,
                              help='이 시간 이내로 떨어진 구간은 같은 그룹으로 묶습니다. 순간 이벤트(시작=종료) 데이터는 1~60초 권장.')
        scopes = {'global': '전체 시간축 (보수적) — 다른 클래스라도 시간이 이어지면 같은 그룹',
                  'class': '클래스별 시간축 — 정상 트래픽 속에 공격이 섞여 수집된 데이터용'}
        scope = st.radio('수집 그룹 추정 범위', list(scopes), format_func=scopes.get, horizontal=True, disabled=not timed,
                         index=list(scopes).index(S.get('split_scope', 'global')))
        go = st.form_submit_button('분할 실행 및 누수 검증', type='primary')
    if go:
        try:
            with st.spinner('수집 그룹 추정, 분할, 누수 감사 중'):
                ratios = [int(v) / 100 for v in ratio.split('/')]
                S.split_scope = scope
                r = capture.split(d, classes(), ratios, int(seed), float(gap), float(emb), scope=scope)
                gc = r['methods'][r['methods'].method.eq('그룹 단위 배정')]['class'].tolist() if timed else None
                same = scope == 'class'
                r['audit'], r['shared'], r['n_groups'] = capture.audit(d, r['split'], r['capture_id'], gc, same)
                r['audit_random'] = r['shared_random'] = None
                if timed:
                    rs = capture.random_split(d.loc[r['split'].notna()], ratios, int(seed)).reindex(d.index)
                    r['audit_random'], r['shared_random'], _ = capture.audit(d, rs, r['capture_id'], gc, same)
                reset([k for k in DOWNSTREAM if k != 'diag'])
                S.split = r
                S.prepared, S.info = prep.prepare(d, r, S.spec, classes())
            st.success('분할 완료. 전처리(rate 추가, 결측 대체)까지 적용했습니다.')
        except Exception as e:
            st.error(str(e))
    if not S.get('split'):
        st.stop()
    r = S.split
    cls, win = capture.coverage(d, r['split'], classes())
    a = r['audit']
    items = [('분할 간 시간 겹침 행', f"{int(a[['a_rows_overlapping_b', 'b_rows_overlapping_a']].sum().sum()):,}"),
             ('경계 제외 행', f"{int(r['split'].isna().sum()):,}")]
    if timed:
        items.insert(0, ('그룹 공유', f"{r['shared']} / {r['n_groups']}", '그룹 단위 배정 대상 그룹 중 여러 split에 걸친 수'))
        items.append(('무작위 분할 시 그룹 공유', f"{r['shared_random']} / {r['n_groups']}", '같은 행을 행 단위로 섞었을 때'))
    else:
        st.warning('시간 정보가 없어 클래스 층화 무작위 분할을 사용했습니다. 시간 누수 여부를 검증할 수 없습니다.')
    ui.metrics(items)
    t1, t2, t3 = st.tabs(['누수 비교', '분할 결과', '누수 영향 실험 (성능)'])
    with t1:
        if r.get('audit_random') is not None:
            both = pd.concat([a.assign(method='누수 방지 분할'), r['audit_random'].assign(method='행 무작위 분할')])
            both['pair'] = both.split_a + ' ↔ ' + both.split_b
            ui.chart(ui.bars(both, 'pair', 'b_overlap_pct', color='method', domain=[0, 100], fmt='.1f',
                             title='뒤쪽 split의 행 중 앞쪽 split과 같은 장치·같은 시각이 겹치는 비율 (%)',
                             palette={'누수 방지 분할': ui.ACCENT, '행 무작위 분할': ui.BAD}))
            ui.table(both[['method', 'split_a', 'split_b', 'rows_a', 'rows_b', 'a_rows_overlapping_b',
                           'b_rows_overlapping_a', 'b_overlap_pct']].round(2))
            st.caption('시간 겹침은 같은 패킷이라는 증명은 아니지만, 같은 장치의 같은 시각 트래픽이 학습과 평가에 함께 쓰였다는 누수 위험 지표입니다.')
            if float((d['_end'] > d['_start']).mean()) < .5:
                st.info('순간 이벤트(구간 길이 0)는 시간 겹침이 항상 0이므로, 누수는 위의 "그룹 공유" 수로 판단합니다.')
        else:
            ui.table(a)
    empty = cls[(cls == 0).any(axis=1)]
    if len(empty):
        hint = (' 정상 트래픽과 같은 시간대에 수집된 공격이라면 "클래스별 시간축"으로 다시 분할하세요.'
                if r['config'].get('scope') == 'global' else ' gap을 줄이거나 비율을 조정하세요.')
        st.error('일부 split에 행이 없는 클래스: ' + ', '.join(empty.index) + '. 이 클래스는 평가할 수 없습니다.' + hint)
    if r['config'].get('scope') == 'class':
        st.caption('클래스별 시간축: 시간 겹침은 같은 장치·같은 클래스 기준으로 셉니다. 다른 클래스의 같은 시각 트래픽은 서로 다른 관측으로 봅니다.')
    with t2:
        st.markdown('**클래스별 분할 방식**')
        ui.table(r['methods'])
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('**클래스 × split 행 수**')
            ui.table(cls.reset_index(names='class'))
        with c2:
            if win is not None:
                st.markdown('**window × split 행 수**')
                ui.table(win.reset_index(names='window'))
        if timed and len(r['assignments']):
            asg = pd.crosstab(r['assignments'].dominant, r['assignments'].split).reindex(columns=capture.SPLITS, fill_value=0)
            few = asg[(asg[['val', 'test']] < 2).any(axis=1)]
            if len(few):
                st.warning('Validation 또는 Test의 수집 그룹이 2개 미만인 클래스: ' + ', '.join(few.index) +
                           '. 이 클래스의 점수는 소수의 수집 사례에 좌우됩니다.')
    with t3:
        st.write('같은 모델·같은 표본 크기로 두 분할 방식의 Validation 점수를 비교해, 누수가 성능을 얼마나 부풀리는지 측정합니다.')
        c1, c2 = st.columns(2)
        avail = [m for m in ['XGB', 'LGBM', 'RF', 'ET', 'CatBoost', 'DT'] if models.available(m)]
        mname = c1.selectbox('실험 모델', avail, format_func=recommend.label)
        ntr = c2.select_slider('Train 표본 행 수', [20000, 40000, 60000, 100000], value=40000)
        if st.button('누수 영향 실험 실행', type='primary'):
            bar = st.progress(0., text='준비')
            S.leak = leakage.run(S.prepared, S.info['candidates'], classes(), normal(), mname, ntr, ntr // 2, 42, N_JOBS,
                                 lambda p, t: bar.progress(p, text=t))
        if S.get('leak') is not None:
            res, pcl = S.leak
            gapv = res.equal_window_f1.iloc[0] - res.equal_window_f1.iloc[1]
            ui.metrics([('무작위 분할 F1', ui.pct(res.equal_window_f1.iloc[0])), ('누수 방지 분할 F1', ui.pct(res.equal_window_f1.iloc[1])),
                        ('부풀려진 점수', f'{gapv * 100:+.1f}%p')] +
                       ([('무작위 분할의 공유 그룹', f'{int(res.shared_groups.iloc[0]):,}개')] if res.shared_groups.notna().all() else []))
            ui.chart(ui.bars(pcl, 'class', 'equal_window_f1', color='scenario', domain=[0, 1], sort=classes(),
                             title='클래스별 Validation F1', palette={leakage.RANDOM: ui.BAD, leakage.SAFE: ui.ACCENT}))
            ui.table(res.round(4))
            st.caption('무작위 분할의 높은 점수는 학습 때 본 수집 그룹을 다시 맞힌 결과입니다. 처음 보는 공격 세션에 대한 성능은 누수 방지 분할 점수에 가깝습니다.')


# ─────────────────────────── 전처리 · 피처 선택 ───────────────────────────
def page_prep():
    header('전처리 · 피처 선택', '모든 통계는 Train에서만 계산합니다. 불러온 데이터가 바뀌면 다시 계산합니다.')
    need('prepared', '누수 방지 분할을 먼저 실행하세요.')
    x, info = S.prepared, S.info
    tr = x[x.split.eq('train')]
    ui.metrics([('입력 피처', f"{len(info['base'])}개"), ('추가 rate 피처', f"{len(info['rates'])}개"),
                ('선택 후보 합계', f"{len(info['candidates'])}개", 'window 길이가 여러 개면 window_sec 포함'),
                ('결측·무한대 행', f"{info['nonfinite_rows']:,}", 'Train 중앙값으로 대체')])
    t1, t2, t3 = st.tabs(['피처 선택', 'Rate 피처', 'Window 가중치'])
    with t1:
        st.markdown("""**방법 (Validation·Test 미사용)**
① Train을 같은 누수 방지 규칙으로 내부 학습 80% / 내부 검증 20%로 나눕니다 (seed 3개).
② 내부 학습 표본에서 상호정보량(MI)으로 순위를 매기고, 순위상관 0.95 이상인 중복 피처를 뺍니다.
③ 상위 k개로 빠른 모델(HistGradientBoosting)을 학습해 내부 검증 Macro-F1 평균을 봅니다.
④ 최고 점수의 99% 이상인 가장 작은 k를 **축약 피처**로 정합니다. seed가 고정되어 같은 데이터면 같은 결과가 나옵니다.""")
        if st.button('피처 선택 실행' if not S.get('sel') else '다시 실행', type='primary'):
            bar = st.progress(0., text='준비')
            S.sel = select.run(x, info, classes(), progress=lambda p, t: bar.progress(min(p, 1.), text=t), n_jobs=N_JOBS)
            S.feature_sets = {'전체 피처': info['candidates'], '축약 피처': S.sel['compact']}
            reset(['bench', 'choice'])
        if S.get('sel'):
            sel = S.sel
            cv = sel['curve']
            ui.metrics([('축약 피처', f"{sel['k']}개", f"후보 {len(sel['all'])}개 → 중복 제외 {len(sel['kept'])}개"),
                        ('내부 검증 F1 (축약)', ui.pct(cv.loc[cv.k.eq(sel['k']), 'score'].iloc[0])),
                        ('내부 검증 F1 (최고)', ui.pct(cv.score.max()))])
            band = alt.Chart(cv.assign(lo=cv.score - cv['std'], hi=cv.score + cv['std'])).mark_area(opacity=.18, color=ui.ACCENT) \
                .encode(x='k:Q', y='lo:Q', y2='hi:Q')
            line = alt.Chart(cv).mark_line(point=True, color=ui.ACCENT).encode(
                x=alt.X('k:Q', title='상위 피처 수 k'), y=alt.Y('score:Q', title='내부 검증 Macro-F1 (평균)', scale=alt.Scale(zero=False)),
                tooltip=['k', alt.Tooltip('score:Q', format='.4f'), alt.Tooltip('std:Q', format='.4f')])
            rule = alt.Chart(pd.DataFrame({'k': [sel['k']]})).mark_rule(color=ui.WARN, strokeDash=[6, 4]).encode(x='k:Q')
            st.markdown('**피처 수에 따른 내부 검증 성능** (음영: 내부 분할 간 표준편차, 점선: 선택된 k)')
            ui.chart((band + line + rule).properties(height=300))
            rk = sel['ranking'].copy()
            rk['선택'] = rk.feature.isin(sel['compact'])
            ui.table(rk[['order', 'feature', 'mi', '선택', 'note']].sort_values(['order', 'mi'], ascending=[True, False],
                                                                              na_position='last').round(4), height=360)
    with t2:
        if info['rates']:
            st.markdown('개수형 피처를 window 길이로 나눈 **초당 값**을 추가합니다. 원본 개수는 유지합니다. '
                        '고유 개수, 평균·표준편차, 시간 간격처럼 길이에 비례하지 않는 값은 변환하지 않습니다.')
            src = st.selectbox('미리보기 피처', info['rate_sources'])
            rp = prep.rate_preview(tr, src, classes())
            c1, c2 = st.columns(2)
            for col, y, t in [(c1, 'count', '원본 (window 길이에 따라 커짐)'), (c2, 'per_sec', '초당 값 (window 간 비교 가능)')]:
                with col:
                    ui.chart(alt.Chart(rp).mark_line(point=True).encode(
                        x=alt.X(f'{WINDOW}:O', title='window (초)', axis=alt.Axis(labelAngle=0)), y=alt.Y(f'{y}:Q', title='중앙값'),
                        color=alt.Color('class:N', title=None)).properties(title=t, height=250))
        else:
            st.info('window 길이가 하나뿐이거나 개수형 피처를 지정하지 않아 rate 피처를 추가하지 않았습니다.')
    with t3:
        if prep.multi_window(x):
            st.markdown('짧은 window가 행 수를 지배하지 않도록 window별 가중치 합을 같게 만드는 값입니다 (`N / (window 수 × N_w)`). '
                        '모델 비교는 가중치 없이 수행합니다.')
            wt = prep.window_weights(tr)
            wt['window'] = wt[WINDOW].map(capture.wlabel)
            ui.chart(ui.bars(wt.melt(id_vars='window', value_vars=['train_rows', 'weighted_rows'], var_name='kind', value_name='rows'),
                             'window', 'rows', color='kind', fmt=',.0f', sort=list(wt.window), title='Train window별 행 수 vs 가중 합',
                             palette={'train_rows': ui.MUTED, 'weighted_rows': ui.ACCENT}))
            ui.table(wt.drop(columns='window').round(4))
        else:
            st.info('window 길이가 하나뿐입니다.')


# ─────────────────────────── 모델 비교 · 추천 ───────────────────────────
def page_recommend():
    header('모델 비교 · 추천', '여러 모델을 같은 조건으로 학습해 Validation에서 비교하고, 방어할 공격과 우선 지표에 맞는 모델을 추천합니다.')
    need('prepared', '누수 방지 분할을 먼저 실행하세요.')
    fsets = feature_sets()
    with st.expander('비교 실행 설정', expanded=not S.get('bench')):
        if not S.get('sel'):
            st.caption('축약 피처를 쓰려면 "전처리 · 피처 선택"에서 피처 선택을 먼저 실행하세요.')
        c1, c2 = st.columns([1, 2])
        fsel = c1.multiselect('피처 세트', list(fsets), default=list(fsets),
                              format_func=lambda k: f'{k} ({len(fsets[k])}개)')
        avail = [m for m in models.TRAINABLE if models.available(m)]
        msel = c2.multiselect('모델 종류', avail, default=avail, format_func=lambda m: f'{m} — {models.INFO[m][0]}')
        c1, c2 = st.columns([1, 2])
        quick = c1.toggle('빠른 모드 (Train 층화 표본)', value=True, help='window × 클래스 비율을 유지한 표본으로 학습합니다.')
        n = c2.select_slider('표본 행 수', [20000, 40000, 80000, 120000, 200000], value=80000, disabled=not quick)
        st.caption(f'{len(fsel) * len(msel)}개 조합을 학습합니다. Validation 전체로 평가하며, Test는 사용하지 않습니다.')
        if st.button('모델 비교 실행', type='primary', disabled=not (fsel and msel)):
            bar = st.progress(0., text='준비')
            S.bench = bench.run(S.prepared, {k: fsets[k] for k in fsel}, msel, classes(), normal(), n if quick else None,
                                lambda p, t: bar.progress(p, text=t), N_JOBS)
            reset(['choice'])
            st.rerun()
    if not S.get('bench'):
        st.stop()
    b = S.bench
    sm, pcl = b['summary'], b['per_class']
    st.caption(f"비교 조건: Train {b['train_rows']:,}행{' (표본)' if b['quick'] else ''} · Validation {b['val_rows']:,}행 · {len(sm)}개 조합")
    c1, c2, c3 = st.columns([1.2, 1.8, 1])
    tg = c1.selectbox('방어할 공격', targets(), format_func=tlabel)
    pr = c2.radio('가장 중요한 지표', list(recommend.PRIORITIES), horizontal=True,
                  help='\n'.join(f'{k}: {v}' for k, v in recommend.PRIORITIES.items()))
    scopes = ['전체'] + sorted(sm.feature_set.unique())
    scope = c3.selectbox('피처 세트', scopes)
    has_n = normal() is not None
    expl = ('종합 기준 — Recall: 공격 탐지율(정상으로 놓치지 않음), Precision: 공격 경보 정확도, F1: 클래스 평균 Macro-F1'
            if has_n else '종합 기준 — 클래스 평균 Recall / Precision / Macro-F1') if tg == recommend.ALL else \
        '해당 클래스의 one-vs-rest 지표 (window별 동일 비중 평균)'
    st.caption(f'**{pr}** — {recommend.PRIORITIES[pr]} · {expl}')
    r = recommend.recommend(sm, pcl, tg, pr, has_n, None if scope == '전체' else scope)
    top, ranked = r['top'], r['ranked']
    t1, t2, t3 = st.tabs(['추천 결과', '공격 × 우선순위 추천표', '전체 비교'])
    with t1:
        rec = ranked.get('equal_window_recall', ranked.get('binary_recall' if has_n else 'macro_recall'))
        prc = ranked.get('equal_window_precision', ranked.get('binary_precision' if has_n else 'macro_precision'))
        f1 = ranked.get('class_f1', ranked['equal_window_f1'])
        sub = f'Recall {ui.pct(rec.iloc[0])} · Precision {ui.pct(prc.iloc[0])} · F1 {ui.pct(f1.iloc[0])}'
        st.markdown(f'<div class="sc-card"><span style="color:#94A3B8">추천 모델</span>'
                    f'<h3>{recommend.label(top.model)} · {top.feature_set}</h3>'
                    f'<div>{pr} 기준 1위 — {r["metric"]} = <b>{top.score:,.4f}</b></div>'
                    f'<div style="color:#cbd5e1;margin-top:4px">{sub} · 추론 {top.rows_per_sec:,.0f}행/초 · 모델 {top.model_mib:.1f}MB</div>'
                    f'<div style="color:#94A3B8;margin-top:6px">{models.INFO[top.model][1]}</div></div>', unsafe_allow_html=True)
        for kind, msg in r['warnings']:
            ui.note(kind, msg)
        st.markdown('**사용할 모델** — 추천을 그대로 쓰거나 다른 모델로 바꿀 수 있습니다.')
        opts = [f'{a} · {c}' for a, c in zip(ranked.model, ranked.feature_set)]
        pick = st.selectbox('모델', opts, index=0)
        pm, pf = pick.split(' · ')
        row = ranked[(ranked.model == pm) & (ranked.feature_set == pf)].iloc[0]
        ui.table(pd.DataFrame([{'구분': '추천', 'model': top.model, 'feature_set': top.feature_set, 'rank': int(top['rank']),
                                'score': top.score, 'rows/s': top.rows_per_sec, 'MB': top.model_mib},
                               {'구분': '선택', 'model': pm, 'feature_set': pf, 'rank': int(row['rank']), 'score': row.score,
                                'rows/s': row.rows_per_sec, 'MB': row.model_mib}]).round(4))
        c1, c2 = st.columns(2)
        if c1.button(f'{pm} · {pf} 확정 → 최종 Test', type='primary'):
            f = b['fitted'][(pm, pf)]
            key = f'{pm} · {pf}' + (f" · 표본 {f['train_rows'] // 1000}k" if b['quick'] else '')
            S.setdefault('trained', {})[key] = dict(bundle=make_bundle(f['model'], f['features'], pm, pf, f['train_rows'], b['quick']),
                                                    summary={**f['summary'], 'fit_sec': f['fit_sec']}, per_class=f['per_class'],
                                                    window=f['window'], cm=f['cm'], warnings=f['warnings'], model=pm, feature_set=pf)
            S.choice = dict(model=pm, feature_set=pf, target=tg, priority=pr)
            S.last_trained = key
            st.switch_page(PAGES['test'])
        if c2.button('전체 Train으로 다시 학습하기 →', disabled=not b['quick']):
            S.choice = dict(model=pm, feature_set=pf, target=tg, priority=pr)
            st.switch_page(PAGES['train'])
        st.markdown(f'**{pr} 기준 순위**')
        cols = ['rank', 'model', 'feature_set', 'score'] + [c for c in ['class_f1', 'equal_window_recall', 'equal_window_precision',
                                                                        'captures', 'missed_as_normal', 'equal_window_f1',
                                                                        'binary_recall', 'binary_precision', 'normal_fpr']
                                                            if c in ranked] + ['rows_per_sec', 'model_mib', 'fit_sec']
        ui.table(ranked[list(dict.fromkeys(cols))].round(4), height=330)
    with t2:
        mtx = recommend.matrix(sm, pcl, targets(), has_n, None if scope == '전체' else scope)
        mtx['label'] = mtx.model + ' · ' + mtx.feature_set + np.where(mtx.warn >= 2, ' ⚠', np.where(mtx.warn == 1, ' △', ''))
        pv = mtx.pivot(index='target', columns='priority', values='label').reindex(index=targets(), columns=list(recommend.PRIORITIES))
        pv.index = [tlabel(i) for i in pv.index]
        ui.table(pv.reset_index(names='공격'))
        st.caption('⚠ = Validation 수집 그룹 1개 또는 1위 점수 50% 미만 (참고용) · △ = 수집 그룹 3개 미만')
    with t3:
        fs = st.selectbox('피처 세트 ', sorted(sm.feature_set.unique()))
        metric = st.selectbox('지표', ['equal_window_f1', 'equal_window_recall', 'equal_window_precision', 'ap'])
        h = pcl[pcl.feature_set.eq(fs)][['class', 'model', metric]]
        order = sm[sm.feature_set.eq(fs)].sort_values('equal_window_f1', ascending=False).model.tolist()
        ui.chart(ui.heatmap(h, 'model', 'class', metric, title=f'{fs} · {metric} (Validation)', x_sort=order, y_sort=classes()))
        keep = [c for c in ['feature_set', 'model', 'n_features', 'equal_window_f1', 'macro_f1', 'worst_window_f1', 'binary_recall',
                            'binary_precision', 'normal_fpr', 'binary_ap', 'macro_recall', 'macro_precision', 'rows_per_sec',
                            'model_mib', 'fit_sec'] if c in sm]
        ui.table(sm[keep].sort_values(['feature_set', 'equal_window_f1'], ascending=[True, False]).round(4), height=420)


# ─────────────────────────── 모델 학습 · 검증 ───────────────────────────
def page_train():
    header('모델 학습 · 검증', '선택한 모델 종류를 Train으로 학습하고 Validation으로 평가합니다. 하이퍼파라미터는 고정입니다.')
    need('prepared', '누수 방지 분할을 먼저 실행하세요.')
    x = S.prepared
    fsets = feature_sets()
    ch = S.get('choice') or dict(model='XGB', feature_set=list(fsets)[0])
    c1, c2, c3 = st.columns([1.2, 1, 1.4])
    avail = [m for m in models.TRAINABLE if models.available(m)]
    mname = c1.selectbox('모델 종류', avail, index=avail.index(ch['model']) if ch['model'] in avail else 0,
                         format_func=lambda m: f'{m} — {models.INFO[m][0]}')
    keys = list(fsets)
    fsn = c2.selectbox('피처 세트', keys, index=keys.index(ch['feature_set']) if ch['feature_set'] in keys else 0,
                       format_func=lambda k: f'{k} ({len(fsets[k])}개)')
    quick = c3.toggle('빠른 모드 (Train 층화 표본)', value=False)
    n = c3.select_slider('표본 행 수', [40000, 80000, 120000, 200000], value=80000, disabled=not quick)
    if S.get('choice'):
        st.caption(f"모델 추천에서 선택: {S.choice['model']} · {S.choice['feature_set']} ({tlabel(S.choice['target'])} / {S.choice['priority']})")
    with st.expander('고정 하이퍼파라미터'):
        st.json(models.params(mname))
    if st.button('학습 및 Validation 평가', type='primary'):
        try:
            feats = fsets[fsn]
            tr = x[x.split.eq('train')]
            tr = select.sample(tr, n) if quick else tr
            va = x[x.split.eq('val')]
            with st.spinner(f'{mname} 학습 중 ({len(tr):,}행 × {len(feats)}개 피처)'):
                model, sec, warn = models.fit(mname, tr[feats].to_numpy(dtype='float32'), tr['y'].to_numpy(), len(classes()),
                                              n_jobs=N_JOBS)
            with st.spinner('Validation 평가 중'):
                s, pc, wc, cm, *_ = evaluate.evaluate(model, va, feats, classes(), normal(), N_JOBS)
            key = f'{mname} · {fsn}' + (f' · 표본 {len(tr) // 1000}k' if quick else ' · 전체')
            S.setdefault('trained', {})[key] = dict(bundle=make_bundle(model, feats, mname, fsn, len(tr), quick),
                                                    summary={**s, 'fit_sec': sec}, per_class=pc, window=wc, cm=cm,
                                                    warnings=warn, model=mname, feature_set=fsn)
            S.last_trained = key
            st.success(f'{key} 학습 완료 ({sec:.0f}초)')
        except Exception as e:
            st.exception(e)
    if not S.get('trained'):
        st.stop()
    keys = list(S.trained)
    key = st.selectbox('결과 보기', keys, index=keys.index(S.get('last_trained', keys[-1])))
    show_result(S.trained[key], key)
    if len(S.trained) > 1:
        st.subheader('이번 세션의 모델 비교')
        ui.table(pd.DataFrame([{'model': k, **{m: v['summary'].get(m) for m in ['equal_window_f1', 'macro_recall', 'binary_recall',
                                                                                'normal_fpr', 'fit_sec']}}
                               for k, v in S.trained.items()]).round(4))
    buf = io.BytesIO()
    joblib.dump(S.trained[key]['bundle'], buf, compress=3)
    st.download_button('모델 파일 저장 (.joblib)', buf.getvalue(), file_name=re.sub(r'[^\w.-]+', '_', key) + '.joblib')
    st.caption('joblib 파일은 신뢰할 수 있는 출처의 것만 불러오세요 (임의 코드 실행 위험).')


def show_result(t, key, ref=None):
    sm = t['summary']
    items = [('Macro-F1 (window 균등)', ui.pct(sm['equal_window_f1']), '클래스 F1 평균을 window별로 구한 뒤 같은 비중으로 평균',
              None if ref is None else f"{(sm['equal_window_f1'] - ref) * 100:+.1f}%p vs Validation")]
    if 'binary_recall' in sm:
        items += [('공격 탐지율', ui.pct(sm['binary_recall']), '공격을 정상으로 놓치지 않은 비율'),
                  ('공격 경보 정확도', ui.pct(sm['binary_precision'])), ('정상 오탐률', ui.pct(sm['normal_fpr'], 2))]
    else:
        items += [('평균 Recall', ui.pct(sm['macro_recall'])), ('평균 Precision', ui.pct(sm['macro_precision']))]
    items.append(('최저 window F1', ui.pct(sm['worst_window_f1'])))
    ui.metrics(items)
    if t.get('warnings'):
        st.caption('학습 경고: ' + t['warnings'][:300])
    c1, c2 = st.columns([1.3, 1])
    with c1:
        pc = t['per_class']
        cols = ['class', 'equal_window_precision', 'equal_window_recall', 'equal_window_f1', 'ap', 'captures', 'support'] + \
               [c for c in ['missed_as_normal', 'wrong_attack_type'] if c in pc]
        ui.table(pc[cols].round(4))
        long = pc.melt(id_vars='class', value_vars=['equal_window_precision', 'equal_window_recall'], var_name='metric', value_name='value')
        ui.chart(ui.bars(long, 'class', 'value', color='metric', domain=[0, 1], sort=classes(), title='클래스별 Precision / Recall',
                         palette={'equal_window_precision': '#60A5FA', 'equal_window_recall': ui.ACCENT}))
    with c2:
        ui.chart(ui.confusion(t['cm']))
        if t['window']['window'].nunique() > 1:
            wf = t['window'].groupby('window').f1.mean().reset_index()
            wf['window'] = wf.window.map(capture.wlabel)
            ui.chart(alt.Chart(wf).mark_line(point=True, color=ui.ACCENT).encode(
                x=alt.X('window:N', sort=list(wf.window), title='window', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('f1:Q', title='Macro-F1', scale=alt.Scale(zero=False))).properties(title='window별 Macro-F1', height=200))


# ─────────────────────────── 최종 Test ───────────────────────────
def page_test():
    header('최종 Test 평가', 'Validation에서 확정한 모델만 Test로 평가합니다. Test 결과를 보고 모델을 다시 고르지 않습니다.')
    need('trained', '모델 비교·추천에서 모델을 확정하거나 모델 학습을 먼저 실행하세요.')
    x = S.prepared
    S.setdefault('test_results', {})
    left = [k for k in S.trained if k not in S.test_results]
    if left:
        last = S.get('last_trained')
        key = st.selectbox('확정한 모델', left, index=left.index(last) if last in left else 0)
        ok = st.checkbox('모델과 설정을 Test 결과 확인 전에 확정했습니다.')
        if st.button('최종 Test 평가', type='primary', disabled=not ok):
            t = S.trained[key]
            with st.spinner('Test 평가 중'):
                s, pc, wc, cm, *_ = evaluate.evaluate(t['bundle']['model'], x[x.split.eq('test')], t['bundle']['features'],
                                                      classes(), normal(), N_JOBS)
            S.test_results[key] = dict(summary=s, per_class=pc, window=wc, cm=cm)
            st.rerun()
    if not S.test_results:
        st.stop()
    key = st.selectbox('결과', list(S.test_results), index=len(S.test_results) - 1)
    r, v = S.test_results[key], S.trained[key]
    show_result(r, key, ref=v['summary']['equal_window_f1'])
    pc = r['per_class'].merge(v['per_class'][['class', 'equal_window_f1']].rename(columns={'equal_window_f1': 'val'}), on='class')
    long = pc.melt(id_vars='class', value_vars=['val', 'equal_window_f1'], var_name='split', value_name='F1') \
        .replace({'split': {'val': 'Validation', 'equal_window_f1': 'Test'}})
    ui.chart(ui.bars(long, 'class', 'F1', color='split', domain=[0, 1], sort=classes(), title='클래스별 F1: Validation vs Test',
                     palette={'Validation': '#60A5FA', 'Test': ui.ACCENT}))
    st.caption('Test 수집 그룹이 적은 클래스는 점수 변동이 큽니다. 같은 데이터셋 안의 holdout 평가이며 외부 환경 성능은 아닙니다.')


# ─────────────────────────── 탐지 ───────────────────────────
def page_detect():
    header('탐지 실행', '학습한 모델로 새 CSV의 각 관측 구간을 판정합니다. 학습 때와 같은 컬럼 매핑·rate 계산·결측 대체를 적용합니다.')
    c1, c2 = st.columns(2)
    bundle = None
    with c1:
        src = st.radio('모델', ['이번 세션의 모델', '저장된 모델 파일 (.joblib)'], horizontal=True)
        if src.startswith('이번'):
            if S.get('trained'):
                k = st.selectbox('모델 선택', list(S.trained))
                bundle = S.trained[k]['bundle']
            else:
                st.info('모델 비교·추천 또는 모델 학습에서 모델을 먼저 만드세요.')
        else:
            f = st.file_uploader('모델 파일', type=['joblib'])
            trust = st.checkbox('직접 만들었거나 팀이 배포한 신뢰할 수 있는 파일입니다.')
            if f is not None and trust:
                try:
                    bundle = detector.validate_bundle(joblib.load(io.BytesIO(f.getvalue())))
                    st.success(f"불러오기 완료: 입력 {len(bundle['features'])}개, 클래스 {len(bundle['classes'])}개")
                except Exception as e:
                    st.error(str(e))
    df, truth, name, wv = None, None, 'input.csv', None
    with c2:
        mode = st.radio('입력', ['CSV 업로드', 'Test에서 시연용 CSV 만들기'], horizontal=True)
        if mode == 'CSV 업로드':
            up = st.file_uploader('CSV', type=['csv'])
            if up is not None:
                df, name = pd.read_csv(up, low_memory=False), up.name
                df.columns = [str(c).strip() for c in df.columns]
            if bundle is not None and bundle['spec']['window'] != 'none':
                if st.toggle('window 길이 직접 입력', help='CSV에 window 정보가 없고 파일명에도 없을 때'):
                    wv = st.number_input('window 길이 (초)', 0.001, 86400.0, 5.0)
        elif S.get('prepared') is None or bundle is None:
            st.info('모델과 누수 방지 분할 결과가 있어야 Test 시연 CSV를 만들 수 있습니다.')
        else:
            te = S.prepared[S.prepared.split.eq('test')]
            ws = capture.windows_of(te)
            if ws:
                w = st.selectbox('window', ws, index=min(len(ws) // 2, len(ws) - 1), format_func=capture.wlabel)
                te = te[te[WINDOW].eq(w)]
            te = te.sort_values('_start') if '_start' in te else te
            te = te.assign(sample_id=[f'test_{i:06d}' for i in range(len(te))])
            spec = bundle['spec']
            out = {'sample_id': te.sample_id}
            if spec['start'] and '_start' in te:
                out[spec['start']] = te['_start']
            if spec['end'] and '_end' in te:
                out[spec['end']] = te['_end']
            if WINDOW in te:
                out[WINDOW] = te[WINDOW]
            for f in detector.required_columns(bundle)[0]:
                out[f] = te[f]
            df = pd.DataFrame(out).reset_index(drop=True)
            truth = pd.DataFrame({'sample_id': te.sample_id.to_numpy(), 'label': te._label.astype(str).to_numpy()})
            st.caption(f'{len(df):,}행. 정답은 입력 CSV와 분리해 결과 확인에만 씁니다. 이미 평가한 Test의 재사용입니다.')
            st.download_button('시연용 입력 CSV 받기', df.to_csv(index=False).encode('utf-8-sig'), file_name='demo_input.csv')
    if bundle is not None:
        cols, win = detector.required_columns(bundle)
        with st.expander(f'입력에 필요한 컬럼 ({len(cols)}개 피처' + (f' + window: {win}' if win else '') + ')'):
            st.write(', '.join(cols))
    if bundle is not None and df is not None and st.button('탐지 실행', type='primary'):
        try:
            with st.spinner('판정 중'):
                S.predictions = dict(out=detector.predict(bundle, df, name, wv), truth=truth, classes=list(bundle['classes']),
                                     normal=bundle['spec'].get('normal'))
        except Exception as e:
            st.error(str(e))
    if S.get('predictions'):
        p = S.predictions
        out, truth, cl = p['out'], p['truth'], p['classes']
        ok = out.prediction.ne('INVALID_INPUT')
        items = [('판정 행', f'{int(ok.sum()):,}'), ('입력 오류', f'{int((~ok).sum()):,}')]
        if p['normal']:
            att = ok & out.prediction.ne(p['normal'])
            items.insert(1, ('공격 판정', f'{int(att.sum()):,} ({att.mean():.1%})'))
        ui.metrics(items)
        dist = out[ok].prediction.value_counts().reindex(cl, fill_value=0).rename_axis('class').reset_index(name='rows')
        c1, c2 = st.columns([1, 1.2])
        with c1:
            ui.chart(ui.bars(dist, 'class', 'rows', sort=cl, fmt=',.0f', title='판정 결과 분포'))
        with c2:
            if truth is not None:
                j = truth.merge(out, on='sample_id')
                st.markdown(f'**정답과 비교** (이미 평가한 Test 재사용): 정확도 {(j.label == j.prediction).mean():.1%}')
                cm = pd.crosstab(j.label, j.prediction).reindex(index=cl, columns=cl, fill_value=0)
                ui.chart(ui.confusion(cm, '정답 대비 판정'))
        ui.table(out.head(300))
        st.download_button('판정 결과 CSV', out.to_csv(index=False).encode('utf-8-sig'), file_name='predictions.csv')
        st.caption('confidence는 최대 클래스 확률, attack_score는 1 − P(정상)이며 보정된 위험 확률은 아닙니다. 실시간 패킷 피처 추출은 포함하지 않습니다.')


# ─────────────────────────── 보고서 ───────────────────────────
def page_report():
    header('보고서 내보내기', '설정, 분석 표, HTML 요약을 하나의 ZIP으로 저장합니다.')
    tables, cfg = report.collect(S)
    st.write(f'포함될 표 {len(tables)}개: ' + (', '.join(tables) if tables else '없음'))
    if st.button('보고서 생성', type='primary'):
        S.report_zip = report.build_zip(tables, cfg)
    if S.get('report_zip'):
        st.download_button('ZIP 다운로드', S.report_zip, file_name=f'secuclean_report_{datetime.now():%Y%m%d_%H%M}.zip', type='primary')
        with zipfile.ZipFile(io.BytesIO(S.report_zip)) as z:
            html = z.read('report.html').decode('utf-8')
        with st.expander('HTML 미리보기', expanded=True):
            st.components.v1.html(html, height=640, scrolling=True)


PAGES = {
    'home': st.Page(page_dashboard, title='대시보드', icon='🛡️', default=True),
    'data': st.Page(page_data, title='데이터 불러오기', icon='📂', url_path='data'),
    'diag': st.Page(page_diag, title='품질 · 시간 중복 진단', icon='⏱️', url_path='diagnosis'),
    'split': st.Page(page_split, title='누수 방지 분할', icon='✂️', url_path='split'),
    'prep': st.Page(page_prep, title='전처리 · 피처 선택', icon='🧮', url_path='preprocess'),
    'reco': st.Page(page_recommend, title='모델 비교 · 추천', icon='🎯', url_path='recommend'),
    'train': st.Page(page_train, title='모델 학습 · 검증', icon='🏋️', url_path='train'),
    'test': st.Page(page_test, title='최종 Test 평가', icon='🧪', url_path='test'),
    'detect': st.Page(page_detect, title='탐지 실행', icon='🚨', url_path='detect'),
    'report': st.Page(page_report, title='보고서 내보내기', icon='📄', url_path='report'),
}
nav = st.navigation({
    'SecuClean': [PAGES['home']],
    '데이터 정제': [PAGES['data'], PAGES['diag'], PAGES['split'], PAGES['prep']],
    '모델': [PAGES['reco'], PAGES['train'], PAGES['test']],
    '탐지 · 보고서': [PAGES['detect'], PAGES['report']],
})
side = st.sidebar.container()
try:
    nav.run()
finally:
    with side:
        st.caption('SECURITY DATA REFINEMENT · v2.1')
        st.caption('데이터: ' + (f"{len(S.raw):,}행 · 클래스 {len(classes())}개" if S.get('raw') is not None else '미입력'))
        st.caption('분할: ' + ('완료' if S.get('split') else '대기') + ' · 모델: ' + str(len(S.get('trained', {}))))
