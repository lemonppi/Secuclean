"""핵심 로직 테스트.

실행: python -m pytest -q tests
실데이터 포함: SECUCLEAN_DATA=<CIC IIoT 2025 DataSense ZIP 또는 표준화 parquet> 지정 시
               팀 노트북 03의 분할 결과와 행 단위로 같은지까지 확인한다.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sc import bench, capture, data, detector, evaluate, leakage, models, prep, recommend, select  # noqa: E402
from sc.data import WINDOW  # noqa: E402

FIX = Path(__file__).parent / 'fixtures'
CLASSES = ['Normal', 'Scan', 'Flood', 'Exploit']


def make_files(tmp, windows=(2, 5), with_time=True, seed=0):
    """DataSense와 다른 형식: 파일명 규칙 없음, 라벨 'Category', 정상 'Normal', 시작 시각 + Duration 컬럼."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp('2024-03-01 09:00:00', tz='UTC')
    rows, g = [], 0
    for label in CLASSES[1:]:
        for _ in range(5):
            start = t0 + pd.Timedelta(seconds=300 * g)
            g += 1
            for w in windows:
                for k in np.arange(0, 120 - w + 1, w):
                    rows.append(dict(Category=label, StartTime=(start + pd.Timedelta(seconds=float(k))).isoformat(),
                                     Duration=w, HostIP=f'10.0.0.{g % 4}'))
    b0 = t0 + pd.Timedelta(hours=6)
    for w in windows:
        for k in np.arange(0, 3000 - w + 1, w):
            rows.append(dict(Category='Normal', StartTime=(b0 + pd.Timedelta(seconds=float(k))).isoformat(), Duration=w,
                             HostIP='10.0.0.9'))
    d = pd.DataFrame(rows)
    y = d.Category.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    for j in range(12):
        d[f'feat_{j}'] = rng.normal(size=len(d)) + y * (j % 3 == 0)
    d['pkt_count'] = np.abs(rng.normal(size=len(d)) * 10 + y * 5) * d.Duration
    d['Flow ID'] = np.arange(len(d))
    if not with_time:
        d = d.drop(columns=['StartTime'])
    half = len(d) // 2
    perm = rng.permutation(len(d))
    paths = []
    for i, part in enumerate([perm[:half], perm[half:]]):
        p = tmp / f'part_{chr(97 + i)}.csv'
        d.iloc[np.sort(part)].to_csv(p, index=False)
        paths.append(p)
    return paths


@pytest.fixture(scope='module')
def ds(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('gen')
    paths = make_files(tmp)
    sc_ = data.scan(paths)
    spec = data.guess(sc_)
    d = data.load(paths, spec)
    classes = data.classes_of(d, spec['normal'])
    r = capture.split(d, classes)
    x, info = prep.prepare(d, r, spec, classes)
    return dict(paths=paths, spec=spec, d=d, classes=classes, r=r, x=x, info=info)


def test_guess_generic_columns(ds):
    s = ds['spec']
    assert s['label'] == 'Category' and s['normal'] == 'Normal'
    assert s['start'] == 'StartTime' and s['window'] == 'column' and s['window_column'] == 'Duration'
    assert s['group'] == 'HostIP'
    assert 'Flow ID' not in s['features'] and 'pkt_count' in s['features']
    assert s['rate_sources'] == ['pkt_count']


def test_load_standardizes(ds):
    d = ds['d']
    assert set(d[WINDOW].unique()) == {2, 5}
    assert ((d._end - d._start).dt.total_seconds() == d[WINDOW]).all()
    assert ds['classes'][0] == 'Normal'


def test_split_no_leakage_and_methods(ds):
    d, r = ds['d'], ds['r']
    m = r['methods'].set_index('class').method
    assert m['Normal'].startswith('시간순') and m['Scan'] == '그룹 단위 배정'
    groups = m.index[m.eq('그룹 단위 배정')].tolist()
    a, shared, n = capture.audit(d, r['split'], r['capture_id'], groups)
    assert shared == 0 and n == 15
    assert a[['a_rows_overlapping_b', 'b_rows_overlapping_a']].to_numpy().sum() == 0
    rs = capture.random_split(d.loc[r['split'].notna()]).reindex(d.index)
    a2, shared2, _ = capture.audit(d, rs, r['capture_id'], groups)
    assert shared2 > 0 and a2.b_rows_overlapping_a.sum() > 0


def test_multiplicity(ds):
    m = capture.observation_multiplicity(ds['d'], 'Normal')
    tot = m[m.scope.eq('전체 통합')].set_index('category').multiplicity
    assert tot['정상'] == pytest.approx(2.0, rel=1e-3)
    assert np.allclose(m[m.scope.ne('전체 통합')].multiplicity, 1.0)


def test_rates_and_fill(ds):
    x = ds['x']
    assert np.allclose(x['pkt_count_per_sec'], x['pkt_count'] / x[WINDOW], rtol=1e-5)
    assert WINDOW in ds['info']['candidates']


def test_select_train_only(ds):
    x = ds['x'].copy()
    x.loc[x.split.ne('train'), [c for c in ds['info']['base']]] = np.nan  # Val/Test 값을 지워도 결과가 같아야 함
    a = select.run(ds['x'], ds['info'], ds['classes'], n_rank=3000, n_fit=4000, n_eval=2000, n_jobs=1)
    b = select.run(x, ds['info'], ds['classes'], n_rank=3000, n_fit=4000, n_eval=2000, n_jobs=1)
    assert a['compact'] == b['compact'] and a['compact'][0] == WINDOW
    assert 1 <= a['k'] <= len(a['all'])


def test_bench_recommend_detect(ds):
    x, cl = ds['x'], ds['classes']
    fs = {'전체 피처': ds['info']['candidates']}
    b = bench.run(x, fs, ['DT', 'LR'], cl, 'Normal', n_train=3000, n_jobs=1)
    assert len(b['summary']) == 2 and set(b['per_class']['class']) == set(cl)
    r = recommend.recommend(b['summary'], b['per_class'], 'Scan', 'Recall', True)
    assert r['top'].model in ('DT', 'LR')
    mtx = recommend.matrix(b['summary'], b['per_class'], [recommend.ALL] + cl[1:], True)
    assert len(mtx) == 4 * 5
    f = b['fitted'][('DT', '전체 피처')]
    bundle = dict(model=f['model'], features=f['features'], classes=cl, spec=ds['spec'],
                  rate_sources=ds['info']['rate_sources'], medians=ds['info']['medians'], config={})
    te = x[x.split.eq('test')]
    raw = pd.read_csv(ds['paths'][0])
    out = detector.predict(bundle, raw, 'part_a.csv')
    assert len(out) == len(raw) and out.prediction.isin(cl).all()
    demo = pd.DataFrame({WINDOW: te[WINDOW], **{c: te[c] for c in detector.required_columns(bundle)[0]}})
    s, *_ = evaluate.evaluate(f['model'], te, f['features'], cl, 'Normal', 1)
    p = detector.predict(bundle, demo)
    assert (p.prediction.to_numpy() == te._label.astype(str).to_numpy()).mean() == pytest.approx(s['accuracy'])
    with pytest.raises(ValueError, match='필수 컬럼 누락'):
        detector.predict(bundle, demo.drop(columns=['feat_0']))
    bad = demo.copy()
    bad.iloc[:5, bad.columns.get_loc('feat_1')] = np.inf
    assert detector.predict(bundle, bad).prediction.isin(cl).all()  # 무한대는 Train 중앙값으로 대체


def test_leakage_experiment(ds):
    res, _ = leakage.run(ds['x'], ds['info']['candidates'], ds['classes'], 'Normal', 'DT', 3000, 1500, n_jobs=1)
    assert res.shared_groups.iloc[1] == 0 and res.shared_groups.iloc[0] > 0


def test_no_time_falls_back(tmp_path):
    paths = make_files(tmp_path, windows=(5,), with_time=False)
    spec = data.guess(data.scan(paths))
    assert spec['start'] is None and spec['window'] == 'column'
    d = data.load(paths, spec)
    cl = data.classes_of(d, spec['normal'])
    r = capture.split(d, cl)
    assert r['config']['mode'] == 'random'
    x, info = prep.prepare(d, r, spec, cl)
    assert info['rates'] == [] and WINDOW not in info['candidates']


def test_interleaved_point_events(tmp_path):
    """정상이 하루 종일 이어지고 공격이 그 사이에 섞인 순간 이벤트 데이터 (일/월/연 시각 형식)."""
    rng = np.random.default_rng(3)
    t0 = pd.Timestamp('2023-06-12 08:00:00')
    rows = []
    for i, lab in enumerate(['PortScan', 'DDoS', 'Bot'] * 4):
        st_ = t0 + pd.Timedelta(minutes=20 * i + 3)
        rows += [(st_ + pd.Timedelta(seconds=float(s)), lab, '10.0.0.5') for s in np.sort(rng.uniform(0, 120, 150))]
    rows += [(t0 + pd.Timedelta(seconds=float(s)), 'BENIGN', '10.0.0.7') for s in np.sort(rng.uniform(0, 5 * 3600, 4000))]
    d = pd.DataFrame(rows, columns=['Timestamp', 'Label', 'Src IP']).sort_values('Timestamp')
    d['Flow Bytes/s'] = rng.exponential(1000, len(d))
    d['Total Fwd Packets'] = rng.poisson(3, len(d))
    d['Init_Win_bytes_forward'] = rng.choice([-1, 8192, 65535], len(d))
    d['Timestamp'] = d.Timestamp.dt.strftime('%d/%m/%Y %H:%M:%S')
    d.to_csv(tmp_path / 'Monday.csv', index=False)
    spec = data.guess(data.scan([tmp_path]))
    assert spec['start'] == 'Timestamp' and spec['window'] == 'none' and spec['group'] == 'Src IP'
    assert 'Init_Win_bytes_forward' in spec['features'] and spec['rate_sources'] == []
    dd = data.load([tmp_path], spec)
    assert dd._start.dt.month.eq(6).all()
    cl = data.classes_of(dd, spec['normal'])
    g = capture.split(dd, cl, gap_sec=60)
    assert (capture.coverage(dd, g['split'], cl)[0] == 0).any(axis=None)  # 전체 시간축: 일부 클래스 누락
    c = capture.split(dd, cl, gap_sec=60, scope='class')
    cov = capture.coverage(dd, c['split'], cl)[0]
    assert (cov > 0).all(axis=None)
    gc = c['methods'][c['methods'].method.eq('그룹 단위 배정')]['class'].tolist()
    assert capture.audit(dd, c['split'], c['capture_id'], gc, True)[1] == 0


def test_filename_windows(tmp_path):
    rng = np.random.default_rng(1)
    for w in (1, 10):
        n = 300
        pd.DataFrame({'label': rng.choice(['benign', 'dos', 'scan'], n), 'x1': rng.normal(size=n),
                      'packets_count': rng.integers(0, 50, n)}).to_csv(tmp_path / f'traffic_{w}s.csv', index=False)
    sc_ = data.scan([tmp_path])
    spec = data.guess(sc_)
    assert spec['window'] == 'filename' and spec['normal'] == 'benign'
    d = data.load([tmp_path], spec)
    assert set(d[WINDOW].unique()) == {1, 10}


def test_recommend_rules_reproduce_team_results():
    """팀 노트북 09의 22개 모델 Validation 결과에 같은 규칙을 적용하면 105개 추천이 모두 같아야 한다."""
    s = pd.read_csv(FIX / 'validation_summary.csv')
    p = pd.read_csv(FIX / 'validation_per_class.csv')
    ref = pd.read_csv(FIX / 'validation_recommendations.csv')
    for scope, g in ref.groupby('scope'):
        fs = None if scope == 'All_network' else scope
        for _, r in g.iterrows():
            top = recommend.recommend(s, p, r.attack, r.priority, True, fs)['top']
            assert (top.model, top.feature_set) == (r.model, r.feature_set), (scope, r.attack, r.priority)


DATA = os.environ.get('SECUCLEAN_DATA')


@pytest.mark.skipif(not DATA, reason='실데이터 경로(SECUCLEAN_DATA) 미지정')
def test_datasense_matches_notebook03():
    if DATA.endswith('.parquet'):
        d = pd.read_parquet(DATA)
    else:
        d = data.load([DATA], data.guess(data.scan([DATA])))
    cl = data.classes_of(d, 'benign')
    assert cl == ['benign', 'recon', 'dos', 'ddos', 'mitm', 'malware', 'web', 'bruteforce']
    r = capture.split(d, cl)
    cls, _ = capture.coverage(d, r['split'], cl)
    expected = {'benign': (279224, 57608, 58862), 'recon': (78795, 13643, 13410), 'dos': (40318, 8656, 8762),
                'ddos': (39718, 8488, 8486), 'mitm': (18273, 3029, 4188), 'malware': (15883, 5325, 2969),
                'web': (5136, 698, 3206), 'bruteforce': (4658, 971, 387)}
    for k, v in expected.items():
        assert tuple(cls.loc[k]) == v, k
    assert int(r['split'].isna().sum()) == 4978 and len(r['summary']) == 937
