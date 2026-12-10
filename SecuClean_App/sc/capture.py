"""시간 구조 진단과 누수 방지 분할 (데이터셋 일반형).

- 수집 그룹(capture) 추정: 모든 행을 한 시간축에 놓고, 앞 구간들의 최대 종료 시각보다 늦게 시작하면 새 그룹.
  서로 다른 그룹은 시간이 절대 겹치지 않는다.
- 분할: 그룹이 충분한(기본 3개 이상) 클래스는 그룹 통째로 Train/Validation/Test에 배정하고,
  그룹이 부족한 클래스(예: 하나로 이어진 정상 트래픽)는 시간순으로 자르고 경계 양쪽을 비운다(embargo).
- 시간 정보가 없으면 클래스 층화 무작위 분할로 대체하고, 누수 방지를 보장할 수 없다고 표시한다.
"""
import numpy as np
import pandas as pd

from .data import WINDOW

SPLITS = ['train', 'val', 'test']
DEFAULTS = dict(ratios=(0.70, 0.15, 0.15), seed=42, gap_sec=0.0, embargo_sec=10.0, min_groups=3)


def has_time(d):
    return '_start' in d and '_end' in d and d['_start'].notna().any()


def windows_of(d):
    return sorted(d[WINDOW].dropna().unique().tolist()) if WINDOW in d else []


def wlabel(w):
    return f'{w:g}초'


def _ns(s):
    return s.dt.as_unit('ns').astype('int64').to_numpy()


def _keys(d):
    k = [c for c in ['_group', '_detail'] if c in d]
    return k + (['_label'] if '_detail' not in d else [])


# ───────────── 품질 ─────────────
def quality(d, features):
    by = [WINDOW] if WINDOW in d else []
    x = pd.DataFrame(index=d.index)
    x['missing_label'] = d['_label'].isna() | d['_label'].astype(str).str.strip().eq('')
    if has_time(d):
        x['bad_time'] = d['_start'].isna() | d['_end'].isna() | (d['_end'] < d['_start'])
        if WINDOW in d:
            dur = (d['_end'] - d['_start']).dt.total_seconds()
            x['window_mismatch'] = (dur - d[WINDOW]).abs() > 1e-3
    vals = d[features].to_numpy(dtype='float32')
    x['nonfinite_feature'] = ~np.isfinite(vals).all(axis=1)
    x['all_zero'] = (np.nan_to_num(vals) == 0).all(axis=1)
    invalid = x['missing_label'] | (x['bad_time'] if 'bad_time' in x else False)
    g = x.groupby(d[WINDOW]) if by else x.groupby(np.zeros(len(x)))
    t = g.agg(['sum']).droplevel(1, axis=1)
    t.insert(0, 'rows', g.size())
    t = t.reset_index().rename(columns={'index': 'scope'})
    if not by:
        t['scope'] = '전체'
    dup = int(d[features].duplicated().sum())
    return t, invalid.to_numpy(), dup


# ───────────── 시간 중복 ─────────────
def _overlap_mask(ls, le, rs, re_):
    if len(rs) == 0:
        return np.zeros(len(ls), dtype=bool)
    o = np.argsort(rs, kind='stable')
    starts, ends = rs[o], np.maximum.accumulate(re_[o])
    pos = np.searchsorted(starts, le, side='left') - 1
    return (pos >= 0) & (ends[np.maximum(pos, 0)] > ls)


def cross_window_overlap(d):
    """가장 짧은 window와 다른 window가 같은 장치·같은 라벨에서 시간이 겹치는 비율."""
    ws = windows_of(d)
    if len(ws) < 2 or not has_time(d):
        return pd.DataFrame()
    keys = _keys(d)
    ref_w = ws[0]
    ref = d[d[WINDOW].eq(ref_w)]
    rg = {k: g for k, g in ref.groupby(keys, observed=True)}
    rows = []
    for w in ws[1:]:
        cur = d[d[WINDOW].eq(w)]
        cg = {k: g for k, g in cur.groupby(keys, observed=True)}
        a = b = 0
        for k, g in rg.items():
            if k in cg:
                h = cg[k]
                a += _overlap_mask(_ns(g._start), _ns(g._end), _ns(h._start), _ns(h._end)).sum()
                b += _overlap_mask(_ns(h._start), _ns(h._end), _ns(g._start), _ns(g._end)).sum()
        rows.append(dict(reference=wlabel(ref_w), window=wlabel(w), ref_rows=len(ref), ref_overlap_pct=100 * a / len(ref),
                         window_rows=len(cur), window_overlap_pct=100 * b / max(len(cur), 1)))
    return pd.DataFrame(rows)


def _category(d, normal):
    if normal is None:
        return pd.Series('전체', index=d.index)
    return np.where(d['_label'].astype(str).eq(normal), '정상', '공격')


def observation_multiplicity(d, normal):
    """관측 반복 배수 = 행 관측 길이 합 / 실제 관측 시간(합집합). 1이면 중복 없음."""
    if not has_time(d):
        return pd.DataFrame()
    cat = pd.Series(_category(d, normal), index=d.index)
    rows = []
    ws = windows_of(d)
    for c in sorted(cat.unique()):
        dc = d[cat.eq(c)]
        for w in ws:
            rows.append(_multiplicity(dc[dc[WINDOW].eq(w)], dict(category=c, scope=wlabel(w))))
        rows.append(_multiplicity(dc, dict(category=c, scope='전체 통합')))
    return pd.DataFrame(rows)


def _multiplicity(g, info):
    total = union = 0.0
    for _, h in g.groupby(_keys(g), observed=True):
        s, e = _ns(h._start), _ns(h._end)
        o = np.argsort(s, kind='stable')
        s, e = s[o], e[o]
        total += (e - s).sum() / 1e9
        run = np.maximum.accumulate(e)
        new = np.r_[True, s[1:] > run[:-1]]
        idx = np.flatnonzero(new)
        last = np.r_[idx[1:], len(s)] - 1
        union += (run[last] - s[idx]).sum() / 1e9
    return dict(**info, rows=len(g), observed_seconds=total, unique_seconds=union,
                multiplicity=total / union if union else np.nan,
                redundant_pct=100 * (1 - union / total) if total else np.nan)


# ───────────── 수집 그룹 ─────────────
def infer_capture_ids(d, gap_sec=0.0, scope='global'):
    """scope='global': 모든 클래스를 한 시간축에서 묶음(보수적). scope='class': 클래스마다 따로 묶음."""
    if scope == 'class':
        out, off = pd.Series(0, index=d.index, dtype='int64'), 0
        for _, g in d.groupby(d['_label'].astype(str), sort=True):
            ids = infer_capture_ids(g, gap_sec) + off
            out[g.index] = ids
            off = int(ids.max())
        return out
    o = d[['_start', '_end']].sort_values(['_start', '_end'], kind='stable')
    prev = o['_end'].cummax().shift()
    new = prev.isna() | (o['_start'] > prev + pd.Timedelta(seconds=float(gap_sec)))
    return new.cumsum().reindex(d.index).astype('int64')


def gap_sensitivity(d, gaps=(0, 1, 5, 10, 60)):
    rows = []
    for gap in gaps:
        ids = infer_capture_ids(d, gap)
        mixed = d.groupby(ids, observed=True)['_label'].nunique()
        rows.append(dict(gap_sec=gap, groups=int(ids.nunique()), mixed_class_groups=int(mixed.gt(1).sum()),
                         largest_group_rows=int(ids.value_counts().max())))
    return pd.DataFrame(rows)


def capture_summary(d, ids, classes):
    rank = {c: i for i, c in enumerate(classes)}
    lab = d['_label'].astype(str)
    cnt = pd.crosstab(ids, lab)
    dom = cnt.apply(lambda r: sorted(r.index[r == r.max()], key=rank.get)[0], axis=1)
    s = pd.DataFrame({'start': d.groupby(ids)['_start'].min(), 'end': d.groupby(ids)['_end'].max(),
                      'rows': cnt.sum(axis=1), 'classes': (cnt > 0).sum(axis=1), 'dominant': dom})
    if WINDOW in d:
        s['windows'] = d.groupby(ids)[WINDOW].nunique()
    s['duration_sec'] = (s['end'] - s['start']).dt.total_seconds()
    return s


def _counts(n, ratios):
    ratios = np.asarray(ratios, float)
    active = ratios > 0
    c = np.where(active, np.maximum(1, np.floor(ratios * n)), 0).astype(int)
    while c.sum() > n:
        c[np.argmax(np.where(c > 1, c - ratios * n, -np.inf))] -= 1
    while c.sum() < n:
        c[np.argmax(np.where(active, ratios * n - c, -np.inf))] += 1
    return c


# ───────────── 분할 ─────────────
def split(d, classes, ratios=DEFAULTS['ratios'], seed=DEFAULTS['seed'], gap_sec=DEFAULTS['gap_sec'],
          embargo_sec=DEFAULTS['embargo_sec'], min_groups=DEFAULTS['min_groups'], scope='global'):
    ratios = np.asarray(ratios, float)
    if not np.isclose(ratios.sum(), 1):
        raise ValueError('분할 비율 합은 1이어야 합니다.')
    if not has_time(d):
        return _random_fallback(d, classes, ratios, seed)
    bad = d['_start'].isna() | d['_end'].isna() | d['_label'].isna()
    if bad.any():
        raise ValueError(f'시간 또는 라벨이 없는 행 {int(bad.sum())}개. 진단 화면에서 확인하세요.')
    ids = infer_capture_ids(d, gap_sec, scope)
    summary = capture_summary(d, ids, classes)
    need = max(min_groups, int((ratios > 0).sum()))
    rng = np.random.default_rng(seed)
    out = pd.Series(np.full(len(d), None, dtype=object), index=d.index)
    methods, assign = [], []
    emb = pd.Timedelta(seconds=float(embargo_sec))
    for c in classes:
        gids = summary.index[summary['dominant'].eq(c)].to_numpy().copy()
        if len(gids) == 0:
            continue
        rows_c = ids.isin(gids)
        if len(gids) >= need:
            rng.shuffle(gids)
            off = 0
            for name, k in zip(SPLITS, _counts(len(gids), ratios)):
                for g in gids[off:off + k]:
                    assign.append(dict(capture_id=g, dominant=c, split=name))
                off += k
            methods.append(dict(**{'class': c}, groups=len(gids), method='그룹 단위 배정'))
        else:
            t0, t1 = d.loc[rows_c, '_start'].min(), d.loc[rows_c, '_end'].max()
            cuts = np.cumsum(ratios)[:-1]
            bounds = [t0] + [t0 + (t1 - t0) * float(r) for r in cuts] + [t1]
            for i, name in enumerate(SPLITS):
                if ratios[i] <= 0:
                    continue
                lo = bounds[i] + (emb if i > 0 else pd.Timedelta(0))
                hi = bounds[i + 1] - (emb if i < 2 and ratios[i + 1:].sum() > 0 else pd.Timedelta(0))
                m = rows_c & (d['_start'] >= lo) & (d['_end'] <= hi)
                out[m] = name
            methods.append(dict(**{'class': c}, groups=len(gids), method=f'시간순 분할 (경계 {embargo_sec:g}초 제외)'))
    assign = pd.DataFrame(assign, columns=['capture_id', 'dominant', 'split'])
    if len(assign):
        m = ids.map(assign.set_index('capture_id')['split'])
        out[m.notna()] = m[m.notna()]
    methods = _class_methods(d, ids, summary, methods, classes)
    cfg = dict(mode='time', scope=scope, ratios=ratios.tolist(), seed=seed, gap_sec=gap_sec, embargo_sec=embargo_sec,
               min_groups=min_groups)
    return dict(split=out, capture_id=ids, summary=summary, assignments=assign,
                methods=pd.DataFrame(methods), config=cfg)


def _class_methods(d, ids, summary, methods, classes):
    """클래스별로 실제 적용된 분할 방식을 정리 (다른 클래스가 주도하는 그룹에 섞인 경우 포함)."""
    by_dom = {m['class']: m['method'] for m in methods}
    lab = d['_label'].astype(str)
    dom = ids.map(summary['dominant'])
    rows = []
    for c in classes:
        mc = lab.eq(c)
        if not mc.any():
            continue
        doms = dom[mc].value_counts()
        groups = int(ids[mc].nunique())
        if list(doms.index) == [c]:
            rows.append({'class': c, 'groups': groups, 'method': by_dom[c]})
        else:
            parts = ', '.join(f"{k} 주도 그룹({by_dom[k].split(' (')[0]}) {v / mc.sum():.0%}" for k, v in doms.items())
            rows.append({'class': c, 'groups': groups, 'method': '다른 클래스와 같은 시간대 → ' + parts})
    return pd.DataFrame(rows)


def _random_fallback(d, classes, ratios, seed):
    out = stratified_random(d, ratios, seed)
    ids = pd.Series(np.arange(len(d)), index=d.index)
    m = pd.DataFrame([dict(**{'class': c}, groups=np.nan, method='무작위 층화 분할 (시간 정보 없음)') for c in classes])
    return dict(split=out, capture_id=ids, summary=pd.DataFrame(), assignments=pd.DataFrame(), methods=m,
                config=dict(mode='random', ratios=list(ratios), seed=seed))


def stratified_random(d, ratios, seed):
    rng = np.random.default_rng(seed)
    out = pd.Series(np.full(len(d), None, dtype=object), index=d.index)
    for _, idx in d.groupby('_label', observed=True).groups.items():
        idx = rng.permutation(np.asarray(idx))
        k = _counts(len(idx), ratios) if len(idx) >= 3 else np.array([len(idx), 0, 0])
        off = 0
        for name, n in zip(SPLITS, k):
            out[idx[off:off + n]] = name
            off += n
    return out


def random_split(d, ratios=DEFAULTS['ratios'], seed=DEFAULTS['seed']):
    """비교용: 행 단위 무작위 분할."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(d))
    a, b = int(len(d) * ratios[0]), int(len(d) * (ratios[0] + ratios[1]))
    out = np.empty(len(d), dtype=object)
    out[p[:a]], out[p[a:b]], out[p[b:]] = 'train', 'val', 'test'
    return pd.Series(out, index=d.index)


def audit(d, split_col, ids, group_classes=None, same_class=False):
    """누수 지표: 그룹 단위 배정 대상 그룹 중 여러 split에 걸친 수, split 간 시간 겹침 행 수.
    겹침은 같은 장치(그룹 컬럼) 기준, same_class=True면 같은 장치·같은 클래스 기준으로 센다."""
    s = pd.Series(split_col, index=d.index)
    keep = s.notna()
    shared = n = 0
    if has_time(d):
        ok = keep.copy()
        if group_classes is not None:
            dom = d['_label'].astype(str)
            ok &= dom.isin(group_classes)
        z = pd.DataFrame({'cap': ids[ok], 'split': s[ok]}).groupby('cap')['split'].nunique()
        shared, n = int(z.gt(1).sum()), int(len(z))
    rows = []
    by = [c for c in (['_group'] if '_group' in d else []) + (['_label'] if same_class else [])] or None
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            ra = rb = 0
            if has_time(d):
                parts = d[keep].groupby(by, observed=True) if by else [(None, d[keep])]
                for _, g in parts:
                    ss = s[g.index]
                    ga, gb = g[ss.eq(a)], g[ss.eq(b)]
                    if len(ga) and len(gb):
                        ra += _overlap_mask(_ns(ga._start), _ns(ga._end), _ns(gb._start), _ns(gb._end)).sum()
                        rb += _overlap_mask(_ns(gb._start), _ns(gb._end), _ns(ga._start), _ns(ga._end)).sum()
            na, nb = int(s.eq(a).sum()), int(s.eq(b).sum())
            rows.append(dict(split_a=a, split_b=b, rows_a=na, rows_b=nb, a_rows_overlapping_b=int(ra),
                             b_rows_overlapping_a=int(rb), a_overlap_pct=100 * ra / max(na, 1),
                             b_overlap_pct=100 * rb / max(nb, 1)))
    return pd.DataFrame(rows), shared, n


def coverage(d, split_col, classes):
    s = pd.Series(split_col, index=d.index)
    keep = s.notna()
    cls = pd.crosstab(d.loc[keep, '_label'].astype(str), s[keep]).reindex(index=classes, columns=SPLITS, fill_value=0)
    win = None
    if WINDOW in d:
        win = pd.crosstab(d.loc[keep, WINDOW], s[keep]).reindex(columns=SPLITS, fill_value=0)
        win.index = [wlabel(w) for w in win.index]
    return cls, win
