"""범용 보안 데이터 로더.

1) scan(): 파일 목록과 표본 행만 읽어 컬럼 구성을 파악한다.
2) guess(): 라벨·정상 클래스·시간·window·그룹·피처 컬럼을 추정한다 (사용자가 수정 가능).
3) load(): 매핑에 필요한 컬럼만 읽어 표준 형식으로 변환한다.

표준 형식 (내부 예약 컬럼은 '_' 로 시작):
  _label (str), _file, _row, _start/_end (UTC datetime, 선택), window_sec (float, 선택),
  _group (장치·호스트 등, 선택), _detail (세부 공격명, 선택), 피처는 원래 이름 그대로.
"""
import io
import re
import tarfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 'window_sec'
MAX_WINDOWS = 30
WINDOW_FROM_NAME = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)\s*(?:sec|secs|second|seconds|s)(?![a-z])', re.I)

LABEL_HINTS = ['label2', 'attack_type', 'attack_cat', 'attack', 'category', 'class', 'label', 'target', 'type', 'y']
NORMAL_HINT = re.compile(r'^(benign|normal|legit\w*|background|clean|none|0)$', re.I)
START_HINTS = ['timestamp_start', 'start_time', 'starttime', 'stime', 'flow_start', 'ts', 'timestamp', 'time',
               'datetime', 'date']
END_HINTS = ['timestamp_end', 'end_time', 'endtime', 'ltime', 'flow_end']
WINDOW_HINTS = ['window_sec', 'windowsec', 'window', 'window_seconds', 'window_length', 'time_window', 'duration_window',
                'duration', 'duration_sec', 'interval_sec']
GROUP_HINTS = ['device_mac', 'device', 'mac', 'host', 'src_mac', 'src_ip', 'source_ip', 'ip_src', 'srcip']
DETAIL_HINTS = ['label_full', 'attack_name', 'subcategory', 'sub_label', 'label4', 'label3', 'attack_detail']
ID_LIKE = re.compile(r'((^|[\s_\-.])id$|^unnamed|^index$|row_in_source|^no\.?$|^sample|^seq)', re.I)
COUNT_LIKE = re.compile(r'(count|packets?|bytes|pkts?|_cnt|messages)', re.I)
NOT_RATE = re.compile(r'(unique|distinct|ips|ports|macs|protocols|types|avg|mean|std|min|max|ratio|rate|per_sec|interval|delta|time|score|/s\b|/sec|per ?sec)', re.I)


# ───────────── 파일 열기 ─────────────
@contextmanager
def _zip_csv(p, n):
    with zipfile.ZipFile(p) as z, z.open(n) as f:
        yield f


class _Stream(io.RawIOBase):
    """tar 스트림 멤버를 pandas가 읽을 수 있는 순차 파일로 감싼다."""
    def __init__(self, f):
        self.f = f

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, b):
        data = self.f.read(len(b))
        b[:len(data)] = data
        return len(data)


@contextmanager
def _tar_csv(fileobj):
    with tarfile.open(fileobj=fileobj, mode='r|*') as t:
        for m in t:
            if m.isfile() and m.name.lower().endswith('.csv'):
                yield io.BufferedReader(_Stream(t.extractfile(m)), buffer_size=1 << 20)
                return
    raise ValueError('압축 안에 CSV가 없습니다.')


@contextmanager
def _tar_in_zip(p, n):
    with zipfile.ZipFile(p) as z, z.open(n) as f, _tar_csv(f) as g:
        yield g


@contextmanager
def _tar_path(p):
    with open(p, 'rb') as f, _tar_csv(f) as g:
        yield g


def _entries(paths):
    """(표시 이름, opener) 목록. opener()는 CSV 스트림을 여는 context manager (압축은 스트리밍 해제)."""
    out = []
    for raw in paths:
        p = Path(str(raw).strip().strip('"'))
        if not p.exists():
            raise FileNotFoundError(p)
        if p.is_dir():
            for f in sorted(p.rglob('*')):
                if f.suffix.lower() in ('.csv', '.zip') or f.name.lower().endswith(TAR_EXT):
                    out += _entries([f])
        elif p.suffix.lower() == '.zip':
            with zipfile.ZipFile(p) as z:
                names = sorted(n for n in z.namelist() if not n.endswith('/'))
            for n in names:
                low = n.lower()
                if low.endswith('.csv'):
                    out.append((Path(n).name, lambda p=p, n=n: _zip_csv(p, n)))
                elif low.endswith(TAR_EXT):
                    out.append((_strip_tar(Path(n).name), lambda p=p, n=n: _tar_in_zip(p, n)))
        elif p.name.lower().endswith(TAR_EXT):
            out.append((_strip_tar(p.name), lambda p=p: _tar_path(p)))
        elif p.suffix.lower() == '.csv':
            out.append((p.name, lambda p=p: open(p, 'rb')))
    names = [n for n, _ in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f'같은 이름의 파일이 두 번 입력되었습니다: {sorted(dup)[:3]}')
    return out


TAR_EXT = ('.tar.xz', '.tar.gz', '.tgz', '.tar')


def _strip_tar(name):
    for e in TAR_EXT:
        if name.lower().endswith(e):
            return name[:-len(e)]
    return name


# ───────────── 1) 스캔 ─────────────
def scan(paths, sample_rows=3000):
    """파일 목록과 각 파일의 컬럼, 첫 파일들의 표본을 반환."""
    entries = _entries(paths)
    if not entries:
        raise ValueError('CSV 파일을 찾지 못했습니다.')
    files, samples = [], []
    per_file = max(200, sample_rows // min(len(entries), 20))
    for i, (name, opener) in enumerate(entries):
        with opener() as f:
            head = pd.read_csv(f, nrows=per_file if i < 20 else 0, low_memory=False)
        head.columns = [str(c).strip() for c in head.columns]
        files.append(dict(file=name, columns=list(head.columns), window_from_name=window_from_name(name)))
        if i < 20 and len(head):
            samples.append(head.assign(_file=name))
    sample = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()
    common = set(files[0]['columns'])
    for f in files[1:]:
        common &= set(f['columns'])
    return dict(paths=[str(p) for p in paths], files=pd.DataFrame(files), sample=sample,
                columns=[c for c in files[0]['columns'] if c in common])


def window_from_name(name):
    m = WINDOW_FROM_NAME.findall(Path(name).stem.replace('_', ' '))
    return float(m[-1]) if m else None


def _numeric_ratio(s):
    if pd.api.types.is_numeric_dtype(s):
        return 1.0 if s.notna().any() else 0.0
    v = pd.to_numeric(s, errors='coerce')
    return float(v.notna().mean()) if len(s) else 0.0


def _datetime_ok(s):
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        return len(v) > 0 and v.between(1e9, 1e14).mean() > .95
    v = to_datetime(s.dropna().astype(str).head(500))
    return v.notna().mean() > .95 if len(v) else False


def to_datetime(s):
    if pd.api.types.is_numeric_dtype(s):
        v = pd.to_numeric(s, errors='coerce')
        unit = 'ms' if v.dropna().median() > 1e12 else 's'
        return pd.to_datetime(v, unit=unit, utc=True, errors='coerce')
    s = s.astype('string').str.strip()
    best, ok = None, -1.0
    for kw in (dict(format='ISO8601'), dict(format='mixed', dayfirst=True), dict(format='mixed', dayfirst=False)):
        try:
            v = pd.to_datetime(s, utc=True, errors='coerce', **kw)
        except (ValueError, TypeError):
            continue
        r = float(v.notna().mean()) if len(v) else 0.0
        if r > ok + 1e-9:
            best, ok = v, r
        if r > .99:
            break
    return best


def _norm(c):
    return re.sub(r'[^0-9a-z]', '', str(c).lower())


def _pick(cols, hints, ok=lambda c: True, exact_only=False):
    """힌트 이름과 정확히 같은 컬럼 우선(대소문자·공백·기호 무시), 그다음 힌트를 포함하는 컬럼."""
    norm = {c: _norm(c) for c in cols}
    for h in hints:
        for c in cols:
            if norm[c] == _norm(h) and ok(c):
                return c
    if exact_only:
        return None
    for h in hints:
        for c in cols:
            if _norm(h) in norm[c] and ok(c):
                return c
    return None


# ───────────── 2) 매핑 추정 ─────────────
def guess(scan_result):
    cols, s = scan_result['columns'], scan_result['sample']
    nuniq = {c: s[c].nunique(dropna=True) for c in cols}
    label = _pick(cols, LABEL_HINTS, lambda c: 2 <= nuniq[c] <= 100 and _numeric_ratio(s[c]) < 1
                  or (2 <= nuniq[c] <= 20))
    normal = None
    if label:
        vals = s[label].dropna().astype(str).str.strip().value_counts()
        hits = [v for v in vals.index if NORMAL_HINT.match(v)]
        normal = hits[0] if hits else None
    start = _pick(cols, START_HINTS, lambda c: c != label and _datetime_ok(s[c]))
    end = _pick(cols, END_HINTS, lambda c: c not in (label, start) and _datetime_ok(s[c]))
    win_col = _pick(cols, WINDOW_HINTS, lambda c: _numeric_ratio(s[c]) == 1 and 1 <= nuniq[c] <= MAX_WINDOWS
                    and (pd.to_numeric(s[c], errors='coerce') > 0).all(), exact_only=True)
    if win_col:
        window = ('column', win_col)
    elif start and end:
        window = ('duration', None)
    elif scan_result['files'].window_from_name.notna().all():
        window = ('filename', None)
    else:
        window = ('none', None)
    group = _pick(cols, GROUP_HINTS, lambda c: c not in (label, start, end) and nuniq[c] >= 1 and _numeric_ratio(s[c]) < .5)
    detail = _pick(cols, DETAIL_HINTS, lambda c: c not in (label, group) and nuniq[c] >= 1 and _numeric_ratio(s[c]) < .5,
                   exact_only=True)
    meta = {label, start, end, win_col, group, detail} - {None}
    features = [c for c in cols if c not in meta and not ID_LIKE.search(c) and 'label' not in c.lower()
                and _numeric_ratio(s[c]) > .99 and nuniq[c] > 0 and not _datetime_ok_named(c)]
    spec = dict(label=label, normal=normal, start=start, end=end, window=window[0], window_column=window[1],
                group=group, detail=detail, features=features)
    spec['rate_sources'] = rate_candidates(spec, s)
    return spec


def _datetime_ok_named(c):
    return any(_norm(h) == _norm(c) for h in START_HINTS + END_HINTS)


def rate_candidates(spec, sample):
    if spec['window'] == 'none':
        return []
    out = []
    for c in spec['features']:
        if COUNT_LIKE.search(c) and not NOT_RATE.search(c):
            v = pd.to_numeric(sample[c], errors='coerce') if c in sample else pd.Series(dtype=float)
            if len(v) == 0 or (v.dropna() >= 0).all():
                out.append(c)
    return out


def describe(spec):
    w = {'column': f"컬럼 '{spec.get('window_column')}'", 'duration': '종료 − 시작 시각',
         'filename': '파일명 (예: _5sec)', 'none': '없음 (단일 관측 단위)'}[spec['window']]
    return w


# ───────────── 3) 불러오기 ─────────────
def load(paths, spec, progress=None, windows=None):
    entries = _entries(paths)
    need = [c for c in [spec['label'], spec['start'], spec['end'], spec.get('window_column') if spec['window'] == 'column' else None,
                        spec['group'], spec['detail']] if c]
    need = list(dict.fromkeys(need + list(spec['features'])))
    if not spec['label']:
        raise ValueError('라벨 컬럼을 지정하세요.')
    frames = []
    for i, (name, opener) in enumerate(entries):
        with opener() as f:
            raw = pd.read_csv(f, usecols=lambda c: str(c).strip() in need, low_memory=False,
                              dtype={c: 'string' for c in need if c not in spec['features']})
        raw.columns = [str(c).strip() for c in raw.columns]
        missing = [c for c in need if c not in raw.columns]
        if missing:
            raise ValueError(f'{name}: 컬럼 누락 {missing[:5]}')
        d = standardize(raw, spec, name)
        if windows is not None and WINDOW in d:
            d = d[d[WINDOW].isin(windows)]
        frames.append(d)
        if progress:
            progress(i + 1, len(entries), name)
    d = pd.concat(frames, ignore_index=True)
    for c in ['_label', '_file', '_group', '_detail']:
        if c in d:
            d[c] = d[c].astype('category')
    return d


def standardize(raw, spec, name='input.csv', require_label=True, window_value=None):
    d = pd.DataFrame(index=raw.index)
    d['_file'] = name
    d['_row'] = np.arange(len(raw), dtype=np.int64)
    if spec['label'] and spec['label'] in raw:
        d['_label'] = raw[spec['label']].astype('string').str.strip()
    elif require_label:
        raise ValueError(f"라벨 컬럼 '{spec['label']}' 이 없습니다.")
    for key, col in [('_start', spec['start']), ('_end', spec['end'])]:
        if col and col in raw:
            d[key] = to_datetime(raw[col])
    w = None
    if WINDOW in raw and spec['window'] != 'none':
        w = pd.to_numeric(raw[WINDOW], errors='coerce')
    elif spec['window'] == 'column' and spec['window_column'] in raw:
        w = pd.to_numeric(raw[spec['window_column']], errors='coerce')
    elif spec['window'] == 'duration' and '_start' in d and '_end' in d:
        w = ((d['_end'] - d['_start']).dt.total_seconds()).round(6)
    elif spec['window'] == 'filename':
        v = window_from_name(name) if window_value is None else window_value
        if v is None:
            raise ValueError(f'{name}: 파일명에서 window 길이를 찾지 못했습니다. window 값을 직접 입력하세요.')
        w = pd.Series(v, index=raw.index, dtype='float64')
    elif spec['window'] != 'none' and window_value is not None:
        w = pd.Series(window_value, index=raw.index, dtype='float64')
    if spec['window'] != 'none':
        if w is None:
            raise ValueError('window 길이를 결정할 수 없습니다 (window_sec 컬럼 또는 시작/종료 시각 필요).')
        d[WINDOW] = w.astype('float32')
    if '_start' in d and '_end' not in d:
        if WINDOW in d:
            d['_end'] = d['_start'] + pd.to_timedelta(d[WINDOW].astype('float64'), unit='s')
        else:  # 순간 이벤트(플로우 시작 시각만 있는 경우): 길이 0 구간
            d['_end'] = d['_start']
    for key, col in [('_group', spec['group']), ('_detail', spec['detail'])]:
        if col and col in raw:
            d[key] = raw[col].astype('string')
    feats = pd.DataFrame({c: pd.to_numeric(raw[c], errors='coerce') for c in spec['features'] if c in raw},
                         index=raw.index).astype('float32')
    return pd.concat([d, feats], axis=1)


def classes_of(d, normal):
    """정상 클래스를 맨 앞, 나머지는 행 수 내림차순 (동률은 이름순)."""
    vc = d['_label'].astype(str).value_counts()
    order = sorted(vc.index, key=lambda c: (c != normal, -vc[c], c))
    return order
