"""평가 지표. window가 여러 개면 window별 지표를 같은 비중으로 평균한 equal-window 값을 기본으로 쓴다."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from .data import WINDOW


def _windows(d):
    return d[WINDOW].to_numpy() if WINDOW in d else np.zeros(len(d))


def window_macro_f1(d, pred, n_classes):
    y, w = d['y'].to_numpy(), _windows(d)
    ids = np.arange(n_classes)
    return float(np.mean([f1_score(y[w == v], pred[w == v], labels=ids, average='macro', zero_division=0)
                          for v in np.unique(w)]))


def predict(model, X, n_classes, n_jobs=4):
    with threadpool_limits(limits=n_jobs):
        t = time.perf_counter()
        prob = np.asarray(model.predict_proba(X))
        sec = time.perf_counter() - t
    cls = [int(c) for c in getattr(model, 'classes_', range(prob.shape[1]))]
    full = np.zeros((len(X), n_classes), dtype='float64')
    full[:, cls] = prob
    return full.argmax(axis=1), full, sec


def per_class(y, p, classes):
    ids = np.arange(len(classes))
    pr, re, f1, su = precision_recall_fscore_support(y, p, labels=ids, zero_division=0)
    return pd.DataFrame({'class': classes, 'precision': pr, 'recall': re, 'f1': f1, 'support': su,
                         'predicted': np.bincount(p, minlength=len(classes))})


def evaluate(model, d, features, classes, normal=None, n_jobs=4):
    X = d[features].to_numpy(dtype='float32')
    y = d['y'].to_numpy(dtype=int)
    k = len(classes)
    pred, prob, sec = predict(model, X, k, n_jobs)
    pc = per_class(y, pred, classes)
    pc['ap'] = [average_precision_score(y == i, prob[:, i]) if (y == i).any() else np.nan for i in range(k)]
    w = _windows(d)
    wc = []
    for v in np.unique(w):
        m = w == v
        z = per_class(y[m], pred[m], classes)
        z['window'] = v
        wc.append(z)
    wc = pd.concat(wc, ignore_index=True)
    eq = wc.groupby('class')[['precision', 'recall', 'f1']].mean().add_prefix('equal_window_')
    pc = pc.merge(eq, left_on='class', right_index=True)
    cap = pd.DataFrame({'cap': d['capture_id'].to_numpy(), 'class': d['_label'].astype(str).to_numpy(),
                        'ok': pred == y})
    cs = cap.groupby(['class', 'cap']).ok.mean().groupby('class').agg(['mean', 'size'])
    pc['capture_recall'] = pc['class'].map(cs['mean'])
    pc['captures'] = pc['class'].map(cs['size']).fillna(0).astype(int)
    nidx = classes.index(normal) if normal in classes else None
    if nidx is not None:
        pc['missed_as_normal'] = [int(np.sum((y == i) & (pred == nidx))) if i != nidx else 0 for i in range(k)]
        pc['wrong_attack_type'] = [int(np.sum((y == i) & (pred != nidx) & (pred != i))) if i != nidx else 0
                                   for i in range(k)]
    win_f1 = wc.groupby('window').f1.mean()
    s = dict(n_features=len(features), rows=len(d), accuracy=float((pred == y).mean()),
             macro_f1=float(pc.f1.mean()), equal_window_f1=float(win_f1.mean()), worst_window_f1=float(win_f1.min()),
             macro_precision=float(pc.equal_window_precision.mean()), macro_recall=float(pc.equal_window_recall.mean()),
             predict_sec=sec, rows_per_sec=len(d) / max(sec, 1e-9))
    if nidx is not None:
        yb, pb = y != nidx, pred != nidx
        bp, br, bf, _ = precision_recall_fscore_support(yb, pb, average='binary', zero_division=0)
        s.update(binary_precision=bp, binary_recall=br, binary_f1=bf,
                 normal_fpr=float(pb[~yb].mean()) if (~yb).any() else np.nan,
                 binary_ap=average_precision_score(yb, 1 - prob[:, nidx]) if yb.any() and (~yb).any() else np.nan)
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=np.arange(k)), index=classes, columns=classes)
    return s, pc, wc, cm, pred, prob
