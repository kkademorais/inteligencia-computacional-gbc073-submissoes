import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, log_loss, confusion_matrix,
                             precision_recall_fscore_support, balanced_accuracy_score)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    ok = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return float(((p - oh) ** 2).sum(1).mean())


def metricas(p, y, completo=False):
    """p: probabilidades (n,3); y: rótulos."""
    pred = p.argmax(1)
    m = dict(acc=accuracy_score(y, pred), logloss=log_loss(y, np.clip(p, 1e-12, 1), labels=[0, 1, 2]),
             f1_macro=f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0))
    if completo:
        pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
        m.update(bal_acc=balanced_accuracy_score(y, pred), brier=brier(p, y), ece=ece(p, y),
                 precisao=pr.tolist(), recall=rc.tolist(), f1=f1.tolist(),
                 confusao=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist())
    return m


def bootstrap_ic(p, y, n=1000, seed=0, chaves=("acc", "logloss", "f1_macro")):
    rng = np.random.default_rng(seed)
    N = len(y)
    acc = {k: [] for k in chaves}
    for _ in range(n):
        i = rng.integers(0, N, N)
        m = metricas(p[i], y[i])
        for k in chaves:
            acc[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}
