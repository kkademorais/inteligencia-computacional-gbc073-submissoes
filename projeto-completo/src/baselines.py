"""Referências: sempre-mandante, prior de classes e regressão logística (mesmas features pré-processadas)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from .metrics import metricas


def referencias(c, completo=False, Cs=(0.001, 0.01, 0.1, 1.0)):
    out = {}
    prior = np.bincount(c.ytr, minlength=3) / len(c.ytr)
    P = np.tile(prior, (len(c.yav), 1))
    out["prior de classes"] = (metricas(P, c.yav, completo), P)
    S = np.zeros_like(P)
    S[:, 0] = 1.0
    out["sempre mandante"] = (metricas(np.clip(S, 1e-3, 1), c.yav, completo), S)
    return out


def logistica(c, C, completo=False):
    lr = LogisticRegression(C=C, max_iter=2000)
    lr.fit(c.Xtr, c.ytr)
    P = lr.predict_proba(c.Xav)
    return metricas(P, c.yav, completo), P
