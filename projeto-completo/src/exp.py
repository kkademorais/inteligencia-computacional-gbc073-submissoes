"""Infra de experimentos: executa (config, seed) em paralelo (processos) e agrega resultados."""
import json, os, warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import numpy as np
from .config import RUNS
from .train import Cfg

warnings.filterwarnings("ignore")
_cache = {}


def _worker(job):
    nome, cfgd, seed, modo = job
    from .data import prepara
    from .train import treina
    if modo not in _cache:
        _cache[modo] = prepara(modo)
    cfgd = dict(cfgd)
    cfgd["hidden"] = tuple(cfgd["hidden"])
    r = treina(Cfg(**cfgd), _cache[modo], seed)
    return dict(nome=nome, seed=seed, cfg=cfgd, metr=r["metr"], hist=r["hist"], melhor_ep=r["melhor_ep"],
                epocas=r["epocas"], probs=r["probs"].tolist() if modo == "final" else None)


def roda(jobs, workers=int(os.environ.get('MLP_WORKERS', 4))):
    """jobs: lista de (nome, Cfg, seed, modo)."""
    js = [(n, asdict(c), s, m) for n, c, s, m in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_worker, js, chunksize=1))


def agrega(res, chaves=("acc", "logloss", "f1_macro")):
    """-> {nome: {metrica: (média, desvio)}, 'melhor_ep': média}"""
    por = {}
    for r in res:
        por.setdefault(r["nome"], []).append(r)
    out = {}
    for n, rs in por.items():
        d = {k: (float(np.mean([r["metr"][k] for r in rs])), float(np.std([r["metr"][k] for r in rs]))) for k in chaves}
        d["melhor_ep"] = float(np.mean([r["melhor_ep"] for r in rs]))
        d["n"] = len(rs)
        d["cfg"] = rs[0]["cfg"]
        out[n] = d
    return out


def salva(nome, res):
    with open(RUNS / f"{nome}.json", "w") as f:
        json.dump(res, f)


def carrega(nome):
    return json.load(open(RUNS / f"{nome}.json"))


def tabela(ag):
    linhas = [f"{'config':<28}{'acc':>16}{'logloss':>16}{'f1_macro':>16}{'ep*':>6}"]
    for n, d in ag.items():
        linhas.append(f"{n:<28}" + "".join(f"{d[k][0]:>10.4f}±{d[k][1]:.4f}" for k in ("acc", "logloss", "f1_macro")) + f"{d['melhor_ep']:>6.1f}")
    return "\n".join(linhas)
