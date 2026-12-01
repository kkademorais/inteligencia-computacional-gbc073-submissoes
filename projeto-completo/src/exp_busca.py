"""Etapa 5 — busca aleatória de hiperparâmetros na VALIDAÇÃO (2 sementes) + reavaliação dos melhores com 5 sementes
e experimentos extras (otimizador, scheduler, ativação, class_weight). Critério primário: val log loss."""
import random, sys
from dataclasses import replace
import numpy as np
from .config import SEEDS, REPORTS
from .train import Cfg
from .exp import roda, agrega, salva, tabela

N_BUSCA = int(sys.argv[1]) if len(sys.argv) > 1 else 40

ESPACO = dict(
    hidden=[(64, 64), (128, 128), (256, 256), (64, 64, 64), (128, 128, 64), (256, 128, 64)],
    lr=[3e-4, 1e-3, 3e-3],
    wd=[0.0, 1e-3, 1e-2, 5e-2, 0.1],
    dropout=[0.1, 0.2, 0.3, 0.5],
    batch=[64, 128, 256],
    act=["relu", "gelu", "silu"],
    muon_primeira=[False, True],
    sched=["wsd", "warmcos"],
)


def amostra(rng):
    d = {k: rng.choice(v) for k, v in ESPACO.items()}
    return Cfg(**d, layernorm=True, es=True, patience=10, epochs=60, opt="muon")


if __name__ == "__main__":
    rng = random.Random(123)
    cfgs = {f"cfg{i:02d}": amostra(rng) for i in range(N_BUSCA)}
    cfgs["referencia"] = Cfg(layernorm=True, dropout=0.3, wd=0.05, es=True, patience=10, epochs=60)
    res = roda([(n, c, s, "dev") for n, c in cfgs.items() for s in SEEDS[:2]])
    salva("busca", res)
    ag = agrega(res)
    rank = sorted(ag.items(), key=lambda kv: kv[1]["logloss"][0])
    print(tabela(dict(rank[:12])))
    top = [n for n, _ in rank[:5] if n != "referencia"][:4]
    # reavaliação dos melhores com 5 sementes
    res2 = roda([(n, cfgs[n], s, "dev") for n in top for s in SEEDS])
    salva("busca_top", res2)
    ag2 = agrega(res2)
    t = tabela(ag2)
    print("\n== top com 5 sementes ==\n" + t)
    (REPORTS / "busca.txt").write_text(tabela(dict(rank)) + "\n\n== top 5 sementes ==\n" + t, encoding="utf-8")
