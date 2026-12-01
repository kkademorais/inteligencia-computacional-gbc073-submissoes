"""Etapa 4 — baseline sem regularização + um fator por vez (isolado) + combinação. Avaliado na VALIDAÇÃO, 5 sementes."""
from dataclasses import replace
from .config import SEEDS, REPORTS
from .train import Cfg
from .exp import roda, agrega, salva, tabela

if __name__ == "__main__":
    base = Cfg(layernorm=False, dropout=0.0, wd=0.0, es=False, epochs=60, lr=1e-3, sched="wsd")
    configs = {
        "baseline (sem regul.)": base,
        "+LayerNorm": replace(base, layernorm=True),
        "+Dropout 0.3": replace(base, dropout=0.3),
        "+Weight decay 0.05": replace(base, wd=0.05),
        "+Early stopping": replace(base, es=True, patience=10),
        "todos combinados": replace(base, layernorm=True, dropout=0.3, wd=0.05, es=True, patience=10),
        "todos - LayerNorm": replace(base, dropout=0.3, wd=0.05, es=True, patience=10),
        "todos - Dropout": replace(base, layernorm=True, wd=0.05, es=True, patience=10),
        "todos - WeightDecay": replace(base, layernorm=True, dropout=0.3, es=True, patience=10),
        "todos - EarlyStop": replace(base, layernorm=True, dropout=0.3, wd=0.05),
    }
    jobs = [(n, c, s, "dev") for n, c in configs.items() for s in SEEDS]
    res = roda(jobs)
    salva("ablacao", res)
    t = tabela(agrega(res))
    print(t)
    (REPORTS / "ablacao.txt").write_text(t, encoding="utf-8")
