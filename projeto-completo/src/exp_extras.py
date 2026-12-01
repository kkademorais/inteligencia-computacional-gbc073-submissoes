"""Etapa 5b — experimentos extras na VALIDAÇÃO (5 sementes), partindo da melhor config da busca:
otimizador (Muon+AdamW vs AdamW), scheduler (wsd/warmcos/const), class_weight."""
from dataclasses import replace
import json
from .config import SEEDS, REPORTS
from .train import Cfg
from .exp import roda, agrega, salva, tabela, carrega

if __name__ == "__main__":
    top = agrega(carrega("busca_top"))
    nome, d = min(top.items(), key=lambda kv: kv[1]["logloss"][0])
    cd = dict(d["cfg"]); cd["hidden"] = tuple(cd["hidden"])
    best = Cfg(**cd)
    print("melhor da busca:", nome, cd)
    configs = {
        "best": best,
        "best, AdamW puro": replace(best, opt="adamw"),
        "best, sched const": replace(best, sched="const"),
        "best, sched wsd": replace(best, sched="wsd"),
        "best, sched warmcos": replace(best, sched="warmcos"),
        "best + class_weight": replace(best, class_weight=True),
        "best sem ES (epochs=60)": replace(best, es=False),
    }
    res = roda([(n, c, s, "dev") for n, c in configs.items() for s in SEEDS])
    salva("extras", res)
    t = tabela(agrega(res))
    print(t)
    (REPORTS / "extras.txt").write_text(t, encoding="utf-8")
    json.dump(cd, open(REPORTS / "melhor_cfg.json", "w"), indent=1)
