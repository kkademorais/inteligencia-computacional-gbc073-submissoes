"""Etapa 3 — testes de sanidade: (a) overfit de lote pequeno; (b) grupos de parâmetros Muon/AdamW; (c) forma do scheduler."""
import json, numpy as np, torch, torch.nn as nn
from .data import prepara
from .model import MLP
from .optim import constroi_otimizador, fator_lr
from .config import REPORTS

if __name__ == "__main__":
    c = prepara("dev")
    out = {}
    m = MLP(c.n_in, (128, 128, 64))
    for primeira in (False, True):
        o = constroi_otimizador(m, "muon", muon_primeira=primeira)
        out[f"muon_primeira={primeira}"] = {type(x).__name__: sum(p.numel() for g in x.param_groups for p in g["params"]) for x in o.opts}
    print("parâmetros por otimizador:", out)
    X = torch.from_numpy(c.Xtr[:128])
    y = torch.from_numpy(c.ytr[:128]).long()
    for modo in ("adamw", "muon"):
        torch.manual_seed(0)
        mm = MLP(c.n_in, (128, 128, 64), dropout=0.0)
        op = constroi_otimizador(mm, modo, 1e-3, 0.0)
        l0 = nn.functional.cross_entropy(mm(X), y).item()
        for _ in range(300):
            op.zero_grad()
            l = nn.functional.cross_entropy(mm(X), y)
            l.backward()
            op.step()
        out[f"overfit_{modo}"] = (l0, l.item())
        print(modo, f"loss {l0:.3f} -> {l.item():.4f}")
        assert l.item() < 0.05, f"{modo} não conseguiu ajustar 128 amostras"
    out["ln3"] = float(np.log(3))
    T = 4000
    out["wsd"] = [round(fator_lr(i, T, "wsd"), 4) for i in range(0, T, 400)] + [round(fator_lr(T - 1, T, "wsd"), 4)]
    print("fator WSD:", out["wsd"])
    json.dump(out, open(REPORTS / "sanidade.json", "w"), indent=1)
