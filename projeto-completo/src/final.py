"""Etapas 6-8 — baselines, retreino em treino+validação e TESTE ÚNICO, figuras.
Trava: se runs/teste_executado.json existir, o teste NÃO roda de novo (protocolo: teste uma única vez).
Épocas do retreino = média das melhores épocas (ES) observadas na validação (sem ES no teste)."""
import json, sys
from dataclasses import replace
import numpy as np
from .config import SEEDS, REPORTS, RUNS, CLASSES
from .train import Cfg
from .exp import roda, carrega, agrega
from .data import prepara
from .baselines import referencias, logistica
from .metrics import metricas, bootstrap_ic

TRAVA = RUNS / "teste_executado.json"


def melhor_cfg():
    d = json.load(open(REPORTS / "melhor_cfg.json"))
    d["hidden"] = tuple(d["hidden"])
    return Cfg(**d)


def main():
    if TRAVA.exists():
        sys.exit("Teste já executado (trava runs/teste_executado.json). Abortando para respeitar o protocolo.")
    best = melhor_cfg()
    ext = agrega(carrega("extras"))
    ep_best = max(1, round(ext["best"]["melhor_ep"]))
    ep_cw = max(1, round(ext["best + class_weight"]["melhor_ep"]))
    out = {}

    # --- Etapa 6: baselines. C da logística escolhido na VALIDAÇÃO ---
    dev = prepara("dev")
    ref_val = {C: logistica(dev, C)[0]["logloss"] for C in (0.001, 0.01, 0.1, 1.0)}
    C_best = min(ref_val, key=ref_val.get)
    out["logistica_C_val"] = {str(k): v for k, v in ref_val.items()}
    out["logistica_C"] = C_best
    out["val_referencias"] = {n: m for n, (m, _) in referencias(dev).items()}
    out["val_referencias"]["logistica"] = logistica(dev, C_best)[0]

    # --- Etapa 7: teste único (ajuste em treino+val) ---
    fin = prepara("final")
    ref = referencias(fin, completo=True)
    P_log = None
    m_log, P_log = logistica(fin, C_best, completo=True)
    teste = {n: m for n, (m, _) in ref.items()}
    teste["logistica"] = m_log
    probs = {n: P for n, (_, P) in ref.items()}
    probs["logistica"] = P_log

    cfgs = {"MLP (principal)": replace(best, parar_em=ep_best, es=False),
            "MLP + class_weight": replace(best, parar_em=ep_cw, es=False, class_weight=True)}
    res = roda([(n, c, s, "final") for n, c in cfgs.items() for s in SEEDS])
    for n in cfgs:
        rs = [r for r in res if r["nome"] == n]
        P = np.mean([np.array(r["probs"]) for r in rs], axis=0)       # ensemble das 5 sementes
        probs[n] = P
        teste[n] = metricas(P, fin.yav, completo=True)
        teste[n]["por_semente"] = {k: [r["metr"][k] for r in rs] for k in ("acc", "logloss", "f1_macro")}
    for n in teste:
        teste[n]["ic95"] = bootstrap_ic(probs[n], fin.yav)
    out["teste"] = teste
    out["epocas_retreino"] = {"principal": ep_best, "class_weight": ep_cw}
    out["n_teste"] = int(len(fin.yav))
    TRAVA.write_text(json.dumps({"feito": True}))
    json.dump(out, open(REPORTS / "resultado_final.json", "w"), indent=1)
    np.savez(RUNS / "probs_teste.npz", y=fin.yav, **{n.replace(" ", "_"): p for n, p in probs.items()})

    linhas = [f"{'modelo':<22}{'acc':>8}{'logloss':>9}{'F1macro':>9}{'balacc':>8}{'brier':>8}{'ECE':>8}   IC95% logloss"]
    for n, m in teste.items():
        lo, hi = m["ic95"]["logloss"]
        linhas.append(f"{n:<22}{m['acc']:>8.4f}{m['logloss']:>9.4f}{m['f1_macro']:>9.4f}{m['bal_acc']:>8.4f}{m['brier']:>8.4f}{m['ece']:>8.4f}   [{lo:.4f}, {hi:.4f}]")
    t = "\n".join(linhas)
    (REPORTS / "teste_final.txt").write_text(f"N teste = {out['n_teste']}\n" + t, encoding="utf-8")
    print(t)


if __name__ == "__main__":
    main()
