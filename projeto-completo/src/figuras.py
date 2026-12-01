"""Etapa 8 — figuras (lê apenas artefatos já gerados; não treina nem toca o teste)."""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import FIG, REPORTS, RUNS, CLASSES
from .exp import carrega, agrega

R = json.load(open(REPORTS / "resultado_final.json"))

# 1) ablação (validação)
ag = agrega(carrega("ablacao"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
nomes = list(ag)
for a, k, t in zip(ax, ("logloss", "acc"), ("Log loss (menor é melhor)", "Acurácia")):
    a.barh(nomes, [ag[n][k][0] for n in nomes], xerr=[ag[n][k][1] for n in nomes], color="#4c72b0")
    a.set_title(t); a.invert_yaxis()
ax[0].axvline(np.log(3), color="r", ls="--", label="ln 3 (uniforme)"); ax[0].set_xscale("log"); ax[0].legend()
plt.suptitle("Ablação de regularização — validação 2019–2021"); plt.tight_layout(); plt.savefig(FIG / "ablacao.png", dpi=130); plt.close()

# 2) curvas de treino da melhor config (validação, semente 0)
ex = [r for r in carrega("extras") if r["nome"] == "best sem ES (epochs=60)" and r["seed"] == 0][0]["hist"]
ep = [h["ep"] for h in ex]
plt.figure(figsize=(6, 4))
plt.plot(ep, [h["loss_tr"] for h in ex], label="treino"); plt.plot(ep, [h["val_loss"] for h in ex], label="validação")
plt.axhline(np.log(3), color="r", ls="--", lw=.8); plt.xlabel("época"); plt.ylabel("log loss"); plt.legend()
plt.title("Curvas de aprendizado (config escolhida, sem ES)"); plt.tight_layout(); plt.savefig(FIG / "curvas.png", dpi=130); plt.close()

# 3) comparação no teste + 4) matrizes de confusão + 5) calibração
T = R["teste"]
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, k in zip(ax, ("logloss", "acc", "f1_macro")):
    v = [T[n][k] for n in T]; ci = np.array([T[n]["ic95"][k] for n in T])
    a.barh(list(T), v, xerr=[np.maximum(0, np.array(v) - ci[:, 0]), np.maximum(0, ci[:, 1] - np.array(v))], color="#55a868")
    a.set_title(k); a.invert_yaxis()
ax[0].set_xlim(0.95, 1.12)   # 'sempre mandante' (3,63) fica fora da escala de propósito
plt.suptitle(f"Teste 2022–2026 (N={R['n_teste']}), IC95% bootstrap"); plt.tight_layout(); plt.savefig(FIG / "teste_comparacao.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, n in zip(ax, ("MLP (principal)", "MLP + class_weight")):
    cm = np.array(T[n]["confusao"]); a.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3): a.text(j, i, cm[i, j], ha="center", va="center")
    a.set_xticks(range(3)); a.set_xticklabels(CLASSES); a.set_yticks(range(3)); a.set_yticklabels(CLASSES)
    a.set_xlabel("previsto"); a.set_ylabel("real"); a.set_title(n)
plt.tight_layout(); plt.savefig(FIG / "confusao_teste.png", dpi=130); plt.close()

d = np.load(RUNS / "probs_teste.npz"); y = d["y"]; P = d["MLP_(principal)"]
conf, ok = P.max(1), (P.argmax(1) == y)
b = np.linspace(conf.min(), conf.max(), 7); idx = np.digitize(conf, b[1:-1])
xs = [conf[idx == i].mean() for i in range(6) if (idx == i).any()]; ys = [ok[idx == i].mean() for i in range(6) if (idx == i).any()]
plt.figure(figsize=(4.5, 4.5)); plt.plot([0.3, 0.7], [0.3, 0.7], "k--"); plt.plot(xs, ys, "o-")
plt.xlabel("confiança média"); plt.ylabel("acurácia"); plt.title("Calibração — MLP (teste)"); plt.tight_layout(); plt.savefig(FIG / "calibracao.png", dpi=130); plt.close()
print("figuras em", FIG)
