"""Treina e SALVA o modelo final (mesma receita avaliada no teste): config escolhida na validação, ajuste em
treino+validação (2003-2021), 20 épocas fixas, 5 sementes (ensemble). Grava models/mlp_final.pt com pesos,
estatísticas do pré-processamento e metadados. Não calcula métricas no teste: apenas confere que as
probabilidades reproduzem as já salvas em runs/probs_teste.npz (a mesma execução do protocolo).

Uso (a partir de projeto-completo/):  python -m src.salvar_modelo
"""
import json
from dataclasses import asdict, replace
import numpy as np, pandas as pd, torch
from .config import SEEDS, REPORTS, RUNS, RAIZ
from .data import prepara, carrega_bruto, colunas_features, divide, Preproc
from .final import melhor_cfg
from .train import treina
from .metrics import softmax

MODELOS = RAIZ / "models"
CAMINHO = MODELOS / "mlp_final.pt"


def main():
    MODELOS.mkdir(exist_ok=True)
    ep = json.load(open(REPORTS / "resultado_final.json"))["epocas_retreino"]["principal"]
    cfg = replace(melhor_cfg(), parar_em=ep, es=False)
    c = prepara("final")                       # ajuste em treino+validação
    df = carrega_bruto(); feats = colunas_features(df); tr, va, _ = divide(df)
    pp = Preproc().fit(pd.concat([tr, va]), feats)   # mesmas estatísticas usadas em prepara("final")

    estados, probs = [], []
    for s in SEEDS:
        r = treina(cfg, c, s, hist=False)
        estados.append({k: v.cpu() for k, v in r["model"].state_dict().items()})
        probs.append(r["probs"])
        print(f"semente {s} ok")

    # conferência (sem recalcular métricas no teste): reproduz probs_teste.npz?
    ref = np.load(RUNS / "probs_teste.npz")["MLP_(principal)"]
    dif = float(np.abs(np.mean(probs, axis=0) - ref).max())
    print(f"max |prob - prob_salva_no_teste| = {dif:.2e}")

    torch.save(dict(cfg=asdict(cfg), n_in=c.n_in, feats=feats, cont=pp.cont, mu=pp.mu.to_dict(), sd=pp.sd.to_dict(),
                    estados=estados, epocas=ep, treino="2003-2021 (treino+validação)"), CAMINHO)
    print("modelo salvo em", CAMINHO)


if __name__ == "__main__":
    main()
