"""Carga, divisão temporal, pré-processamento (ajustado só no treino) e DataLoaders."""
from dataclasses import dataclass
import numpy as np, pandas as pd, torch
from torch.utils.data import TensorDataset, DataLoader
from .config import *


def carrega_bruto() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET).sort_values(["data", "partida_id"]).reset_index(drop=True)
    df["y"] = df["resultado"].map(MAPA_RESULTADO).astype(int)
    return df


def colunas_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in COLS_META and c != "y"]


def divide(df: pd.DataFrame):
    """Divisão temporal por temporada inteira, ANTES de qualquer pré-processamento. Sem embaralhar."""
    tr = df[df.temporada <= ANO_TREINO_FIM]
    va = df[(df.temporada > ANO_TREINO_FIM) & (df.temporada <= ANO_VAL_FIM)]
    te = df[df.temporada > ANO_VAL_FIM]
    assert tr.data.max() < va.data.min() <= va.data.max() < te.data.min(), "vazamento temporal na divisão"
    return tr, va, te


class Preproc:
    """log1p em colunas de cauda pesada -> padronização (média/desvio do TREINO). Binárias ficam 0/1."""
    def fit(self, d: pd.DataFrame, feats: list[str]):
        self.feats = feats
        self.cont = [c for c in feats if c not in COLS_BINARIAS]
        x = self._base(d)
        self.mu, self.sd = x[self.cont].mean(), x[self.cont].std().replace(0, 1.0)
        return self

    def _base(self, d):
        x = d[self.feats].astype(float).copy()
        for c in COLS_LOG1P:
            x[c] = np.log1p(x[c].clip(lower=0))
        return x

    def transform(self, d: pd.DataFrame) -> np.ndarray:
        x = self._base(d)
        x[self.cont] = (x[self.cont] - self.mu) / self.sd
        return x.values.astype(np.float32)


@dataclass
class Conjuntos:
    """Matrizes já pré-processadas. Xtr = conjunto de ajuste; Xav = conjunto avaliado."""
    Xtr: np.ndarray
    ytr: np.ndarray
    Xav: np.ndarray
    yav: np.ndarray
    n_in: int
    feats: list
    df_av: pd.DataFrame


def prepara(modo: str = "dev") -> Conjuntos:
    """modo='dev'  : ajusta no treino, avalia na validação (escolha de hiperparâmetros).
       modo='final': ajusta em treino+validação, avalia no teste (uso único)."""
    df = carrega_bruto()
    feats = colunas_features(df)
    tr, va, te = divide(df)
    if modo == "dev":
        ajuste, aval = tr, va
    elif modo == "final":
        ajuste, aval = pd.concat([tr, va]), te
    else:
        raise ValueError(modo)
    pp = Preproc().fit(ajuste, feats)                       # estatísticas SÓ do conjunto de ajuste
    return Conjuntos(pp.transform(ajuste), ajuste.y.values, pp.transform(aval), aval.y.values, len(feats), feats, aval)


def loaders(c: Conjuntos, batch: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    mk = lambda X, y: TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    dl_tr = DataLoader(mk(c.Xtr, c.ytr), batch_size=batch, shuffle=True, generator=g)   # shuffle só no treino
    dl_av = DataLoader(mk(c.Xav, c.yav), batch_size=1024, shuffle=False)
    return dl_tr, dl_av
