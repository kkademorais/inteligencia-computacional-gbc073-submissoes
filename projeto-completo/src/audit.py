"""Etapa 1 — auditoria de vazamento: recomputa features-chave de forma independente a partir dos placares."""
import numpy as np, pandas as pd
from .config import PARQUET, MAPA_RESULTADO

df = pd.read_parquet(PARQUET).sort_values(["data", "partida_id"]).reset_index(drop=True)
# Linhas por time (long format)
m = df[["partida_id", "temporada", "data", "mandante", "gols_mandante", "gols_visitante"]].rename(
    columns={"mandante": "time", "gols_mandante": "gf", "gols_visitante": "gs"}); m["casa"] = 1
v = df[["partida_id", "temporada", "data", "visitante", "gols_visitante", "gols_mandante"]].rename(
    columns={"visitante": "time", "gols_visitante": "gf", "gols_mandante": "gs"}); v["casa"] = 0
L = pd.concat([m, v]).sort_values(["time", "data", "partida_id"]).reset_index(drop=True)
L["pts"] = np.where(L.gf > L.gs, 3, np.where(L.gf == L.gs, 1, 0))
L["vit"] = (L.gf > L.gs).astype(int)

# 1) vitórias/jogos na temporada ANTES da partida e forma_pontos_5 (sempre com shift)
g = L.groupby(["time", "temporada"])
L["jogos_ant"] = g.cumcount()
L["vit_ant"] = g["vit"].cumsum() - L["vit"]
L["pts_ant"] = g["pts"].cumsum() - L["pts"]
ch = L.merge(df[["partida_id", "mandante", "mandante_jogos_temporada", "mandante_vitorias_temporada",
                 "mandante_pontos_tabela"]], left_on=["partida_id", "time"], right_on=["partida_id", "mandante"])
r = {}
r["jogos_temporada igual"] = (ch.jogos_ant == ch.mandante_jogos_temporada).mean()
r["vitorias_temporada igual"] = (ch.vit_ant == ch.mandante_vitorias_temporada).mean()
r["pontos_tabela igual (sem ajuste punitivo)"] = (ch.pts_ant == ch.mandante_pontos_tabela).mean()

# 2) forma_pontos_5 = média dos 5 jogos anteriores (qualquer mando, ao longo das temporadas)
L["f5"] = L.groupby("time")["pts"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
c2 = L.merge(df[["partida_id", "mandante", "mandante_forma_pontos_5", "mandante_jogos_temporada"]],
             left_on=["partida_id", "time"], right_on=["partida_id", "mandante"])
c2 = c2[c2.mandante_jogos_temporada >= 5]
r["forma_pontos_5 (>=5 jogos na temp.) bate"] = np.isclose(c2.f5, c2.mandante_forma_pontos_5, atol=1e-6).mean()

# 3) posicao_tabela: tabela só com jogos ESTRITAMENTE anteriores à data vs. até a data inclusive
rows = []
for temp, d in df.groupby("temporada"):
    jogos = L[L.temporada == temp]
    for dt, dd in d.groupby("data"):
        ant = jogos[jogos.data < dt].groupby("time").pts.sum()
        inc = jogos[jogos.data <= dt].groupby("time").pts.sum()      # variante COM vazamento (inclui o dia)
        for _, p in dd.iterrows():
            if p.mandante in ant.index and len(ant) > 4:
                rk = ant.rank(method="min", ascending=False)
                ri = inc.rank(method="min", ascending=False)
                rows.append((p.partida_id, rk.get(p.mandante), p.mandante_posicao_tabela, ri.get(p.mandante)))
P = pd.DataFrame(rows, columns=["id", "pos_estrita", "pos_dataset", "pos_incl"])
r["posicao_tabela == ranking estritamente anterior (diferença de empates ignorada)"] = (P.pos_estrita == P.pos_dataset).mean()
r["posicao_tabela == ranking COM jogos do mesmo dia (variante vazada)"] = (P.pos_incl == P.pos_dataset).mean()
r["|dif| <= 1 posição"] = ((P.pos_estrita - P.pos_dataset).abs() <= 1).mean()

# 4) Sanidade do alvo
tgt = df.resultado.map(MAPA_RESULTADO)
chk = np.where(df.gols_mandante > df.gols_visitante, 0, np.where(df.gols_mandante < df.gols_visitante, 1, 2))
r["resultado coerente com placar"] = (tgt.values == chk).mean()
for k, x in r.items(): print(f"{k}: {x:.4f}")
