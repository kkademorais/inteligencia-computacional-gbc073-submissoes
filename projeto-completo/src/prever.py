"""Previsão interativa de uma partida com o modelo treinado (models/mlp_final.pt).

Uso (a partir de projeto-completo/, com o .venv ativado):
    python -m src.prever                          # modo interativo (digita os índices dos times)
    python -m src.prever --mandante 3 --visitante 12   # direto, sem perguntar
    python -m src.prever --todos                  # lista todos os 47 clubes do dataset, não só os da última temporada
    python -m src.prever --data 2026-12-05        # data da partida hipotética (padrão: dia seguinte ao último jogo do dataset)

As estatísticas dos times são calculadas com o MESMO código do dataset (dataset/ml/build_features.py), tratando a
partida como um jogo futuro: só usa informação anterior à data. O resultado são as probabilidades das 3 classes.
"""
import argparse, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.config import PARQUET, CLASSES            # noqa: E402
from src.model import MLP                          # noqa: E402
from src.metrics import softmax                    # noqa: E402

CAMINHO_MODELO = RAIZ / "models" / "mlp_final.pt"


def _importa_build_features():
    """build_features.py depende do 'datalake' (fora deste repositório) só por AJUSTES_PONTOS e SILVER_DIR.
    Injeta um módulo 'config' mínimo: sem ajustes de pontos (que só existem em temporadas antigas, 2003-2018,
    e não afetam a temporada corrente)."""
    stub = types.ModuleType("config"); stub.AJUSTES_PONTOS = {}; stub.SILVER_DIR = RAIZ
    anterior = sys.modules.get("config"); sys.modules["config"] = stub
    try:
        sys.path.insert(0, str(RAIZ / "dataset" / "ml"))
        import build_features as bf
    finally:
        sys.modules.pop("config", None)
        if anterior is not None: sys.modules["config"] = anterior
    return bf


def carrega_modelo():
    if not CAMINHO_MODELO.exists():
        sys.exit(f"Modelo não encontrado em {CAMINHO_MODELO}.\nGere-o com:  python -m src.salvar_modelo")
    ck = torch.load(CAMINHO_MODELO, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; modelos = []
    for st in ck["estados"]:
        m = MLP(ck["n_in"], tuple(cfg["hidden"]), cfg["act"], cfg["layernorm"], cfg["dropout"])
        m.load_state_dict(st); m.eval(); modelos.append(m)
    return ck, modelos


def partidas_do_dataset() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET)
    cols = ["partida_id", "temporada", "rodada", "data", "mandante", "visitante", "gols_mandante", "gols_visitante", "fonte"]
    return df[cols].sort_values(["data", "partida_id"]).reset_index(drop=True)


def features_partida(bf, matches: pd.DataFrame, mand: str, vis: str, data: pd.Timestamp, temporada: int) -> pd.Series:
    """Linha de features de uma partida futura hipotética (placar fictício 0x0 só como marcador: com 'shift' e
    as-of strictly-before, o resultado da própria linha nunca entra nas suas features)."""
    fantasma = pd.DataFrame([dict(partida_id=int(matches.partida_id.max()) + 1, temporada=temporada,
                                  rodada=int(matches.rodada.max()), data=data, mandante=mand, visitante=vis,
                                  gols_mandante=0, gols_visitante=0, fonte="simulacao")])
    m = pd.concat([matches, fantasma], ignore_index=True).sort_values(["data", "partida_id"]).reset_index(drop=True)
    tg = bf.add_team_features(bf.build_team_game(m))
    ds = bf.add_posicao_tabela(bf.assemble_dataset(m, tg, bf.build_h2h(m)), tg)
    return ds[ds.partida_id == fantasma.partida_id[0]].iloc[0]


def preve(ck, modelos, linha: pd.Series) -> np.ndarray:
    x = linha[ck["feats"]].astype(float).copy()
    for c in ["mandante_dias_descanso", "visitante_dias_descanso"]:
        x[c] = np.log1p(max(x[c], 0))
    for c in ck["cont"]:
        x[c] = (x[c] - ck["mu"][c]) / ck["sd"][c]
    X = torch.tensor(x.values.astype(np.float32)[None, :])
    with torch.no_grad():
        return np.mean([softmax(m(X).numpy()) for m in modelos], axis=0)[0]


def mostra(linha: pd.Series, p: np.ndarray):
    g = lambda pre, c: linha[f"{pre}_{c}"]
    mand, vis = linha["mandante"], linha["visitante"]
    L = [("Posição na tabela", "posicao_tabela", "{:.0f}º"), ("Pontos", "pontos_tabela", "{:.0f}"), ("Jogos na temporada", "jogos_temporada", "{:.0f}"),
         ("Vitórias / Empates / Derrotas", None, None),
         ("Forma: pontos/jogo (últ. 5)", "forma_pontos_5", "{:.2f}"), ("Forma: pontos/jogo (últ. 10)", "forma_pontos_10", "{:.2f}"),
         ("Saldo de gols médio (últ. 5)", "forma_saldo_gols_5", "{:+.2f}"), ("Saldo de gols médio (últ. 10)", "forma_saldo_gols_10", "{:+.2f}"),
         ("% vitórias (últ. 5)", "forma_pct_vitorias_5", "{:.0f}%"), ("% vitórias (últ. 10)", "forma_pct_vitorias_10", "{:.0f}%"),
         ("Em casa: % V / E / D", None, None), ("Fora: % V / E / D", None, None),
         ("Seq. vitórias casa | fora", None, None), ("Seq. sem vencer casa | fora", None, None),
         ("Dias de descanso", "dias_descanso", "{:.0f}")]

    def val(pre, rot, col, fmt):
        if rot.startswith("Vitórias /"):
            return f"{g(pre,'vitorias_temporada'):.0f} / {g(pre,'empates_temporada'):.0f} / {g(pre,'derrotas_temporada'):.0f}"
        if rot.startswith("Em casa"):
            return f"{g(pre,'pct_v_casa'):.0f} / {g(pre,'pct_e_casa'):.0f} / {g(pre,'pct_d_casa'):.0f}"
        if rot.startswith("Fora"):
            return f"{g(pre,'pct_v_fora'):.0f} / {g(pre,'pct_e_fora'):.0f} / {g(pre,'pct_d_fora'):.0f}"
        if rot.startswith("Seq. vitórias"):
            return f"{g(pre,'sequencia_vitorias_casa'):.0f} | {g(pre,'sequencia_vitorias_fora'):.0f}"
        if rot.startswith("Seq. sem"):
            return f"{g(pre,'sequencia_sem_vencer_casa'):.0f} | {g(pre,'sequencia_sem_vencer_fora'):.0f}"
        return fmt.format(g(pre, col))

    print(f"\n{'=' * 74}\n  {mand} (mandante)  x  {vis} (visitante)   —   {linha['data']:%d/%m/%Y}\n{'=' * 74}")
    print(f"  {'ESTATÍSTICAS ANTES DA PARTIDA':<34}{mand[:17]:>18}{vis[:17]:>18}")
    for rot, col, fmt in L:
        print(f"  {rot:<34}{val('mandante', rot, col, fmt):>18}{val('visitante', rot, col, fmt):>18}")
    n = int(linha["h2h_num_jogos"])
    if n:
        print(f"\n  Confronto direto (últimos {n}): {mand} {linha['h2h_pct_vitorias_mandante']:.0f}% V · "
              f"{linha['h2h_pct_empates']:.0f}% E · {vis} {linha['h2h_pct_vitorias_visitante']:.0f}% V · saldo médio do mandante {linha['h2h_saldo_gols_mandante']:+.2f}")
    else:
        print("\n  Confronto direto: sem histórico no dataset (valores neutros usados pelo modelo)")
    print(f"\n  PROBABILIDADES PREVISTAS PELO MODELO")
    nomes = {0: f"Vitória do mandante ({mand})", 1: f"Vitória do visitante ({vis})", 2: "Empate"}
    for k in (0, 1, 2):
        print(f"   {nomes[k]:<42}{p[k] * 100:6.1f}%  {'█' * int(round(p[k] * 40))}")
    print(f"\n  Resultado mais provável: {['mandante', 'visitante', 'empate'][int(p.argmax())]}"
          "\n  Aviso: modelo com acurácia ≈ 48% e log loss ≈ 1,03 no teste (2022–2026); use como estimativa probabilística, não como certeza.")


def le_indice(txt, n):
    try:
        i = int(txt)
        return i if 1 <= i <= n else None
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mandante", type=int); ap.add_argument("--visitante", type=int)
    ap.add_argument("--todos", action="store_true"); ap.add_argument("--data", type=str)
    a = ap.parse_args()

    ck, modelos = carrega_modelo()
    matches = partidas_do_dataset()
    ult = matches.data.max(); temporada = int(matches.temporada.max())
    data = pd.Timestamp(a.data) if a.data else ult + pd.Timedelta(days=1)
    if data <= ult:
        sys.exit(f"A data da partida ({data:%d/%m/%Y}) precisa ser posterior ao último jogo do dataset ({ult:%d/%m/%Y}).")
    base = matches if a.todos else matches[matches.temporada == temporada]
    times = sorted(set(base.mandante) | set(base.visitante))
    bf = _importa_build_features()

    print(f"\nModelo: MLP {tuple(ck['cfg']['hidden'])}, ensemble de {len(modelos)} sementes, treinado em {ck['treino']}")
    print(f"Dataset até {ult:%d/%m/%Y} (temporada {temporada}); a partida será simulada em {data:%d/%m/%Y}.\n")
    for i, t in enumerate(times, 1):
        print(f"  {i:>2}) {t:<18}", end="\n" if i % 3 == 0 else "")
    print()

    interativo = a.mandante is None or a.visitante is None
    while True:
        if interativo:
            mi = le_indice(input("\nÍndice do time MANDANTE (Enter para sair): ").strip() or "x", len(times))
            if mi is None: break
            vi = le_indice(input("Índice do time VISITANTE: ").strip() or "x", len(times))
            if vi is None: print("Índice inválido."); continue
        else:
            mi, vi = a.mandante, a.visitante
        if mi == vi or not (1 <= mi <= len(times)) or not (1 <= vi <= len(times)):
            print("Escolha dois índices válidos e diferentes.")
            if not interativo: sys.exit(1)
            continue
        print("Calculando estatísticas...", flush=True)
        linha = features_partida(bf, matches, times[mi - 1], times[vi - 1], data, temporada)
        mostra(linha, preve(ck, modelos, linha))
        if not interativo: break


if __name__ == "__main__":
    main()
