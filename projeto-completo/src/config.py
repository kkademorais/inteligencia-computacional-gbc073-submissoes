"""Constantes globais do projeto (fonte única de verdade para rótulos, caminhos e divisão temporal)."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PARQUET = RAIZ / "dataset" / "ml" / "output" / "features_dataset.parquet"
RUNS = RAIZ / "runs"
REPORTS = RAIZ / "reports"
FIG = REPORTS / "fig"
for _d in (RUNS, REPORTS, FIG):
    _d.mkdir(parents=True, exist_ok=True)

# --- Rótulos (conforme ESPECIFICACAO-TECNICA.md) -------------------------------------------
# 0 = vitória do mandante, 1 = vitória do visitante, 2 = empate
CLASSES = ["Mandante", "Visitante", "Empate"]
MAPA_RESULTADO = {"V": 0, "D": 1, "E": 2}   # 'resultado' no parquet é do ponto de vista do mandante

# --- Divisão temporal (por temporada inteira) ----------------------------------------------
ANO_TREINO_FIM = 2018      # treino: 2003..2018
ANO_VAL_FIM = 2021         # validação: 2019..2021   | teste: 2022..2026

# --- Colunas que NÃO são features -----------------------------------------------------------
COLS_META = ["partida_id", "temporada", "rodada", "data", "mandante", "visitante",
             "gols_mandante", "gols_visitante", "fonte", "resultado"]
COLS_BINARIAS = ["mandante_cold_start_casa", "mandante_cold_start_fora",
                 "visitante_cold_start_casa", "visitante_cold_start_fora", "h2h_sem_historico"]
# Cauda pesada (dias corridos desde o último jogo / sequências): log1p antes de padronizar
COLS_LOG1P = ["mandante_dias_descanso", "visitante_dias_descanso"]

SEEDS = [0, 1, 2, 3, 4]
