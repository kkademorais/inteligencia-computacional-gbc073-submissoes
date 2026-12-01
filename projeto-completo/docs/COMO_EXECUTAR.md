# Como executar o projeto e testar a previsão de uma partida

Todos os comandos abaixo são executados **a partir da pasta `projeto-completo/`**.

## 1. Ambiente (uma vez)

```powershell
cd projeto-completo
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned   # só vale para esta sessão do PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` fixa `torch==2.15.0+cpu` (versão CPU, publicada no índice do PyTorch indicado acima). Se o `.venv` já existe, basta ativá-lo (2ª e 3ª linhas).
GPU opcional: `MLP_DEVICE=cuda` (exige um ambiente com torch CUDA, como o `.venv-gpu` usado no desenvolvimento); a previsão roda em CPU.

## 2. Obter o modelo treinado

O modelo final fica em `models/mlp_final.pt` (MLP 56→64→64→3, ensemble de 5 sementes, treinado em 2003–2021 com 20 épocas — a mesma receita avaliada no teste). Se o arquivo não existir, gere-o:

```powershell
python -m src.salvar_modelo      # alguns minutos em CPU
```

O comando retreina com a configuração escolhida na validação (`reports/melhor_cfg.json`) e confere que as probabilidades reproduzem as já salvas do teste (`runs/probs_teste.npz`; esperado: diferença ≈ 1e-7). **Não calcula métricas novas no teste.**

## 3. Prever uma partida (script interativo)

```powershell
python -m src.prever
```

O script:
1. lista os clubes da temporada mais recente do dataset (20 clubes, numerados);
2. pede o **índice do mandante** e o **índice do visitante** (Enter vazio encerra; dá para consultar várias partidas em sequência);
3. calcula as estatísticas de cada time **antes da partida** e imprime o quadro comparativo (posição, pontos, V/E/D, forma 5/10 jogos, saldo de gols, % em casa/fora, sequências, descanso, confronto direto);
4. imprime as **probabilidades** de vitória do mandante, vitória do visitante e empate, com barras.

Opções:

| opção | efeito |
|---|---|
| `--mandante N --visitante M` | executa direto, sem perguntar |
| `--todos` | lista os 47 clubes do dataset (não só os da última temporada) |
| `--data AAAA-MM-DD` | data simulada da partida (padrão: dia seguinte ao último jogo do dataset; precisa ser posterior a ele) |

Exemplo: `python -m src.prever --mandante 10 --visitante 15 --data 2026-12-06`. Se o console mostrar caracteres quebrados, use `python -X utf8 -m src.prever`.

### Como funciona (e limites)
- As features da partida hipotética são geradas pelo **mesmo código do dataset** (`dataset/ml/build_features.py`), com a partida tratada como jogo futuro: só dados anteriores à data entram. Validado reconstruindo 3 partidas reais de 2024–2026 apenas com o histórico anterior: **0 divergências** nas 56 features contra o parquet.
- Cada consulta recalcula o histórico completo (≈ 9 s).
- O dataset vai até a data do último jogo (veja a mensagem inicial do script); times/rodadas posteriores precisam ser adicionados ao dataset para refletir jogos novos.
- Como nos testes (2022–2026): acurácia ≈ 48%, log loss ≈ 1,03. Interprete como probabilidades, não como certeza; o empate raramente é a classe mais provável.
- `AJUSTES_PONTOS` (punições de pontos de temporadas 2003–2018) não é aplicado aqui, pois depende do datalake, que não está neste repositório; não afeta a temporada corrente.

## 4. Reproduzir todo o pipeline (opcional)

```powershell
python -m src.audit            # auditoria de vazamento
python -m src.sanidade         # testes de sanidade
python -m src.exp_ablacao      # ablação de regularização (validação)
python -m src.exp_busca 40     # busca de hiperparâmetros (validação)
python -m src.exp_extras       # otimizador / scheduler / class_weight
python -m src.final            # baselines + TESTE ÚNICO (trava runs/teste_executado.json impede repetir)
python -m src.figuras          # figuras em reports/fig/
python -m src.salvar_modelo    # grava models/mlp_final.pt
python apresentacao/gerar_slides.py   # apresentacao/slides.pdf
```

Variáveis: `MLP_WORKERS` (processos paralelos, padrão 4; 8 estoura a RAM de uma máquina de 12 GB), `MLP_DEVICE` (`cpu` | `cuda`).

## 5. Mapa de arquivos

| caminho | conteúdo |
|---|---|
| `src/prever.py` | script interativo de previsão |
| `src/salvar_modelo.py` | treina e salva o modelo final |
| `models/mlp_final.pt` | pesos (5 sementes), estatísticas do pré-processamento, metadados |
| `dataset/ml/output/features_dataset.parquet` | dataset de features (9.528 partidas) |
| `docs/IMPLEMENTACAO.md` | diário de implementação e resultados |
| `docs/ESPECIFICACAO-TECNICA.md` · `docs/REFERENCIAS.md` | especificação e referências |
| `reports/` · `runs/` | relatórios, figuras e resultados brutos |
| `apresentacao/` | gerador e PDF dos slides |
