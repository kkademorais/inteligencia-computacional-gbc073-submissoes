# Diário de Implementação — MLP para previsão do Brasileirão

Documento vivo: **atualizado ao fim de cada etapa**. Especificação de origem: [`ESPECIFICACAO-TECNICA.md`](ESPECIFICACAO-TECNICA.md).
Dataset: [`../dataset/ml/DOCUMENTATION.md`](../dataset/ml/DOCUMENTATION.md) (9.528 partidas, 2003–2026).

## Como executar (a partir de `projeto-completo/`, com `.venv` ativado)

```powershell
python -m src.audit            # Etapa 1
python -m src.sanidade         # Etapa 3
python -m src.exp_ablacao      # Etapa 4
python -m src.exp_busca 40     # Etapa 5
python -m src.exp_extras       # Etapa 5b
python -m src.final            # Etapas 6-7 (TESTE ÚNICO; trava impede repetir)
python -m src.figuras          # Etapa 8
```
Variável `MLP_DEVICE=cuda` usa a GPU (`.venv-gpu`, torch 2.14.1+cu126, GTX 1050 Ti); padrão é CPU (`.venv`, torch 2.15.0+cpu, 8 núcleos, 1 thread por processo).

## Status das etapas

| # | Etapa | Status | Artefatos |
|---|---|---|---|
| 1 | Auditoria de vazamento das features | ✅ feita | `src/audit.py`, `reports/auditoria_vazamento.txt` |
| 2 | Infra: dados, modelo, otimizador, treino, métricas | ✅ feita | `src/{config,data,model,optim,train,metrics,exp}.py` |
| 3 | Testes de sanidade | ✅ feita | `src/sanidade.py`, `reports/sanidade.json` |
| 4 | Ablação de regularização (validação, 5 sementes) | ✅ feita | `src/exp_ablacao.py`, `reports/ablacao.txt`, `runs/ablacao.json` |
| 5 | Busca de hiperparâmetros (validação) | ✅ feita (retomada após falha de memória) | `src/exp_busca.py`, `src/exp_extras.py` |
| 6 | Baselines de referência (prior, logística) | ✅ feita | `src/baselines.py`, `src/final.py` |
| 7 | Retreino em treino+validação e **teste único** | ✅ feita (trava `runs/teste_executado.json`) | `src/final.py`, `reports/teste_final.txt`, `reports/resultado_final.json`, `runs/probs_teste.npz` |
| 8 | Figuras e relatório final | ✅ figuras feitas; relatório = este documento | `src/figuras.py`, `reports/fig/*.png` |

## Decisões de projeto (já implementadas)

- **Divisão temporal por temporada inteira** (`config.py`): treino 2003–2018, validação 2019–2021, teste 2022–2026; assert de que `max(data_treino) < min(data_val) < min(data_teste)`. Nada é embaralhado antes da divisão.
- **Pré-processamento ajustado só no conjunto de ajuste** (`data.Preproc`): `log1p` em `dias_descanso` (cauda pesada) + padronização z-score; as 5 colunas binárias ficam em 0/1. Modo `dev` ajusta no treino/avalia na validação; modo `final` ajusta em treino+validação/avalia no teste.
- **Rótulos**: 0 = mandante, 1 = visitante, 2 = empate (`MAPA_RESULTADO` V→0, D→1, E→2).
- **DataLoader padrão** do PyTorch; `shuffle=True` só no treino.
- **MLP** (`model.py`): `[Linear → LayerNorm → ativação → Dropout] × L → Linear(3)`; logits crus para `nn.CrossEntropyLoss`; Softmax só para exibir probabilidades. Inicialização **He** (`kaiming_normal_`, bias zero).
- **Otimizadores** (`optim.py`): **Muon** nas Linear ocultas oculta→oculta (a de entrada e a de saída ficam no AdamW, pois Muon é pensado para matrizes ocultas) e **AdamW** nas demais (entrada, saída, bias, LayerNorm). `adjust_lr_fn="match_rms_adamw"` permite um único `lr` para ambos. Opção `muon_primeira` testa Muon também na primeira camada.
  - *Adaptação:* o Newton–Schulz nativo do `torch.optim.Muon` usa bfloat16, ~25× mais lento em CPU sem suporte; foi substituído por versão float32 (mesmo algoritmo) por *monkey-patch* em `optim.py`.
- **Scheduler**: Warmup-Stable-Decay — warmup linear (5%), platô, decaimento em cosseno nos últimos 30% (piso 1%). Alternativa `warmcos` entra na busca.
- **Early stopping**: monitora `val log loss`, paciência configurável, restaura os melhores pesos.
- **Métricas**: acurácia, log loss, macro-F1 (+ balanced acc, Brier, ECE, matriz de confusão no modo completo). Critério primário de seleção: **log loss de validação**.
- **Paralelismo** (`exp.py`): runs (config, semente) em `ProcessPoolExecutor`, 1 thread torch por processo.

## Resultados por etapa

### Etapa 1 — Auditoria de vazamento (`reports/auditoria_vazamento.txt`)
Recomputação independente das features a partir dos placares:
- `jogos_temporada`, `vitorias_temporada`: 100% iguais; `forma_pontos_5` (≥5 jogos): 100%; `pontos_tabela`: 98,7% (diferença = ajustes punitivos oficiais).
- `posicao_tabela` bate 91,9% com ranking **estritamente anterior** à data e só 37,0% com a variante que inclui jogos do mesmo dia (vazada) → **sem vazamento**; |Δ| ≤ 1 posição em 98,7% (diferenças = critérios de desempate).
- Alvo coerente com o placar em 100%.

### Etapa 3 — Sanidade (`reports/sanidade.json`)
- Perda inicial ≈ 1,108 ≈ ln 3 = 1,0986 (esperado para 3 classes com inicialização correta).
- Overfit de 128 amostras: AdamW 1,108→0,049; Muon 1,108→0,048 (ambos < 0,05, assert passa).
- Grupos de parâmetros: `muon_primeira=False` → Muon 24.576 / AdamW 8.323; `True` → Muon 31.744 / AdamW 1.155.
- Forma do WSD: 0,005 → 1,0 (platô) → 0,01 (piso), como esperado.

### Etapa 4 — Ablação de regularização (validação 2019–2021, 5 sementes, 60 épocas)
Config base: MLP (128,128,64), lr 1e-3, WSD, sem LayerNorm/Dropout/WD/ES.

| config | acc | log loss | macro-F1 | época* |
|---|---|---|---|---|
| baseline (sem regul.) | 0,405 | 3,686 | 0,360 | 60 |
| +LayerNorm | 0,400 | 3,712 | 0,357 | 60 |
| +Dropout 0,3 | 0,469 | 1,053 | 0,278 | 60 |
| +Weight decay 0,05 | 0,399 | 3,234 | 0,355 | 60 |
| +Early stopping | 0,463 | 1,080 | 0,316 | 4,4 |
| todos combinados | 0,471 | 1,040 | 0,263 | 17,6 |
| todos − LayerNorm | 0,469 | 1,041 | 0,233 | 16,6 |
| todos − Dropout | 0,464 | 1,065 | 0,299 | 3,8 |
| todos − WeightDecay | 0,472 | 1,040 | 0,274 | 19,2 |
| todos − EarlyStop | 0,463 | 1,059 | 0,309 | 60 |

Leituras:
- O baseline **sobreajusta fortemente** (log loss 3,69 ≫ ln 3 ≈ 1,10): sem regularização o modelo fica pior que um palpite uniforme em probabilidade.
- **Dropout** e **Early stopping** são os fatores que mais ajudam (log loss ≈ 1,05–1,08); LayerNorm isolado e WD 0,05 isolado quase não ajudam. LayerNorm e WD também são dispensáveis na combinação (log loss igual com/sem WD).
- **Ressalva:** o macro-F1 *cai* quando a regularização aumenta (0,36 → 0,26): o modelo passa a quase não prever Empate (comportamento esperado de quem minimiza log loss em dados desbalanceados e ruidosos). Acurácia e log loss melhoram, mas o macro-F1 pede atenção — a etapa 5 testará `class_weight`.

## Observações / pendências abertas
- `bench_tmp.py` removido. `MLP_WORKERS` controla o paralelismo (padrão 4; 8 estoura a RAM desta máquina).
- Comentários de `src/optim.py` tinham *mojibake* (codificação) — corrigido.

## Log cronológico (atualizado a cada passo)

- **Retomada (01/12/2026):** auditoria do estado do projeto. Etapas 1–4 concluídas e documentadas. A Etapa 5 (`exp_busca`) **falhou** na 1ª execução: `numpy ArrayMemoryError` (alocação de 559 KiB) em `data.prepara` dentro dos workers — causa: 8 processos `ProcessPoolExecutor` × (torch + pandas) na máquina com 12 GB RAM / ~4 GB livres. Traceback em `reports/busca_log.txt` (sobrescrito na nova execução). Nenhum resultado parcial foi salvo.
- **Correção aplicada:** workers padrão = 4 (`MLP_WORKERS`, ~440 MB/worker); `bench_tmp.py` removido (descartável).
- **Etapa 5 concluída** (40 configs aleatórias + referência × 2 sementes; top-4 reavaliados com 5 sementes; `reports/busca.txt`, `runs/busca*.json`). Todas usam LayerNorm + ES (paciência 10) + Muon.

### Etapa 5 — Busca de hiperparâmetros (validação, critério: log loss)
Top com 5 sementes: cfg05 1,0389±0,0014 · cfg06 1,0390±0,0019 · cfg13 1,0391±0,0011 · cfg01 1,0397±0,0031; referência (128,128,64; dropout 0,3; wd 0,05) 1,0400.
Leitura: **as diferenças (≈0,001) estão dentro do desvio entre sementes** — a busca não achou ganho real sobre a configuração de referência; o teto de log loss com estas features fica ≈1,04 (vs. 1,0986 do palpite uniforme). A seleção usa a regra predefinida (menor média de log loss), sem alegar superioridade estatística.
- **Etapa 5b concluída** (`src/exp_extras.py` → `reports/extras.txt`, `reports/melhor_cfg.json`, `runs/extras.json`).

### Etapa 5b — Config escolhida e experimentos extras (validação, 5 sementes)
**Config escolhida (cfg05):** MLP (64,64), SiLU, LayerNorm, dropout 0,5, wd 0,01, lr 1e-3, batch 64, Muon (inclui 1ª camada) + AdamW, WSD, ES paciência 10 (≈20 épocas).

| variante | acc | log loss | macro-F1 |
|---|---|---|---|
| best (Muon+AdamW, WSD) | 0,470 | 1,0389 | 0,253 |
| AdamW puro | 0,470 | 1,0384 | 0,244 |
| sched const | 0,471 | 1,0385 | 0,256 |
| sched warmcos | 0,470 | 1,0390 | 0,253 |
| + class_weight | 0,444 | 1,0675 | **0,396** |
| sem ES (60 ép.) | 0,468 | 1,0453 | 0,291 |

Leituras: otimizador e scheduler **não** diferem além do ruído (±0,001) → mantemos **Muon + AdamW e WSD, conforme a especificação**. ES ajuda (1,045 → 1,039). `class_weight` troca ~0,03 de log loss por +0,14 de macro-F1 (passa a prever Empate): é um *trade-off*, não ganho puro. Decisão (tomada **antes** do teste): avaliar no teste a config principal (sem pesos) e a variante `class_weight` como secundária declarada, ambas uma única vez.
- **Etapas 6–7 concluídas** (`src.final`): C da logística escolhido na validação (C=0,001; log loss val 1,0419); retreino em treino+validação (2003–2021) com 20 épocas (média do ES na validação; sem ES no teste) × 5 sementes, ensemble das probabilidades; **teste rodado uma única vez** (N=1883, 2022–2026).
- **Etapa 8 concluída** (`src.figuras`): `ablacao.png`, `curvas.png`, `teste_comparacao.png`, `confusao_teste.png`, `calibracao.png` em `reports/fig/`.

## Resultado final no TESTE (2022–2026, N=1883) — executado uma vez

| modelo | acc | log loss | macro-F1 | IC95% log loss (bootstrap) |
|---|---|---|---|---|
| prior de classes | 0.4742 | 1.0582 | 0.2145 | [1.0413, 1.0753] |
| sempre mandante | 0.4742 | 3.6318 | 0.2145 | [13.8955, 15.2172] |
| logistica | 0.4806 | 1.0256 | 0.2614 | [1.0068, 1.0444] |
| MLP (principal) | 0.4838 | 1.0288 | 0.2719 | [1.0100, 1.0488] |
| MLP + class_weight | 0.4392 | 1.0695 | 0.3957 | [1.0603, 1.0787] |

Por semente (MLP principal): log loss 1,028–1,032; acc 0,475–0,484. Matriz de confusão (principal): praticamente nunca prevê Empate (0 acertos em 502 empates), acerta 860/893 mandantes e 51/488 visitantes.

### Conclusões honestas
- O MLP (log loss 1,029) **melhora sobre o prior de classes (1,058)**, mas **não supera a regressão logística (1,026)**: diferença desprezível e ICs sobrepostos. Com estas features, a não linearidade da MLP não trouxe ganho mensurável — consistente com o fato de prever futebol ser intrinsecamente ruidoso (acurácia ≈ 0,48 vs 0,474 de "sempre mandante").
- Acurácia de 0,484 é só ≈1 p.p. acima do baseline "sempre mandante"; o valor do modelo está nas **probabilidades** (log loss/Brier), não na classificação dura.
- `class_weight` eleva macro-F1 (0,27 → 0,40) e recall de Empate, ao custo de log loss (1,069) e acurácia (0,439): escolha depende do objetivo.
- Calibração: ECE ≈ 0,034 (aceitável; ver `calibracao.png`).
- Limitações: IC por bootstrap trata partidas como independentes (há dependência temporal/por time); não foi feito teste pareado entre modelos; o IC do "sempre mandante" (13,9–15,2) está inconsistente com o ponto (3,63) pois o bootstrap usou probabilidades 0/1 sem o *clip* 1e-3 do ponto — ignorar essa linha de IC (o teste não pôde ser repetido, por protocolo).
- Sugestões futuras (não implementadas): features adicionais (força de elenco/odds), ajuste de limiar de decisão para Empate, comparação com gradient boosting.

- **Apresentação (pós-projeto):** gerado `apresentacao/slides.pdf` (17 slides, 16:9) por `apresentacao/gerar_slides.py` (matplotlib, lê `reports/resultado_final.json` e `reports/fig/`; não treina nem toca o teste). Conteúdo: problema, dataset, protocolo anti-vazamento, auditoria, arquitetura, otimizadores/WSD, regularização, 3 experimentos, resultados no teste, calibração, conclusões e reprodutibilidade. Para regenerar: `python apresentacao/gerar_slides.py` (com `.venv` ativado, a partir de `projeto-completo/`).
- **Apresentação v2 (em andamento):** `gerar_slides.py` ampliado para 27 slides: trabalhos relacionados (Tax & Joustra 2015; McCabe & Trevathan 2008, com referência no formato de `docs/REFERENCIAS.md`), aplicações semelhantes (Kaggle), 4 slides técnicos (hiperparâmetros/épocas, 8.259 parâmetros, ativação, normalização), comparação com a literatura e valor do projeto (antes das conclusões) e página de referências. Valores guardados: MLP de Tax & Joustra = 54,7%; redes neurais no melhor caso (citado por McCabe & Trevathan) = 58%; especialistas = 60–65% (rugby/AFL) e 50–55% (futebol). Corrigido: parâmetros do modelo final = 8.259 (antes dizia ≈9 mil). **Pendente:** imagens da 1ª página dos 2 PDFs (`apresentacao/img/tax.png`, `mccabe.png`); sem elas o script gera `slides_rascunho.pdf`.
- **Apresentação v2 concluída:** `apresentacao/slides.pdf` (27 slides) com as 1ªs páginas dos 2 artigos (renderizadas de `apresentacao/img/*.pdf` pelo renderizador de PDF nativo do Windows, `Windows.Data.Pdf`, e salvas como `tax.png`/`mccabe.png`), slide do dataset com a API SofaScore e referências. Verificação nos dados: coluna `fonte` = `historico_csv` até a temporada 2023 e `sofascore6` em 2024–2026 (2026 até 27/11/2026), por isso o slide diz 'histórico até 2023; API para 2024–2026'.
- **Previsão interativa:** `src/salvar_modelo.py` (treina/salva `models/mlp_final.pt`: 5 sementes, treino+validação, 20 épocas; reproduz as probabilidades do teste com diferença 9,5e-8, sem recalcular métricas no teste) e `src/prever.py` (índices dos times → estatísticas pré-jogo + probabilidades das 3 classes). Features da partida hipotética geradas pelo próprio `build_features.py` (config do datalake simulada por módulo mínimo); validado com 3 partidas reais (2024–2026): 0 divergências nas 56 features. Passo a passo em `docs/COMO_EXECUTAR.md`.
- **Slide de demonstração:** adicionado o log de execução de `src.prever` (`apresentacao/img/log-execucao.png`) antes das referências; deck com 28 slides.
