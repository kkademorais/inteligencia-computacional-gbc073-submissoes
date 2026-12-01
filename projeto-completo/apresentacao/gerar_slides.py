"""Gera apresentacao/slides.pdf (16:9) a partir dos artefatos do projeto.
Rodar da raiz do projeto: .venv/Scripts/python apresentacao/gerar_slides.py"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.optim import fator_lr
from src.config import REPORTS, FIG

OUT = Path(__file__).parent
IMG = OUT / "img"
(OUT / "_png").mkdir(exist_ok=True)
R = json.load(open(REPORTS / "resultado_final.json")); T = R["teste"]
BG, FG, AC, AC2, MUT = "#0f172a", "#f1f5f9", "#38bdf8", "#fbbf24", "#94a3b8"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.facecolor": BG, "axes.edgecolor": MUT,
                     "axes.labelcolor": FG, "xtick.color": MUT, "ytick.color": MUT})
pages = []


def slide(titulo):
    f = plt.figure(figsize=(13.33, 7.5), facecolor=BG)
    f.text(0.05, 0.9, titulo, fontsize=26, weight="bold", color=FG)
    f.add_artist(plt.Line2D([0.05, 0.25], [0.865, 0.865], color=AC, lw=3))
    pages.append(f)
    f.text(0.95, 0.03, str(len(pages)), ha="right", fontsize=10, color=MUT)
    f.text(0.05, 0.03, "MLP · Brasileirão · UFU — Inteligência Computacional", fontsize=10, color=MUT)
    return f


def bullets(f, itens, x=0.05, y=0.80, size=16, gap=0.075, wrap=95):
    import textwrap
    for it in itens:
        sub = it.startswith("-")
        txt = it.lstrip("- ")
        s = size - (2 if sub else 0)
        linhas = textwrap.wrap(("– " if sub else "• ") + txt, width=int(wrap * 16 / s * (1 - (x - 0.05)) ))
        corpo = "\n".join([linhas[0]] + ["   " + l for l in linhas[1:]])
        f.text(x + (0.03 if sub else 0), y, corpo, fontsize=s, color=MUT if sub else FG, va="top", linespacing=1.3)
        y -= gap * (0.85 if sub else 1) + 0.04 * (len(linhas) - 1) * s / 16


def box(f, x, y, w, h, txt, cor=AC, size=12, fc="#1e293b"):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.01", fc=fc, ec=cor, lw=2, transform=f.transFigure))
    f.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=size, color=FG)


def seta(f, x1, y1, x2, y2):
    f.add_artist(FancyArrowPatch((x1, y1), (x2, y2), transform=f.transFigure, arrowstyle="-|>", mutation_scale=18, color=MUT, lw=2))


def imagem(f, path, rect):
    ax = f.add_axes(rect); ax.imshow(mpimg.imread(path)); ax.axis("off")


def tabela(f, dados, cab, rect, size=12, dest=None, colw=None):
    ax = f.add_axes(rect); ax.axis("off")
    t = ax.table(cellText=dados, colLabels=cab, loc="center", cellLoc="center", colWidths=colw)
    t.auto_set_font_size(False); t.set_fontsize(size); t.scale(1, 1.8)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#334155"); cell.set_facecolor("#1e293b" if r else "#0c4a6e"); cell.get_text().set_color(FG)
        if r == 0: cell.get_text().set_weight("bold")
        if dest is not None and r == dest + 1: cell.set_facecolor("#14532d")


# 1 capa
f = plt.figure(figsize=(13.33, 7.5), facecolor=BG); pages.append(f)
f.text(0.07, 0.62, "Prevendo o Brasileirão\ncom uma MLP", fontsize=46, weight="bold", color=FG, va="center")
f.add_artist(plt.Line2D([0.07, 0.35], [0.45, 0.45], color=AC, lw=4))
f.text(0.07, 0.38, "Classificação multiclasse (mandante · visitante · empate) com PyTorch,\nMuon + AdamW, LayerNorm, Dropout, Early Stopping e validação temporal",
       fontsize=17, color=MUT, va="top")
f.text(0.07, 0.12, "Inteligência Computacional · UFU · 8º semestre", fontsize=14, color=MUT)

# 2 problema
f = slide("O problema")
bullets(f, ["Prever o resultado de uma partida do Campeonato Brasileiro a partir de estatísticas dos dois times",
            "3 classes mutuamente exclusivas: 0 = vitória do mandante · 1 = vitória do visitante · 2 = empate",
            "Distribuição no dataset: mandante 49,6% · visitante 24,0% · empate 26,4%",
            "- Baseline trivial 'sempre mandante' já acerta ≈ 47–50%: acurácia sozinha engana",
            "Métricas: acurácia, log loss (critério primário de seleção) e macro-F1; extras: Brier, ECE",
            "Risco central: vazamento temporal; toda decisão do projeto gira em torno de evitá-lo"])

# 3 trabalhos relacionados — Tax & Joustra
REF_TAX = ("Tax, Niek & Joustra, Yme. (2015). Predicting The Dutch Football Competition Using Public Data: A Machine Learning Approach. "
           "10.13140/RG.2.1.1383.4729.\nhttps://www.researchgate.net/publication/282026611_Predicting_The_Dutch_Football_Competition_Using_Public_Data_A_Machine_Learning_Approach")
REF_MCC = ("Mccabe, Alan & Trevathan, Jarrod. (2008). Artificial Intelligence in Sports Prediction. 1194-1197. 10.1109/ITNG.2008.203.\n"
           "https://www.researchgate.net/publication/220841301_Artificial_Intelligence_in_Sports_Prediction")


def pagina_pdf(f, nome, rect):
    p = IMG / nome
    if p.exists():
        imagem(f, p, rect)
    else:
        x, y, w, h = rect
        box(f, x, y, w, h, "[imagem da 1ª página\nda pesquisa — pendente]", AC2, 11)


f = slide("Trabalhos relacionados (1/2): Tax & Joustra (2015)")
pagina_pdf(f, "tax.png", [0.05, 0.25, 0.29, 0.58])
f.text(0.05, 0.2, REF_TAX, fontsize=8.5, color=MUT, va="top", linespacing=1.4, wrap=True)
bullets(f, ["Predição da Eredivisie (Holanda) com dados públicos de 13 temporadas e classificação em 3 classes (vitória / empate / derrota)",
            "Esta pesquisa auxiliou na definição das features do nosso projeto: forma recente, % V/E/D em casa e fora, confrontos diretos e posição na tabela",
            "Avaliação respeitando a ordem cronológica (sem validação cruzada comum): mesma preocupação de evitar vazamento temporal",
            "Acurácia relatada com MLP: 54,7%",
            "Nenhum modelo conseguiu prever empates (classe de ≈22%)"], x=0.38, y=0.80, size=13.5, gap=0.075, wrap=92)

# 4 trabalhos relacionados — McCabe & Trevathan
f = slide("Trabalhos relacionados (2/2): McCabe & Trevathan (2008)")
pagina_pdf(f, "mccabe.png", [0.05, 0.25, 0.29, 0.58])
f.text(0.05, 0.2, REF_MCC, fontsize=8.5, color=MUT, va="top", linespacing=1.4, wrap=True)
bullets(f, ["MLPs para prever resultados de NRL, AFL, Super Rugby e Premier League usando só features objetivas",
            "Esta pesquisa também auxiliou na definição das features: desempenho nos últimos n jogos, ranking na tabela, desempenho em casa × fora e mando de campo",
            "Na literatura que o artigo cita, o melhor resultado de redes neurais foi de 58% de acerto (melhor caso)",
            "Especialistas humanos acertam entre 60% e 65% (NRL, AFL, Super Rugby); no futebol (Premier League), entre 50% e 55%",
            "Empates exigem tratamento específico (limiar entre as notas dos times)"], x=0.38, y=0.80, size=13.5, gap=0.075, wrap=92)

# 5 aplicações semelhantes
f = slide("Aplicações semelhantes com o mesmo dataset")
bullets(f, ["Dataset do Brasileirão (datalake brasileirao-dataset) usado por outras análises públicas no Kaggle:"], size=15, gap=0.08)
tabela(f, [["Previsão Brasileirão: Forest e MLP com embeddings", "rodrigoazs", "kaggle.com/code/rodrigoazs/previsao-brasileirao-forest-e-mlp-com-embeddings"],
           ["Modelo de previsão para o Campeonato Brasileiro", "sslp23", "kaggle.com/code/sslp23/modelo-de-previs-o-para-o-campeonato-brasileiro"]],
       ["Notebook", "Autor", "Endereço"], (0.04, 0.5, 0.92, 0.22), size=10.5, colw=[0.36, 0.12, 0.52])
bullets(f, ["Mostram que o mesmo dado já foi explorado com Random Forest e MLP no contexto brasileiro",
            "Nosso diferencial: protocolo temporal estrito (divisão por temporada, teste único com trava), ablação de regularização, Muon + AdamW e avaliação por log loss e calibração",
            "Escopo deste slide: títulos e autores dos notebooks; os resultados deles não são comparados aqui"], y=0.42, size=14, gap=0.1, wrap=100)

# 6 dataset
f = slide("Dataset e features")
bullets(f, ["9.528 partidas · 2003–2026 · 56 features numéricas (metadados descartados)",
            "Cada feature usa apenas informação anterior à partida (prefixos mandante_ / visitante_ por time):"], gap=0.065, size=15)
tabela(f, [["Forma recente", "pontos / saldo de gols / % vitórias (5 e 10 jogos)"],
           ["Temporada", "V/E/D e jogos acumulados antes da partida"],
           ["Casa × fora", "% V/E/D como mandante e como visitante"],
           ["Sequências", "vitórias / jogos sem vencer (casa e fora)"],
           ["Tabela", "pontos e posição na data da partida"],
           ["Descanso", "dias desde o último jogo"],
           ["Confronto direto", "últimos 5 H2H (+ flag 'sem histórico')"],
           ["Cold start", "5 flags binárias (início de temporada / sem histórico)"]],
       ["Grupo", "Conteúdo"], (0.05, 0.30, 0.9, 0.30), size=10.5, colw=[0.25, 0.75])
bullets(f, ["Fonte: datalake do Brasileirão (github.com/leeofernandes1980/brasileirao-dataset)",
            "O dataset histórico cobre as partidas até 2023 (CSV, 2003–2023)",
            "Resultados de 2024 a 2026 (até 27/11/2026) foram obtidos pela API SofaScore (sofascore6, via RapidAPI)"], y=0.26, size=13, gap=0.065, wrap=100)

# 4 protocolo
f = slide("Protocolo anti-vazamento: divisão temporal")
ax = f.add_axes([0.06, 0.5, 0.88, 0.2]); ax.axis("off"); ax.set_xlim(2003, 2027); ax.set_ylim(0, 1)
for a, b, c, n, nn in [(2003, 2019, "#0369a1", "Treino 2003–2018", "6.505"), (2019, 2022, "#a16207", "Validação\n2019–2021", "1.140"), (2022, 2027, "#15803d", "Teste\n2022–2026", "1.883")]:
    ax.barh(0.5, b - a, left=a, height=0.8, color=c, ec=BG); ax.text((a + b) / 2, 0.5, f"{n}\n{nn} jogos", ha="center", va="center", fontsize=11, weight="bold")
bullets(f, ["Divisão por temporada inteira ANTES de qualquer pré-processamento; nada é embaralhado antes",
            "assert: max(data treino) < min(data val) < min(data teste)",
            "Pré-processamento (log1p nos dias de descanso + z-score) ajustado SÓ no conjunto de ajuste",
            "Hiperparâmetros na validação → retreino em treino+validação → teste UMA vez (trava em disco)",
            "DataLoader padrão do PyTorch: shuffle=True só no treino"], y=0.42, size=15, gap=0.07)

# 5 auditoria
f = slide("Auditoria de vazamento das features")
bullets(f, ["Recomputação independente das features a partir dos placares brutos",
            "- jogos/vitórias na temporada: 100% iguais · forma_pontos_5: 100% · pontos_tabela: 98,7% (resto = ajustes punitivos oficiais)",
            "posicao_tabela vs. ranking ESTRITAMENTE anterior à data: 91,9% de acordo",
            "- vs. variante que inclui jogos do mesmo dia (vazada): só 37,0%, logo não há vazamento",
            "- |Δ| ≤ 1 posição em 98,7% (diferenças = critérios de desempate)",
            "Alvo coerente com o placar em 100% dos casos",
            "Conclusão: features válidas para previsão real (informação disponível antes do jogo)"])

# 6 arquitetura
f = slide("Arquitetura da MLP")
xs = [0.05, 0.22, 0.39, 0.56, 0.73]
box(f, xs[0], 0.55, 0.12, 0.15, "Entrada\n56 features", AC2)
for x in xs[1:3]:
    box(f, x, 0.55, 0.12, 0.15, "Linear(64)\nLayerNorm\nSiLU\nDropout 0,5", AC, 11)
box(f, xs[3], 0.55, 0.12, 0.15, "Linear(3)\nlogits", AC2)
box(f, xs[4], 0.55, 0.2, 0.15, "CrossEntropyLoss\n(softmax interno)\nSoftmax só p/ exibir", "#a78bfa", 11)
for a, b in zip(xs[:4], xs[1:]): seta(f, a + 0.125, 0.625, b - 0.005, 0.625)
bullets(f, ["Bloco: [Linear → LayerNorm → ativação → Dropout] × L → Linear(3); rótulo como índice inteiro",
            "Inicialização He (kaiming_normal_, bias 0); perda inicial medida 1,108 ≈ ln 3 = 1,0986",
            "Modelo final: 2 camadas ocultas de 64 (8.259 parâmetros); SiLU escolhida na busca (ReLU era o padrão)",
            "Largura e profundidade foram buscadas: 6 topologias, de (64,64) a (256,128,64)"], y=0.45, size=14, gap=0.075)

# T1 hiperparâmetros e treinamento
f = slide("Hiperparâmetros finais e treinamento")
tabela(f, [["Entrada / camadas ocultas", "56 → 64 → 64 → 3", "busca (6 topologias)"],
           ["Ativação · normalização · dropout", "SiLU · LayerNorm · 0,5", "busca / especificação"],
           ["Otimizador", "Muon (7.680 pesos) + AdamW (579)", "especificação + busca"],
           ["Learning rate · weight decay", "1e-3 · 0,01", "busca"],
           ["Batch", "64 (102 passos por época)", "busca"],
           ["Scheduler", "WSD: warmup 5%, decay cosseno 30%, piso 1%", "especificação"],
           ["Épocas", "máx. 60 · Early Stopping (paciência 10)", "validação"],
           ["Época do melhor modelo", "≈ 20,4 na média → retreino com 20 épocas", "validação (5 sementes)"],
           ["Sementes", "5 (0–4); ensemble das probabilidades no teste", "protocolo"]],
       ["Item", "Valor", "Origem"], (0.04, 0.3, 0.92, 0.5), size=11.5, colw=[0.3, 0.45, 0.25])
bullets(f, ["Early Stopping para por volta da época 20, antes do início do decaimento do WSD (época 42 de 60): na prática o lr fica no platô",
            "Retreino final em treino+validação (7.645 jogos), 20 épocas fixas, sem Early Stopping (não há validação separada)"], y=0.27, size=13, gap=0.08, wrap=105)

# T2 parâmetros
f = slide("Escolha técnica: tamanho do modelo e nº de parâmetros")
tabela(f, [["Linear 56 → 64", "3.584 + 64", "3.648"], ["LayerNorm (64)", "64 + 64", "128"], ["Linear 64 → 64", "4.096 + 64", "4.160"],
           ["LayerNorm (64)", "64 + 64", "128"], ["Dropout 0,5", "—", "0"], ["Linear 64 → 3 (saída)", "192 + 3", "195"], ["Total", "", "8.259"]],
       ["camada", "pesos + bias", "parâmetros"], (0.04, 0.38, 0.55, 0.42), size=12, dest=6, colw=[0.45, 0.3, 0.25])
bullets(f, ["Modelo pequeno de propósito: 6.505 jogos de treino (≈ 0,8 amostra por parâmetro)",
            "Sobreajuste é o principal risco (log loss 3,69 sem regularização)",
            "A busca testou de (64,64) a (256,128,64): nenhum modelo maior superou o pequeno além do ruído entre sementes",
            "Muon atua nas 2 matrizes ocultas (7.680 pesos); AdamW em saída, bias e LayerNorm (579)"], x=0.62, y=0.76, size=12.5, gap=0.1, wrap=88)

# T3 ativação e inicialização
f = slide("Escolha técnica: função de ativação e inicialização")
bullets(f, ["Especificação: ReLU, aberta a alternativas; a busca comparou ReLU, GELU e SiLU",
            "Escolhida: SiLU (x · sigmoide(x)): suave, sem região de gradiente zero como a ReLU",
            "- diferença para as outras no log loss de validação (≈ 0,001) está dentro do ruído; a escolha segue a regra predefinida da busca",
            "Inicialização He (kaiming_normal_, bias = 0), pensada para ReLU; mantida com SiLU (comportamento semelhante)",
            "Saída: logits crus → nn.CrossEntropyLoss (softmax interno); Softmax só para exibir probabilidades",
            "Checagem: com a inicialização, a perda inicial é 1,108 ≈ ln 3 = 1,0986 (3 classes equiprováveis)"], size=15, gap=0.1, wrap=100)

# T4 normalização
f = slide("Escolha técnica: normalização")
bullets(f, ["Nas entradas: log1p nos dias de descanso (cauda pesada) + z-score; média e desvio calculados SÓ no treino; 5 binárias ficam 0/1",
            "Nas camadas: LayerNorm após cada Linear, antes da ativação",
            "- normaliza por amostra, sem depender do batch (batch pequeno, 64) e sem estatísticas móveis",
            "Evidência da ablação (validação, 5 sementes):",
            "- LayerNorm isolada: log loss 3,71 vs 3,69 do baseline (sem ganho sozinha)",
            "- 'todos − LayerNorm': 1,0406 vs 1,0397 com todos (diferença ≈ 0,001, no ruído)",
            "Decisão: mantida por exigência da especificação e por estabilizar as ativações; o ganho medido é pequeno"], size=15, gap=0.09, wrap=100)

# 7 otimização
f = slide("Otimizadores e scheduler")
bullets(f, ["Muon nas Linear ocultas oculta→oculta; AdamW na entrada*, saída, biases e LayerNorm",
            "- *na config final o Muon também cobre a 1ª camada (muon_primeira=True)",
            "- adjust_lr_fn='match_rms_adamw': um único lr serve aos dois",
            "- Newton–Schulz em float32 (monkey-patch): o bfloat16 nativo é ~25× mais lento em CPU",
            "Scheduler Warmup-Stable-Decay: warmup linear 5% → platô → cosseno nos últimos 30% (piso 1%)"], size=14, gap=0.07)
ax = f.add_axes([0.12, 0.12, 0.8, 0.27]); N = 1000
ax.plot([fator_lr(i, N) for i in range(N)], color=AC, lw=3, label="WSD (usado)")
ax.plot([fator_lr(i, N, "warmcos") for i in range(N)], color=AC2, lw=1.5, ls="--", label="warmup + cosseno (testado)")
ax.set_xlabel("passo de treino (normalizado)"); ax.set_ylabel("fator do lr"); ax.legend(facecolor="#1e293b", edgecolor=MUT, labelcolor=FG)
for s in ("top", "right"): ax.spines[s].set_visible(False)

# 8 regularização
f = slide("Regularização e testes de sanidade")
bullets(f, ["Arquitetura: LayerNorm (controla a escala das ativações)",
            "Treino: Dropout (ruído) + Early Stopping (val log loss, paciência 10, restaura os melhores pesos)",
            "Perda: weight decay (desacoplado, no AdamW/Muon)",
            "Ablação exigida: baseline SEM regularização, um fator de cada vez, todos juntos e 'todos − um'",
            "Sanidade antes dos experimentos:",
            "- perda inicial ≈ ln 3 ✔ · overfit de 128 amostras (AdamW 1,108→0,049; Muon 1,108→0,048) ✔ · forma do WSD ✔",
            "Cada experimento: 5 sementes (0–4), em paralelo (ProcessPool, 1 thread torch por processo)"], size=15, gap=0.08)

# 9 ablação
f = slide("Experimento 1 — ablação de regularização (validação)")
imagem(f, FIG / "ablacao.png", [0.03, 0.2, 0.55, 0.62])
bullets(f, ["Sem regularização: log loss 3,69 ≫ ln 3, pior que chutar uniforme (sobreajuste forte)",
            "Dropout (1,05) e Early Stopping (1,08) são os fatores decisivos",
            "LayerNorm e WD isolados quase não ajudam; WD é dispensável na combinação",
            "Todos combinados: acc 0,471 · log loss 1,040",
            "Ressalva: macro-F1 cai (0,36→0,26); o modelo quase não prevê empate"], x=0.6, y=0.78, size=13, gap=0.1, wrap=60)

# 10 busca
f = slide("Experimento 2 — busca de hiperparâmetros")
bullets(f, ["Busca aleatória: 40 configurações + referência × 2 sementes; top-4 reavaliados com 5 sementes (critério: val log loss)",
            "Espaço: topologia, lr, wd, dropout, batch, ativação, Muon na 1ª camada, scheduler"], size=14, gap=0.075)
tabela(f, [["cfg05 (escolhida)", "1,0389 ± 0,0014"], ["cfg06", "1,0390 ± 0,0019"], ["cfg13", "1,0391 ± 0,0011"], ["cfg01", "1,0397 ± 0,0031"], ["referência (128,128,64; dp 0,3; wd 0,05)", "1,0400"]],
       ["config (5 sementes)", "val log loss"], (0.1, 0.28, 0.8, 0.3), size=13, dest=0, colw=[0.65, 0.35])
bullets(f, ["Diferenças (≈0,001) dentro do desvio entre sementes: a busca NÃO achou ganho real; escolha por regra predefinida",
            "Escolhida: MLP (64,64), SiLU, dropout 0,5, wd 0,01, lr 1e-3, batch 64, Muon+AdamW, WSD"], y=0.24, size=13, gap=0.075)

# 11 extras
f = slide("Experimento 3 — otimizador, scheduler, class_weight")
tabela(f, [["best (Muon+AdamW, WSD)", "0,470", "1,0389", "0,253"], ["AdamW puro", "0,470", "1,0384", "0,244"], ["scheduler constante", "0,471", "1,0385", "0,256"],
           ["warmup + cosseno", "0,470", "1,0390", "0,253"], ["+ class_weight", "0,444", "1,0675", "0,396"], ["sem Early Stopping", "0,468", "1,0453", "0,291"]],
       ["variante (validação, 5 sementes)", "acc", "log loss", "macro-F1"], (0.08, 0.38, 0.84, 0.4), size=13, colw=[0.4, 0.2, 0.2, 0.2])
bullets(f, ["Otimizador e scheduler não diferem além do ruído: mantidos Muon + WSD (especificação)",
            "Early Stopping ajuda (1,045 → 1,039); class_weight troca log loss por macro-F1 (trade-off)",
            "Decisão ANTES do teste: avaliar a config principal e class_weight como secundária declarada"], y=0.28, size=13, gap=0.07)

# 12 curvas
f = slide("Curvas de aprendizado")
imagem(f, FIG / "curvas.png", [0.03, 0.15, 0.5, 0.68])
bullets(f, ["Sem ES, a perda de treino cai continuamente enquanto a de validação sobe após poucas épocas",
            "Sobreajuste clássico em dado ruidoso e pequeno (6,5 mil jogos de treino)",
            "Retreino final com ≈20 épocas (média do ES na validação), sem olhar o teste"], x=0.56, y=0.74, size=14, gap=0.12, wrap=62)

# 13 resultados
f = slide(f"Resultado final no teste (2022–2026, N={R['n_teste']})")
nm = list(T)
dados = [[n, f"{T[n]['acc']:.3f}", f"{T[n]['logloss']:.3f}", f"{T[n]['f1_macro']:.3f}",
          "—" if n == "sempre mandante" else f"[{T[n]['ic95']['logloss'][0]:.3f}, {T[n]['ic95']['logloss'][1]:.3f}]"] for n in nm]
tabela(f, dados, ["modelo", "acurácia", "log loss", "macro-F1", "IC95% log loss"], (0.05, 0.42, 0.9, 0.4), size=13, dest=nm.index("logistica"), colw=[0.3, 0.14, 0.14, 0.14, 0.28])
bullets(f, ["Teste rodado uma única vez; MLP = ensemble de 5 sementes, retreinado em treino+validação",
            "MLP melhora o prior (1,058), mas empata com a regressão logística (ICs sobrepostos): a não linearidade não trouxe ganho",
            "(IC do 'sempre mandante' omitido: bootstrap sem clip, inconsistente com o valor pontual)"], y=0.34, size=13, gap=0.075)

# 14 teste gráfico
f = slide("Comparação no teste e erros por classe")
imagem(f, FIG / "teste_comparacao.png", [0.02, 0.5, 0.96, 0.34]); imagem(f, FIG / "confusao_teste.png", [0.02, 0.06, 0.55, 0.42])
bullets(f, ["MLP principal: acerta 860/893 mandantes, 51/488 visitantes e 0/502 empates",
            "class_weight recupera empates (79 acertos) ao custo de acurácia"], x=0.6, y=0.4, size=13, gap=0.1, wrap=55)

# 15 calibração
f = slide("Calibração")
imagem(f, FIG / "calibracao.png", [0.05, 0.1, 0.4, 0.7])
bullets(f, [f"ECE do MLP principal ≈ {T['MLP (principal)']['ece']:.3f}; Brier {T['MLP (principal)']['brier']:.3f}",
            "Probabilidades razoavelmente calibradas: o valor do modelo está nas probabilidades, não na classe dura",
            "Acurácia 0,484 é só ≈1 p.p. acima de 'sempre mandante'"], x=0.5, y=0.7, size=15, gap=0.12, wrap=60)

# C1 comparação com a literatura
f = slide("Nosso resultado frente às pesquisas")
ax = f.add_axes([0.2, 0.36, 0.7, 0.42])
rot = ["Especialistas humanos\n(60–65%, rugby/AFL)", "Redes neurais, melhor caso\n(58%, McCabe & Trevathan)", "MLP, Tax & Joustra\n(54,7%, Eredivisie)", "Nosso MLP\n(48,4%, Brasileirão)", "Sempre mandante\n(47,4%, nosso teste)"]
val = [62.5, 58.0, 54.7, 48.4, 47.4]
cores = ["#64748b", "#a78bfa", "#38bdf8", "#22c55e", "#475569"]
ax.barh(rot[::-1], val[::-1], color=cores[::-1]); ax.set_xlim(40, 66); ax.set_xlabel("acurácia (%)")
ax.errorbar([62.5], [4], xerr=[[2.5], [2.5]], color=FG, capsize=4)
for i, v in enumerate(val[::-1]): ax.text(v + 0.3, i, "60–65" if v == 62.5 else f"{v:.1f}".replace(".", ","), va="center", fontsize=11, color=FG)
for s in ("top", "right"): ax.spines[s].set_visible(False)
bullets(f, ["Nossa acurácia é menor, mas os estudos não são diretamente comparáveis: ligas, épocas, esportes e protocolos diferentes",
            "No futebol, humanos acertam 50–55% (McCabe & Trevathan); com 3 classes e empates, nosso 48,4% fica ≈ 1 p.p. acima de 'sempre mandante'"],
        y=0.28, size=12.5, gap=0.085, wrap=112)
f.text(0.05, 0.07, "Valores de acurácia: nosso teste (reports/teste_final.txt) e dados reportados nos artigos.", fontsize=10, color=MUT)

# C2 valor do projeto
f = slide("Por que o projeto tem valor mesmo com acurácia modesta")
bullets(f, ["Prever futebol é intrinsecamente ruidoso: as próprias pesquisas ficam em 50–58%, e o empate nunca é previsto",
            "Resultado honesto: teste único e travado, divisão temporal, auditoria de vazamento; nada de acurácia inflada por validação cruzada",
            "Avaliamos probabilidades, não só acertos: log loss 1,029 < prior 1,058 e calibração razoável (ECE 0,034)",
            "Ablação e busca documentam o que funciona (Dropout e Early Stopping: log loss 3,69 → 1,04) e o que não faz diferença",
            "Comparação com regressão logística mostra o limite: o gargalo está nas features, não na arquitetura",
            "Tudo reprodutível: código, relatórios, figuras e documentação viva do passo a passo"], size=15, gap=0.1, wrap=100)

# 16 conclusões
f = slide("Conclusões, limitações e próximos passos")
bullets(f, ["Pipeline completo e sem vazamento: divisão temporal, pré-processamento no treino, teste único com trava",
            "Regularização foi essencial (log loss 3,69 → 1,04); Dropout e ES são os fatores principais",
            "Com estas features, a MLP (1,029) ≈ regressão logística (1,026): o limite está nos dados, não na arquitetura",
            "Limitações: bootstrap trata jogos como independentes; sem teste pareado; empate quase não é previsto",
            "Próximos passos: novas features (elenco, odds), limiar de decisão para empate, gradient boosting"], size=15, gap=0.09)

# 17 reprodutibilidade
f = slide("Reprodutibilidade")
tabela(f, [["src.audit", "auditoria de vazamento"], ["src.sanidade", "testes de sanidade"], ["src.exp_ablacao", "ablação (validação)"], ["src.exp_busca 40", "busca de hiperparâmetros"],
           ["src.exp_extras", "otimizador / scheduler / class_weight"], ["src.final", "baselines + teste único (com trava)"], ["src.figuras", "figuras"], ["src.salvar_modelo", "treina e salva o modelo final"], ["src.prever", "previsão interativa de uma partida"]],
       ["python -m …", "etapa"], (0.08, 0.3, 0.84, 0.52), size=12.5, colw=[0.35, 0.65])
bullets(f, ["Documentação viva: docs/IMPLEMENTACAO.md · especificação: docs/ESPECIFICACAO-TECNICA.md",
            "MLP_WORKERS (padrão 4) controla o paralelismo · MLP_DEVICE=cuda usa GPU", "Passo a passo completo: docs/COMO_EXECUTAR.md"], y=0.25, size=13, gap=0.07)

# L log de execução do script de previsão
f = slide("Demonstração: log de execução da previsão")
imagem(f, IMG / "log-execucao.png", [0.03, 0.1, 0.65, 0.74])
bullets(f, ["python -m src.prever: o usuário digita o índice do mandante e do visitante",
            "Exemplo: Vasco (19) × Flamengo (10), simulado em 28/11/2026",
            "O script mostra as estatísticas de cada time antes da partida e as probabilidades das 3 classes",
            "Previsão: mandante 32,7% · visitante 36,4% · empate 30,9%",
            "Modelo: ensemble de 5 MLPs treinados em 2003–2021"], x=0.7, y=0.80, size=12, gap=0.07, wrap=88)

# R referências
f = slide("Referências")
refs = [("Datalake do Brasileirão (histórico até 2023)", "https://github.com/leeofernandes1980/brasileirao-dataset"),
        ("Tax, N. & Joustra, Y. (2015). Predicting The Dutch Football Competition Using Public Data: A Machine Learning Approach. 10.13140/RG.2.1.1383.4729.",
         "https://www.researchgate.net/publication/282026611_Predicting_The_Dutch_Football_Competition_Using_Public_Data_A_Machine_Learning_Approach"),
        ("McCabe, A. & Trevathan, J. (2008). Artificial Intelligence in Sports Prediction. 1194-1197. 10.1109/ITNG.2008.203.",
         "https://www.researchgate.net/publication/220841301_Artificial_Intelligence_in_Sports_Prediction"),
        ("API SofaScore (sofascore6, RapidAPI): resultados das partidas de 2024 a 2026", "https://rapidapi.com/rapidapi-org1-rapidapi-org-default/api/sofascore6"),
        ("Kaggle: Previsão Brasileirão: Forest e MLP com embeddings (rodrigoazs)", "https://www.kaggle.com/code/rodrigoazs/previsao-brasileirao-forest-e-mlp-com-embeddings"),
        ("Kaggle: Modelo de previsão para o Campeonato Brasileiro (sslp23)", "https://www.kaggle.com/code/sslp23/modelo-de-previs-o-para-o-campeonato-brasileiro")]
y = 0.82
import textwrap
for i, (t, u) in enumerate(refs, 1):
    f.text(0.05, y, f"[{i}] " + "\n      ".join(textwrap.wrap(t, 105)), fontsize=12.5, color=FG, va="top", linespacing=1.3)
    nl = len(textwrap.wrap(t, 105))
    f.text(0.08, y - 0.036 * nl - 0.005, "\n".join(textwrap.wrap(u, 125)), fontsize=9.5, color=AC, va="top")
    y -= 0.034 * nl + 0.03 * len(textwrap.wrap(u, 125)) + 0.04

FALTAM = not all((IMG / n).exists() for n in ("tax.png", "mccabe.png"))
SAIDA = "slides_rascunho.pdf" if FALTAM else "slides.pdf"
with PdfPages(OUT / SAIDA) as pdf:
    for i, fg in enumerate(pages):
        pdf.savefig(fg, facecolor=BG)
        fg.savefig(OUT / "_png" / f"s{i+1:02d}.png", dpi=55, facecolor=BG)
print(len(pages), "slides ->", SAIDA)
