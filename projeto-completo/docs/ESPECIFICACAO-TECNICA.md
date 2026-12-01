# Projeto: Previsão de Resultado de Partida de Futebol do Campeonato Brasileiro de Futebol (Brasileirão)

Esse projeto tem o objetivo de construir uma MLP para realizar a previsão do resultado de uma partida de futebol do Campeonato Brasileiro de Futebol.
Com base nas estatísticas (features definidas) de cada um dos dois times, o modelo deve aprender os padrões necessários para prever um dentre três possíveis resultados mutualmente exclusivos:

1. Vitória do Mandante [0]
2. Vitória do Visitante [1]
3. Empate [2]

---

# Tipo do Problema a ser resolvido

Considerando o contexto do projeto, busca-se resolver um problema de classificação multiclasse (3 classes mutualmente exclusivas). Todas as decisões de implementação, arquitetura e especificações técnicas do projeto devem considerar tanto o contexto quanto o problema a ser solucionado, de forma que a implementação seja feita de acordo com essas abordagens.

# Dataset e Diretrizes do Projeto

As features já estão definidas no dataset. O dataset apresenta uma série temporal. Dessa forma, todo o projeto e treinamento do modelo deve garantir a separação temporal do dataset para evitar vazamento temporal (data leakage), de forma a evitar pegar dados futuros, e cada feature deve representar informações disponíveis no instante em que a previsão seja realizada.

Não se deve embaralhar o dataset antes de separar treino, validação e teste.

Para servir os dados, o DataLoader pode ser utilizado pelo default do PyTorch, sem precisar de criar um customizado.

shuffle = True no treinamento e False em validação e teste

# Arquitetura MLP

A MLP deve receber como entrada todas as features definidas e mapeadas no dataset (projeto-completo\dataset\ml\output\features_dataset.parquet).
Com isso, ela deve possuir camadas internas (hidden layers), e uma camada de saída composta de 3 neurônios (um para cada classe a ser prevista). Dessa forma, os logits produzidos passam para a Softmax, que produz as probabilidades para cada classe.

O número de neurônios em cada camada interna (altura/largura), assim como a quantidade de camadas internas (profundidade) devem ser sugeridas e definidas.

## Função de Perda (Loss Function)

A Função de Perda definida para o projeto, considerando o problema de classificação multiclasse, é a Entropia Cruzada (implementada em PyTorch em nn.CrossEntropyLoss). Ela recebe os logits sem serem convertidos em probabilidades, por conta da sua implementação interna já aplicar a Softmax. Os logits são enviados de forma bruta para a função, e o rótulo target enviado como índice inteiro (0 = vitória mandante, 1 = vitória visitante, 2 = empate), sem a necessidade de One-Hot Encoding.

## Função de Ativação na Saída

Para visualizar as probabilidades previstas pelo modelo, é definido o uso da Softmax para converter os logits produzidos em probabilidades para cada classe.

## Função de Ativação

Como Função de Ativação para o projeto, deve ser utilizada a ReLU. Entretanto, ainda está aberta a possibilidade de trocar para outra mais eficiente, e o projeto está aberto para sugestões.

## Inicialização Adequada dos Pesos

Como uma das formas para solucionar o problema de propagação dos gradientes, a inicialização adequada dos pesos deve ser feita seguindo He, indicada para casos onde a ReLU é aplicada.

## Otimizadores

Como otimizadores, deve ser aplicada o Muon nas camadas lineares internas, e Adam nas outras.
A melhor forma de aplicar elas deve ser definida. Aberta a sugestões.

## Schedulers

Para garantir que a learning-rate não seja fixa, utilize o padrão moderno: Aquecimento Linear e Decaímento Cosseno (Warmup-Stable-Decay).

# Protocolo para evitar sobreajuste (overfitting)

1. Dividir os conjuntos do dataset antes de qualquer pré-processamento
2. Ajustar normalização/padronização só no treino
3. Escolher hiperparâmetros na validação
4. Reajustar no treino e validação. Teste só roda uma vez

# Regularização

Devem ser aplicadas técnicas de regularização para reduzir o erro de generalização do modelo e evitar sobreajuste (overfitting).

Durante o treinamento, as técnicas devem ser avaliadas sobre o conjunto de dados de treino e validação. Rodar teste uma única vez.

O baseline deve ser avaliado sem regularização, e então avaliar com a adição de um fator de cada vez.

## Regularização na Arquitetura

Como forma de controlar a escala das ativações e evitar saturações dos neurônios, deve ser aplicada a LayerNorm (Normalização em Layer).

## Regularização no Treino

Como forma de injetar ruído e incerteza, deve ser aplicado o Dropout (desativar aleatoriamente uma fração de neurônios (saída = 0) a cada iteração durante o treinamento).

Além disso, deve ser avaliado o Early Stopping para ser considerado. 1. A cada época: avaliar na validação 2. Se melhorou: salve e zere a paciência 3. Se não: incremente; pare após patience 4. Ao final: restaure os melhores pesos

## Regularização na Perda

Como forma de restringir o espaço, deve ser aplicado o decaímento de pesos (weight decay) para diminuir os pesos e tornar a função mais suave e menos sensível a ruídos dos dados. O valor do weight decay deve ser definido.

# Métricas de Avaliação

Como métricas de avaliação, devem ser utilizadas a Acurácia, Log Loss (Entropia Cruzada Média), além do Macro F1-Score. Aberta a sugestões.
