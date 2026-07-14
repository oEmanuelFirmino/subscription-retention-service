# 4. Arquitetura de treinamento, validação e decisão para Análise de Sobrevivência

## Formulação principal: Análise de Sobrevivência

A formulação principal será a **Análise de Sobrevivência**, estimando a função de risco (`h(t)`) ou a função de sobrevivência (`S(t)`) para cada assinatura. Isso permite prever a probabilidade de churn em qualquer horizonte futuro (`P(T <= t_horizon | X) = 1 - S(t_horizon | X)`) e lida naturalmente com observações censuradas.

## Arquitetura lógica

`fontes brutas -> validações de esquema -> eventos tipados -> reconciliação/deduplicação -> snapshots point-in-time (com duration e event) -> splits temporais -> pipeline de pré-processamento por fold -> treino/tuning -> calibração out-of-time -> avaliação de negócio -> registro do modelo -> scoring em lote -> monitoramento de dados, risco e desfecho`.

A matriz de features deve ser reproduzível para qualquer `(subscription_id, snapshot_date)`. O mesmo código cria treino e scoring; não haverá notebooks com transformações exclusivas de produção.

## Baselines e candidatos

| Nível | Modelo | Objetivo |
| --- | --- | --- |
| Baseline 0 | Taxa de churn histórica global e por coorte/plano | Detectar se o ML supera prevalência e segmentação simples. |
| Baseline 1 | Regras operacionais, como falha recente e proximidade da renovação | Comparar contra prática atual e validar sinal mínimo. |
| Baseline 2 | **Cox Proportional Hazards (CPH)** | Baseline interpretável e estável para Survival Analysis; exige encoding e escala dentro do pipeline. Assume riscos proporcionais. |
| Candidato principal | **Random Survival Forests (RSF) ou Gradient Boosting Survival (GBS)** | Capturar não linearidades, interações e lidar com censura de forma robusta. |
| Candidatos adicionais | Outros modelos de GBS (ex: `lifelines.CoxPHSurvivalAnalysis`, `skorch.NeuralNetSurvival`) | Verificar robustez e custo; não manter complexidade sem ganho out-of-time. |

Redes neurais para Survival Analysis (ex: DeepSurv) não são prioridade para 70 campos tabulares e histórico provavelmente moderado; só entram com volume, sequências ricas e ganho demonstrado.

## Funções matemáticas de treino

Para **Cox Proportional Hazards (CPH)**, a função de risco é modelada como:

`h(t | x_i) = h_0(t) * exp(beta^T x_i)`

Onde `h_0(t)` é a função de risco base e `exp(beta^T x_i)` é o componente que ajusta o risco com base nas features `x_i`. O modelo é treinado para maximizar a log-verossimilhança parcial.

Para **Random Survival Forests (RSF)** e **Gradient Boosting Survival (GBS)**, a função objetivo geralmente envolve a otimização de métricas como a Concordance Index (C-index) ou variantes do Brier Score para dados censurados, ou a minimização de funções de perda específicas para sobrevivência (ex: log-rank loss, negative partial likelihood).

Hiperparâmetros centrais para modelos baseados em árvores: profundidade/número de folhas, learning rate, número de iterações, regularização, subsampling, mínimo por folha e tratamento categórico.

## Splits temporais e backtesting

Reservar os meses mais recentes com eventos maduros como teste final intocado. No desenvolvimento, usar folds de origem deslizante/expansiva. Exemplo conceitual:

| Fold | Treino por snapshot | Embargo/maturação | Validação |
| --- | --- | --- | --- |
| 1 | meses 1–6 | `H_max` para eventos e censura | mês 8 |
| 2 | meses 1–7 | mesma regra | mês 9 |
| 3 | meses 1–8 | mesma regra | mês 10 |
| Teste | todo período anterior elegível | mesma regra | últimos 1–3 meses maduros |

O embargo garante que os `duration` e `event` do treino não usem informação que atravessa o início da validação. Quando um cliente possui várias assinaturas/snapshots, a implementação deve evitar memorização: dentro de cada corte, todas as linhas temporalmente contemporâneas do mesmo cliente permanecem juntas; qualquer sobreposição que forneça informação futura é removida. A avaliação principal é sempre em períodos posteriores, nunca em split aleatório.

## Tuning sem contaminar o teste

O tuning usa apenas folds temporais internos. A cada trial: ajustar transformadores no treino do fold; transformar treino/validação; treinar; prever; registrar C-index, Brier Score temporal e custo; agregar média e pior fold; penalizar instabilidade. Selecionar um conjunto pequeno de hiperparâmetros por busca aleatória/Bayesiana, com early stopping em validação temporal. O teste final é executado uma única vez após congelamento.

## Desbalanceamento

Em Survival Analysis, o desbalanceamento se manifesta na proporção de eventos (churn) versus observações censuradas. Primeiro medir a taxa de eventos por tempo, plano, método e coorte. Priorizar loss padrão, métricas adequadas e threshold/capacidade. Técnicas como `class_weight` ou oversampling são menos diretas em Survival Analysis e devem ser aplicadas com cautela, se aplicáveis, e sempre com recalibração posterior. Nunca balancear validação/teste, que devem manter prevalência real.

## Métricas de discriminação e probabilidade para Survival Analysis

| Dimensão | Métrica | Definição/uso |
| --- | --- | --- |
| Discriminação | **Concordance Index (C-index)** | Probabilidade de que, para um par de indivíduos comparáveis, o modelo preveja corretamente qual terá o evento primeiro. Varia de 0 a 1, onde 0.5 é aleatório e 1 é perfeito. |
| Calibração | **Brier Score dependente do tempo** | Extensão do Brier Score para dados censurados, avalia a acurácia das probabilidades de sobrevivência em diferentes pontos no tempo. Menor é melhor. |
| Calibração | **Curvas de calibração dependentes do tempo** | Compara as probabilidades de sobrevivência previstas com as observadas em diferentes horizontes temporais. |
| Operação | **Precision@K, Recall@K, Lift@K (adaptado)** | Medir a faixa que a equipe realmente consegue contatar, adaptado para um horizonte de tempo específico (ex: churn em 30 dias). `Lift@K = precision@K / prevalence`. |
| Negócio | Valor líquido esperado | Incorporar margem em risco, custo, capacidade e efeito causal estimado da ação. |

Reportar intervalos de confiança por bootstrap em blocos de cliente e, quando possível, período; não usar reamostragem linha a linha se houver snapshots correlacionados.

## Calibração

Um modelo de Survival Analysis pode ser calibrado para garantir que as probabilidades de sobrevivência (ou risco) sejam bem alinhadas com as frequências observadas. A calibração deve utilizar dados não empregados para ajustar o modelo base, por exemplo predições out-of-fold.

Para CPH, a calibração pode ser avaliada diretamente. Para modelos mais complexos, técnicas como Platt Scaling ou Isotonic Regression podem ser adaptadas para as probabilidades de sobrevivência em horizontes específicos. Avaliar curvas de calibração dependentes do tempo, Brier Score dependente do tempo e outras métricas de calibração. O conjunto de teste final não ajusta calibrador nem threshold.

## Limiar de ação e valor esperado

O threshold não será 0,5 por convenção. Se uma intervenção custa `C_i`, a margem preservável em caso de sucesso é `L_i`, e o efeito causal da ação é `u_i = P(retido|ação)-P(retido|sem ação)`, o benefício incremental estimado é:

`EV_i = P(churn em t_horizon | X_i) * u_i * L_i - C_i`

Onde `P(churn em t_horizon | X_i) = 1 - S(t_horizon | X_i)`. Agir quando `EV_i > 0`, sujeito à capacidade. Se `u` e `L` forem constantes, o limiar aproximado é `P(churn em t_horizon | X_i) > C/(uL)`. Enquanto não houver experimento para estimar `u`, usar o modelo apenas para risco, priorizar top-K conforme capacidade e medir campanha com grupo de controle; risco alto não implica, por si só, que o cliente seja persuadível.

## Experimento de retenção

Para transformar score em resultado, sortear clientes elegíveis dentro de faixas de risco entre tratamento e controle, estratificando por período/plano. Medir churn, margem e custo incremental. Após volume suficiente, construir modelo de uplift/CATE para estimar `u_i`, evitando oferecer incentivos caros a clientes que permaneceriam sem ação ou que não respondem.

## Explicabilidade e governança

Para CPH, fornecer coeficientes e odds ratios após escala/encoding, com cautela causal. Para RSF/GBS, usar importância por permutação no holdout, SHAP local/global e curvas PDP/ALE para variáveis-chave, adaptadas para Survival Analysis. Validar estabilidade de importância entre folds, monotonicidade quando exigida e gerar reason codes entendíveis, nunca expor PII. Explicações representam associações do modelo, não causas.

Comparar desempenho e calibração por plano/produto, método de pagamento, estado/região, tenure, coorte, dispositivo e renovação manual. Proibir atributos sensíveis diretos; para proxies geográficos, medir disparidades, documentar justificativa e considerar exclusão. Criar model card com objetivo, população, dados, limites, métricas, subgrupos, data de validade, responsável e rollback.

## Critérios de promoção

O candidato só vira campeão se: superar baselines de forma consistente nos folds e teste temporal; manter calibração aceitável; gerar lift na faixa de capacidade; não depender de vazamento/PII; apresentar latência/custo adequados; manter desempenho mínimo nos segmentos; e passar revisão de negócio e dados. O ganho deve ser material e estável, não apenas uma diferença pequena em uma única métrica.

## Monitoramento pós-produção

Monitorar em cada lote: cobertura, nulos, categorias novas, faixas, falhas de features, atraso do pipeline e distribuição de scores. Para drift, usar PSI por feature/score: `PSI = sum_b (a_b-e_b)*ln(a_b/e_b)` com suavização; complementar com Jensen-Shannon/KS e inspeção temporal, sem tratar limites universais como verdade absoluta. Quando eventos amadurecerem, calcular C-index, Brier Score dependente do tempo, curvas de calibração, lift@K, taxa real e métricas por segmento.

Definir alertas e ações: dados quebrados interrompem scoring; drift moderado abre investigação; calibração degradada pode exigir recalibração; queda persistente de ranking exige retreino; mudança de regra comercial exige nova definição de alvo/versão. Manter champion/challenger, rollback para último artefato válido e retreino por gatilho, não apenas calendário.

## Reprodutibilidade

Versionar código, dados/snapshots, esquema, dicionário, features, parâmetros, sementes, dependências, artefato, calibrador, threshold e relatório. Cada score deve registrar `model_version`, `feature_timestamp`, `scored_at`, probabilidade bruta/calibrada, decisão e reason codes. Testes unitários cobrem fórmulas; testes de integração garantem paridade treino-scoring; testes point-in-time tentam inserir eventos futuros e devem falhar.