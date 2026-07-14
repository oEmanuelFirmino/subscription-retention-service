# Planejamento completo para modelo de probabilidade de churn

**Autor:** Manus AI**Escopo:** clube de assinatura com cobrança recorrente**Base analisada:** amostra CSV fornecida, com 6 registros e 70 colunas**Objetivo:** construir um dataset temporal confiável e um modelo calibrado de **Análise de Sobrevivência** para prever o churn de assinantes, adequado à priorização de ações de retenção.

## 1. Resumo executivo

A base fornecida contém uma linha por assinatura e campos de contrato, renovação, valores, produto, cobrança, entrega, dispositivo e identificação do cliente. Ela é suficiente para desenhar a arquitetura e as regras de tratamento, mas a amostra analisada **não é suficiente para treinar nem validar** um modelo: há somente seis assinaturas, todas iniciadas praticamente no mesmo momento, sem churn observado e sem histórico detalhado de eventos.

O principal risco técnico não é a escolha do algoritmo; é a **construção temporal do dataset**. Campos como `Cancelled Date`, `End Date`, `Days Between Started And Cancelled`, status final e contagens acumuladas de renovação podem revelar o futuro. Se forem usados como aparecem em um export atual, o modelo poderá apresentar métricas artificialmente altas e falhar em produção. A solução será construir snapshots point-in-time: para cada assinatura e data de corte, as features usarão apenas informações disponíveis até o corte, enquanto o alvo de sobrevivência (`duration` e `event`) observará a trajetória da assinatura.

> **Recomendação central:** iniciar com um modelo de **Análise de Sobrevivência** para estimar o risco de churn ao longo do tempo, usando snapshots mensais ou alinhados ao ciclo de renovação. Modelos como Cox Proportional Hazards, Random Survival Forests ou Gradient Boosting Survival serão os candidatos principais. A saída deverá ser calibrada, avaliada em backtesting temporal e convertida em priorização por capacidade ou valor esperado — nunca por um corte arbitrário de 0,5.

A implantação será preferencialmente em **scoring em lote**, diário ou semanal, porque o problema não exige necessariamente inferência em tempo real. O score será utilizado em campanha com grupo de controle para medir efeito causal. Um modelo de risco estima quem tem maior probabilidade de sair; ele não demonstra, sozinho, quem será persuadido por um desconto ou contato.

## 2. Diagnóstico da amostra recebida

A auditoria estrutural encontrou **6 linhas, 70 colunas e nenhuma duplicata exata**. Trinta colunas apresentam alguma ausência; 24 estão integralmente vazias na amostra; 12 têm apenas um valor observado distinto. Esses números descrevem somente o pequeno recorte recebido e não devem ser extrapolados para a base completa.

| Achado | Resultado observado | Implicação |
| --- | --- | --- |
| Registros | 6 | Permite revisar o esquema, mas não estimar prevalência, padrões ou desempenho. |
| Colunas | 70 | Há amplitude razoável de contrato, pedido, produto, pagamento e contexto. |
| Duplicatas exatas | 0 | Não elimina a necessidade de deduplicação por assinatura/versão na base completa. |
| Colunas com alguma ausência | 30 | A semântica de cada nulo precisa ser definida: zero, não aplicável, ainda não ocorreu ou falha de exportação. |
| Colunas 100% ausentes | 24 | Podem ser úteis no histórico completo; não devem ser descartadas antes da auditoria integral. |
| Colunas constantes na amostra | 12 | A ausência de variância pode ser apenas consequência do recorte temporal/coorte. |
| Status observados | `active` e `pending` | Não há exemplos de cancelamento ou expiração no recorte. |
| Período de cobrança | mensal, intervalo 1 | Sustenta um horizonte inicial de 30 dias, sujeito à regra comercial. |

As colunas integralmente ausentes incluem eventos fundamentais como `Cancelled Date`, `End Date`, `Payment Retry Date`, `Suspension Count`, contagens de renovação e informações de cupom. A base completa precisa conter assinaturas encerradas e eventos históricos. Caso o export produza apenas o **estado atual** de cada assinatura, será necessário recuperar logs ou realizar snapshots recorrentes; sem isso, não será possível reconstruir corretamente o que era conhecido antes do churn.

## 3. Decisão de negócio que o modelo suportará

O modelo deve responder a uma pergunta operacional definida. A formulação recomendada é:

> **Entre as assinaturas elegíveis na data de corte, qual é o risco de ocorrer churn em diferentes horizontes temporais, considerando uma tolerância após a data de renovação e excluindo reativações rápidas conforme a política comercial?**

A decisão associada será priorizar clientes para uma ação de retenção antes da próxima cobrança. Se a operação atua, por exemplo, sete dias antes da renovação, o snapshot deve ser gerado nesse instante. Caso a equipe trabalhe por fila semanal, poderão ser usados snapshots semanais e horizonte móvel de 30 dias.

| Elemento | Padrão inicial recomendado | Decisão a validar com o negócio |
| --- | --- | --- |
| Unidade analítica | `(subscription_id, snapshot_date)` | Uma assinatura por ciclo ou snapshots semanais/mensais. |
| População | Assinaturas ativas e renováveis no corte | Tratamento de `pending`, `on-hold`, trial e renovação manual. |
| Horizonte `H` | Variável, estimado pelo modelo | O modelo de sobrevivência estima o risco para qualquer horizonte. |
| Tolerância `G` | 7–14 dias após cobrança esperada | Tempo real em que uma falha ainda é recuperável. |
| Confirmação de reativação `R` | 30 dias | Período em que cancelamento seguido de retorno não conta como churn definitivo. |
| Cadência de score | semanal ou diária em lote | Capacidade e antecedência da equipe de retenção. |
| Ação | top-K por risco/valor esperado | Canal, custo, oferta e capacidade semanal. |

## 4. Definição matemática do problema de sobrevivência: tempo até o evento, censura e risco (Hazard)

O objetivo de negócio é prever a probabilidade de uma assinatura cancelar antes da próxima renovação. Este problema é naturalmente modelado como **Análise de Sobrevivência (Survival Analysis)**, que estima o tempo até a ocorrência de um evento (churn) e lida com observações censuradas (assinaturas que ainda não churnaram).

### 4.1. Elementos da Análise de Sobrevivência

### 4.1.1. Tempo até o Evento (`T`)

Para cada assinatura `i`, o tempo até o evento (`T_i`) é a duração desde o início da assinatura (ou uma data de referência) até a ocorrência do churn. Se a assinatura ainda estiver ativa, `T_i` é o tempo de observação atual.

### 4.1.2. Evento (`E`)

O evento de interesse é o churn. Para cada assinatura `i`, `E_i` é uma variável binária que indica se o evento de churn foi observado (`E_i = 1`) ou se a observação foi censurada (`E_i = 0`).

### 4.1.3. Censura

A censura ocorre quando o evento de churn não é observado para uma assinatura durante o período de estudo. Isso pode acontecer por:

- **Censura à direita:** A assinatura ainda está ativa no final do período de observação ou foi desativada por um motivo que não é churn (ex: migração, fusão de contas). Este é o tipo mais comum em churn de assinaturas.

- **Censura à esquerda:** O início da assinatura ocorreu antes do início do período de observação, e o tempo exato de início não é conhecido.

- **Censura por intervalo:** O evento ocorreu em algum momento dentro de um intervalo, mas a data exata é desconhecida.

No contexto de churn, focaremos principalmente na **censura à direita**. Assinaturas ativas no momento do snapshot são consideradas censuradas.

### 4.1.4. Função de Sobrevivência (`S(t)`)

A função de sobrevivência `S(t)` representa a probabilidade de uma assinatura sobreviver (não churnar) além de um tempo `t`. Ou seja, `S(t) = P(T > t)`.

### 4.1.5. Função de Risco (Hazard Function, `h(t)`)

A função de risco `h(t)` representa a taxa instantânea de churn em um tempo `t`, dado que a assinatura sobreviveu até `t`. É a probabilidade condicional de churn em um pequeno intervalo de tempo `dt`, dado que a assinatura não churnou antes de `t`:

`h(t) = lim (dt -> 0) P(t <= T < t + dt | T >= t) / dt`

Modelos de Survival Analysis estimam diretamente `h(t)` ou `S(t)`.

## 4.2. Definição do Alvo para Análise de Sobrevivência

Para cada assinatura `i` e uma data de corte `t_c` (data do snapshot para features):

- **Tempo de Observação (****`duration_i`****):** Será o tempo decorrido desde o `start_date_i` até a `end_date_i` (se churnou) ou até a `t_c` (se censurado). Se a assinatura foi iniciada após `t_c`, ela não será incluída no snapshot.

- **Status do Evento (****`event_i`****):** Será `1` se a assinatura `i` churnou (i.e., `end_date_i` é uma data de churn válida e `end_date_i <= t_c`); será `0` se a assinatura `i` ainda estava ativa ou foi desativada por um motivo não-churn (`end_date_i > t_c` ou `end_date_i` é nula ou o motivo não é churn).
  - **Churn Válido:** Cancelamento voluntário confirmado, expiração definitiva ou falha de renovação não recuperada. Eventos administrativos, fraude, migração técnica ou status ambíguo serão tratados como censura ou exclusão, não como churn.
  - **Reativações:** Uma reativação rápida após um cancelamento pode ser tratada como não-churn, dependendo da política de negócio. Se `end_date_i` é seguida por uma `start_date_i'` dentro de um período `R`, o evento `E_i` pode ser reclassificado como `0` (censurado) ou a assinatura `i` pode ser tratada como uma nova assinatura `i'` a partir de `start_date_i'`.

O dataset para treinamento de modelos de sobrevivência terá, no mínimo, as colunas `duration_i` e `event_i` para cada observação, além das features `X_i(t_c)`.

## 4.3. População Elegível e Snapshots

- **População:** Assinaturas ativas e observáveis na data de corte `t_c`. Assinaturas em `trial` ou `pending` podem ser incluídas se o modelo for projetado para prever churn desde o início do ciclo de vida, ou excluídas se o foco for churn de assinaturas já estabelecidas.

- **Snapshots:** Serão gerados snapshots point-in-time, onde as features `X_i(t_c)` refletem apenas informações disponíveis até a data de corte `t_c`. O `duration_i` e `event_i` também serão calculados com base em eventos até `t_c`.
  - Para assinaturas que churnaram antes de `t_c`, `duration_i` será `end_date_i - start_date_i` e `event_i = 1`.
  - Para assinaturas ativas em `t_c`, `duration_i` será `t_c - start_date_i` e `event_i = 0`.

Essa abordagem garante que o modelo não veja informações futuras e que a censura seja tratada corretamente.

## 5. Arquitetura de dados e treinamento

![Arquitetura ponta a ponta](https://private-us-east-1.manuscdn.com/sessionFile/ztNP9QkLZ8I0BayQ8SjlDU/sandbox/ucJxnyw0zQOE2EHvnMGatl-images_1784056955447_na1fn_L2hvbWUvdWJ1bnR1L2NodXJuX3BsYW5uaW5nL2FyY2hpdGVjdHVyZQ.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvenROUDlRa0xaOEkwQmF5UThTamxEVS9zYW5kYm94L3VjSnhueXcwelFPRTJFSHZuTUdhdGwtaW1hZ2VzXzE3ODQwNTY5NTU0NDdfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwyTm9kWEp1WDNCc1lXNXVhVzVuTDJGeVkyaHBkR1ZqZEhWeVpRLnBuZyIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc4NTU0MjQwMH19fV19&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEYCIQCae~B1tUrPdBxPPKirqtiTkmEEyI8o5pUe58jatjM4MwIhALpyYdkBnV1vtR84v-mdlM8NPbfGYzAgq4rGzSFs3Qxx)

A arquitetura separa dados brutos, dados tratados, construção temporal, treinamento e produção. O dado bruto é imutável; qualquer correção ocorre em camadas derivadas, com rastreabilidade até a fonte.

| Camada | Conteúdo | Regras principais |
| --- | --- | --- |
| `raw` | Arquivos/tabelas exatamente como extraídos | Imutável, particionado por extração, com hash, schema e período de cobertura. |
| `staging` | Colunas renomeadas e tipadas | Conversão controlada, normalização de nulos, datas, moeda e categorias. |
| `curated` | Entidades e eventos reconciliados | Deduplicação, integridade de chaves, correções rastreáveis e quarentena. |
| `feature_snapshot` | Uma linha por assinatura e corte | Todas as features calculadas com `event_time <= snapshot_date`. Inclui `duration` e `event`. |
| `labeled_dataset` | Snapshots com alvo maduro | População, rótulo, motivo de inclusão/exclusão e versão da definição. |
| `model_matrix` | Entradas finais por fold | Encoders, imputadores e escalas ajustados somente no treino. |
| `model_registry` | Modelo, calibrador e metadados | Versões, métricas, dependências, threshold, validade e rollback. |
| `scoring_output` | Probabilidade e decisão | ID, data das features, versão, score bruto/calibrado, reason codes e ação. |

## 6. Fontes históricas necessárias

O arquivo atual parece concentrar estado da assinatura e resumo do pedido. O projeto deve solicitar as fontes abaixo, sempre com `event_time`, `ingested_at` e chaves estáveis.

| Fonte | Campos mínimos | Valor para o modelo |
| --- | --- | --- |
| Assinaturas | ID, cliente, início, plano, ciclo, status e datas válidas por versão | População, tenure, contrato e alvo de sobrevivência. |
| Histórico de status | status anterior/novo, data, motivo, ator | Reconstrução point-in-time e separação de churn real/administrativo. |
| Pedidos de renovação | pedido, assinatura, criação, conclusão, valor e status | Recência, frequência, valor e sucesso de renovação. |
| Tentativas de pagamento | data, método, resultado, código de falha, retry e recuperação | Churn involuntário e sinais de risco próximos. |
| Histórico de plano/produto | mudança, produto, peso, preço, frequência | Downgrade, troca, aumento de preço e preferências. |
| Entregas | despacho, previsão, entrega, atraso e ocorrência | Experiência logística e SLA. |
| Atendimento | contato, motivo, canal, resolução e satisfação | Insatisfação, recorrência de problema e esforço. |
| Campanhas de retenção | elegibilidade, tratamento, oferta, custo e resultado | Avaliação causal e futuro modelo de uplift. |

Se essas fontes não existirem, a primeira fase operacional deverá criar captura histórica. Treinar apenas com um snapshot atual e um status final produziria vazamento ou um dataset sem trajetória pré-churn.

## 7. Contrato de dados e controles de ingestão

Cada execução registrará: identificador da extração, horário, fonte, período coberto, número de linhas, hash, versão de esquema e relatório de qualidade. Mudanças incompatíveis de tipo, remoção de colunas críticas ou timestamps fora da cobertura interromperão o pipeline.

As chaves serão `Subscription ID` para assinatura, `Customer ID` para cliente e `Parent Order ID` para pedido inicial. Os IDs permanecem strings, mesmo quando parecem numéricos. Eles não entram como features; servem para joins, deduplicação, agrupamento e auditoria.

### 7.1. Testes de integridade

| Teste | Regra | Ação em falha |
| --- | --- | --- |
| Chave | `subscription_id` não nulo; unicidade conforme versão/data | Bloquear ou colocar duplicatas em quarentena. |
| Referência | pedidos/tentativas apontam para assinatura existente ou justificativa | Quarentena e relatório de órfãos. |
| Cronologia | `created_at <= start_date`; renovação após início; eventos ordenáveis | Corrigir apenas por regra comprovada; caso contrário, excluir do treino. |
| Futuro | nenhuma feature contém evento após o corte | Bloqueio crítico por vazamento. |
| Rótulo | horizonte completamente observado | Snapshot sem maturidade não entra no treino. |
| Financeiro | totais e componentes reconciliam dentro da tolerância | Sinalizar origem e preservar valores brutos. |
| Domínio | país/UF/status/método pertencem a dicionário ou `unknown` | Mapear categoria nova e alertar drift. |
| Cobertura | datas mínimas/máximas e volumes coerentes com a extração | Bloquear cargas truncadas. |

## 8. Limpeza e tratamento das 70 colunas

### 8.1. Regras universais

Strings terão espaços externos removidos, Unicode normalizado e tokens vazios convertidos em nulo verdadeiro. Nomes serão convertidos para `snake_case` com mapa reversível. Datas serão interpretadas no fuso de negócio, armazenadas em UTC e acompanhadas de validação de coerência. Valores monetários serão armazenados como decimal de duas casas; ponto flutuante não será usado para reconciliação financeira. CEP, telefone, IDs e chaves permanecerão strings para preservar zeros e formatação significativa.

Toda estatística de transformação será ajustada **dentro do treino de cada fold**. Isso inclui medianas, média/desvio, IQR, quantis de clipping, categorias raras e encoders. Nenhum transformador verá validação ou teste durante o ajuste.

### 8.2. Disposição por campo

| Colunas | Tratamento | Destino no modelo |
| --- | --- | --- |
| `Subscription ID`, `Parent Order ID`, `Customer ID`, `Transaction ID`, `Key` | Tipar como string, validar integridade e unicidade. | Excluir como preditores; manter em joins, grupos e auditoria. |
| `Billing Period`, `Billing Interval` | Canonicalizar período; converter intervalo em duração nominal e ciclos/ano. | Features contratuais, se houver variância. |
| `Start Date`, `Created At` | Parse temporal, validar ordem e diferença entre criação/ativação. | Derivar tenure, coorte, dia/hora/canal de entrada. Crucial para `duration`. |
| `Trial End Date`, `Trial Period` | Definir semântica; distinguir ausência de trial de dado faltante. | Flags e duração do trial, somente se conhecidas no corte. |
| `Next Payment Date` | Usar a versão registrada no corte, não o valor atual reescrito. | Dias até pagamento e posição no ciclo. |
| `End Date`, `Cancelled Date`, `Days Between Started And Cancelled` | Validar e usar na construção do desfecho (`duration` e `event`). | **Proibidos como features** do modelo que prevê churn. |
| `Payment Retry Date` | Reconstruir por evento e usar somente se `<= t_c`. | Recência de retry e proximidade, sem resultados futuros. |
| `Suspension Count` | Recalcular cumulativamente até o corte. | Contagem histórica e recência de suspensão. |
| `Requires Manual Renewal` | Converter em booleano, distinguindo nulo de falso. | Feature ou segmento/modelo separado. |
| `Parent Total` | Decimal, validar contra pedido inicial e moeda. | Preço inicial e diferença para valores posteriores. |
| `Renewal Orders Count`, `Renewal Orders Total`, `Renewal Orders Completed Count`, `Renewal Orders Completed Total` | Não confiar em acumulados atuais; recalcular por eventos até `t_c`. | Frequência, valor, taxa de sucesso e recência. |
| `First Renewal Order`, `Last Renewal Order` | Interpretar tipo e origem; preferir datas de eventos normalizados. | Recência e tempo até primeira renovação, somente point-in-time. |
| `Status`, `Last Status Change` | Manter histórico de estados; status terminal posterior forma o alvo. | Estado conhecido no corte e dias desde mudança, quando legítimos. |
| `Currency` | Canonicalizar ISO e validar BRL; converter valores se houver múltiplas moedas. | Excluir se constante; usar categoria se houver variância. |
| `Total`, `Total Shipping`, `Total Discount`, `Cart Tax`, `Shipping Tax`, `Discount Tax`, `Total Tax`, `Total Items`, `Total Fees` | Converter em decimal, diferenciar nulo de zero. | Preço, frete, desconto, impostos, quantidade de itens. |
| `Payment Method`, `Payment Method Title` | Canonicalizar e mapear categorias. | Método de pagamento. |
| `Shipping Method`, `Shipping Method Title` | Canonicalizar e mapear categorias. | Método de envio. |
| `Line Items` | Parse determinístico para produto, peso, formato, quantidade. | Características do produto (ex: tipo de café, moagem, peso). |
| `Coupon Codes`, `Coupon Amounts`, `Fees` | Parse e agregação. | Uso de cupom, valor do desconto. |
| `Billing/Shipping Address City, State, Postcode, Country` | Canonicalizar. | Região geográfica (estado, país). |
| `Company` | Converter em flag B2B. | Indicador de cliente corporativo. |
| `First Name`, `Last Name`, `Address 1`, `Address 2`, `Email`, `Phone`, `Shipping Phone`, `Customer IP` | **Remover da matriz de features**. | PII direta. Derivados (ex: domínio de e-mail) com justificativa. |
| `Created Via`, `Customer User Agent` | Canonicalizar canal, parsear dispositivo/OS/navegador. | Canal de aquisição, tipo de dispositivo. |
| `Customer Note` | Não usar inicialmente. | Texto livre, alto risco de PII e instabilidade. |

## 9. Prevenção de vazamento (Leakage Prevention)

O vazamento será controlado por uma regra simples: **se a informação não existia no sistema no instante do snapshot (****`t_c`****), ela não pode estar em ****`X_i(t_c)`**. A data do evento e, quando necessário, a data de ingestão serão verificadas.

| Campo/situação | Risco | Regra |
| --- | --- | --- |
| `End Date`, `Cancelled Date`, `Days Between Started And Cancelled` | Usados para definir `duration` e `event` do alvo. | **Proibidos como features** se o valor observado for posterior a `t_c`. Apenas o valor conhecido em `t_c` (se a assinatura já churnou) é usado para o alvo. |
| Status final e última mudança posterior ao corte | Informa que o churn já ocorreu. | Reconstruir status vigente no corte (`t_c`). |
| Contagens/totais atuais de renovação | Podem incluir pedidos futuros. | Recalcular em eventos com `event_time <= t_c`. |
| `Last Renewal Order` atual | Pode avançar após o snapshot histórico. | Usar apenas a última renovação anterior ao corte (`t_c`). |
| `Next Payment Date` reescrita | O valor atual pode refletir ciclos futuros. | Usar versão historicamente registrada conhecida em `t_c`. |
| Intervenções de retenção após o corte | Ação é consequência do risco/desfecho. | Excluir como feature; registrar para análise causal. |
| Imputação/encoding global | Estatísticas do teste entram no treino. | Ajustar transformadores exclusivamente no treino de cada fold. |
| Split aleatório | Mistura futuro e passado. | Backtesting temporal com embargo. |

Testes automatizados criarão eventos deliberadamente posteriores ao corte (`t_c`) e confirmarão que nenhuma feature muda. Esse teste point-in-time deverá bloquear a promoção do pipeline se falhar.

## 10. Controles de qualidade automatizados

Bloquear o pipeline quando houver: quebra de chave; timestamps fora da cobertura; feature com timestamp futuro; alteração incompatível de esquema; taxa de duplicação acima do limite; ou divergência material de reconciliação financeira. Alertas não bloqueantes acompanham drift de nulos, cardinalidade, categorias novas, limites e falhas do parser de produto. Para Survival Analysis, a ausência de eventos de churn ou a presença de apenas observações censuradas em um fold de validação/teste pode ser um alerta crítico.

## 11. Ausências

O significado do nulo será documentado por coluna: `not_applicable`, `not_yet_occurred`, `unknown`, `export_omission` ou `true_zero`. Para numéricos, usar mediana do treino por segmento estável ou imputação nativa e adicionar indicador de ausência quando informativo. Para categóricos, usar categoria explícita `missing`. Para datas, nunca inventar uma data; criar indicador e intervalos apenas quando a data existir. Colunas 100% ausentes no treino são removidas daquela versão, mas monitoradas para eventual ativação futura.

Matematicamente, para variável numérica `x_j`, a imputação simples é `x'_ij = x_ij` se observado e `median_train(x_j)` se ausente, acompanhada de `m_ij = 1[x_ij ausente]`. O valor mediano e toda estatística são estimados dentro de cada fold.

## 12. Outliers e transformações

Valores inválidos são tratados por regra de domínio, não por clipping automático. Para distribuições monetárias/contagens assimétricas, avaliar `log1p(x) = log(1+x)` após garantir `x >= 0`. Quando necessário, winsorizar apenas atributos contínuos nos quantis treinados `q_low` e `q_high`: `x_clip = min(max(x,q_low),q_high)`, mantendo uma flag de outlier. Comparar com modelos de árvores, que normalmente exigem menos transformação. Escalonamento para modelos lineares usa `z=(x-median_train)/IQR_train` ou padronização `z=(x-mean_train)/sd_train`.

## 13. Atributos temporais e comportamentais

Para snapshot `t_c`, calcular:

- `tenure_days = t_c - start_date` (tempo de vida da assinatura até o snapshot);

- `days_to_next_payment = next_payment_date_as_known_at_tc - t_c`;

- `days_since_last_status_change = t_c - last_status_change_as_known_at_tc`;

- `days_since_last_successful_renewal = t_c - last_successful_renewal_before_tc`;

- `renewals_30d`, `renewals_90d`, `renewals_lifetime` por contagem de eventos até `t_c`;

- `failed_payments_30d/90d`, `retry_count_30d/90d`, `days_since_last_failure` a partir da tabela de tentativas, com eventos até `t_c`;

- `successful_renewal_rate = completed_renewals / max(eligible_renewals,1)` (calculado até `t_c`);

- `retry_recovery_rate = recovered_failed_cycles / max(failed_cycles,1)` (calculado até `t_c`);

- `avg_paid_value = sum(completed_amounts)/max(completed_renewals,1)` (calculado até `t_c`);

- `value_change_rate = (last_paid_value - previous_paid_value)/max(abs(previous_paid_value),epsilon)` (calculado até `t_c`);

- `shipping_share = total_shipping/max(total,epsilon)` (calculado até `t_c`);

- `discount_share = total_discount/max(gross_value,epsilon)` (calculado até `t_c`);

- `effective_monthly_price = contract_total / billing_interval_in_months`;

- `expected_cycles = floor(tenure_days/nominal_cycle_days)` e `missed_cycle_gap = expected_cycles-completed_renewals`, com cautela para calendários mensais;

- flags de frete grátis, renovação manual, trial, suspensão prévia, pagamento PIX/cartão e dispositivo móvel;

- coorte de início, mês/semana do ano e efeitos sazonais codificados como `sin(2*pi*k/P)` e `cos(2*pi*k/P)` quando apropriado.

## 14. Produtos e logística

De `Line Items`, extrair com parser versionado padrões como `1kg`, `750g`, `2kg`, quantidade após `xN`, variante e moagem. Converter tudo para gramas, calcular `total_grams = unit_grams * quantity`, manter o texto bruto fora da matriz e medir taxa de falha por versão. De frete, derivar `free_shipping`, família do serviço, prazo prometido quando estruturado e custo. Idealmente, integrar eventos de entrega para atrasos e SLA, pois o método selecionado sozinho é um proxy fraco.

## 15. Variáveis adicionais essenciais a solicitar

O esquema atual não mostra o histórico detalhado de tentativas de cobrança, códigos de falha, datas/valores de cada renovação, status ao longo do tempo, reativações, comunicações, tickets/NPS, entregas/atrasos ou campanhas de retenção. Para um modelo acionável, priorizar tabelas `subscription_status_events`, `renewal_orders`, `payment_attempts`, `deliveries`, `customer_service_interactions`, `retention_actions` e `product_plan_history`, todas com timestamps de evento e ingestão.

## 16. Arquitetura de treinamento, validação e decisão para Análise de Sobrevivência

### 16.1. Formulação principal: Análise de Sobrevivência

A formulação principal será a **Análise de Sobrevivência**, estimando a função de risco (`h(t)`) ou a função de sobrevivência (`S(t)`) para cada assinatura. Isso permite prever a probabilidade de churn em qualquer horizonte futuro (`P(T <= t_horizon | X) = 1 - S(t_horizon | X)`) e lida naturalmente com observações censuradas.

### 16.2. Arquitetura lógica

`fontes brutas -> validações de esquema -> eventos tipados -> reconciliação/deduplicação -> snapshots point-in-time (com duration e event) -> splits temporais -> pipeline de pré-processamento por fold -> treino/tuning -> calibração out-of-time -> avaliação de negócio -> registro do modelo -> scoring em lote -> monitoramento de dados, risco e desfecho`.

A matriz de features deve ser reproduzível para qualquer `(subscription_id, snapshot_date)`. O mesmo código cria treino e scoring; não haverá notebooks com transformações exclusivas de produção.

### 16.3. Baselines e candidatos

| Nível | Modelo | Objetivo |
| --- | --- | --- |
| Baseline 0 | Taxa de churn histórica global e por coorte/plano | Detectar se o ML supera prevalência e segmentação simples. |
| Baseline 1 | Regras operacionais, como falha recente e proximidade da renovação | Comparar contra prática atual e validar sinal mínimo. |
| Baseline 2 | **Cox Proportional Hazards (CPH)** | Baseline interpretável e estável para Survival Analysis; exige encoding e escala dentro do pipeline. Assume riscos proporcionais. |
| Candidato principal | **Random Survival Forests (RSF) ou Gradient Boosting Survival (GBS)** | Capturar não linearidades, interações e lidar com censura de forma robusta. |
| Candidatos adicionais | Outros modelos de GBS (ex: `lifelines.CoxPHSurvivalAnalysis`, `skorch.NeuralNetSurvival`) | Verificar robustez e custo; não manter complexidade sem ganho out-of-time. |

Redes neurais para Survival Analysis (ex: DeepSurv) não são prioridade para 70 campos tabulares e histórico provavelmente moderado; só entram com volume, sequências ricas e ganho demonstrado.

### 16.4. Funções matemáticas de treino

Para **Cox Proportional Hazards (CPH)**, a função de risco é modelada como:

`h(t | x_i) = h_0(t) * exp(beta^T x_i)`

Onde `h_0(t)` é a função de risco base e `exp(beta^T x_i)` é o componente que ajusta o risco com base nas features `x_i`. O modelo é treinado para maximizar a log-verossimilhança parcial.

Para **Random Survival Forests (RSF)** e **Gradient Boosting Survival (GBS)**, a função objetivo geralmente envolve a otimização de métricas como a Concordance Index (C-index) ou variantes do Brier Score para dados censurados, ou a minimização de funções de perda específicas para sobrevivência (ex: log-rank loss, negative partial likelihood).

Hiperparâmetros centrais para modelos baseados em árvores: profundidade/número de folhas, learning rate, número de iterações, regularização, subsampling, mínimo por folha e tratamento categórico.

### 16.5. Splits temporais e backtesting

Reservar os meses mais recentes com eventos maduros como teste final intocado. No desenvolvimento, usar folds de origem deslizante/expansiva. Exemplo conceitual:

| Fold | Treino por snapshot | Embargo/maturação | Validação |
| --- | --- | --- | --- |
| 1 | meses 1–6 | `H_max` para eventos e censura | mês 8 |
| 2 | meses 1–7 | mesma regra | mês 9 |
| 3 | meses 1–8 | mesma regra | mês 10 |
| Teste | todo período anterior elegível | mesma regra | últimos 1–3 meses maduros |

O embargo garante que os `duration` e `event` do treino não usem informação que atravessa o início da validação. Quando um cliente possui várias assinaturas/snapshots, a implementação deve evitar memorização: dentro de cada corte, todas as linhas temporalmente contemporâneas do mesmo cliente permanecem juntas; qualquer sobreposição que forneça informação futura é removida. A avaliação principal é sempre em períodos posteriores, nunca em split aleatório.

### 16.6. Tuning sem contaminar o teste

O tuning usa apenas folds temporais internos. A cada trial: ajustar transformadores no treino do fold; transformar treino/validação; treinar; prever; registrar C-index, Brier Score temporal e custo; agregar média e pior fold; penalizar instabilidade. Selecionar um conjunto pequeno de hiperparâmetros por busca aleatória/Bayesiana, com early stopping em validação temporal. O teste final é executado uma única vez após congelamento.

### 16.7. Desbalanceamento

Em Survival Analysis, o desbalanceamento se manifesta na proporção de eventos (churn) versus observações censuradas. Primeiro medir a taxa de eventos por tempo, plano, método e coorte. Priorizar loss padrão, métricas adequadas e threshold/capacidade. Técnicas como `class_weight` ou oversampling são menos diretas em Survival Analysis e devem ser aplicadas com cautela, se aplicáveis, e sempre com recalibração posterior. Nunca balancear validação/teste, que devem manter prevalência real.

### 16.8. Métricas de discriminação e probabilidade para Survival Analysis

| Dimensão | Métrica | Definição/uso |
| --- | --- | --- |
| Discriminação | **Concordance Index (C-index)** | Probabilidade de que, para um par de indivíduos comparáveis, o modelo preveja corretamente qual terá o evento primeiro. Varia de 0 a 1, onde 0.5 é aleatório e 1 é perfeito. |
| Calibração | **Brier Score dependente do tempo** | Extensão do Brier Score para dados censurados, avalia a acurácia das probabilidades de sobrevivência em diferentes pontos no tempo. Menor é melhor. |
| Calibração | **Curvas de calibração dependentes do tempo** | Compara as probabilidades de sobrevivência previstas com as observadas em diferentes horizontes temporais. |
| Operação | **Precision@K, Recall@K, Lift@K (adaptado)** | Medir a faixa que a equipe realmente consegue contatar, adaptado para um horizonte de tempo específico (ex: churn em 30 dias). `Lift@K = precision@K / prevalence`. |
| Negócio | Valor líquido esperado | Incorporar margem em risco, custo, capacidade e efeito causal estimado da ação. |

Reportar intervalos de confiança por bootstrap em blocos de cliente e, quando possível, período; não usar reamostragem linha a linha se houver snapshots correlacionados.

### 16.9. Calibração

Um modelo de Survival Analysis pode ser calibrado para garantir que as probabilidades de sobrevivência (ou risco) sejam bem alinhadas com as frequências observadas. A calibração deve utilizar dados não empregados para ajustar o modelo base, por exemplo predições out-of-fold.

Para CPH, a calibração pode ser avaliada diretamente. Para modelos mais complexos, técnicas como Platt Scaling ou Isotonic Regression podem ser adaptadas para as probabilidades de sobrevivência em horizontes específicos. Avaliar curvas de calibração dependentes do tempo, Brier Score dependente do tempo e outras métricas de calibração. O conjunto de teste final não ajusta calibrador nem threshold.

### 16.10. Limiar de ação e valor esperado

O threshold não será 0,5 por convenção. Se uma intervenção custa `C_i`, a margem preservável em caso de sucesso é `L_i`, e o efeito causal da ação é `u_i = P(retido|ação)-P(retido|sem ação)`, o benefício incremental estimado é:

`EV_i = P(churn em t_horizon | X_i) * u_i * L_i - C_i`

Onde `P(churn em t_horizon | X_i) = 1 - S(t_horizon | X_i)`. Agir quando `EV_i > 0`, sujeito à capacidade. Se `u` e `L` forem constantes, o limiar aproximado é `P(churn em t_horizon | X_i) > C/(uL)`. Enquanto não houver experimento para estimar `u`, usar o modelo apenas para risco, priorizar top-K conforme capacidade e medir campanha com grupo de controle; risco alto não implica, por si só, que o cliente seja persuadível.

### 16.11. Experimento de retenção

Para transformar score em resultado, sortear clientes elegíveis dentro de faixas de risco entre tratamento e controle, estratificando por período/plano. Medir churn, margem e custo incremental. Após volume suficiente, construir modelo de uplift/CATE para estimar `u_i`, evitando oferecer incentivos caros a clientes que permaneceriam sem ação ou que não respondem.

### 16.12. Explicabilidade e governança

Para CPH, fornecer coeficientes e odds ratios após escala/encoding, com cautela causal. Para RSF/GBS, usar importância por permutação no holdout, SHAP local/global e curvas PDP/ALE para variáveis-chave, adaptadas para Survival Analysis. Validar estabilidade de importância entre folds, monotonicidade quando exigida e gerar reason codes entendíveis, nunca expor PII. Explicações representam associações do modelo, não causas.

Comparar desempenho e calibração por plano/produto, método de pagamento, estado/região, tenure, coorte, dispositivo e renovação manual. Proibir atributos sensíveis diretos; para proxies geográficos, medir disparidades, documentar justificativa e considerar exclusão. Criar model card com objetivo, população, dados, limites, métricas, subgrupos, data de validade, responsável e rollback.

## 17. Critérios de promoção do modelo

O candidato só será promovido se superar baselines de forma consistente nos folds e no teste temporal; mantiver calibração aceitável; gerar lift relevante na faixa de capacidade; não depender de PII ou vazamento; apresentar estabilidade por segmento; e atender custo, tempo e reprodutibilidade.

Não será definido antecipadamente um número universal de C-index ou lift. O critério final deverá ser relativo aos baselines, consistente ao longo do tempo e material para a operação. A aprovação será conjunta entre dados, negócio e responsável por privacidade/governança.

## 18. Implantação e scoring

A implantação inicial será em lote. Um job diário ou semanal carregará assinaturas elegíveis, reconstruirá features point-in-time com o mesmo código do treino, aplicará modelo e calibrador, e gravará a fila priorizada.

| Campo de saída | Finalidade |
| --- | --- |
| `subscription_id`, `customer_id` | Vincular score à operação sem entrar no modelo. |
| `snapshot_date`, `feature_timestamp` | Provar a data da informação usada. |
| `model_version`, `feature_version` | Reprodutibilidade e rollback. |
| `raw_hazard_function`, `calibrated_survival_function` | Auditoria da calibração e risco. |
| `probability_churn_30d`, `probability_churn_60d` | Probabilidades para horizontes operacionais. |
| `priority_rank`, `decision`, `threshold_version` | Aplicação operacional. |
| `reason_codes` | Explicação controlada. |
| `scored_at`, `pipeline_run_id` | Linhagem e suporte. |

Se o pipeline de dados falhar, o sistema não deverá gerar scores parciais silenciosos. A operação utilizará o último lote válido ou fallback de regras, com indicação explícita de versão e idade.

## 19. Monitoramento

O monitoramento será separado em qualidade de dados, drift, desempenho e impacto.

| Camada | Indicadores | Gatilho de ação |
| --- | --- | --- |
| Pipeline | atraso, volume, cobertura, erros de join e parser | Falha crítica bloqueia scoring. |
| Features | nulos, categorias novas, limites, cardinalidade e distribuição | Investigar mudança de fonte/processo. |
| Scores | média, quantis, faixa top-K e proporção acionada | Recalibrar/investigar mudança populacional. |
| Drift | PSI, Jensen-Shannon/KS e comparação por período | Analisar causa; não usar limites universais sem contexto. |
| Performance madura | C-index, Brier Score dependente do tempo, curvas de calibração, lift@K | Recalibração ou retreino conforme tipo de queda. |
| Negócio | churn incremental, margem, custo, ROI e opt-out | Ajustar política de ação e experimento. |
| Subgrupos | métricas por plano, tenure, pagamento, região e dispositivo | Revisar features, thresholds e cobertura. |

O Population Stability Index poderá ser calculado por bins com suavização:

`PSI = sum_b (actual_b - expected_b) * ln(actual_b/expected_b)`.

O PSI será um alerta, não uma prova automática de degradação. Quando os rótulos amadurecerem, a decisão será baseada principalmente em calibração, ranking e impacto econômico. Champion/challenger e rollback serão mantidos; retreino ocorrerá por gatilho de mudança ou degradação, além de uma revisão periódica.

## 20. Testes e reprodutibilidade

O código será versionado com ambiente, dependências e sementes. O artefato incluirá pipeline de transformação, modelo, calibrador e metadados. Notebooks poderão existir para exploração, mas nenhuma transformação essencial ficará exclusiva neles.

| Tipo de teste | Cobertura |
| --- | --- |
| Unitário | Parsers de datas/produtos, fórmulas de janelas, taxas, valores e alvo de sobrevivência. |
| Point-in-time | Eventos posteriores ao corte não alteram features. |
| Integração | Da extração ao snapshot, com chaves, versões e reconciliação. |
| Paridade | O mesmo registro recebe a mesma transformação em treino e scoring. |
| Regressão | Mudanças de código não alteram volume/distribuição sem explicação. |
| Schema | Tipos, obrigatoriedade, domínios e compatibilidade de versão. |
| Modelo | Artefato carrega, prevê risco/sobrevivência e reproduz métricas esperadas. |
| Operacional | Falha, timeout, retry, idempotência e rollback do lote. |

## 21. Critérios de promoção do modelo

O candidato só será promovido se superar baselines de forma consistente nos folds e no teste temporal; mantiver calibração aceitável; gerar lift relevante na faixa de capacidade; não depender de PII ou vazamento; apresentar estabilidade por segmento; e atender custo, tempo e reprodutibilidade.

Não será definido antecipadamente um número universal de C-index ou lift. O critério final deverá ser relativo aos baselines, consistente ao longo do tempo e material para a operação. A aprovação será conjunta entre dados, negócio e responsável por privacidade/governança.

## 22. Plano de execução

O cronograma abaixo pressupõe acesso às tabelas históricas e disponibilidade dos responsáveis. A duração típica é de 8 a 12 semanas; ausência de histórico pode adicionar um período de coleta antes do treinamento.

| Fase | Duração estimada | Entregáveis | Critério de aceite |
| --- | --- | --- | --- |
| 0. Alinhamento | 2–3 dias | Definição de churn, ação, `G`, `R`, população e capacidade | Documento aprovado por negócio e dados. |
| 1. Inventário e extração | 1 semana | Mapa de fontes, chaves, cobertura, dicionário e carga raw | Histórico inclui ativos, churns e eventos necessários. |
| 2. Auditoria integral | 1 semana | Perfil de qualidade, duplicatas, nulos, cronologia e reconciliação | Problemas críticos classificados e plano de correção. |
| 3. Eventos e alvo de sobrevivência | 1–2 semanas | Tabelas normalizadas, taxonomia e testes de `duration`/`event` | Amostra manual de rótulos revisada; maturidade comprovada. |
| 4. Snapshots/features | 1–2 semanas | Dataset point-in-time, catálogo e testes de vazamento | Reexecução reproduz dataset; evento futuro não altera feature. |
| 5. EDA temporal | 3–5 dias | Prevalência de eventos, coortes, segmentos e estabilidade | Splits e baselines aprovados. |
| 6. Modelagem de sobrevivência | 1–2 semanas | Baselines (CPH), candidatos (RSF/GBS), tuning e backtests | Ganho consistente e sem contaminação do teste. |
| 7. Calibração/decisão | 3–5 dias | Calibrador, curvas de sobrevivência, top-K e simulação econômica | Probabilidades e capacidade operacional validadas. |
| 8. Governança | 3–5 dias | Model card, subgrupos, PII, reason codes e aprovação | Uso, limites e responsáveis formalizados. |
| 9. Produção | 1–2 semanas | Job de scoring, registro, fila, alertas e rollback | Paridade treino-produção e testes operacionais aprovados. |
| 10. Piloto causal | 1–3 ciclos | Campanha randomizada e análise incremental | Impacto, custo e margem estimados com controle. |
| 11. Operação contínua | recorrente | Dashboard, revisão, recalibração/retreino | SLAs, métricas maduras e processo de resposta ativos. |

## 23. Papéis e responsabilidades

| Papel | Responsabilidades |
| --- | --- |
| Dono de negócio | Definir churn, ação, custo, capacidade, tolerância e sucesso econômico. |
| Dono dos dados | Garantir acesso, semântica, qualidade, histórico e correções de origem. |
| Engenharia de dados | Ingestão, camadas, eventos, snapshots, testes e observabilidade. |
| Ciência de dados | EDA, alvo de sobrevivência, features, modelos, calibração, métricas e model card. |
| Engenharia/MLOps | Registro, scoring, deploy, rollback, segurança e monitoramento. |
| CRM/Retenção | Operacionalizar fila, registrar tratamento, custo e desfecho. |
| Privacidade/Governança | Revisar PII, minimização, acesso, retenção e uso por subgrupos. |

## 24. Decisões que precisam ser fechadas antes do código de treinamento

| Pergunta | Por que é necessária |
| --- | --- |
| Quais status e motivos significam churn real? | Determina o `event` e evita misturar eventos administrativos. |
| Quantos dias de atraso ainda são recuperáveis? | Define `G` e churn involuntário. |
| Reativação rápida cancela o churn? | Define `R` e estabilidade do desfecho. |
| Quando a equipe consegue agir? | Define snapshot e antecedência. |
| Qual a capacidade semanal e o custo por contato/oferta? | Define top-K e decisão econômica. |
| Há histórico de eventos ou apenas estado atual? | Determina viabilidade de construção point-in-time. |
| Existem múltiplas assinaturas por cliente? | Define agrupamento e unidade operacional. |
| Quais exclusões administrativas/fraudes/migrações existem? | Evita rótulos incorretos. |
| Quais campanhas passadas tiveram controle? | Determina se já é possível estimar uplift. |
| Qual margem e horizonte financeiro por assinatura? | Permite priorização por valor, não somente risco. |

## 25. Ordem prática recomendada

A primeira entrega não deve ser o modelo. Deve ser um **dataset rotulado e reproduzível**, acompanhado de uma auditoria manual de casos. Em seguida, um modelo de Cox Proportional Hazards ou uma baseline simples estabelecem o baseline. Somente depois entram modelos mais complexos, a calibração e a escolha econômica. Essa ordem reduz o risco de investir tempo em otimização sobre rótulos errados ou features com vazamento.

A amostra recebida já evidencia o ponto mais importante: diversos campos de cancelamento e renovação existem, mas estão vazios por serem assinaturas recentes. Na base histórica, esses mesmos campos provavelmente serão altamente preditivos justamente porque descrevem eventos posteriores. Portanto, o projeto deve priorizar a reconstrução por eventos e datas de corte antes de qualquer treinamento.

## 26. Resultado esperado ao fim do projeto

Ao final, o clube terá: um contrato de dados; tabelas históricas normalizadas; definição versionada de churn (`duration` e `event`); dataset point-in-time; pipeline reproduzível de limpeza e features; baselines; modelo campeão de sobrevivência calibrado; backtesting temporal; métricas técnicas, econômicas e por segmento; model card; scoring em lote; fila priorizada; monitoramento; rollback; e desenho experimental para demonstrar retenção incremental.

Esse conjunto permite responder não apenas **quem tem maior risco**, mas também se as probabilidades são confiáveis, se a fila cabe na operação, quais sinais sustentam a priorização e se a campanha realmente reduz churn com retorno econômico.

## Referências

[1]: https://scikit-learn.org/stable/modules/calibration.html "Scikit-learn — Probability calibration"

[2]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html "Scikit-learn — TimeSeriesSplit"

[3]: https://scikit-learn.org/stable/modules/model_evaluation.html "Scikit-learn — Metrics and scoring: quantifying the quality of predictions"

[4]: https://lifelines.readthedocs.io/en/latest/Quickstart.html "Lifelines — Quickstart (Survival Analysis in Python )"

[5]: https://scikit-survival.readthedocs.io/en/stable/ "scikit-survival — Survival Analysis in Python"