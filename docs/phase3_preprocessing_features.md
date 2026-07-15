# 3. Limpeza, transformação e engenharia de atributos para Análise de Sobrevivência

## Contrato de entrada e camadas

A construção deve separar `raw` imutável, `staging` tipado, `curated` deduplicado e reconciliado, `feature_snapshot` point-in-time e `model_matrix`. Toda execução registra data de extração, período coberto, contagem de linhas, hash do arquivo, versão do esquema, versão do código e relatório de qualidade. Para Análise de Sobrevivência, a camada `feature_snapshot` e `model_matrix` incluirá as variáveis `duration` e `event` para cada observação.

## Chaves e granularidade

`Subscription ID` será a chave da assinatura; `Customer ID` identifica o cliente; `Parent Order ID` vincula o pedido inicial. Nenhuma dessas chaves entra diretamente como preditor. Elas servem para joins, deduplicação, agrupamento e separação de clientes. Uma linha por assinatura no arquivo atual não é suficiente para comportamento temporal; é necessário anexar tabelas/eventos de pedidos de renovação, tentativas de pagamento e histórico de status.

## Regras universais de normalização

1. Remover espaços externos, converter strings vazias e tokens `null/none/nan/n/a` em nulo verdadeiro, preservar o valor bruto em camada anterior.

1. Padronizar nomes de colunas para `snake_case` e manter mapa reversível de origem.

1. Datas: parse estrito em timezone definido pelo negócio, preferencialmente `America/Sao_Paulo`, armazenadas em UTC e apresentadas no fuso local. Rejeitar datas impossíveis e sinalizar datas futuras em relação à extração.

1. Valores monetários: `decimal(18,2)` em BRL; nunca usar ponto flutuante para reconciliação financeira. Validar moeda e relações contábeis.

1. Telefones, CEPs, IDs e chaves permanecem strings; zeros à esquerda são significativos.

1. Categorias: trim, Unicode NFC, versão canônica em minúsculas sem destruir a coluna original; criar dicionários para cidades, estados, países, métodos e status.

1. O ajuste de imputadores, limites, categorias raras e encoders ocorre exclusivamente no treino de cada fold.

## Tratamento por grupo de colunas

| Grupo | Colunas observadas | Tratamento e uso |
| --- | --- | --- |
| Identificadores | Subscription ID, Parent Order ID, Customer ID, Transaction ID, Key | Validar unicidade/referência; usar somente em joins, grupos e auditoria; excluir da matriz. Transaction ID e Key podem indicar presença, mas o valor em si não é atributo. |
| Ciclo contratual | Billing Period, Billing Interval, Start Date, Trial End Date, Next Payment Date, End Date, Cancelled Date, Days Between Started And Cancelled, Payment Retry Date, Trial Period, Suspension Count, Requires Manual Renewal, Status, Last Status Change | Tipar e validar cronologia. `Start Date` é crucial para `duration`. `End Date` e `Cancelled Date` são usadas para definir o `event` e `duration` do alvo de sobrevivência. `Next Payment Date` e `Payment Retry Date` são features temporais. Todas as features devem usar apenas valores conhecidos no corte. |
| Renovação e receita histórica | Parent Total, Renewal Orders Count, Renewal Orders Total, Renewal Orders Completed Count, Renewal Orders Completed Total, First Renewal Order, Last Renewal Order | Reconstruir point-in-time a partir de eventos até o corte. Agregados do export atual podem conter futuro e não devem ser usados sem versionamento histórico. |
| Valores do pedido | Currency, Total, Total Shipping, Total Discount, Cart Tax, Shipping Tax, Discount Tax, Total Tax, Total Items, Total Fees | Converter em decimais/números, reconciliar, diferenciar nulo de zero, criar proporções e indicadores. Constantes/sem variância são removidas no fold de treino. |
| Cobrança e entrega | Payment Method, Payment Method Title, Shipping Method, Shipping Method Title | Consolidar código e título; mapear categorias; extrair frete grátis, modalidade/prazo e método de pagamento. Categorias raras viram `other` ou são tratadas nativamente pelo modelo. |
| Produto | Line Items | Parse determinístico para produto, peso/gramatura, formato (grãos/moído quando disponível), quantidade, número de SKUs, peso total e plano. Manter flag `parse_failed`. |
| Promoções | Coupon Codes, Coupon Amounts, Fees | Explodir listas se necessário, calcular quantidade de cupons, desconto absoluto/relativo, tipo de cupom; nulo não equivale automaticamente a zero sem confirmar semântica do export. |
| Endereço | Billing/Shipping Address City, State, Postcode, Country e Company | Canonicalizar localidade. Usar estado/região, distância/faixa logística ou CEP truncado somente se houver justificativa operacional, controles de privacidade e análise por subgrupos. Company vira indicador B2B; não usar endereço completo. |
| PII direta | First Name, Last Name, Address 1, Address 2, Email, Phone, Shipping Phone, Customer IP | Remover da matriz e restringir acesso. Podem gerar apenas sinais não identificadores claramente justificados, como `email_domain_group`, `phone_present` ou correspondência billing/shipping; preferir não persistir derivados desnecessários. IP completo é descartado. |
| Aquisição/dispositivo | Created Via, Created At, Customer User Agent | Canonicalizar canal; derivar hora/dia do cadastro e parsear família de dispositivo, sistema operacional, navegador e mobile/desktop. Não usar a string bruta de user-agent. |
| Texto livre | Customer Note | Não usar inicialmente por risco de PII e instabilidade. Se houver valor comprovado, aplicar redação de PII, vocabulário ajustado no treino e revisão de governança. |

## Regras de consistência temporal

Validar, quando aplicável: `created_at <= start_date`; `start_date <= next_payment_date`; `start_date <= cancelled_date` (se `cancelled_date` existir); `last_status_change >= start_date`; `first_renewal <= last_renewal`; datas de renovação dentro da vida observada; e `days_between_started_and_cancelled` igual à diferença calculada, dentro da convenção de arredondamento. Violações são classificadas como corrigíveis, quarentena ou exclusão.

## Deduplicação e reconciliação

A deduplicação ocorre em três níveis. Duplicatas exatas são removidas conservando linhagem. Para múltiplas linhas do mesmo `Subscription ID`, selecionar a versão válida por `updated_at`/extração e manter histórico; sem timestamp confiável, colocar em quarentena. Para múltiplas assinaturas do mesmo cliente, preservar todas, mas impedir que snapshots do mesmo cliente atravessem treino e validação quando houver sobreposição temporal ou risco de memorização.

## Ausências

O significado do nulo será documentado por coluna: `not_applicable`, `not_yet_occurred`, `unknown`, `export_omission` ou `true_zero`. Para numéricos, usar mediana do treino por segmento estável ou imputação nativa e adicionar indicador de ausência quando informativo. Para categóricos, usar categoria explícita `missing`. Para datas, nunca inventar uma data; criar indicador e intervalos apenas quando a data existir. Colunas 100% ausentes no treino são removidas daquela versão, mas monitoradas para eventual ativação futura.

Matematicamente, para variável numérica `x_j`, a imputação simples é `x'_ij = x_ij` se observado e `median_train(x_j)` se ausente, acompanhada de `m_ij = 1[x_ij ausente]`. O valor mediano e toda estatística são estimados dentro de cada fold.

## Outliers e transformações

Valores inválidos são tratados por regra de domínio, não por clipping automático. Para distribuições monetárias/contagens assimétricas, avaliar `log1p(x) = log(1+x)` após garantir `x >= 0`. Quando necessário, winsorizar apenas atributos contínuos nos quantis treinados `q_low` e `q_high`: `x_clip = min(max(x,q_low),q_high)`, mantendo uma flag de outlier. Comparar com modelos de árvores, que normalmente exigem menos transformação. Escalonamento para modelos lineares usa `z=(x-median_train)/IQR_train` ou padronização `z=(x-mean_train)/sd_train`.

## Atributos temporais e comportamentais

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

## Produtos e logística

De `Line Items`, extrair com parser versionado padrões como `1kg`, `750g`, `2kg`, quantidade após `xN`, variante e moagem. Converter tudo para gramas, calcular `total_grams = unit_grams * quantity`, manter o texto bruto fora da matriz e medir taxa de falha por versão. De frete, derivar `free_shipping`, família do serviço, prazo prometido quando estruturado e custo. Idealmente, integrar eventos de entrega para atrasos e SLA, pois o método selecionado sozinho é um proxy fraco.

## Variáveis adicionais essenciais a solicitar

O esquema atual não mostra o histórico detalhado de tentativas de cobrança, códigos de falha, datas/valores de cada renovação, status ao longo do tempo, reativações, comunicações, tickets/NPS, entregas/atrasos ou campanhas de retenção. Para um modelo acionável, priorizar tabelas `subscription_status_events`, `renewal_orders`, `payment_attempts`, `deliveries`, `customer_service_interactions`, `retention_actions` e `product_plan_history`, todas com timestamps de evento e ingestão.

## Prevenção de vazamento (Leakage Prevention)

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

## Controles de qualidade automatizados

Bloquear o pipeline quando houver: quebra de chave; timestamps fora da cobertura; rótulo sem maturidade (para o caso de classificação binária, se ainda for usado); feature com timestamp futuro; alteração incompatível de esquema; taxa de duplicação acima do limite; classe positiva ausente em um split; ou divergência material de reconciliação financeira. Alertas não bloqueantes acompanham drift de nulos, cardinalidade, categorias novas, limites e falhas do parser de produto. Para Survival Analysis, a ausência de eventos de churn ou a presença de apenas observações censuradas em um fold de validação/teste pode ser um alerta crítico.