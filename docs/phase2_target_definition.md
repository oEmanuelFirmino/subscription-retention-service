# 2. Definição formal do problema de sobrevivência: tempo até o evento, censura e risco (Hazard)

O objetivo de negócio é prever a probabilidade de uma assinatura cancelar antes da próxima renovação. Este problema é naturalmente modelado como **Análise de Sobrevivência (Survival Analysis)**, que estima o tempo até a ocorrência de um evento (churn) e lida com observações censuradas (assinaturas que ainda não churnaram).

## 2.1. Elementos da Análise de Sobrevivência

### 2.1.1. Tempo até o Evento (`T`)

Para cada assinatura `i`, o tempo até o evento (`T_i`) é a duração desde o início da assinatura (ou uma data de referência) até a ocorrência do churn. Se a assinatura ainda estiver ativa, `T_i` é o tempo de observação atual.

### 2.1.2. Evento (`E`)

O evento de interesse é o churn. Para cada assinatura `i`, `E_i` é uma variável binária que indica se o evento de churn foi observado (`E_i = 1`) ou se a observação foi censurada (`E_i = 0`).

### 2.1.3. Censura

A censura ocorre quando o evento de churn não é observado para uma assinatura durante o período de estudo. Isso pode acontecer por:

- **Censura à direita:** A assinatura ainda está ativa no final do período de observação ou foi desativada por um motivo que não é churn (ex: migração, fusão de contas). Este é o tipo mais comum em churn de assinaturas.

- **Censura à esquerda:** O início da assinatura ocorreu antes do início do período de observação, e o tempo exato de início não é conhecido.

- **Censura por intervalo:** O evento ocorreu em algum momento dentro de um intervalo, mas a data exata é desconhecida.

No contexto de churn, focaremos principalmente na **censura à direita**. Assinaturas ativas no momento do snapshot são consideradas censuradas.

### 2.1.4. Função de Sobrevivência (`S(t)`)

A função de sobrevivência `S(t)` representa a probabilidade de uma assinatura sobreviver (não churnar) além de um tempo `t`. Ou seja, `S(t) = P(T > t)`.

### 2.1.5. Função de Risco (Hazard Function, `h(t)`)

A função de risco `h(t)` representa a taxa instantânea de churn em um tempo `t`, dado que a assinatura sobreviveu até `t`. É a probabilidade condicional de churn em um pequeno intervalo de tempo `dt`, dado que a assinatura não churnou antes de `t`:

`h(t) = lim (dt -> 0) P(t <= T < t + dt | T >= t) / dt`

Modelos de Survival Analysis estimam diretamente `h(t)` ou `S(t)`.

## 2.2. Definição do Alvo para Análise de Sobrevivência

Para cada assinatura `i` e uma data de corte `t_c` (data do snapshot para features):

- **Tempo de Observação (****`duration_i`****):** Será o tempo decorrido desde o `start_date_i` até a `end_date_i` (se churnou) ou até a `t_c` (se censurado). Se a assinatura foi iniciada após `t_c`, ela não será incluída no snapshot.

- **Status do Evento (****`event_i`****):** Será `1` se a assinatura `i` churnou (i.e., `end_date_i` é uma data de churn válida e `end_date_i <= t_c`); será `0` se a assinatura `i` ainda estava ativa ou foi desativada por um motivo não-churn (`end_date_i > t_c` ou `end_date_i` é nula ou o motivo não é churn).
  - **Churn Válido:** Cancelamento voluntário confirmado, expiração definitiva ou falha de renovação não recuperada. Eventos administrativos, fraude, migração técnica ou status ambíguo serão tratados como censura ou exclusão, não como churn.
  - **Reativações:** Uma reativação rápida após um cancelamento pode ser tratada como não-churn, dependendo da política de negócio. Se `end_date_i` é seguida por uma `start_date_i'` dentro de um período `R`, o evento `E_i` pode ser reclassificado como `0` (censurado) ou a assinatura `i` pode ser tratada como uma nova assinatura `i'` a partir de `start_date_i'`.

O dataset para treinamento de modelos de sobrevivência terá, no mínimo, as colunas `duration_i` e `event_i` para cada observação, além das features `X_i(t_c)`.

## 2.3. População Elegível e Snapshots

- **População:** Assinaturas ativas e observáveis na data de corte `t_c`. Assinaturas em `trial` ou `pending` podem ser incluídas se o modelo for projetado para prever churn desde o início do ciclo de vida, ou excluídas se o foco for churn de assinaturas já estabelecidas.

- **Snapshots:** Serão gerados snapshots point-in-time, onde as features `X_i(t_c)` refletem apenas informações disponíveis até a data de corte `t_c`. O `duration_i` e `event_i` também serão calculados com base em eventos até `t_c`.
  - Para assinaturas que churnaram antes de `t_c`, `duration_i` será `end_date_i - start_date_i` e `event_i = 1`.
  - Para assinaturas ativas em `t_c`, `duration_i` será `t_c - start_date_i` e `event_i = 0`.

Essa abordagem garante que o modelo não veja informações futuras e que a censura seja tratada corretamente.