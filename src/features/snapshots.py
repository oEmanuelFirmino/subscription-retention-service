import pandas as pd
import numpy as np
import logging
from typing import List

# billing_period normalizado -> quantos meses representa 1 unidade de billing_interval
MONTHS_BY_BILLING_PERIOD = {
    "day": 1 / 30,
    "days": 1 / 30,
    "week": 0.25,
    "weeks": 0.25,
    "month": 1.0,
    "months": 1.0,
    "year": 12.0,
    "years": 12.0,
}

# Colunas incluidas na model_matrix. Todas sao derivadas de atributos
# contratuais/estaticos da assinatura (conhecidos desde start_date) ou de
# colunas explicitamente truncadas em t_c - nenhuma delas depende de
# agregados cumulativos "correntes" (ver docstring da classe).
SNAPSHOT_FEATURE_COLUMNS = [
    "subscription_id",
    "customer_id",
    "snapshot_date",
    "tenure_days",
    "billing_interval_months",
    "effective_monthly_price",
    "is_trial",
    "requires_manual_renewal_flag",
    "is_b2b",
    "free_shipping_flag",
    "shipping_share",
    "discount_share",
    "days_since_last_status_change",
    "start_seasonality_sin",
    "start_seasonality_cos",
    "payment_method",
    "billing_period",
]


class TemporalSnapshotEngine:
    """
    Constroi a matriz de features point-in-time X_i(t_c) a partir da tabela de
    assinaturas (uma linha por assinatura, com atributos de estado atual).

    Regra de ouro (phase3_preprocessing_features.md): apenas informacao que ja
    existia no sistema em t_c pode entrar na feature. A base atual so
    disponibiliza o estado CORRENTE da assinatura (nao um log de eventos
    historizado), entao agregados cumulativos como contagem/valor de
    renovacoes, suspension_count e next_payment_date NAO sao usados aqui: o
    valor "atual" dessas colunas pode ja refletir ciclos posteriores a t_c, e
    usa-los produziria vazamento silencioso. Essas features ficam bloqueadas
    ate existir uma tabela de eventos versionada (renewal_orders,
    payment_attempts, subscription_status_events - ver planning.md secao 6).
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def _apply_temporal_embargo(
        self, df_events: pd.DataFrame, snapshot_date: pd.Timestamp
    ) -> pd.DataFrame:
        """
        Utilitario generico para tabelas de EVENTOS (ex: payment_attempts,
        renewal_orders, subscription_status_events) com uma coluna event_time.
        Remove qualquer linha posterior a t_c. Pronto para quando essas fontes
        historizadas existirem na base; hoje nenhum caller as possui.
        """
        mask_past_events = df_events["event_time"] <= snapshot_date
        return df_events.loc[mask_past_events].copy()

    def _neutralize_future_subscription_state(
        self, df: pd.DataFrame, snapshot_date: pd.Timestamp
    ) -> pd.DataFrame:
        """
        A tabela de assinaturas tem uma linha por assinatura com o estado
        CORRENTE, nao historizado. Neutraliza colunas de estado que podem ter
        sido reescritas apos t_c (ex: last_status_change de uma mudanca
        futura), transformando-as em ausencia em vez de vazamento.
        """
        df = df.copy()
        future_status_change = df["last_status_change"] > snapshot_date
        df.loc[future_status_change, "last_status_change"] = pd.NaT
        return df

    def _billing_interval_months(self, df: pd.DataFrame) -> pd.Series:
        period = df["billing_period"].astype(str).str.lower().str.strip()
        interval = pd.to_numeric(df["billing_interval"], errors="coerce").fillna(1)
        months_per_unit = period.map(MONTHS_BY_BILLING_PERIOD)
        return interval * months_per_unit

    def _calculate_snapshot_features(
        self, df_t: pd.DataFrame, snapshot_date: pd.Timestamp
    ) -> pd.DataFrame:
        """
        Calcula as features point-in-time seguras para uma unica data de corte,
        assumindo que df_t ja foi filtrado por elegibilidade e embargado.
        """
        df_t = df_t.copy()
        df_t["snapshot_date"] = snapshot_date
        df_t["tenure_days"] = (snapshot_date - df_t["start_date"]).dt.days

        df_t["billing_interval_months"] = self._billing_interval_months(df_t)
        parent_total = pd.to_numeric(df_t["parent_total"], errors="coerce")
        df_t["effective_monthly_price"] = parent_total / df_t[
            "billing_interval_months"
        ].replace(0, np.nan)

        df_t["is_trial"] = df_t["trial_end_date"].notna() | df_t["trial_period"].notna()

        manual_renewal_raw = df_t["requires_manual_renewal"].astype(str).str.lower()
        df_t["requires_manual_renewal_flag"] = manual_renewal_raw.isin(
            ["1", "true", "yes", "sim", "y"]
        )

        company = df_t.get("billing_address_company")
        df_t["is_b2b"] = company.notna() & (company.astype(str).str.strip() != "")

        total = pd.to_numeric(df_t["total"], errors="coerce")
        total_shipping = pd.to_numeric(df_t["total_shipping"], errors="coerce")
        total_discount = pd.to_numeric(df_t["total_discount"], errors="coerce")

        df_t["free_shipping_flag"] = total_shipping.fillna(0) == 0
        df_t["shipping_share"] = total_shipping / total.replace(0, np.nan)
        df_t["discount_share"] = total_discount / total.replace(0, np.nan)

        known_status_change = df_t["last_status_change"].notna()
        df_t["days_since_last_status_change"] = np.where(
            known_status_change,
            (snapshot_date - df_t["last_status_change"]).dt.days,
            np.nan,
        )

        start_doy = df_t["start_date"].dt.dayofyear
        df_t["start_seasonality_sin"] = np.sin(2 * np.pi * start_doy / 365.25)
        df_t["start_seasonality_cos"] = np.cos(2 * np.pi * start_doy / 365.25)

        return df_t

    def build_snapshot_matrix(
        self, df_subscriptions: pd.DataFrame, snapshot_dates: List[pd.Timestamp]
    ) -> pd.DataFrame:
        """
        Constroe a model_matrix iterando de maneira controlada pelas datas de corte t.
        """
        date_cols = ["start_date", "trial_end_date", "last_status_change"]
        df_base = df_subscriptions.copy()
        for col in date_cols:
            df_base[col] = pd.to_datetime(df_base[col], errors="coerce")

        snapshots = []
        for t in snapshot_dates:
            self.logger.info(f"Construindo features para a data de corte: {t}")

            eligible = df_base["start_date"].notna() & (df_base["start_date"] <= t)
            df_t = df_base.loc[eligible]
            df_t = self._neutralize_future_subscription_state(df_t, t)
            df_t = self._calculate_snapshot_features(df_t, t)

            snapshots.append(df_t[SNAPSHOT_FEATURE_COLUMNS])

        return pd.concat(snapshots, ignore_index=True)
