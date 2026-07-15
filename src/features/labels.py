import pandas as pd
import numpy as np
import logging
from typing import Iterable


class SurvivalTargetGenerator:
    """
    Constrói o alvo de Análise de Sobrevivência (`duration`, `event`) por data de corte t_c,
    conforme phase2_target_definition.md. Toda a informação usada é truncada em t_c: nenhum
    evento posterior ao corte influencia o resultado.
    """

    def __init__(
        self,
        valid_churn_statuses: Iterable[str] = ("cancelled", "on-hold", "pending-cancel"),
        reactivation_days: int = 30,
    ):
        self.valid_churn_statuses = set(valid_churn_statuses)
        self.R = reactivation_days
        self.logger = logging.getLogger(__name__)

    def _detect_reactivations(self, df: pd.DataFrame) -> pd.Series:
        """
        Para cada cliente, marca assinaturas encerradas cuja saída foi seguida por uma nova
        assinatura do mesmo cliente dentro da janela de reativação R. Essas saídas são
        reclassificadas como censura, não como churn definitivo.
        """
        df_sorted = df.sort_values(["customer_id", "start_date"])
        next_start = df_sorted.groupby("customer_id")["start_date"].shift(-1)
        gap_days = (next_start - df_sorted["end_date"]).dt.days

        reactivated = gap_days.between(0, self.R)
        return reactivated.reindex(df.index).fillna(False)

    def generate_targets(
        self, df_subscriptions: pd.DataFrame, snapshot_date: pd.Timestamp
    ) -> pd.DataFrame:
        """
        Calcula duration/event por assinatura elegível (start_date <= t_c), truncando toda
        a informação em snapshot_date.
        """
        df = df_subscriptions.copy()
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
        df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce")

        eligible = df["start_date"].notna() & (df["start_date"] <= snapshot_date)
        df = df.loc[eligible].copy()

        reactivated = self._detect_reactivations(df)

        resolved_by_tc = df["end_date"].notna() & (df["end_date"] <= snapshot_date)
        is_valid_churn_status = df["status"].isin(self.valid_churn_statuses)
        churn_confirmed = resolved_by_tc & is_valid_churn_status & ~reactivated

        duration_resolved = (df["end_date"] - df["start_date"]).dt.days
        duration_ongoing = (snapshot_date - df["start_date"]).dt.days

        df["event"] = churn_confirmed.astype(int)
        df["duration"] = np.where(resolved_by_tc, duration_resolved, duration_ongoing)
        df["snapshot_date"] = snapshot_date
        # Marca qualquer assinatura com desfecho permanentemente determinado em t_c -
        # churn confirmado OU censura definitiva (reativação, encerramento administrativo).
        # Diferente de "event", cobre também os casos censurados-para-sempre: sem essa
        # distinção, uma assinatura reativada em 2020 reaparece em TODO snapshot mensal de
        # 2025 com duration congelada (a mesma desde 2020) enquanto suas outras features
        # point-in-time continuam avançando - linhas ruidosas e inconsistentes. Ver
        # main.py:_drop_snapshots_after_resolution.
        df["resolved"] = resolved_by_tc

        n_events = int(df["event"].sum())
        self.logger.info(
            f"[{snapshot_date.date()}] Elegíveis: {len(df)} | Eventos (churn): {n_events} | "
            f"Censurados: {len(df) - n_events} | Reativações detectadas: {int(reactivated.sum())}"
        )

        return df[["subscription_id", "customer_id", "snapshot_date", "duration", "event", "resolved"]]
