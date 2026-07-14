import pandas as pd
import numpy as np
import logging
from typing import List

class TemporalSnapshotEngine:
    def __init__(self, target_horizon_days: int = 30, tolerance_days: int = 7):
        self.horizon = target_horizon_days
        self.tolerance = tolerance_days
        self.logger = logging.getLogger(__name__)

    def _apply_temporal_embargo(self, df_events: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
        """
        Garante que NENHUM evento futuro vaze para o cálculo das features.
        Aplica a Regra de Ouro com complexidade linear O(N) de filtragem.
        """
        mask_past_events = df_events['event_time'] <= snapshot_date
        df_valid_history = df_events.loc[mask_past_events].copy()
        
        return df_valid_history

    def _calculate_recency_features(self, df_history: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
        """
        Calcula variáveis comportamentais baseadas no histórico point-in-time até t.
        """
        df_success = df_history[df_history['status'] == 'completed']
        
        last_success = df_success.groupby('subscription_id')['event_time'].max().reset_index()
        last_success.rename(columns={'event_time': 'last_successful_renewal'}, inplace=True)
        
        last_success['days_since_last_successful_renewal'] = (snapshot_date - last_success['last_successful_renewal']).dt.days
        
        return last_success

    def build_snapshot_matrix(self, df_curated: pd.DataFrame, snapshot_dates: List[pd.Timestamp]) -> pd.DataFrame:
        """
        Constroe a model_matrix iterando de maneira controlada pelas datas de corte t.
        """
        snapshots = []
        for t in snapshot_dates:
            self.logger.info(f"Construindo matriz para a data de corte: {t}")
            
            df_t = self._apply_temporal_embargo(df_curated, t)
            
            features_t = self._calculate_recency_features(df_t, t)
            features_t['snapshot_date'] = t
            
            snapshots.append(features_t)
            
        return pd.concat(snapshots, ignore_index=True)