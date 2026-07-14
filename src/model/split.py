import pandas as pd
import numpy as np
import logging
from typing import Iterator, Tuple

class TimeSeriesEmbargoSplitter:
    def __init__(self, n_splits: int, horizon_days: int, tolerance_days: int, reactivation_days: int, val_window_days: int = 30):
        self.n_splits = n_splits
        self.val_window_days = val_window_days
        self.embargo_days = horizon_days + max(tolerance_days, reactivation_days)
        self.logger = logging.getLogger(__name__)

    def split(self, df_snapshots: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Gera os índices de (treino, validação) garantindo a expansão temporal e o embargo.
        """
        df = df_snapshots.copy()
        
        df = df.sort_values('snapshot_date').reset_index(drop=True)
        dates = df['snapshot_date']
        
        min_date = dates.min()
        max_date = dates.max()
        
        
        for i in range(self.n_splits):
            
            val_end = max_date - pd.Timedelta(days=self.val_window_days * i)
            val_start = val_end - pd.Timedelta(days=self.val_window_days)
            
            train_end = val_start - pd.Timedelta(days=self.embargo_days)
            
            if train_end <= min_date:
                self.logger.warning(f"Fold {i}: Dados insuficientes para treino. Interrompendo splits.")
                break
                
            train_mask = dates < train_end
            val_mask = (dates >= val_start) & (dates < val_end)
            
            val_customers = set(df.loc[val_mask, 'customer_id'])
            
            train_mask_safe = train_mask & (~df['customer_id'].isin(val_customers))
            
            train_indices = np.where(train_mask_safe)[0]
            val_indices = np.where(val_mask)[0]
            
            self.logger.info(f"Fold {i} | Treino até: {train_end.date()} | Validação: {val_start.date()} a {val_end.date()}")
            
            yield train_indices, val_indices