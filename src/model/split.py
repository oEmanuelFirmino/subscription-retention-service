import pandas as pd
import numpy as np
import logging
from typing import Iterator, Tuple


class TimeSeriesEmbargoSplitter:
    def __init__(
        self,
        n_splits: int,
        horizon_days: int,
        tolerance_days: int,
        reactivation_days: int,
    ):
        self.n_splits = n_splits
        self.embargo_days = horizon_days + max(tolerance_days, reactivation_days)
        self.logger = logging.getLogger(__name__)

    def split(self, df_snapshots: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Gera os índices de (treino, validação) por fold walk-forward, com
        embargo temporal entre eles.

        A validação de cada fold é exatamente uma data de corte (a i-ésima
        mais recente entre as datas de snapshot presentes nos dados) - não uma
        janela de dias em calendário. Datas em calendário fixas (ex: 30 dias)
        podem desalinhar com uma cadência mensal real (meses tem 28-31 dias) e
        deixar a janela sem nenhum snapshot dentro dela; ancorar nas datas de
        snapshot reais evita esse problema por construção.

        Não excluímos por customer_id: assinaturas de longa duração aparecem
        legitimamente em todo snapshot mensal em que seguem ativas/censuradas,
        então um cliente pode (e deve) aparecer tanto no treino quanto na
        validação, desde que suas linhas estejam separadas pelo embargo
        temporal - excluir o cliente inteiro do treino só por ele reaparecer
        no futuro zeraria o treino para justamente a base mais valiosa
        (assinantes de longa duração).
        """
        df = df_snapshots
        dates = df["snapshot_date"]
        unique_dates = np.sort(dates.unique())

        if len(unique_dates) < 2:
            self.logger.warning("Datas de snapshot insuficientes para gerar folds.")
            return

        for i in range(self.n_splits):
            val_date_idx = len(unique_dates) - 1 - i
            if val_date_idx < 0:
                break

            val_date = pd.Timestamp(unique_dates[val_date_idx])
            val_start = val_date
            val_end = val_date + pd.Timedelta(days=1)

            train_end = val_start - pd.Timedelta(days=self.embargo_days)

            train_mask = dates < train_end
            val_mask = (dates >= val_start) & (dates < val_end)

            if not train_mask.any():
                self.logger.warning(f"Fold {i}: dados insuficientes para treino. Interrompendo splits.")
                break

            train_indices = np.where(train_mask)[0]
            val_indices = np.where(val_mask)[0]

            self.logger.info(
                f"Fold {i} | Treino até: {train_end.date()} | Validação: {val_date.date()}"
            )

            yield train_indices, val_indices
