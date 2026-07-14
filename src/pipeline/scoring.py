import pandas as pd
import numpy as np
import logging
from typing import Dict

class BatchScoringEngine:
    def __init__(self, model_pipeline, calibrator, version: str):
        self.pipeline = model_pipeline
        self.calibrator = calibrator
        self.version = version
        self.logger = logging.getLogger(__name__)

    def _calculate_psi(self, expected_scores: np.ndarray, actual_scores: np.ndarray, bins: int = 10) -> float:
        """
        Calcula o Population Stability Index (PSI) das probabilidades.
        Implementação otimizada O(N) com vetorização NumPy.
        """
        breakpoints = np.percentile(expected_scores, np.arange(0, 101, 100/bins))
        breakpoints[0] = 0.0 
        breakpoints[-1] = 1.0 

        expected_counts, _ = np.histogram(expected_scores, bins=breakpoints)
        actual_counts, _ = np.histogram(actual_scores, bins=breakpoints)

        expected_fractions = np.maximum(expected_counts / len(expected_scores), 1e-6)
        actual_fractions = np.maximum(actual_counts / len(actual_scores), 1e-6)

        psi_values = (actual_fractions - expected_fractions) * np.log(actual_fractions / expected_fractions)
        return np.sum(psi_values)

    def run_scoring(self, df_snapshot: pd.DataFrame, expected_train_scores: np.ndarray) -> pd.DataFrame:
        """
        Executa a inferência em lote garantindo paridade treino-produção e gerando o contrato de saída.
        """
        self.logger.info(f"Iniciando batch scoring com modelo versão {self.version}")
        
        X_prod = df_snapshot.drop(columns=['subscription_id', 'customer_id', 'snapshot_date'], errors='ignore')
        
        raw_prob = self.pipeline.predict_proba(X_prod)
        
        calibrated_prob = self.calibrator.predict_proba(raw_prob.reshape(-1, 1))
        
        psi = self._calculate_psi(expected_train_scores, calibrated_prob)
        self.logger.info(f"Drift Detectado (PSI): {psi:.4f}")
        if psi > 0.2: 
            self.logger.warning("ALERTA CRÍTICO: PSI acima do limite. A distribuição de dados em produção divergiu significativamente do treino.")

        df_output = pd.DataFrame({
            'subscription_id': df_snapshot['subscription_id'],
            'customer_id': df_snapshot['customer_id'],
            'snapshot_date': df_snapshot['snapshot_date'],
            'model_version': self.version,
            'raw_probability': raw_prob,
            'calibrated_probability': calibrated_prob,
            'scored_at': pd.Timestamp.utcnow()
        })
        
        return df_output.sort_values(by='calibrated_probability', ascending=False)