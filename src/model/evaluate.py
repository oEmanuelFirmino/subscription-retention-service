# src/model/evaluate.py
import numpy as np
import pandas as pd
import logging
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve, auc
from sklearn.calibration import CalibratedClassifierCV


class ProbabilityCalibrator:
    def __init__(self, method: str = "sigmoid"):
        """
        Métodos aceitos: 'sigmoid' (Platt) ou 'isotonic'.
        Sigmoid é o padrão seguro para amostras menores.
        """
        self.method = method
        self.logger = logging.getLogger(__name__)

    def fit_calibrator_out_of_time(self, base_pipeline, X_calib, y_calib):
        """
        O calibrador NUNCA deve ver os dados de treino do modelo base.
        Usa-se predições out-of-fold ou uma janela temporal posterior.
        """
        self.logger.info(f"Ajustando calibrador via método: {self.method}")

        calibrated_model = CalibratedClassifierCV(
            estimator=base_pipeline, method=self.method, cv="prefit"
        )
        calibrated_model.fit(X_calib, y_calib)
        return calibrated_model


class ChurnEvaluator:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def calculate_strict_metrics(self, y_true: np.ndarray, p_pred: np.ndarray) -> dict:
        """
        Foco na predição probabilística, não em hard-labels.
        """
        metrics = {}

        metrics["log_loss"] = log_loss(y_true, p_pred)
        metrics["brier_score"] = brier_score_loss(y_true, p_pred)

        precision, recall, _ = precision_recall_curve(y_true, p_pred)
        metrics["pr_auc"] = auc(recall, precision)

        self.logger.info(
            f"Métricas Calculadas - LogLoss: {metrics['log_loss']:.4f} | Brier: {metrics['brier_score']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}"
        )
        return metrics

    def calculate_expected_value(
        self, p_calibrated: np.ndarray, cost: float, margin: float, causal_effect: float
    ) -> np.ndarray:
        """
        Cálculo do EV_i.
        Até que exista um teste A/B para calcular o uplift (u_i), assume-se um efeito causal fixo.
        """
        ev_array = (p_calibrated * causal_effect * margin) - cost
        return ev_array
