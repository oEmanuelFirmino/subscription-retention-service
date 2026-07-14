# src/model/evaluate.py
import numpy as np
import logging
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sklearn.isotonic import IsotonicRegression


class SurvivalEvaluator:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def calculate_concordance_index(self, y_true: np.ndarray, risk_scores: np.ndarray) -> float:
        """
        C-index: probabilidade de, para um par comparável de assinaturas, o
        modelo ordenar corretamente qual terá o evento primeiro. risk_scores
        deve seguir a convenção "maior valor = maior risco" (a saída de
        .predict() dos estimadores do scikit-survival já segue essa convenção).
        """
        c_index, *_ = concordance_index_censored(
            y_true["event"], y_true["time"], risk_scores
        )
        self.logger.info(f"C-index: {c_index:.4f}")
        return c_index

    def calculate_time_dependent_brier(
        self, y_train: np.ndarray, y_val: np.ndarray, survival_functions, horizons_days: np.ndarray
    ) -> dict:
        """
        Brier Score dependente do tempo, integrado sobre horizons_days.
        survival_functions: uma função S(t) por observação de y_val, como
        retornado por pipeline[-1].predict_survival_function(). Horizontes
        fora do intervalo observado em y_val são descartados (a métrica não é
        definida além do maior tempo observado no conjunto de avaliação).
        """
        max_val_time = y_val["time"].max()
        valid_horizons = horizons_days[horizons_days < max_val_time]
        if len(valid_horizons) == 0:
            self.logger.warning(
                "Nenhum horizonte dentro do intervalo observado em y_val - Brier não calculado."
            )
            return {"integrated_brier_score": np.nan, "horizons_days": valid_horizons}

        surv_probs = np.asarray(
            [[fn(t) for t in valid_horizons] for fn in survival_functions]
        )
        ibs = integrated_brier_score(y_train, y_val, surv_probs, valid_horizons)
        self.logger.info(
            f"Integrated Brier Score ({valid_horizons.min():.0f}-{valid_horizons.max():.0f}d): {ibs:.4f}"
        )
        return {"integrated_brier_score": ibs, "horizons_days": valid_horizons}

    def calculate_expected_value(
        self, p_calibrated: np.ndarray, cost: float, margin: float, causal_effect: float
    ) -> np.ndarray:
        """
        Cálculo do EV_i. p_calibrated = P(churn em t_horizon) = 1 - S(t_horizon).
        Até que exista um teste A/B para calcular o uplift real (u_i),
        assume-se um efeito causal fixo.
        """
        return (p_calibrated * causal_effect * margin) - cost


class SurvivalCalibrator:
    """
    Calibra P(churn até um horizonte fixo) = 1 - S(horizon) via Isotonic
    Regression. Diferente de calibração de classificador binário, aqui a
    calibração é sempre amarrada a um horizonte específico (ex: 30 dias) e
    deve usar previsões out-of-time - nunca os dados de treino do modelo base.
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def fit_calibrator_at_horizon(
        self, p_churn_raw: np.ndarray, event_by_horizon: np.ndarray
    ) -> IsotonicRegression:
        """
        p_churn_raw: 1 - S(horizon) prevista pelo modelo base, calculada em
        dados fora do treino (predições out-of-fold ou janela temporal
        posterior). event_by_horizon: 1 se o churn de fato ocorreu até o
        horizonte, 0 caso contrário (apenas observações maduras).
        """
        self.logger.info("Ajustando calibrador isotônico para horizonte fixo.")
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(p_churn_raw, event_by_horizon)
        return calibrator
