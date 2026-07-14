# tests/test_survival_models.py
import numpy as np
import pandas as pd
from sksurv.util import Surv

from src.features.preprocessing import PreprocessingPipelineFactory
from src.model.train import SurvivalModelTrainer
from src.model.evaluate import SurvivalEvaluator, SurvivalCalibrator


def _make_synthetic_dataset(n=200, seed=42):
    rng = np.random.default_rng(seed)

    num_feature = rng.normal(size=n)
    cat_feature = rng.choice(["a", "b", "c"], size=n)

    # risco cresce com num_feature, para o modelo ter sinal real para aprender
    true_hazard = np.exp(0.8 * num_feature)
    duration = rng.exponential(scale=100 / true_hazard)
    censoring_time = rng.uniform(20, 150, size=n)

    event = duration <= censoring_time
    observed_time = np.minimum(duration, censoring_time)
    observed_time = np.clip(observed_time, 1, None)

    X = pd.DataFrame({"num_feature": num_feature, "cat_feature": cat_feature})
    y = Surv.from_arrays(event=event, time=observed_time)

    return X, y


def test_cph_pipeline_treina_e_prediz_score_de_risco():
    X, y = _make_synthetic_dataset()
    preproc = PreprocessingPipelineFactory(["num_feature"], ["cat_feature"])
    trainer = SurvivalModelTrainer()

    pipeline = trainer.build_cph_baseline(preproc.build_logistic_regression_pipeline())
    treinado = trainer.train_fold(pipeline, X, y)

    risk_scores = treinado.predict(X)
    assert len(risk_scores) == len(X)
    assert np.isfinite(risk_scores).all()


def test_rsf_pipeline_treina_com_categorico_string():
    X, y = _make_synthetic_dataset()
    preproc = PreprocessingPipelineFactory(["num_feature"], ["cat_feature"])
    trainer = SurvivalModelTrainer()

    pipeline = trainer.build_rsf_candidate(
        preproc.build_tree_pipeline(), n_estimators=10, max_depth=3, min_samples_leaf=5
    )
    treinado = trainer.train_fold(pipeline, X, y)

    risk_scores = treinado.predict(X)
    assert len(risk_scores) == len(X)


def test_gbs_pipeline_treina_e_prediz():
    X, y = _make_synthetic_dataset()
    preproc = PreprocessingPipelineFactory(["num_feature"], ["cat_feature"])
    trainer = SurvivalModelTrainer()

    pipeline = trainer.build_gbs_candidate(
        preproc.build_tree_pipeline(), n_estimators=20, max_depth=2
    )
    treinado = trainer.train_fold(pipeline, X, y)

    risk_scores = treinado.predict(X)
    assert len(risk_scores) == len(X)


def test_concordance_index_modelo_informativo_supera_aleatorio():
    """
    Com sinal real (duration depende de num_feature), o C-index de um modelo
    treinado deve ficar bem acima de 0.5 (aleatorio).
    """
    X, y = _make_synthetic_dataset(n=400)
    preproc = PreprocessingPipelineFactory(["num_feature"], ["cat_feature"])
    trainer = SurvivalModelTrainer()
    evaluator = SurvivalEvaluator()

    pipeline = trainer.build_cph_baseline(preproc.build_logistic_regression_pipeline())
    treinado = trainer.train_fold(pipeline, X, y)

    risk_scores = treinado.predict(X)
    c_index = evaluator.calculate_concordance_index(y, risk_scores)

    assert 0.0 <= c_index <= 1.0
    assert c_index > 0.6, "Modelo com sinal real deveria discriminar melhor que o acaso"


def test_time_dependent_brier_score_fica_entre_0_e_1():
    X, y = _make_synthetic_dataset(n=300)
    preproc = PreprocessingPipelineFactory(["num_feature"], ["cat_feature"])
    trainer = SurvivalModelTrainer()
    evaluator = SurvivalEvaluator()

    pipeline = trainer.build_cph_baseline(preproc.build_logistic_regression_pipeline())
    treinado = trainer.train_fold(pipeline, X, y)

    survival_functions = treinado.predict_survival_function(X)
    horizons = np.array([10, 30, 60])

    result = evaluator.calculate_time_dependent_brier(y, y, survival_functions, horizons)

    assert 0.0 <= result["integrated_brier_score"] <= 1.0


def test_expected_value_formula():
    evaluator = SurvivalEvaluator()
    p_churn = np.array([0.0, 0.5, 1.0])

    ev = evaluator.calculate_expected_value(p_churn, cost=10.0, margin=100.0, causal_effect=0.2)

    assert np.allclose(ev, [-10.0, 0.0, 10.0])


def test_calibrador_isotonico_ajusta_sem_erro():
    calibrator = SurvivalCalibrator()
    rng = np.random.default_rng(0)
    p_raw = rng.uniform(0, 1, 100)
    event = (rng.uniform(0, 1, 100) < p_raw).astype(int)

    fitted = calibrator.fit_calibrator_at_horizon(p_raw, event)
    calibrated = fitted.predict(p_raw)

    assert calibrated.min() >= 0.0
    assert calibrated.max() <= 1.0
