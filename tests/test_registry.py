# tests/test_registry.py
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from src.model.registry import ModelRegistry


def _make_fitted_pipeline():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    y = Surv.from_arrays(event=[True, False, True, False, True], time=[10, 20, 15, 25, 5])

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", CoxPHSurvivalAnalysis(alpha=0.1)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def test_save_gera_versao_e_persiste_artefato_e_metadata(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    pipeline = _make_fitted_pipeline()

    version = registry.save(
        pipeline,
        model_name="cph",
        metrics={"c_index": 0.75},
        feature_columns=["x"],
    )

    artifact_path = tmp_path / "cph" / version / "model.joblib"
    metadata_path = tmp_path / "cph" / version / "metadata.json"
    assert artifact_path.exists()
    assert metadata_path.exists()


def test_load_recupera_pipeline_funcional(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    pipeline = _make_fitted_pipeline()
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    expected = pipeline.predict(X)

    version = registry.save(pipeline, model_name="cph", metrics={}, feature_columns=["x"])
    loaded = registry.load("cph", version)

    assert np.allclose(loaded.predict(X), expected)


def test_load_latest_pega_a_versao_mais_recente(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    pipeline = _make_fitted_pipeline()

    v1 = registry.save(pipeline, model_name="cph", metrics={"c_index": 0.70}, feature_columns=["x"])
    v2 = registry.save(pipeline, model_name="cph", metrics={"c_index": 0.80}, feature_columns=["x"])
    assert v1 != v2

    latest_metadata = registry.load_metadata("cph", version="latest")
    assert latest_metadata["version"] == v2
    assert latest_metadata["metrics"]["c_index"] == 0.80


def test_metadata_contem_campos_essenciais_de_reprodutibilidade(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    pipeline = _make_fitted_pipeline()

    version = registry.save(
        pipeline,
        model_name="cph",
        metrics={"c_index": 0.9},
        feature_columns=["x"],
        extra_metadata={"fold": 0, "train_until": "2025-10-02"},
    )

    metadata = registry.load_metadata("cph", version)

    assert metadata["model_class"] == "CoxPHSurvivalAnalysis"
    assert metadata["feature_columns"] == ["x"]
    assert metadata["metrics"] == {"c_index": 0.9}
    assert "dependencies" in metadata
    assert metadata["dependencies"]["scikit-survival"]
    assert metadata["fold"] == 0
    assert metadata["train_until"] == "2025-10-02"


def test_list_versions_retorna_todas_em_ordem_cronologica(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    pipeline = _make_fitted_pipeline()

    v1 = registry.save(pipeline, model_name="gbs", metrics={}, feature_columns=["x"])
    v2 = registry.save(pipeline, model_name="gbs", metrics={}, feature_columns=["x"])

    versions = registry.list_versions("gbs")

    assert versions == sorted([v1, v2])


def test_load_sem_versoes_registradas_levanta_erro_claro(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))

    with pytest.raises(FileNotFoundError):
        registry.load("modelo_inexistente")


def test_list_versions_para_modelo_inexistente_retorna_lista_vazia(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))

    assert registry.list_versions("modelo_inexistente") == []
