import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
import sksurv

logger = logging.getLogger(__name__)


def _get_git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _dependency_versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scikit-survival": sksurv.__version__,
    }


class ModelRegistry:
    """
    Registro de modelos em arquivo, sem depender de um serviço externo
    (MLflow, etc.) - cada versão é uma pasta com o artefato (joblib) e um
    metadata.json ao lado. Suficiente para reprodutibilidade e rollback
    manual (planning.md, seção 20: "Versionar código, dados/snapshots,
    esquema... artefato, calibrador, threshold e relatório" e seção 104:
    "Cada score deve registrar model_version, feature_timestamp...").

    Artefatos não são versionados no git (ver .gitignore) - são binários,
    potencialmente grandes, e reproduzíveis a partir do código + dados, que
    já estão versionados separadamente.
    """

    def __init__(self, registry_dir: str = "model_registry"):
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def save(
        self,
        pipeline: Any,
        model_name: str,
        metrics: dict,
        feature_columns: List[str],
        extra_metadata: Optional[dict] = None,
    ) -> str:
        """
        Salva o pipeline treinado (transformadores + estimador) e o metadata
        associado. Retorna a versão gerada (timestamp UTC com microssegundos,
        para não colidir entre folds/candidatos salvos no mesmo segundo).
        """
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        version_dir = self.registry_dir / model_name / version
        version_dir.mkdir(parents=True, exist_ok=True)

        artifact_path = version_dir / "model.joblib"
        joblib.dump(pipeline, artifact_path)

        model_step = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
        metadata = {
            "model_name": model_name,
            "version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "model_class": (
                model_step.__class__.__name__ if model_step is not None else pipeline.__class__.__name__
            ),
            "hyperparameters": model_step.get_params() if model_step is not None else {},
            "feature_columns": list(feature_columns),
            "metrics": metrics,
            "dependencies": _dependency_versions(),
            "git_commit": _get_git_commit(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        metadata_path = version_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )

        self._update_latest_pointer(model_name, version)

        self.logger.info(f"Modelo registrado: {model_name}/{version} -> {artifact_path}")
        return version

    def _update_latest_pointer(self, model_name: str, version: str) -> None:
        latest_path = self.registry_dir / model_name / "latest.json"
        latest_path.write_text(
            json.dumps({"latest_version": version}, ensure_ascii=False), encoding="utf-8"
        )

    def _resolve_latest(self, model_name: str) -> str:
        latest_path = self.registry_dir / model_name / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(f"Nenhuma versão registrada para '{model_name}'.")
        return json.loads(latest_path.read_text(encoding="utf-8"))["latest_version"]

    def load(self, model_name: str, version: str = "latest") -> Any:
        """Carrega o pipeline de uma versão específica, ou a mais recente."""
        if version == "latest":
            version = self._resolve_latest(model_name)

        artifact_path = self.registry_dir / model_name / version / "model.joblib"
        if not artifact_path.exists():
            raise FileNotFoundError(f"Nenhum artefato encontrado em {artifact_path}.")

        return joblib.load(artifact_path)

    def load_metadata(self, model_name: str, version: str = "latest") -> dict:
        if version == "latest":
            version = self._resolve_latest(model_name)

        metadata_path = self.registry_dir / model_name / version / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Nenhum metadata encontrado em {metadata_path}.")

        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def list_versions(self, model_name: str) -> List[str]:
        """Versões em ordem cronológica (o formato de versão - timestamp - ordena lexicograficamente)."""
        model_dir = self.registry_dir / model_name
        if not model_dir.exists():
            return []
        return sorted(p.name for p in model_dir.iterdir() if p.is_dir())
