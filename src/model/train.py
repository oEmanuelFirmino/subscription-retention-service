import logging
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.ensemble import HistGradientBoostingClassifier


class ChurnModelTrainer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)

    def build_logistic_baseline(
        self, preprocessor: Pipeline, C: float = 1.0, l1_ratio: float = 0.5
    ) -> Pipeline:
        """
        Baseline 2: Regressão Logística com regularização ElasticNet (L1/L2).
        Exige o solver 'saga' para suportar ambas as penalidades simultaneamente.
        """
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=C,  
            l1_ratio=l1_ratio, 
            max_iter=1000,
            class_weight=None,  
            random_state=self.random_state,
        )

        return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

    def build_boosting_candidate(
        self, preprocessor: Pipeline, learning_rate: float = 0.05, max_depth: int = 5
    ) -> Pipeline:
        """
        Candidato Principal: Gradient Boosting Tabular otimizado para Log Loss.
        Árvores capturam interações não lineares sem necessidade de engenharia manual extrema.
        """
        model = HistGradientBoostingClassifier(
            loss="log_loss",  
            learning_rate=learning_rate,
            max_depth=max_depth,
            max_iter=200,  
            min_samples_leaf=20,  
            l2_regularization=0.1,  
            random_state=self.random_state,
        )

        return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

    def train_fold(self, pipeline: Pipeline, X_train, y_train):
        """
        Executa o fit do modelo completo (transformadores + estimador) no fold isolado.
        Nenhuma estatística global vaza para este processo.
        """
        self.logger.info(
            f"Iniciando treino do modelo: {pipeline.named_steps['classifier'].__class__.__name__}"
        )

        pipeline.fit(X_train, y_train)

        return pipeline
