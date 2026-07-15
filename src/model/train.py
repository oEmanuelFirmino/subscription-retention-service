import logging
from sklearn.pipeline import Pipeline

from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis


class SurvivalModelTrainer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)

    def build_cph_baseline(self, preprocessor, alpha: float = 0.1) -> Pipeline:
        """
        Baseline 2: Cox Proportional Hazards. h(t|x) = h_0(t) * exp(beta^T x).
        alpha regulariza (ridge) a log-verossimilhança parcial - útil com
        colunas one-hot correlacionadas. Assume riscos proporcionais.
        """
        model = CoxPHSurvivalAnalysis(alpha=alpha)
        return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    def build_rsf_candidate(
        self,
        preprocessor,
        n_estimators: int = 200,
        max_depth: int = 6,
        min_samples_leaf: int = 20,
    ) -> Pipeline:
        """
        Candidato: Random Survival Forest. Captura não linearidades e
        interações sem exigir a suposição de riscos proporcionais do CPH.
        """
        model = RandomSurvivalForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=self.random_state,
        )
        return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    def build_gbs_candidate(
        self,
        preprocessor,
        learning_rate: float = 0.05,
        n_estimators: int = 200,
        max_depth: int = 3,
        subsample: float = 1.0,
        min_samples_leaf: int = 20,
    ) -> Pipeline:
        """
        Candidato principal: Gradient Boosting Survival, otimizando a
        log-verossimilhança parcial negativa via boosting. subsample < 1.0
        ativa boosting estocástico (cada árvore vê só uma fração das linhas),
        principal alavanca de custo em CPU para este modelo - ver
        src/utils/cpu_training_optimizer.py.
        """
        model = GradientBoostingSurvivalAnalysis(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            max_depth=max_depth,
            subsample=subsample,
            min_samples_leaf=min_samples_leaf,
            random_state=self.random_state,
        )
        return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    def train_fold(self, pipeline: Pipeline, X_train, y_train):
        """
        Executa o fit do modelo completo (transformadores + estimador) no fold
        isolado. Nenhuma estatística global vaza para este processo. y_train
        deve ser um structured array (event, time) - ver sksurv.util.Surv.
        """
        model_name = pipeline.named_steps["model"].__class__.__name__
        self.logger.info(f"Iniciando treino do modelo: {model_name}")

        pipeline.fit(X_train, y_train)

        return pipeline
