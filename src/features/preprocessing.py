import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
import logging


class PreprocessingPipelineFactory:
    def __init__(self, numeric_features: list, categorical_features: list):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.logger = logging.getLogger(__name__)

    def build_logistic_regression_pipeline(self) -> ColumnTransformer:
        """
        Constrói o artefato de transformação focado no baseline de Regressão Logística.
        Exige imputação robusta, flags de nulos e escalonamento estrito.
        """
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "scaler",
                    RobustScaler(),
                ),  
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        # Orquestrador de colunas
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
            ],
            remainder="drop",  
        )

        return preprocessor

    def build_tree_pipeline(self) -> ColumnTransformer:
        """
        Constrói o artefato otimizado para Gradient Boosting Tabular.
        Árvores não precisam de RobustScaler, mas precisam das flags de missing e tipagem correta.
        """
        numeric_transformer = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing"))
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
            ],
            remainder="drop",
        )

        return preprocessor
