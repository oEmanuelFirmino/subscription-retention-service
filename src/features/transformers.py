import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizer(BaseEstimator, TransformerMixin):
    """
    Winsoriza colunas contínuas nos quantis [q_low, q_high] aprendidos
    exclusivamente no fit (deve ser ajustado apenas com dados de treino do
    fold - ver phase3_preprocessing_features.md, seção "Outliers e
    transformações": x_clip = min(max(x, q_low), q_high).

    Sem isso, outliers extremos (ex: effective_monthly_price para
    assinaturas com billing_period='day', onde dividir por uma fração de mês
    infla o preço mensal equivalente em ordens de magnitude) inflam
    exp(beta^T x) no CPH até estourar (overflow) e desestabilizam a busca de
    splits nos modelos de árvore, tornando o treino patologicamente lento -
    não é um problema de paralelismo/CPU, é um problema de escala dos dados.
    """

    def __init__(self, q_low: float = 0.01, q_high: float = 0.99):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.q_low, axis=0)
        self.high_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.low_, self.high_)
