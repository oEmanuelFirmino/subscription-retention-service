# tests/test_transformers.py
import numpy as np
from src.features.transformers import Winsorizer


def test_winsorizer_clipa_outlier_extremo():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [1000.0]])

    winsorizer = Winsorizer(q_low=0.01, q_high=0.90)
    winsorizer.fit(X)
    X_clipped = winsorizer.transform(X)

    assert X_clipped.max() < 1000.0
    assert X_clipped.max() == winsorizer.high_[0]


def test_winsorizer_nao_altera_dados_dentro_do_intervalo():
    X = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])

    winsorizer = Winsorizer(q_low=0.0, q_high=1.0)
    winsorizer.fit(X)
    X_clipped = winsorizer.transform(X)

    assert np.allclose(X_clipped, X)


def test_winsorizer_limites_aprendidos_apenas_no_fit_treino():
    """
    Falha crítica de vazamento: os limites (quantis) devem vir só do fit
    (treino do fold) - aplicar transform em dados de validação com outliers
    maiores não deve mudar os limites aprendidos.
    """
    X_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    X_val = np.array([[9999.0]])

    winsorizer = Winsorizer(q_low=0.0, q_high=0.8)
    winsorizer.fit(X_train)
    low_before, high_before = winsorizer.low_.copy(), winsorizer.high_.copy()

    X_val_clipped = winsorizer.transform(X_val)

    assert np.array_equal(winsorizer.low_, low_before)
    assert np.array_equal(winsorizer.high_, high_before)
    assert X_val_clipped[0, 0] == winsorizer.high_[0]
