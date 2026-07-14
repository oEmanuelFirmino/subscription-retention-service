# tests/test_split.py
import pandas as pd
from src.model.split import TimeSeriesEmbargoSplitter


def _make_snapshots():
    """
    3 assinaturas com snapshots mensais de jan a dez/2025, simulando o
    padrao real: mesmo customer_id recorrendo em varios meses enquanto
    permanece ativo (censurado).
    """
    dates = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
    rows = []
    for sub_id in ["sub_1", "sub_2", "sub_3"]:
        for d in dates:
            rows.append({"subscription_id": sub_id, "customer_id": f"cust_{sub_id}", "snapshot_date": d})
    return pd.DataFrame(rows)


def test_split_nao_zera_treino_quando_cliente_recorre_em_varios_meses():
    """
    Falha critica: assinaturas de longa duracao aparecem em todo snapshot
    mensal em que seguem ativas. Excluir esses clientes do treino so por
    reaparecerem na validacao zeraria o treino inteiro - o que aconteceu
    antes desta correcao.
    """
    df = _make_snapshots()
    splitter = TimeSeriesEmbargoSplitter(
        n_splits=3, horizon_days=30, tolerance_days=7, reactivation_days=30
    )

    folds = list(splitter.split(df))
    assert len(folds) > 0

    for train_idx, val_idx in folds:
        assert len(train_idx) > 0, "Treino nao deveria ficar vazio"
        assert len(val_idx) > 0, "Validacao nao deveria ficar vazia"


def test_embargo_impede_sobreposicao_temporal_entre_treino_e_validacao():
    df = _make_snapshots()
    splitter = TimeSeriesEmbargoSplitter(
        n_splits=2, horizon_days=30, tolerance_days=7, reactivation_days=30
    )

    for train_idx, val_idx in splitter.split(df):
        train_dates = df.iloc[train_idx]["snapshot_date"]
        val_dates = df.iloc[val_idx]["snapshot_date"]

        gap_days = (val_dates.min() - train_dates.max()).days
        assert gap_days >= 60, "Embargo (horizon + max(tolerance, reactivation) = 60d) violado"
