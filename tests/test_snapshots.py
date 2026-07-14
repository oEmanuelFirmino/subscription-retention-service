# tests/test_snapshots.py
import pandas as pd
from src.features.snapshots import TemporalSnapshotEngine


def test_temporal_embargo_blocks_future_leakage():
    """
    Testa se a Regra de Ouro funciona: eventos com timestamp MAIOR que a data de corte
    devem ser exterminados do dataset para a construção da feature[cite: 2, 4].
    """
    engine = TemporalSnapshotEngine()

    t = pd.Timestamp("2026-01-15")

    mock_events = pd.DataFrame(
        {
            "subscription_id": ["sub_1", "sub_1", "sub_1"],
            "event_time": [
                pd.Timestamp("2026-01-01"),
                pd.Timestamp("2026-01-10"),
                pd.Timestamp("2026-01-20"),
            ],
            "status": ["completed", "completed", "cancelled"],
        }
    )

    df_filtered = engine._apply_temporal_embargo(mock_events, t)

    assert (
        df_filtered["event_time"].max() <= t
    ), "Falha crítica: Dados do futuro vazaram para o corte."
    assert (
        "cancelled" not in df_filtered["status"].values
    ), "Falha crítica: Status futuro observado pelo motor."
    assert (
        len(df_filtered) == 2
    ), "A quantidade de eventos históricos divergente do esperado."
