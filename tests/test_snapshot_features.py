# tests/test_snapshot_features.py
import pandas as pd
from src.features.snapshots import TemporalSnapshotEngine


def _make_subscription(**overrides):
    base = {
        "subscription_id": "sub_1",
        "customer_id": "cust_1",
        "start_date": pd.Timestamp("2026-01-01"),
        "trial_end_date": pd.NaT,
        "trial_period": None,
        "last_status_change": pd.Timestamp("2026-01-05"),
        "requires_manual_renewal": "0",
        "billing_period": "month",
        "billing_interval": "1",
        "parent_total": 100.0,
        "total": 100.0,
        "total_shipping": 0.0,
        "total_discount": 0.0,
        "billing_address_company": None,
        "payment_method": "credit_card",
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_tenure_days_e_effective_monthly_price_calculados_corretamente():
    engine = TemporalSnapshotEngine()
    t_c = pd.Timestamp("2026-02-01")

    df = _make_subscription(billing_period="month", billing_interval="1", parent_total=90.0)
    out = engine.build_snapshot_matrix(df, [t_c])

    assert out.loc[0, "tenure_days"] == 31
    assert out.loc[0, "billing_interval_months"] == 1.0
    assert out.loc[0, "effective_monthly_price"] == 90.0


def test_status_change_futuro_e_neutralizado_sem_vazamento():
    """
    Falha critica: last_status_change registrado DEPOIS de t_c nao pode
    influenciar days_since_last_status_change nesse snapshot.
    """
    engine = TemporalSnapshotEngine()
    t_c = pd.Timestamp("2026-01-10")

    df = _make_subscription(last_status_change=pd.Timestamp("2026-01-20"))
    out = engine.build_snapshot_matrix(df, [t_c])

    assert pd.isna(out.loc[0, "days_since_last_status_change"])


def test_status_change_passado_e_usado_normalmente():
    engine = TemporalSnapshotEngine()
    t_c = pd.Timestamp("2026-01-10")

    df = _make_subscription(last_status_change=pd.Timestamp("2026-01-05"))
    out = engine.build_snapshot_matrix(df, [t_c])

    assert out.loc[0, "days_since_last_status_change"] == 5


def test_assinatura_iniciada_apos_o_corte_e_excluida():
    engine = TemporalSnapshotEngine()
    t_c = pd.Timestamp("2026-01-01")

    df = _make_subscription(start_date=pd.Timestamp("2026-02-01"))
    out = engine.build_snapshot_matrix(df, [t_c])

    assert len(out) == 0


def test_flags_derivados_corretamente():
    engine = TemporalSnapshotEngine()
    t_c = pd.Timestamp("2026-02-01")

    df = _make_subscription(
        trial_end_date=pd.Timestamp("2026-01-15"),
        requires_manual_renewal="true",
        billing_address_company="Acme Ltda",
        total_shipping=0.0,
    )
    out = engine.build_snapshot_matrix(df, [t_c])

    assert bool(out.loc[0, "is_trial"]) is True
    assert bool(out.loc[0, "requires_manual_renewal_flag"]) is True
    assert bool(out.loc[0, "is_b2b"]) is True
    assert bool(out.loc[0, "free_shipping_flag"]) is True


def test_shipping_e_discount_share_calculados_sobre_total():
    engine = TemporalSnapshotEngine()
    t_c = pd.Timestamp("2026-02-01")

    df = _make_subscription(total=200.0, total_shipping=20.0, total_discount=10.0)
    out = engine.build_snapshot_matrix(df, [t_c])

    assert out.loc[0, "shipping_share"] == 0.1
    assert out.loc[0, "discount_share"] == 0.05


def test_multiplas_datas_de_corte_geram_uma_linha_por_snapshot():
    engine = TemporalSnapshotEngine()
    datas = [pd.Timestamp("2026-02-01"), pd.Timestamp("2026-03-01")]

    df = _make_subscription()
    out = engine.build_snapshot_matrix(df, datas)

    assert len(out) == 2
    assert sorted(out["tenure_days"].tolist()) == [31, 59]
