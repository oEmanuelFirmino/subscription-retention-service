# tests/test_labels.py
import pandas as pd
from src.features.labels import SurvivalTargetGenerator


def _make_generator(**kwargs):
    return SurvivalTargetGenerator(
        valid_churn_statuses=("cancelled", "on-hold", "pending-cancel"),
        reactivation_days=30,
        **kwargs,
    )


def test_churn_confirmado_antes_do_corte_gera_evento_1():
    gen = _make_generator()
    t_c = pd.Timestamp("2026-03-01")

    df = pd.DataFrame(
        {
            "subscription_id": ["sub_1"],
            "customer_id": ["cust_1"],
            "start_date": [pd.Timestamp("2026-01-01")],
            "end_date": [pd.Timestamp("2026-02-01")],
            "status": ["cancelled"],
        }
    )

    out = gen.generate_targets(df, t_c)

    assert out.loc[0, "event"] == 1
    assert out.loc[0, "duration"] == 31
    assert bool(out.loc[0, "resolved"]) is True


def test_assinatura_ativa_no_corte_gera_evento_0_e_duration_ate_tc():
    gen = _make_generator()
    t_c = pd.Timestamp("2026-03-01")

    df = pd.DataFrame(
        {
            "subscription_id": ["sub_1"],
            "customer_id": ["cust_1"],
            "start_date": [pd.Timestamp("2026-01-01")],
            "end_date": [pd.NaT],
            "status": ["active"],
        }
    )

    out = gen.generate_targets(df, t_c)

    assert out.loc[0, "event"] == 0
    assert out.loc[0, "duration"] == (t_c - pd.Timestamp("2026-01-01")).days
    assert bool(out.loc[0, "resolved"]) is False, "Assinatura ainda ativa nao deveria estar resolvida"


def test_evento_apos_o_corte_nao_vaza_como_churn():
    """
    Falha crítica: um cancelamento que só ocorre DEPOIS de t_c não pode aparecer
    como churn no snapshot de t_c. Deve ser tratado como censurado até ali.
    """
    gen = _make_generator()
    t_c = pd.Timestamp("2026-02-01")

    df = pd.DataFrame(
        {
            "subscription_id": ["sub_1"],
            "customer_id": ["cust_1"],
            "start_date": [pd.Timestamp("2026-01-01")],
            "end_date": [pd.Timestamp("2026-03-01")],  # depois de t_c
            "status": ["cancelled"],
        }
    )

    out = gen.generate_targets(df, t_c)

    assert out.loc[0, "event"] == 0
    assert out.loc[0, "duration"] == (t_c - pd.Timestamp("2026-01-01")).days


def test_reativacao_dentro_da_janela_r_reclassifica_para_censura():
    gen = _make_generator()
    t_c = pd.Timestamp("2026-04-01")

    df = pd.DataFrame(
        {
            "subscription_id": ["sub_1", "sub_2"],
            "customer_id": ["cust_1", "cust_1"],
            "start_date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-15")],
            "end_date": [pd.Timestamp("2026-02-01"), pd.NaT],
            "status": ["cancelled", "active"],
        }
    )

    out = gen.generate_targets(df, t_c)

    sub_1 = out[out["subscription_id"] == "sub_1"].iloc[0]
    assert sub_1["event"] == 0, "Reativação em 14 dias (< R=30) deveria censurar o churn"
    assert bool(sub_1["resolved"]) is True, (
        "Mesmo censurada por reativação, a saída é permanente para ESSA assinatura - "
        "resolved=True permite ao pipeline parar de repeti-la em snapshots futuros "
        "(ver main.py:_drop_snapshots_after_resolution)"
    )


def test_status_administrativo_fora_da_lista_nao_conta_como_churn():
    gen = _make_generator()
    t_c = pd.Timestamp("2026-03-01")

    df = pd.DataFrame(
        {
            "subscription_id": ["sub_1"],
            "customer_id": ["cust_1"],
            "start_date": [pd.Timestamp("2026-01-01")],
            "end_date": [pd.Timestamp("2026-02-01")],
            "status": ["fraude"],
        }
    )

    out = gen.generate_targets(df, t_c)

    assert out.loc[0, "event"] == 0


def test_assinatura_iniciada_apos_o_corte_e_excluida_da_populacao():
    gen = _make_generator()
    t_c = pd.Timestamp("2026-01-01")

    df = pd.DataFrame(
        {
            "subscription_id": ["sub_1"],
            "customer_id": ["cust_1"],
            "start_date": [pd.Timestamp("2026-02-01")],
            "end_date": [pd.NaT],
            "status": ["active"],
        }
    )

    out = gen.generate_targets(df, t_c)

    assert len(out) == 0
