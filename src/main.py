import logging

from src.utils.cpu_training_optimizer import (
    configure_blas_threads,
    run_parallel_jobs,
    cpu_friendly_gbs_params,
    log_duration,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Configurar threads de BLAS antes de importar numpy/pandas/sklearn/sksurv -
# ver docstring de configure_blas_threads (o thread-pool costuma ser fixado
# na primeira importação). 6 = até 3 folds x 2 candidatos (CPH+GBS) rodando
# em paralelo, o cenário padrão deste pipeline.
configure_blas_threads(n_parallel_processes=6)

import pandas as pd
from sksurv.util import Surv

from src.pipeline.ingest import IngestionContractValidator
from src.features.snapshots import TemporalSnapshotEngine
from src.features.labels import SurvivalTargetGenerator
from src.features.preprocessing import PreprocessingPipelineFactory
from src.model.split import TimeSeriesEmbargoSplitter
from src.model.train import SurvivalModelTrainer
from src.model.evaluate import SurvivalEvaluator
from src.model.registry import ModelRegistry

NUM_FEATURES = [
    "tenure_days",
    "billing_interval_months",
    "effective_monthly_price",
    "shipping_share",
    "discount_share",
    "days_since_last_status_change",
    "start_seasonality_sin",
    "start_seasonality_cos",
    "is_trial",
    "requires_manual_renewal_flag",
    "is_b2b",
    "free_shipping_flag",
]
CAT_FEATURES = ["payment_method", "billing_period"]


def _drop_snapshots_after_resolution(df_labeled: pd.DataFrame) -> pd.DataFrame:
    """
    Uma vez que o desfecho de uma assinatura é permanentemente determinado num
    snapshot - `resolved=True`, seja por churn confirmado (event=1) OU por
    censura definitiva (reativação, encerramento administrativo) -, ela sai
    do "risco" e não deve gerar novas observações nos snapshots seguintes.

    Usar apenas `event==1` aqui (versão anterior) deixava passar um bug real:
    uma assinatura censurada por reativação (ex: cliente cancelou em 2020 e
    reabriu em menos de 30 dias) tem `duration`/`event` fixos desde então,
    mas `event` permanece 0 para sempre - então ela reaparecia em TODO
    snapshot mensal de 2025 com a MESMA duration de 2020, enquanto suas
    features point-in-time (tenure_days etc.) continuavam avançando
    normalmente. Isso gerava linhas internamente inconsistentes (duration
    "congelada" vs. features "vivas") concentradas no treino, contribuindo
    para o treino ter desempenho pior que a validação num teste de
    ablação - o oposto do padrão esperado de overfitting.

    Assinaturas genuinamente censuradas (resolved=False, ainda ativas e sem
    desfecho definido) continuam aparecendo em cada snapshot normalmente -
    isso é esperado e correto (observação repetida de quem segue em risco).
    """
    df = df_labeled.sort_values(["subscription_id", "snapshot_date"])
    first_resolution_date = (
        df.loc[df["resolved"]].groupby("subscription_id")["snapshot_date"].min()
    )
    df = df.merge(first_resolution_date.rename("first_resolution_date"), on="subscription_id", how="left")
    keep = df["first_resolution_date"].isna() | (df["snapshot_date"] <= df["first_resolution_date"])
    return df.loc[keep].drop(columns=["first_resolution_date"]).reset_index(drop=True)


def run_labeling_pipeline() -> pd.DataFrame:
    """
    Constrói o labeled_dataset (features point-in-time + duration/event) por
    data de corte, a partir da base histórica de assinaturas.
    """
    validator = IngestionContractValidator(schema_version="v1.0")
    df_curated = validator.run_pipeline("data/01_raw/assinaturas_historico.csv")

    snapshot_engine = TemporalSnapshotEngine()
    target_gen = SurvivalTargetGenerator(
        valid_churn_statuses=("cancelled", "on-hold", "pending-cancel"),
        reactivation_days=30,
    )

    datas_de_corte = pd.date_range(start="2025-01-01", end="2025-12-01", freq="MS")

    df_features = snapshot_engine.build_snapshot_matrix(df_curated, datas_de_corte)
    df_targets = pd.concat(
        [target_gen.generate_targets(df_curated, t_c) for t_c in datas_de_corte],
        ignore_index=True,
    )

    df_labeled = df_features.merge(
        df_targets, on=["subscription_id", "customer_id", "snapshot_date"], how="inner"
    )
    df_labeled = _drop_snapshots_after_resolution(df_labeled)

    logging.info(
        f"Labeled dataset construído: {len(df_labeled)} linhas em "
        f"{len(datas_de_corte)} snapshots."
    )

    return df_labeled


def _train_and_score(model_name: str, df_train: pd.DataFrame, df_val: pd.DataFrame, fold_idx: int) -> dict:
    """
    Job independente de (fold, candidato), executado em paralelo via
    run_parallel_jobs (ver src/utils/cpu_training_optimizer.py). Registra o
    artefato treinado no ModelRegistry (src/model/registry.py) - todo fold e
    candidato ficam auditáveis, não só o que eventualmente for promovido a
    campeão (critério de promoção ainda não implementado - fase 4).
    """
    preproc_factory = PreprocessingPipelineFactory(NUM_FEATURES, CAT_FEATURES)
    trainer = SurvivalModelTrainer()
    evaluator = SurvivalEvaluator()
    registry = ModelRegistry()

    X_train = df_train[NUM_FEATURES + CAT_FEATURES]
    X_val = df_val[NUM_FEATURES + CAT_FEATURES]
    y_train = Surv.from_arrays(event=df_train["event"].astype(bool), time=df_train["duration"])
    y_val = Surv.from_arrays(event=df_val["event"].astype(bool), time=df_val["duration"])

    if model_name == "cph":
        pipeline = trainer.build_cph_baseline(preproc_factory.build_logistic_regression_pipeline())
    elif model_name == "gbs":
        pipeline = trainer.build_gbs_candidate(
            preproc_factory.build_tree_pipeline(), **cpu_friendly_gbs_params()
        )
    else:
        raise ValueError(f"Candidato desconhecido: {model_name}")

    with log_duration(f"fold {fold_idx} | {model_name}"):
        treinado = trainer.train_fold(pipeline, X_train, y_train)
        c_index_train = evaluator.calculate_concordance_index(y_train, treinado.predict(X_train))
        c_index_val = evaluator.calculate_concordance_index(y_val, treinado.predict(X_val))

    metrics = {"c_index_train": c_index_train, "c_index_val": c_index_val}
    version = registry.save(
        treinado,
        model_name=model_name,
        metrics=metrics,
        feature_columns=NUM_FEATURES + CAT_FEATURES,
        extra_metadata={
            "fold": fold_idx,
            "n_train": len(df_train),
            "n_val": len(df_val),
            "train_until": str(df_train["snapshot_date"].max().date()),
            "val_snapshot": str(df_val["snapshot_date"].max().date()),
        },
    )

    return {
        "fold": fold_idx,
        "model": model_name,
        "version": version,
        "c_index_train": c_index_train,
        "c_index_val": c_index_val,
        "n_train": len(df_train),
        "n_val": len(df_val),
    }


def run_training_pipeline() -> None:
    """
    Treina e faz backtesting temporal dos candidatos de sobrevivência (baseline
    CPH e candidato GBS) sobre o labeled_dataset, seguindo o walk-forward com
    embargo da fase 4. Cada combinação (fold, candidato) é independente e
    treina em paralelo (ver src/utils/cpu_training_optimizer.py) - nenhum
    tuning de hiperparâmetros ainda, fica para uma iteração seguinte.
    """
    df_labeled = run_labeling_pipeline()
    df_labeled = df_labeled.dropna(subset=["duration", "event"])
    df_labeled["duration"] = df_labeled["duration"].clip(lower=1)

    splitter = TimeSeriesEmbargoSplitter(
        n_splits=3, horizon_days=30, tolerance_days=7, reactivation_days=30
    )

    jobs = []
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(df_labeled)):
        if len(train_idx) == 0 or len(val_idx) == 0:
            logging.warning(f"Fold {fold_idx}: sem dados suficientes, pulando.")
            continue

        df_train = df_labeled.iloc[train_idx]
        df_val = df_labeled.iloc[val_idx]

        if df_val["event"].sum() == 0:
            logging.warning(f"Fold {fold_idx}: nenhum evento de churn na validação, pulando.")
            continue

        for model_name in ("cph", "gbs"):
            jobs.append((model_name, df_train, df_val, fold_idx))

    with log_duration("treino paralelo de todos os folds/candidatos"):
        results = run_parallel_jobs(_train_and_score, jobs, n_jobs=-1)

    for r in sorted(results, key=lambda r: (r["fold"], r["model"])):
        logging.info(
            f"Fold {r['fold']} | {r['model'].upper()} | Treino: {r['n_train']} | "
            f"Validação: {r['n_val']} | C-index treino: {r['c_index_train']:.4f} | "
            f"C-index validação: {r['c_index_val']:.4f} | versão registrada: {r['version']}"
        )


if __name__ == "__main__":
    run_training_pipeline()
