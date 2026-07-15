import logging
import pandas as pd
from src.pipeline.ingest import IngestionContractValidator
from src.features.snapshots import TemporalSnapshotEngine
from src.features.labels import SurvivalTargetGenerator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_labeling_pipeline() -> pd.DataFrame:
    """
    Constrói o labeled_dataset (features point-in-time + duration/event) por
    data de corte, a partir da base histórica de assinaturas. Etapa ainda
    pendente (fora deste passo): treinar modelos de sobrevivência CPH/RSF/GBS
    (fase 4).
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

    logging.info(
        f"Labeled dataset construído: {len(df_labeled)} linhas em "
        f"{len(datas_de_corte)} snapshots. Próximo passo: modelos de sobrevivência "
        "(fase 4)."
    )

    return df_labeled


if __name__ == "__main__":
    run_labeling_pipeline()
