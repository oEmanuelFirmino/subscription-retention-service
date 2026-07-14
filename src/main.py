import logging
import pandas as pd
from src.pipeline.ingest import IngestionContractValidator
from src.features.labels import SurvivalTargetGenerator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_labeling_pipeline() -> pd.DataFrame:
    """
    Constrói o dataset rotulado (duration/event) por data de corte, a partir da
    base histórica de assinaturas. Etapas ainda pendentes (não fazem parte deste
    passo): expandir features point-in-time (fase 3) e treinar modelos de
    sobrevivência CPH/RSF/GBS (fase 4).
    """
    validator = IngestionContractValidator(schema_version="v1.0")
    df_curated = validator.run_pipeline("data/01_raw/assinaturas_historico.csv")

    target_gen = SurvivalTargetGenerator(
        valid_churn_statuses=("cancelled", "on-hold", "pending-cancel"),
        reactivation_days=30,
    )

    datas_de_corte = pd.date_range(start="2025-01-01", end="2025-12-01", freq="MS")
    df_labeled = pd.concat(
        [target_gen.generate_targets(df_curated, t_c) for t_c in datas_de_corte],
        ignore_index=True,
    )

    logging.info(
        f"Dataset rotulado (duration/event) construído: {len(df_labeled)} linhas "
        f"em {len(datas_de_corte)} snapshots. Próximos passos: features point-in-time "
        "(fase 3) e modelos de sobrevivência (fase 4)."
    )

    return df_labeled


if __name__ == "__main__":
    run_labeling_pipeline()
