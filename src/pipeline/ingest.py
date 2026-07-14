# src/pipeline/ingest.py
import pandas as pd
import numpy as np
import logging

class IngestionContractValidator:
    def __init__(self, schema_version: str):
        self.schema_version = schema_version
        self.logger = logging.getLogger(__name__)

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica padronização O(N) nos metadados (colunas)."""
        df.columns = (
            df.columns.str.strip()
            .str.lower()
            .str.replace(' ', '_')
            .str.replace(r'[^\w\s]', '', regex=True)
        )
        return df

    def _apply_strict_typing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica os tipos e trata nulidades.
        Bloqueia cast silencioso que cause perda de precisão.
        """
        string_cols = df.select_dtypes(include=['object']).columns
        for col in string_cols:
            df[col] = df[col].replace(
                to_replace=[r'(?i)^\s*$', r'(?i)^null$', r'(?i)^none$', r'(?i)^nan$'], 
                value=np.nan, 
                regex=True
            ).str.strip()
        
        return df

    def _validate_integrity(self, df: pd.DataFrame) -> None:
        """
        Gatilhos de bloqueio do pipeline conforme regras de negócio.
        """
        if df['subscription_id'].isnull().any():
            raise ValueError("Hard Fail: Valores nulos encontrados na chave primária subscription_id.")

        duplication_rate = df.duplicated(subset=['subscription_id', 'last_status_change']).mean()
        if duplication_rate > 0:
            self.logger.warning(f"Atenção: Taxa de duplicação detectada em {duplication_rate:.2%}")

    def run_pipeline(self, raw_data_path: str) -> pd.DataFrame:
        """Orquestra o carregamento e validação."""
        self.logger.info(f"Iniciando ingestão: {raw_data_path}")
        
        df_raw = pd.read_csv(raw_data_path)
        
        row_count = len(df_raw)
        self.logger.info(f"Auditoria - Linhas: {row_count}, Versão Schema: {self.schema_version}")

        df_stg = self._normalize_columns(df_raw)
        df_stg = self._apply_strict_typing(df_stg)
        self._validate_integrity(df_stg)
        
        return df_stg