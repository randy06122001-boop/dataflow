"""SQL database ingestor."""

import pandas as pd
import logging
from typing import Any, Dict
from .base import BaseIngestor

logger = logging.getLogger(__name__)


class SQLIngestor(BaseIngestor):
    """Ingest data from SQL databases via SQLAlchemy connection strings."""

    def validate_config(self) -> bool:
        if "connection_string" not in self.config:
            raise ValueError(f"[{self.name}] SQL ingestor requires 'connection_string'.")
        if "query" not in self.config:
            raise ValueError(f"[{self.name}] SQL ingestor requires 'query'.")
        return True

    def ingest(self) -> pd.DataFrame:
        self.validate_config()
        from sqlalchemy import create_engine

        conn_str = self.config["connection_string"]
        query = self.config["query"]

        logger.info(f"[{self.name}] Executing SQL query")
        engine = create_engine(conn_str)

        with engine.connect() as conn:
            df = pd.read_sql(query, conn)

        self.metadata = {
            "source": conn_str.split("@")[-1] if "@" in conn_str else "local_db",
            "query": query[:200],
            "rows": len(df),
            "columns": list(df.columns),
        }
        logger.info(f"[{self.name}] Loaded {len(df)} rows from SQL")
        return df
