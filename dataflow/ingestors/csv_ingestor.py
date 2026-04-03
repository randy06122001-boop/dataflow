"""CSV file ingestor."""

import pandas as pd
import logging
from pathlib import Path
from typing import Any, Dict
from .base import BaseIngestor

logger = logging.getLogger(__name__)


class CSVIngestor(BaseIngestor):
    """Ingest data from CSV files."""

    def validate_config(self) -> bool:
        if "path" not in self.config:
            raise ValueError(f"[{self.name}] CSV ingestor requires 'path' in config.")
        path = Path(self.config["path"])
        if not path.exists():
            raise FileNotFoundError(f"[{self.name}] File not found: {path}")
        return True

    def ingest(self) -> pd.DataFrame:
        self.validate_config()
        path = self.config["path"]
        read_opts = self.config.get("read_options", {})

        logger.info(f"[{self.name}] Ingesting CSV from {path}")
        df = pd.read_csv(path, **read_opts)

        self.metadata = {
            "source": str(path),
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
        logger.info(f"[{self.name}] Loaded {len(df)} rows, {len(df.columns)} columns")
        return df
