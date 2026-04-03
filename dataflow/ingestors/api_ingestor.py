"""Generic REST API ingestor."""

import pandas as pd
import requests
import logging
from typing import Any, Dict
from .base import BaseIngestor

logger = logging.getLogger(__name__)


class APIIngestor(BaseIngestor):
    """Ingest data from REST API endpoints."""

    def validate_config(self) -> bool:
        if "url" not in self.config:
            raise ValueError(f"[{self.name}] API ingestor requires 'url' in config.")
        return True

    def ingest(self) -> pd.DataFrame:
        self.validate_config()
        url = self.config["url"]
        method = self.config.get("method", "GET").upper()
        headers = self.config.get("headers", {})
        params = self.config.get("params", {})
        json_path = self.config.get("json_path", None)  # dot-notation path into response
        timeout = self.config.get("timeout", 30)

        logger.info(f"[{self.name}] Fetching from {url}")
        resp = requests.request(method, url, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()

        data = resp.json()

        # Navigate into nested JSON if json_path specified (e.g., "data.results")
        if json_path:
            for key in json_path.split("."):
                data = data[key]

        df = pd.DataFrame(data) if isinstance(data, list) else pd.json_normalize(data)

        self.metadata = {
            "source": url,
            "status_code": resp.status_code,
            "rows": len(df),
            "columns": list(df.columns),
        }
        logger.info(f"[{self.name}] Loaded {len(df)} rows from API")
        return df
