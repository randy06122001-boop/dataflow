"""Base ingestor interface."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class BaseIngestor(ABC):
    """Abstract base class for all data ingestors."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.name = config.get("name", self.__class__.__name__)
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def ingest(self) -> pd.DataFrame:
        """Fetch data and return as DataFrame."""
        pass

    @abstractmethod
    def validate_config(self) -> bool:
        """Validate that the config has all required fields."""
        pass

    def get_metadata(self) -> Dict[str, Any]:
        """Return metadata about the last ingestion."""
        return self.metadata
