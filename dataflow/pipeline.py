"""Core pipeline engine — orchestrates ingestion, transformation, quality checks, and output."""

import yaml
import json
import pandas as pd
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .ingestors import CSVIngestor, APIIngestor, SQLIngestor, YahooFinanceIngestor
from .transformers import TransformEngine
from .quality import QualityChecker

logger = logging.getLogger(__name__)

INGESTOR_MAP = {
    "csv": CSVIngestor,
    "api": APIIngestor,
    "sql": SQLIngestor,
    "yahoo_finance": YahooFinanceIngestor,
}


class Pipeline:
    """Main pipeline class — reads YAML config and executes the full ETL flow.
    
    Usage:
        pipeline = Pipeline("configs/market_data.yaml")
        result = pipeline.run()
    """

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)

        self.name = self.config.get("pipeline", {}).get("name", "unnamed")
        self.output_dir = Path(self.config.get("pipeline", {}).get("output_dir", "data/processed"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.run_log_path = Path(self.config.get("pipeline", {}).get("run_log", "data/run_history.json"))
        self.run_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.df: Optional[pd.DataFrame] = None
        self.run_metadata: Dict[str, Any] = {}

    def run(self) -> Dict[str, Any]:
        """Execute the full pipeline: ingest → transform → quality check → output."""
        start_time = time.time()
        logger.info(f"{'='*60}")
        logger.info(f"Pipeline '{self.name}' starting at {datetime.now().isoformat()}")
        logger.info(f"{'='*60}")

        result = {
            "pipeline": self.name,
            "started_at": datetime.now().isoformat(),
            "status": "running",
            "stages": {},
        }

        try:
            # --- Stage 1: Ingestion ---
            logger.info("Stage 1: Ingestion")
            ingest_config = self.config.get("ingestion", {})
            ingestor_type = ingest_config.get("type")

            if ingestor_type not in INGESTOR_MAP:
                raise ValueError(f"Unknown ingestor type: {ingestor_type}")

            ingestor = INGESTOR_MAP[ingestor_type](ingest_config)
            self.df = ingestor.ingest()
            result["stages"]["ingestion"] = {
                "status": "success",
                "rows": len(self.df),
                "columns": len(self.df.columns),
                "metadata": ingestor.get_metadata(),
            }

            # --- Stage 2: Transformation ---
            transforms_config = self.config.get("transforms", [])
            if transforms_config:
                logger.info("Stage 2: Transformation")
                engine = TransformEngine(transforms_config)
                self.df = engine.apply(self.df)
                result["stages"]["transformation"] = {
                    "status": "success",
                    "rows_after": len(self.df),
                    "history": engine.history,
                }
            else:
                result["stages"]["transformation"] = {"status": "skipped"}

            # --- Stage 3: Quality Checks ---
            quality_config = self.config.get("quality_checks", [])
            if quality_config:
                logger.info("Stage 3: Quality Checks")
                report_dir = self.config.get("pipeline", {}).get(
                    "quality_report_dir", "data/quality_reports"
                )
                checker = QualityChecker(quality_config, report_dir=report_dir)
                quality_report = checker.run(self.df)
                result["stages"]["quality"] = {
                    "status": "success",
                    "overall_score": quality_report["overall_score"],
                    "summary": quality_report["summary"],
                }
            else:
                result["stages"]["quality"] = {"status": "skipped"}

            # --- Stage 4: Output ---
            logger.info("Stage 4: Output")
            output_config = self.config.get("output", {"format": "parquet"})
            output_path = self._write_output(output_config)
            result["stages"]["output"] = {
                "status": "success",
                "path": str(output_path),
                "rows": len(self.df),
                "format": output_config.get("format", "parquet"),
            }

            result["status"] = "success"

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            result["status"] = "failed"
            result["error"] = str(e)

        elapsed = time.time() - start_time
        result["elapsed_seconds"] = round(elapsed, 2)
        result["finished_at"] = datetime.now().isoformat()

        self._log_run(result)
        self.run_metadata = result

        logger.info(f"Pipeline '{self.name}' finished in {elapsed:.1f}s — status: {result['status']}")
        return result

    def _write_output(self, output_config: dict) -> Path:
        """Write the processed DataFrame to disk."""
        fmt = output_config.get("format", "parquet")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_config.get("filename", f"{self.name}_{ts}")

        if fmt == "parquet":
            path = self.output_dir / f"{filename}.parquet"
            self.df.to_parquet(path, index=False)
        elif fmt == "csv":
            path = self.output_dir / f"{filename}.csv"
            self.df.to_csv(path, index=False)
        elif fmt == "sqlite":
            import sqlite3
            db_path = self.output_dir / f"{filename}.db"
            table_name = output_config.get("table_name", self.name)
            conn = sqlite3.connect(db_path)
            self.df.to_sql(table_name, conn, if_exists="replace", index=False)
            conn.close()
            path = db_path
        else:
            path = self.output_dir / f"{filename}.csv"
            self.df.to_csv(path, index=False)

        logger.info(f"Output written to {path}")
        return path

    def _log_run(self, result: dict):
        """Append run metadata to the run history log."""
        history = []
        if self.run_log_path.exists():
            try:
                with open(self.run_log_path) as f:
                    history = json.load(f)
            except (json.JSONDecodeError, Exception):
                history = []

        history.append(result)

        # Keep last 100 runs
        history = history[-100:]

        with open(self.run_log_path, "w") as f:
            json.dump(history, f, indent=2, default=str)

    def get_dataframe(self) -> Optional[pd.DataFrame]:
        """Return the processed DataFrame (available after run())."""
        return self.df
