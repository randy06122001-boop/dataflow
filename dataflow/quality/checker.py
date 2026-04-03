"""Data quality checker — schema validation, null checks, anomaly detection, scoring."""

import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class QualityChecker:
    """Run automated data quality checks and produce a scored report.
    
    Check types (configurable via YAML):
        - null_check: flag columns exceeding a null threshold
        - type_check: verify columns match expected dtypes
        - range_check: verify numeric columns fall within bounds
        - uniqueness_check: verify uniqueness constraints
        - freshness_check: verify most recent date within expected recency
        - anomaly_check: z-score based outlier detection
        - completeness_check: overall row/column completeness
        - custom_check: arbitrary pandas query returning violating rows
    """

    def __init__(self, checks: List[Dict[str, Any]], report_dir: str = "data/quality_reports"):
        self.checks = checks
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.results: List[Dict[str, Any]] = []
        self.overall_score: float = 0.0

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run all quality checks and produce a scored report."""
        self.results = []
        total_weight = 0
        weighted_score = 0

        for check in self.checks:
            c_type = check.get("type")
            weight = check.get("weight", 1.0)
            handler = getattr(self, f"_check_{c_type}", None)

            if handler is None:
                logger.warning(f"Unknown check type: {c_type}")
                continue

            try:
                result = handler(df, check)
                result["type"] = c_type
                result["weight"] = weight
                self.results.append(result)

                total_weight += weight
                weighted_score += result["score"] * weight

            except Exception as e:
                logger.error(f"Check {c_type} failed: {e}")
                self.results.append({
                    "type": c_type, "weight": weight,
                    "score": 0.0, "status": "error", "message": str(e),
                })
                total_weight += weight

        self.overall_score = (weighted_score / total_weight * 100) if total_weight > 0 else 0
        report = self._build_report(df)
        self._save_report(report)
        return report

    # --- Individual check implementations ---

    def _check_null_check(self, df: pd.DataFrame, check: dict) -> dict:
        columns = check.get("columns", list(df.columns))
        threshold = check.get("threshold", 0.05)  # max 5% nulls by default

        violations = {}
        for col in columns:
            if col in df.columns:
                null_pct = df[col].isnull().mean()
                if null_pct > threshold:
                    violations[col] = round(null_pct, 4)

        passed = len(violations) == 0
        score = 1.0 - (len(violations) / max(len(columns), 1))
        return {
            "status": "pass" if passed else "fail",
            "score": max(score, 0),
            "message": f"{len(violations)} columns exceed {threshold:.0%} null threshold",
            "details": violations,
        }

    def _check_type_check(self, df: pd.DataFrame, check: dict) -> dict:
        expected = check.get("expected_types", {})
        violations = {}

        for col, expected_type in expected.items():
            if col not in df.columns:
                violations[col] = {"expected": expected_type, "actual": "MISSING"}
                continue
            actual = str(df[col].dtype)
            if expected_type not in actual:
                violations[col] = {"expected": expected_type, "actual": actual}

        passed = len(violations) == 0
        score = 1.0 - (len(violations) / max(len(expected), 1))
        return {
            "status": "pass" if passed else "fail",
            "score": max(score, 0),
            "message": f"{len(violations)} type mismatches",
            "details": violations,
        }

    def _check_range_check(self, df: pd.DataFrame, check: dict) -> dict:
        rules = check.get("rules", [])
        violations = {}

        for rule in rules:
            col = rule["column"]
            if col not in df.columns:
                continue
            min_val = rule.get("min", None)
            max_val = rule.get("max", None)
            series = df[col].dropna()

            out_of_range = 0
            if min_val is not None:
                out_of_range += (series < min_val).sum()
            if max_val is not None:
                out_of_range += (series > max_val).sum()

            if out_of_range > 0:
                violations[col] = {"out_of_range_count": int(out_of_range), "total": len(series)}

        passed = len(violations) == 0
        score = 1.0 - (len(violations) / max(len(rules), 1))
        return {
            "status": "pass" if passed else "fail",
            "score": max(score, 0),
            "message": f"{len(violations)} range violations",
            "details": violations,
        }

    def _check_uniqueness_check(self, df: pd.DataFrame, check: dict) -> dict:
        columns = check.get("columns", [])
        dupes = df.duplicated(subset=columns, keep=False).sum() if columns else 0
        total = len(df)
        dupe_pct = dupes / total if total > 0 else 0

        return {
            "status": "pass" if dupes == 0 else "fail",
            "score": 1.0 - dupe_pct,
            "message": f"{dupes} duplicate rows on {columns}",
            "details": {"duplicate_count": int(dupes), "duplicate_pct": round(dupe_pct, 4)},
        }

    def _check_freshness_check(self, df: pd.DataFrame, check: dict) -> dict:
        date_col = check.get("date_column", "Date")
        max_age_days = check.get("max_age_days", 7)

        if date_col not in df.columns:
            return {"status": "fail", "score": 0, "message": f"Column {date_col} not found", "details": {}}

        dates = pd.to_datetime(df[date_col], utc=True)
        latest = dates.max()
        now = pd.Timestamp.now(tz="UTC")
        age = (now - latest).days

        passed = age <= max_age_days
        score = max(0, 1.0 - (age / max(max_age_days * 3, 1)))
        return {
            "status": "pass" if passed else "fail",
            "score": min(score, 1.0),
            "message": f"Most recent data: {latest.date()} ({age} days old, limit: {max_age_days})",
            "details": {"latest_date": str(latest.date()), "age_days": age},
        }

    def _check_anomaly_check(self, df: pd.DataFrame, check: dict) -> dict:
        columns = check.get("columns", [])
        z_threshold = check.get("z_threshold", 3.0)
        anomalies = {}

        for col in columns:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            series = df[col].dropna()
            if len(series) < 10:
                continue
            mean, std = series.mean(), series.std()
            if std == 0:
                continue
            z_scores = ((series - mean) / std).abs()
            n_anomalies = (z_scores > z_threshold).sum()
            if n_anomalies > 0:
                anomalies[col] = {
                    "count": int(n_anomalies),
                    "pct": round(n_anomalies / len(series), 4),
                    "max_z": round(z_scores.max(), 2),
                }

        total_checked = len([c for c in columns if c in df.columns])
        score = 1.0 - (len(anomalies) / max(total_checked, 1))
        return {
            "status": "pass" if not anomalies else "warn",
            "score": max(score, 0),
            "message": f"{len(anomalies)} columns with z>{z_threshold} anomalies",
            "details": anomalies,
        }

    def _check_completeness_check(self, df: pd.DataFrame, check: dict) -> dict:
        total_cells = df.shape[0] * df.shape[1]
        non_null = df.notna().sum().sum()
        completeness = non_null / total_cells if total_cells > 0 else 0

        threshold = check.get("threshold", 0.95)
        return {
            "status": "pass" if completeness >= threshold else "fail",
            "score": completeness,
            "message": f"Dataset is {completeness:.1%} complete (threshold: {threshold:.0%})",
            "details": {
                "total_cells": int(total_cells),
                "non_null_cells": int(non_null),
                "completeness_pct": round(completeness, 4),
            },
        }

    def _check_custom_check(self, df: pd.DataFrame, check: dict) -> dict:
        name = check.get("name", "custom")
        query = check.get("query", "")
        if not query:
            return {"status": "skip", "score": 1.0, "message": "No query provided", "details": {}}

        violating = df.query(query)
        passed = len(violating) == 0
        score = 1.0 - (len(violating) / max(len(df), 1))
        return {
            "status": "pass" if passed else "fail",
            "score": max(score, 0),
            "message": f"[{name}] {len(violating)} rows match violation query",
            "details": {"violating_rows": len(violating)},
        }

    # --- Report generation ---

    def _build_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        return {
            "timestamp": datetime.now().isoformat(),
            "overall_score": round(self.overall_score, 1),
            "dataset_shape": {"rows": df.shape[0], "columns": df.shape[1]},
            "checks": self.results,
            "summary": {
                "total_checks": len(self.results),
                "passed": sum(1 for r in self.results if r.get("status") == "pass"),
                "failed": sum(1 for r in self.results if r.get("status") == "fail"),
                "warnings": sum(1 for r in self.results if r.get("status") == "warn"),
                "errors": sum(1 for r in self.results if r.get("status") == "error"),
            },
        }

    def _save_report(self, report: Dict[str, Any]):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.report_dir / f"quality_report_{ts}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Quality report saved to {path}")
