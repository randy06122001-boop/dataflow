"""Transformation engine — applies a sequence of transforms defined in YAML config."""

import pandas as pd
import numpy as np
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class TransformEngine:
    """Apply a declarative sequence of transformations to a DataFrame.
    
    Supported transform types:
        - rename_columns: {old: new, ...}
        - drop_columns: [col1, col2, ...]
        - filter_rows: SQL-style query string
        - fill_na: {column: value} or {column: "method:ffill"}
        - cast_types: {column: "float", column2: "datetime"}
        - add_column: {name: str, expr: str}  (Python expression using df)
        - sort: {by: [col], ascending: [true/false]}
        - deduplicate: {subset: [cols], keep: "first"/"last"}
        - rolling: {column: str, window: int, func: "mean"/"std"/"sum", output: str}
        - groupby_agg: {by: [cols], aggs: {col: "mean"}}
    """

    VALID_TYPES = {
        "rename_columns", "drop_columns", "filter_rows", "fill_na",
        "cast_types", "add_column", "sort", "deduplicate",
        "rolling", "groupby_agg",
    }

    def __init__(self, transforms: List[Dict[str, Any]]):
        self.transforms = transforms
        self.history: List[Dict[str, Any]] = []

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all transforms sequentially."""
        self.history = []

        for i, t in enumerate(self.transforms):
            t_type = t.get("type")
            if t_type not in self.VALID_TYPES:
                logger.warning(f"Unknown transform type '{t_type}', skipping.")
                continue

            rows_before = len(df)
            cols_before = set(df.columns)

            try:
                df = getattr(self, f"_apply_{t_type}")(df, t)
            except Exception as e:
                logger.error(f"Transform {i} ({t_type}) failed: {e}")
                self.history.append({"step": i, "type": t_type, "status": "failed", "error": str(e)})
                continue

            self.history.append({
                "step": i,
                "type": t_type,
                "status": "success",
                "rows_before": rows_before,
                "rows_after": len(df),
                "cols_added": list(set(df.columns) - cols_before),
                "cols_removed": list(cols_before - set(df.columns)),
            })
            logger.info(f"Transform {i} ({t_type}): {rows_before} -> {len(df)} rows")

        return df

    # --- Individual transform implementations ---

    def _apply_rename_columns(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        mapping = t.get("mapping", {})
        return df.rename(columns=mapping)

    def _apply_drop_columns(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        cols = t.get("columns", [])
        existing = [c for c in cols if c in df.columns]
        return df.drop(columns=existing)

    def _apply_filter_rows(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        query = t.get("query", "")
        return df.query(query) if query else df

    def _apply_fill_na(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        fills = t.get("mapping", {})
        for col, val in fills.items():
            if col not in df.columns:
                continue
            if isinstance(val, str) and val.startswith("method:"):
                method = val.split(":")[1]
                df[col] = df[col].fillna(method=method) if method in ("ffill", "bfill") else df[col].fillna(method="ffill")
            else:
                df[col] = df[col].fillna(val)
        return df

    def _apply_cast_types(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        casts = t.get("mapping", {})
        for col, dtype in casts.items():
            if col not in df.columns:
                continue
            if dtype == "datetime":
                df[col] = pd.to_datetime(df[col], errors="coerce")
            elif dtype == "numeric":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = df[col].astype(dtype)
        return df

    def _apply_add_column(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        name = t.get("name")
        expr = t.get("expr")
        if name and expr:
            df[name] = df.eval(expr)
        return df

    def _apply_sort(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        by = t.get("by", [])
        ascending = t.get("ascending", [True] * len(by))
        if by:
            df = df.sort_values(by=by, ascending=ascending).reset_index(drop=True)
        return df

    def _apply_deduplicate(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        subset = t.get("subset", None)
        keep = t.get("keep", "first")
        return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)

    def _apply_rolling(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        col = t.get("column")
        window = t.get("window", 20)
        func = t.get("func", "mean")
        output = t.get("output", f"{col}_rolling_{func}_{window}")
        group_by = t.get("group_by", None)

        if col not in df.columns:
            return df

        if group_by:
            df[output] = df.groupby(group_by)[col].transform(
                lambda x: getattr(x.rolling(window, min_periods=1), func)()
            )
        else:
            df[output] = getattr(df[col].rolling(window, min_periods=1), func)()
        return df

    def _apply_groupby_agg(self, df: pd.DataFrame, t: dict) -> pd.DataFrame:
        by = t.get("by", [])
        aggs = t.get("aggs", {})
        if by and aggs:
            return df.groupby(by).agg(aggs).reset_index()
        return df
