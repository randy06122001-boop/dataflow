"""Yahoo Finance market data ingestor."""

import pandas as pd
import yfinance as yf
import logging
from typing import Any, Dict, List
from datetime import datetime
from .base import BaseIngestor

logger = logging.getLogger(__name__)


class YahooFinanceIngestor(BaseIngestor):
    """Ingest financial market data from Yahoo Finance.
    
    Config options:
        tickers: list of ticker symbols
        period: data period (e.g., '5y', '1y', '6mo')
        interval: data interval (e.g., '1d', '1wk')
        start: start date (YYYY-MM-DD), overrides period
        end: end date (YYYY-MM-DD)
    """

    def validate_config(self) -> bool:
        if "tickers" not in self.config:
            raise ValueError(f"[{self.name}] Yahoo Finance ingestor requires 'tickers' list.")
        tickers = self.config["tickers"]
        if not isinstance(tickers, list) or len(tickers) == 0:
            raise ValueError(f"[{self.name}] 'tickers' must be a non-empty list.")
        return True

    def ingest(self) -> pd.DataFrame:
        self.validate_config()

        tickers: List[str] = self.config["tickers"]
        period = self.config.get("period", "2y")
        interval = self.config.get("interval", "1d")
        start = self.config.get("start", None)
        end = self.config.get("end", None)

        logger.info(f"[{self.name}] Downloading {len(tickers)} tickers: {tickers}")

        all_frames = []
        failed = []

        for ticker in tickers:
            try:
                t = yf.Ticker(ticker)
                if start:
                    hist = t.history(start=start, end=end, interval=interval)
                else:
                    hist = t.history(period=period, interval=interval)

                if hist.empty:
                    logger.warning(f"[{self.name}] No data for {ticker}")
                    failed.append(ticker)
                    continue

                hist = hist.reset_index()
                hist["Ticker"] = ticker

                # Fetch additional info
                try:
                    info = t.info
                    hist["Sector"] = info.get("sector", "Unknown")
                    hist["Industry"] = info.get("industry", "Unknown")
                    hist["MarketCap"] = info.get("marketCap", None)
                except Exception:
                    hist["Sector"] = "Unknown"
                    hist["Industry"] = "Unknown"
                    hist["MarketCap"] = None

                all_frames.append(hist)
                logger.info(f"[{self.name}] {ticker}: {len(hist)} rows")
            except Exception as e:
                logger.error(f"[{self.name}] Failed to download {ticker}: {e}")
                failed.append(ticker)

        if not all_frames:
            raise RuntimeError(f"[{self.name}] No data downloaded for any ticker.")

        df = pd.concat(all_frames, ignore_index=True)

        # Standardize column names
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]

        # Add computed fields
        if "Close" in df.columns:
            df["Daily_Return"] = df.groupby("Ticker")["Close"].pct_change()
            df["Cumulative_Return"] = df.groupby("Ticker")["Daily_Return"].transform(
                lambda x: (1 + x).cumprod() - 1
            )

        self.metadata = {
            "source": "Yahoo Finance",
            "tickers": tickers,
            "failed_tickers": failed,
            "rows": len(df),
            "columns": list(df.columns),
            "date_range": {
                "start": str(df["Date"].min()) if "Date" in df.columns else None,
                "end": str(df["Date"].max()) if "Date" in df.columns else None,
            },
        }
        logger.info(f"[{self.name}] Total: {len(df)} rows across {len(all_frames)} tickers")
        return df
