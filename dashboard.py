"""DataFlow Streamlit Dashboard — Data quality, pipeline monitoring, and LLM queries."""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --- Page Config ---
st.set_page_config(
    page_title="DataFlow Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, .stApp { font-family: 'Inter', sans-serif; }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 8px;
    }
    .metric-value { font-size: 2.2rem; font-weight: 700; color: #f8fafc; margin: 0; }
    .metric-label { font-size: 0.85rem; color: #94a3b8; margin-top: 4px;
                    text-transform: uppercase; letter-spacing: 0.05em; }
</style>
""", unsafe_allow_html=True)


# --- Helpers ---

def get_latest_parquet():
    """Find the most recently modified parquet or csv in data/processed/."""
    processed = Path("data/processed")
    if not processed.exists():
        return None, None
    files = sorted(processed.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        files = sorted(processed.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None, None
    p = files[0]
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    return df, p


def load_quality_reports():
    report_dir = Path("data/quality_reports")
    if not report_dir.exists():
        return []
    reports = []
    for f in sorted(report_dir.glob("*.json"), reverse=True):
        try:
            with open(f) as fh:
                reports.append(json.load(fh))
        except Exception:
            pass
    return reports


def load_run_history():
    path = Path("data/run_history.json")
    if not path.exists():
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return []


def quality_color(score):
    if score >= 90: return "#4ade80"
    if score >= 70: return "#fbbf24"
    return "#f87171"


def run_pipeline():
    """Run the market data pipeline and reload the app."""
    from dataflow.pipeline import Pipeline
    with st.spinner("Running pipeline — downloading market data..."):
        try:
            p = Pipeline("configs/market_data.yaml")
            result = p.run()
            if result["status"] == "success":
                st.success(f"Pipeline complete — {result['stages']['output']['rows']:,} rows loaded.")
                st.rerun()
            else:
                st.error(f"Pipeline failed: {result.get('error', 'Unknown error')}")
        except Exception as e:
            st.error(f"Error: {e}")


# --- Auto-run on first load ---
df, data_path = get_latest_parquet()

if df is None:
    # Create necessary dirs
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/quality_reports").mkdir(parents=True, exist_ok=True)

# --- Sidebar ---
st.sidebar.title("📊 DataFlow")
st.sidebar.caption("Modular Data Pipeline Framework")
st.sidebar.divider()

page = st.sidebar.radio("Navigation", [
    "Overview", "Data Explorer", "Quality Report", "Pipeline History", "LLM Query"
])

st.sidebar.divider()

# Run pipeline button always visible
if st.sidebar.button("▶ Run Pipeline", type="primary", use_container_width=True):
    run_pipeline()

st.sidebar.caption(f"Refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
if st.sidebar.button("🔄 Refresh", use_container_width=True):
    st.rerun()

quality_reports = load_quality_reports()
run_history = load_run_history()


# ==========================
# PAGE: Overview
# ==========================
if page == "Overview":
    st.title("DataFlow Dashboard")
    st.caption("Pipeline monitoring · Data quality · Market analytics")

    if df is None:
        st.info("No data loaded yet. Click **▶ Run Pipeline** in the sidebar to fetch market data.")
        st.stop()

    # Metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f'<div class="metric-card"><p class="metric-value">{len(df):,}</p>'
                    f'<p class="metric-label">Rows</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><p class="metric-value">{len(df.columns)}</p>'
                    f'<p class="metric-label">Columns</p></div>', unsafe_allow_html=True)
    with c3:
        n = df["Ticker"].nunique() if "Ticker" in df.columns else 0
        st.markdown(f'<div class="metric-card"><p class="metric-value">{n}</p>'
                    f'<p class="metric-label">Assets</p></div>', unsafe_allow_html=True)
    with c4:
        if quality_reports:
            qs = quality_reports[0]["overall_score"]
            col = quality_color(qs)
        else:
            qs, col = "—", "#94a3b8"
        st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:{col}">{qs}</p>'
                    f'<p class="metric-label">Quality Score</p></div>', unsafe_allow_html=True)
    with c5:
        st.markdown(f'<div class="metric-card"><p class="metric-value">{len(run_history)}</p>'
                    f'<p class="metric-label">Runs</p></div>', unsafe_allow_html=True)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Price Trends (Normalized)")
        if {"Ticker", "Date", "Close"}.issubset(df.columns):
            ndf = df.copy()
            ndf["Date"] = pd.to_datetime(ndf["Date"], utc=True)
            first_px = ndf.groupby("Ticker")["Close"].transform("first")
            ndf["Indexed"] = (ndf["Close"] / first_px) * 100
            fig = px.line(ndf, x="Date", y="Indexed", color="Ticker", template="plotly_dark")
            fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=-0.2),
                              yaxis_title="Indexed (100 = start)")
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("20-Day Volatility Heatmap")
        if {"Ticker", "Date", "Volatility_20d"}.issubset(df.columns):
            vdf = df.copy()
            vdf["Date"] = pd.to_datetime(vdf["Date"], utc=True)
            vdf["Month"] = vdf["Date"].dt.to_period("M").astype(str)
            pivot = vdf.groupby(["Ticker", "Month"])["Volatility_20d"].mean().reset_index()
            pt = pivot.pivot(index="Ticker", columns="Month", values="Volatility_20d").iloc[:, -12:]
            fig = px.imshow(pt, aspect="auto", color_continuous_scale="YlOrRd", template="plotly_dark")
            fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

    # Daily returns distribution
    if {"Ticker", "Daily_Return"}.issubset(df.columns):
        st.subheader("Daily Return Distribution")
        tickers_sel = st.multiselect("Select tickers", sorted(df["Ticker"].unique()),
                                     default=sorted(df["Ticker"].unique())[:5])
        filt = df[df["Ticker"].isin(tickers_sel)] if tickers_sel else df
        fig = px.violin(filt, x="Ticker", y="Daily_Return", box=True,
                        template="plotly_dark", color="Ticker")
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Quality trend
    if len(quality_reports) > 1:
        st.subheader("Quality Score Over Time")
        qdf = pd.DataFrame([{"ts": r["timestamp"][:19], "score": r["overall_score"]}
                             for r in quality_reports])
        qdf["ts"] = pd.to_datetime(qdf["ts"])
        fig = px.line(qdf, x="ts", y="score", template="plotly_dark", markers=True)
        fig.update_layout(height=250, margin=dict(l=10, r=10, t=20, b=10),
                          yaxis=dict(range=[0, 100]))
        fig.add_hline(y=90, line_dash="dash", line_color="#4ade80", opacity=0.5)
        fig.add_hline(y=70, line_dash="dash", line_color="#fbbf24", opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)


# ==========================
# PAGE: Data Explorer
# ==========================
elif page == "Data Explorer":
    st.title("Data Explorer")

    if df is None:
        st.info("Run the pipeline first.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    with c1:
        if "Ticker" in df.columns:
            tickers = st.multiselect("Tickers", sorted(df["Ticker"].unique()),
                                     default=sorted(df["Ticker"].unique())[:4])
        else:
            tickers = []
    with c2:
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], utc=True)
            min_d, max_d = df["Date"].dt.date.min(), df["Date"].dt.date.max()
            date_range = st.date_input("Date Range", value=(min_d, max_d),
                                       min_value=min_d, max_value=max_d)
        else:
            date_range = None
    with c3:
        num_cols = df.select_dtypes("number").columns.tolist()
        default_y = "Close" if "Close" in num_cols else num_cols[0]
        y_col = st.selectbox("Metric", num_cols, index=num_cols.index(default_y))

    filt = df.copy()
    if tickers and "Ticker" in df.columns:
        filt = filt[filt["Ticker"].isin(tickers)]
    if date_range and len(date_range) == 2 and "Date" in filt.columns:
        filt = filt[(filt["Date"].dt.date >= date_range[0]) &
                    (filt["Date"].dt.date <= date_range[1])]

    if "Ticker" in filt.columns and "Date" in filt.columns:
        fig = px.line(filt, x="Date", y=y_col, color="Ticker", template="plotly_dark")
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Schema", expanded=False):
        schema = [{"Column": c, "Type": str(filt[c].dtype),
                   "Non-Null": int(filt[c].notna().sum()),
                   "Null %": f"{filt[c].isnull().mean():.1%}",
                   "Unique": int(filt[c].nunique())}
                  for c in filt.columns]
        st.dataframe(pd.DataFrame(schema), use_container_width=True, hide_index=True)

    st.subheader(f"Last 200 rows ({len(filt):,} total)")
    st.dataframe(filt.tail(200), use_container_width=True, hide_index=True)


# ==========================
# PAGE: Quality Report
# ==========================
elif page == "Quality Report":
    st.title("Data Quality Report")

    if not quality_reports:
        st.info("Run the pipeline to generate a quality report.")
        st.stop()

    report = quality_reports[0]
    score = report["overall_score"]
    col = quality_color(score)

    st.markdown(f"""
    <div style="text-align:center;padding:24px 0">
        <span style="font-size:3.5rem;font-weight:700;color:{col}">{score:.1f}</span>
        <span style="font-size:1.2rem;color:#94a3b8"> / 100</span>
        <p style="color:#94a3b8;margin:4px 0">Overall Quality Score</p>
    </div>""", unsafe_allow_html=True)

    s = report["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Checks", s["total_checks"])
    c2.metric("Passed ✅", s["passed"])
    c3.metric("Failed ❌", s["failed"])
    c4.metric("Warnings ⚠️", s["warnings"])

    st.divider()

    st.subheader("Check Results")
    for chk in report["checks"]:
        status = chk.get("status", "?")
        icon = {"pass": "✅", "fail": "❌", "warn": "⚠️", "error": "🔴"}.get(status, "❓")
        sc = chk.get("score", 0)
        with st.expander(f"{icon} **{chk['type']}** — {chk['message']}  `score: {sc:.2f}`"):
            if chk.get("details"):
                st.json(chk["details"])

    if len(report["checks"]) > 1:
        st.subheader("Score Breakdown")
        cdf = pd.DataFrame([{"Check": c["type"], "Score": c.get("score", 0) * 100}
                             for c in report["checks"]])
        fig = px.bar(cdf, x="Check", y="Score", template="plotly_dark",
                     color="Score", color_continuous_scale=["#f87171", "#fbbf24", "#4ade80"],
                     range_color=[0, 100])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10),
                          yaxis=dict(range=[0, 100]), showlegend=False)
        fig.add_hline(y=90, line_dash="dash", line_color="#4ade80", opacity=0.5)
        fig.add_hline(y=70, line_dash="dash", line_color="#fbbf24", opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)


# ==========================
# PAGE: Pipeline History
# ==========================
elif page == "Pipeline History":
    st.title("Pipeline Run History")

    if not run_history:
        st.info("No runs recorded yet.")
        st.stop()

    ok = sum(1 for r in run_history if r["status"] == "success")
    fail = sum(1 for r in run_history if r["status"] == "failed")
    avg_t = np.mean([r["elapsed_seconds"] for r in run_history])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Runs", len(run_history))
    c2.metric("Successful", ok)
    c3.metric("Failed", fail)
    c4.metric("Avg Duration", f"{avg_t:.1f}s")

    st.divider()

    rows = []
    for r in reversed(run_history[-30:]):
        qs = r.get("stages", {}).get("quality", {}).get("overall_score", "—")
        rows.append({
            "": "✅" if r["status"] == "success" else "❌",
            "Pipeline": r["pipeline"],
            "Started": r["started_at"][:19],
            "Duration": f"{r['elapsed_seconds']}s",
            "Quality": qs,
            "Rows": r.get("stages", {}).get("output", {}).get("rows", "—"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Run Duration")
    ddf = pd.DataFrame([{"time": r["started_at"][:19], "seconds": r["elapsed_seconds"],
                          "status": r["status"]} for r in run_history])
    ddf["time"] = pd.to_datetime(ddf["time"])
    fig = px.scatter(ddf, x="time", y="seconds", color="status", template="plotly_dark",
                     color_discrete_map={"success": "#4ade80", "failed": "#f87171"})
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ==========================
# PAGE: LLM Query
# ==========================
elif page == "LLM Query":
    st.title("Natural Language Query")

    if df is None:
        st.info("Run the pipeline first.")
        st.stop()

    st.info(f"Dataset: **{len(df):,} rows × {len(df.columns)} cols** — "
            f"{', '.join(list(df.columns[:8]))}{'...' if len(df.columns) > 8 else ''}")

    # LLM config
    with st.sidebar:
        st.subheader("LLM Settings")
        api_base = st.text_input("API Base URL", value="http://localhost:1234/v1",
                                  help="LM Studio or any OpenAI-compatible endpoint")
        model = st.text_input("Model name", value="local-model")
        st.caption("Requires a running LM Studio instance or OpenAI-compatible API.")

    st.subheader("Ask a question about your data")
    question = st.text_input("", placeholder="e.g. What is the average daily return for each ticker?")

    if st.button("Run Query", type="primary") and question:
        with st.spinner("Generating answer..."):
            try:
                from dataflow.llm import LLMQueryEngine
                engine = LLMQueryEngine(df=df, api_base=api_base, model=model)
                result = engine.query(question)

                if result["success"]:
                    st.subheader("Generated Code")
                    st.code(result["code"], language="python")
                    st.subheader("Result")
                    # Try to render as dataframe if possible
                    import re
                    try:
                        local_ns = {"df": df, "pd": pd, "np": np}
                        exec(result["code"], local_ns)
                        val = local_ns.get("result")
                        if isinstance(val, (pd.DataFrame, pd.Series)):
                            st.dataframe(val, use_container_width=True)
                        else:
                            st.write(val)
                    except Exception:
                        st.write(result["result"])
                else:
                    st.error(f"Query failed: {result['error']}")
                    st.caption("Make sure your LLM endpoint is running and reachable from this environment.")

            except Exception as e:
                st.error(f"Connection error: {e}")
                st.markdown("""
**On Streamlit Cloud**, the LLM query page requires an external OpenAI-compatible API endpoint
(LM Studio only works locally). Options:
- Point the API Base URL to an OpenAI key endpoint: `https://api.openai.com/v1`
- Or run the dashboard locally: `streamlit run dashboard.py`
""")

    with st.expander("Example questions"):
        for ex in [
            "What is the average daily return for each ticker?",
            "Which ticker has the highest 20-day volatility?",
            "Show the top 5 trading days by volume for SPY",
            "What is the correlation between BTC-USD and QQQ daily returns?",
            "What is the max drawdown for each ticker?",
            "Compare SMA_20 vs SMA_50 crossovers for GLD",
        ]:
            st.code(ex, language=None)
