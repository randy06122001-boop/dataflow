"""DataFlow Streamlit Dashboard — Data quality, pipeline monitoring, and LLM queries."""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime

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
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .quality-pass { color: #4ade80; }
    .quality-fail { color: #f87171; }
    .quality-warn { color: #fbbf24; }
    
    div[data-testid="stSidebar"] {
        background: #0f172a;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# --- Helper functions ---

def load_data():
    """Load the most recent processed dataset."""
    processed_dir = Path("data/processed")
    if not processed_dir.exists():
        return None

    # Find latest parquet or csv
    files = sorted(processed_dir.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        files = sorted(processed_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None

    path = files[0]
    if path.suffix == ".parquet":
        return pd.read_parquet(path), path
    else:
        return pd.read_csv(path), path


def load_quality_reports():
    """Load all quality reports."""
    report_dir = Path("data/quality_reports")
    if not report_dir.exists():
        return []

    reports = []
    for f in sorted(report_dir.glob("*.json"), reverse=True):
        try:
            with open(f) as fh:
                reports.append(json.load(fh))
        except Exception:
            continue
    return reports


def load_run_history():
    """Load pipeline run history."""
    path = Path("data/run_history.json")
    if not path.exists():
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return []


def quality_score_color(score):
    if score >= 90:
        return "#4ade80"
    elif score >= 70:
        return "#fbbf24"
    else:
        return "#f87171"


# --- Sidebar ---

st.sidebar.title("📊 DataFlow")
st.sidebar.caption("Modular Data Pipeline Framework")
st.sidebar.divider()

page = st.sidebar.radio("Navigation", [
    "Overview",
    "Data Explorer",
    "Quality Report",
    "Pipeline History",
    "LLM Query",
])

st.sidebar.divider()
st.sidebar.caption(f"Last refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# Refresh button
if st.sidebar.button("🔄 Refresh Data"):
    st.rerun()


# --- Load data ---
data_result = load_data()
if data_result:
    df, data_path = data_result
else:
    df, data_path = None, None

quality_reports = load_quality_reports()
run_history = load_run_history()


# ==========================
# PAGE: Overview
# ==========================
if page == "Overview":
    st.title("DataFlow Dashboard")
    st.caption("Pipeline monitoring, data quality, and analytics")

    if df is None:
        st.warning("No processed data found. Run `python -m dataflow.cli run configs/market_data.yaml` first.")
        st.stop()

    # --- Metrics Row ---
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{len(df):,}</p>
            <p class="metric-label">Total Rows</p>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{len(df.columns)}</p>
            <p class="metric-label">Columns</p>
        </div>""", unsafe_allow_html=True)

    with col3:
        n_tickers = df["Ticker"].nunique() if "Ticker" in df.columns else 0
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{n_tickers}</p>
            <p class="metric-label">Assets</p>
        </div>""", unsafe_allow_html=True)

    with col4:
        if quality_reports:
            qscore = quality_reports[0]["overall_score"]
            color = quality_score_color(qscore)
        else:
            qscore = "—"
            color = "#94a3b8"
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value" style="color: {color}">{qscore}</p>
            <p class="metric-label">Quality Score</p>
        </div>""", unsafe_allow_html=True)

    with col5:
        n_runs = len(run_history)
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{n_runs}</p>
            <p class="metric-label">Pipeline Runs</p>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # --- Charts ---
    left, right = st.columns(2)

    with left:
        st.subheader("Price Trends (Normalized)")
        if "Ticker" in df.columns and "Date" in df.columns and "Close" in df.columns:
            # Normalize to 100 base
            norm_df = df.copy()
            norm_df["Date"] = pd.to_datetime(norm_df["Date"])
            first_prices = norm_df.groupby("Ticker")["Close"].transform("first")
            norm_df["Normalized"] = (norm_df["Close"] / first_prices) * 100

            fig = px.line(
                norm_df, x="Date", y="Normalized", color="Ticker",
                template="plotly_dark",
            )
            fig.update_layout(
                height=400, margin=dict(l=20, r=20, t=30, b=20),
                legend=dict(orientation="h", y=-0.15),
                yaxis_title="Indexed (100 = Start)",
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Volatility Heatmap (20d)")
        if "Ticker" in df.columns and "Volatility_20d" in df.columns:
            vol_df = df.copy()
            vol_df["Date"] = pd.to_datetime(vol_df["Date"])
            vol_df["Month"] = vol_df["Date"].dt.to_period("M").astype(str)

            pivot = vol_df.groupby(["Ticker", "Month"])["Volatility_20d"].mean().reset_index()
            pivot_table = pivot.pivot(index="Ticker", columns="Month", values="Volatility_20d")

            # Keep last 12 months
            pivot_table = pivot_table.iloc[:, -12:]

            fig = px.imshow(
                pivot_table, aspect="auto",
                color_continuous_scale="YlOrRd",
                template="plotly_dark",
            )
            fig.update_layout(
                height=400, margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    # --- Quality trend ---
    if len(quality_reports) > 1:
        st.subheader("Quality Score Trend")
        q_df = pd.DataFrame([
            {"timestamp": r["timestamp"][:19], "score": r["overall_score"]}
            for r in quality_reports
        ])
        q_df["timestamp"] = pd.to_datetime(q_df["timestamp"])
        fig = px.line(q_df, x="timestamp", y="score", template="plotly_dark",
                      markers=True)
        fig.update_layout(
            height=250, margin=dict(l=20, r=20, t=20, b=20),
            yaxis=dict(range=[0, 100]),
            yaxis_title="Score",
        )
        fig.add_hline(y=90, line_dash="dash", line_color="#4ade80", opacity=0.5)
        fig.add_hline(y=70, line_dash="dash", line_color="#fbbf24", opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)


# ==========================
# PAGE: Data Explorer
# ==========================
elif page == "Data Explorer":
    st.title("Data Explorer")

    if df is None:
        st.warning("No data loaded.")
        st.stop()

    # Filters
    col1, col2, col3 = st.columns(3)

    with col1:
        if "Ticker" in df.columns:
            tickers = st.multiselect("Ticker", options=sorted(df["Ticker"].unique()),
                                     default=sorted(df["Ticker"].unique())[:3])
        else:
            tickers = None

    with col2:
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            min_date = df["Date"].min().date()
            max_date = df["Date"].max().date()
            date_range = st.date_input("Date Range", value=(min_date, max_date),
                                       min_value=min_date, max_value=max_date)

    with col3:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        y_col = st.selectbox("Metric", options=numeric_cols, index=numeric_cols.index("Close") if "Close" in numeric_cols else 0)

    # Apply filters
    filtered = df.copy()
    if tickers and "Ticker" in df.columns:
        filtered = filtered[filtered["Ticker"].isin(tickers)]
    if "Date" in df.columns and len(date_range) == 2:
        filtered = filtered[
            (filtered["Date"].dt.date >= date_range[0]) &
            (filtered["Date"].dt.date <= date_range[1])
        ]

    # Chart
    if "Ticker" in filtered.columns and "Date" in filtered.columns:
        fig = px.line(filtered, x="Date", y=y_col, color="Ticker", template="plotly_dark")
        fig.update_layout(height=450, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Schema
    with st.expander("Schema & Profiling", expanded=False):
        schema_data = []
        for col_name in filtered.columns:
            schema_data.append({
                "Column": col_name,
                "Type": str(filtered[col_name].dtype),
                "Non-Null": filtered[col_name].notna().sum(),
                "Null %": f"{filtered[col_name].isnull().mean():.1%}",
                "Unique": filtered[col_name].nunique(),
            })
        st.dataframe(pd.DataFrame(schema_data), use_container_width=True, hide_index=True)

    # Data table
    st.subheader("Data Table")
    st.dataframe(filtered.tail(100), use_container_width=True, hide_index=True)


# ==========================
# PAGE: Quality Report
# ==========================
elif page == "Quality Report":
    st.title("Data Quality Report")

    if not quality_reports:
        st.warning("No quality reports found. Run a pipeline first.")
        st.stop()

    report = quality_reports[0]  # Most recent

    # Overall score
    score = report["overall_score"]
    color = quality_score_color(score)

    st.markdown(f"""
    <div style="text-align: center; padding: 30px;">
        <h1 style="font-size: 4rem; color: {color}; margin: 0;">{score:.1f}</h1>
        <p style="color: #94a3b8; font-size: 1.1rem;">Overall Quality Score</p>
    </div>
    """, unsafe_allow_html=True)

    # Summary metrics
    summary = report["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Checks", summary["total_checks"])
    c2.metric("Passed", summary["passed"])
    c3.metric("Failed", summary["failed"])
    c4.metric("Warnings", summary["warnings"])

    st.divider()

    # Individual checks
    st.subheader("Check Details")
    for check in report["checks"]:
        status = check.get("status", "?")
        icon = {"pass": "✅", "fail": "❌", "warn": "⚠️", "error": "🔴"}.get(status, "❓")
        check_score = check.get("score", 0)

        with st.expander(f"{icon} {check['type']} — {check['message']} (score: {check_score:.2f})"):
            if check.get("details"):
                st.json(check["details"])

    # Score breakdown chart
    if len(report["checks"]) > 1:
        st.subheader("Score Breakdown")
        check_df = pd.DataFrame([
            {"Check": c["type"], "Score": c.get("score", 0) * 100, "Weight": c.get("weight", 1)}
            for c in report["checks"]
        ])
        fig = px.bar(check_df, x="Check", y="Score", template="plotly_dark",
                     color="Score", color_continuous_scale=["#f87171", "#fbbf24", "#4ade80"])
        fig.update_layout(
            height=350, margin=dict(l=20, r=20, t=30, b=20),
            yaxis=dict(range=[0, 100]),
            showlegend=False,
        )
        fig.add_hline(y=90, line_dash="dash", line_color="#4ade80", opacity=0.5, annotation_text="Good")
        fig.add_hline(y=70, line_dash="dash", line_color="#fbbf24", opacity=0.5, annotation_text="Warning")
        st.plotly_chart(fig, use_container_width=True)


# ==========================
# PAGE: Pipeline History
# ==========================
elif page == "Pipeline History":
    st.title("Pipeline Run History")

    if not run_history:
        st.warning("No runs recorded yet.")
        st.stop()

    # Summary
    successful = sum(1 for r in run_history if r["status"] == "success")
    failed = sum(1 for r in run_history if r["status"] == "failed")
    avg_time = np.mean([r["elapsed_seconds"] for r in run_history])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Runs", len(run_history))
    c2.metric("Successful", successful)
    c3.metric("Failed", failed)
    c4.metric("Avg Duration", f"{avg_time:.1f}s")

    st.divider()

    # Run history table
    hist_data = []
    for run in reversed(run_history[-20:]):
        q_score = run.get("stages", {}).get("quality", {}).get("overall_score", "—")
        hist_data.append({
            "Status": "✅" if run["status"] == "success" else "❌",
            "Pipeline": run["pipeline"],
            "Started": run["started_at"][:19],
            "Duration": f"{run['elapsed_seconds']}s",
            "Quality": q_score,
            "Rows": run.get("stages", {}).get("output", {}).get("rows", "—"),
        })
    st.dataframe(pd.DataFrame(hist_data), use_container_width=True, hide_index=True)

    # Duration chart
    st.subheader("Run Duration Over Time")
    dur_df = pd.DataFrame([
        {"time": r["started_at"][:19], "seconds": r["elapsed_seconds"], "status": r["status"]}
        for r in run_history
    ])
    dur_df["time"] = pd.to_datetime(dur_df["time"])
    fig = px.scatter(dur_df, x="time", y="seconds", color="status", template="plotly_dark",
                     color_discrete_map={"success": "#4ade80", "failed": "#f87171"})
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


# ==========================
# PAGE: LLM Query
# ==========================
elif page == "LLM Query":
    st.title("Natural Language Query")
    st.caption("Ask questions about your data using natural language. Requires LM Studio running at localhost:1234.")

    if df is None:
        st.warning("No data loaded.")
        st.stop()

    st.info(f"Dataset: {len(df):,} rows × {len(df.columns)} columns | "
            f"Columns: {', '.join(df.columns[:8])}{'...' if len(df.columns) > 8 else ''}")

    # Query input
    question = st.text_input("Ask a question about your data:",
                             placeholder="e.g., What is the average daily return for each ticker?")

    api_base = st.sidebar.text_input("LLM API Base", value="http://localhost:1234/v1")

    if st.button("Run Query", type="primary") and question:
        with st.spinner("Querying LLM..."):
            try:
                from dataflow.llm import LLMQueryEngine
                engine = LLMQueryEngine(df=df, api_base=api_base)
                result = engine.query(question)

                if result["success"]:
                    st.subheader("Generated Code")
                    st.code(result["code"], language="python")

                    st.subheader("Result")
                    # Try to parse as DataFrame for nice display
                    try:
                        result_val = eval(result["code"].split("result = ")[-1].split("\n")[0],
                                          {"df": df, "pd": pd, "np": np})
                        if isinstance(result_val, (pd.DataFrame, pd.Series)):
                            st.dataframe(result_val, use_container_width=True)
                        else:
                            st.write(result["result"])
                    except Exception:
                        st.write(result["result"])
                else:
                    st.error(f"Query failed: {result['error']}")
                    st.caption("Make sure LM Studio is running with a model loaded at the configured endpoint.")

            except Exception as e:
                st.error(f"Connection error: {e}")
                st.caption("Make sure LM Studio is running at the configured endpoint.")

    # Example queries
    with st.expander("Example queries"):
        examples = [
            "What is the average daily return for each ticker?",
            "Which ticker has the highest volatility?",
            "Show me the correlation matrix of closing prices",
            "What are the top 5 trading days by volume for SPY?",
            "What is the max drawdown for each ticker?",
            "Compare the Sharpe ratio for all tickers",
        ]
        for ex in examples:
            st.code(ex, language=None)

    # Query history
    if "query_history" not in st.session_state:
        st.session_state.query_history = []
