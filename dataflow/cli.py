"""DataFlow CLI — single entry point for all pipeline operations."""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("dataflow")


def cmd_run(args):
    """Run a pipeline from YAML config."""
    from .pipeline import Pipeline

    pipeline = Pipeline(args.config)
    result = pipeline.run()

    print(f"\n{'='*50}")
    print(f"Pipeline: {result['pipeline']}")
    print(f"Status:   {result['status']}")
    print(f"Duration: {result['elapsed_seconds']}s")

    if "quality" in result.get("stages", {}):
        q = result["stages"]["quality"]
        if q.get("status") == "success":
            score = q["overall_score"]
            bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
            print(f"Quality:  [{bar}] {score:.1f}/100")

    if result["status"] == "success":
        print(f"Output:   {result['stages']['output']['path']}")
    elif "error" in result:
        print(f"Error:    {result['error']}")
    print(f"{'='*50}\n")


def cmd_query(args):
    """Query a processed dataset with natural language."""
    import pandas as pd
    from .llm import LLMQueryEngine

    # Load the dataset
    path = Path(args.data)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        print(f"Unsupported format: {path.suffix}")
        sys.exit(1)

    engine = LLMQueryEngine(
        df=df,
        api_base=args.api_base,
        model=args.model,
    )

    if args.question:
        result = engine.query(args.question)
        if result["success"]:
            print(f"\nCode:\n{result['code']}\n")
            print(f"Result:\n{result['result']}")
        else:
            print(f"Error: {result['error']}")
    else:
        engine.chat()


def cmd_quality(args):
    """Run quality checks on a dataset."""
    import pandas as pd
    import yaml
    from .quality import QualityChecker

    path = Path(args.data)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        print(f"Unsupported format: {path.suffix}")
        sys.exit(1)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    checks = config.get("quality_checks", [])
    checker = QualityChecker(checks)
    report = checker.run(df)

    score = report["overall_score"]
    bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
    print(f"\nQuality Score: [{bar}] {score:.1f}/100")
    print(f"Checks: {report['summary']['passed']} passed, "
          f"{report['summary']['failed']} failed, "
          f"{report['summary']['warnings']} warnings\n")

    for check in report["checks"]:
        icon = {"pass": "✓", "fail": "✗", "warn": "⚠", "error": "!"}
        status = check.get("status", "?")
        print(f"  {icon.get(status, '?')} [{check['type']}] {check['message']}")


def cmd_schedule(args):
    """Run a pipeline on a schedule."""
    from .scheduler import PipelineScheduler
    import time

    sched = PipelineScheduler()
    sched.add_pipeline(
        args.config,
        cron=args.cron,
        interval_minutes=args.interval,
    )
    sched.start()

    print(f"Scheduler running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        sched.stop()
        print("Stopped.")


def cmd_history(args):
    """Show pipeline run history."""
    log_path = Path(args.log or "data/run_history.json")
    if not log_path.exists():
        print("No run history found.")
        return

    with open(log_path) as f:
        history = json.load(f)

    n = args.last or 10
    for run in history[-n:]:
        status_icon = "✓" if run["status"] == "success" else "✗"
        print(f"  {status_icon} {run['pipeline']} | {run['started_at'][:19]} | "
              f"{run['elapsed_seconds']}s | {run['status']}")
        if run.get("stages", {}).get("quality", {}).get("overall_score"):
            print(f"    Quality: {run['stages']['quality']['overall_score']:.1f}/100")


def cmd_profile(args):
    """Profile a dataset — quick summary stats."""
    import pandas as pd

    path = Path(args.data)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        print(f"Unsupported format: {path.suffix}")
        sys.exit(1)

    print(f"\nDataset: {path.name}")
    print(f"Shape:   {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumns:")
    for col in df.columns:
        dtype = str(df[col].dtype)
        nulls = df[col].isnull().sum()
        nunique = df[col].nunique()
        null_str = f" ({nulls} nulls)" if nulls > 0 else ""
        print(f"  {col:30s} {dtype:15s} {nunique:>8} unique{null_str}")

    print(f"\nNumeric Summary:")
    print(df.describe().to_string())


def main():
    parser = argparse.ArgumentParser(
        prog="dataflow",
        description="DataFlow — Modular Data Pipeline Framework",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # run
    p_run = subparsers.add_parser("run", help="Run a pipeline from YAML config")
    p_run.add_argument("config", help="Path to pipeline YAML config")

    # query
    p_query = subparsers.add_parser("query", help="Query a dataset with natural language")
    p_query.add_argument("data", help="Path to processed data (parquet or csv)")
    p_query.add_argument("-q", "--question", help="One-shot question (omit for interactive chat)")
    p_query.add_argument("--api-base", default="http://localhost:1234/v1", help="LLM API base URL")
    p_query.add_argument("--model", default="local-model", help="Model name")

    # quality
    p_quality = subparsers.add_parser("quality", help="Run quality checks on a dataset")
    p_quality.add_argument("data", help="Path to dataset")
    p_quality.add_argument("config", help="Path to YAML config with quality_checks")

    # schedule
    p_sched = subparsers.add_parser("schedule", help="Run a pipeline on a schedule")
    p_sched.add_argument("config", help="Path to pipeline YAML config")
    p_sched.add_argument("--cron", help="Cron expression (e.g., '0 9 * * 1-5')")
    p_sched.add_argument("--interval", type=int, help="Interval in minutes")

    # history
    p_hist = subparsers.add_parser("history", help="Show pipeline run history")
    p_hist.add_argument("--log", help="Path to run history log")
    p_hist.add_argument("--last", type=int, default=10, help="Number of recent runs")

    # profile
    p_prof = subparsers.add_parser("profile", help="Profile a dataset")
    p_prof.add_argument("data", help="Path to dataset")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    cmd_map = {
        "run": cmd_run,
        "query": cmd_query,
        "quality": cmd_quality,
        "schedule": cmd_schedule,
        "history": cmd_history,
        "profile": cmd_profile,
    }
    cmd_map[args.command](args)


if __name__ == "__main__":
    main()
