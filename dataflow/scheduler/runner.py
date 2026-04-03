"""Pipeline scheduler using APScheduler for automated recurring runs."""

import logging
from typing import Dict, Optional
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from ..pipeline import Pipeline

logger = logging.getLogger(__name__)


class PipelineScheduler:
    """Schedule pipeline runs on cron or interval triggers.
    
    Usage:
        scheduler = PipelineScheduler()
        scheduler.add_pipeline("configs/market_data.yaml", cron="0 9 * * 1-5")  # weekdays 9am
        scheduler.add_pipeline("configs/crypto.yaml", interval_minutes=60)
        scheduler.start()
    """

    def __init__(self):
        self.scheduler = BackgroundScheduler()
        self.pipelines: Dict[str, dict] = {}

    def add_pipeline(
        self,
        config_path: str,
        cron: Optional[str] = None,
        interval_minutes: Optional[int] = None,
        job_id: Optional[str] = None,
    ):
        """Add a pipeline to the schedule.
        
        Args:
            config_path: Path to the pipeline YAML config
            cron: Cron expression (e.g., "0 9 * * 1-5" for weekdays at 9am)
            interval_minutes: Run every N minutes instead of cron
            job_id: Custom job ID (defaults to pipeline name)
        """
        pipeline = Pipeline(config_path)
        job_id = job_id or pipeline.name

        if cron:
            parts = cron.split()
            trigger = CronTrigger(
                minute=parts[0] if len(parts) > 0 else "*",
                hour=parts[1] if len(parts) > 1 else "*",
                day=parts[2] if len(parts) > 2 else "*",
                month=parts[3] if len(parts) > 3 else "*",
                day_of_week=parts[4] if len(parts) > 4 else "*",
            )
            schedule_desc = f"cron({cron})"
        elif interval_minutes:
            trigger = IntervalTrigger(minutes=interval_minutes)
            schedule_desc = f"every {interval_minutes} min"
        else:
            raise ValueError("Must specify either 'cron' or 'interval_minutes'.")

        def _run_pipeline():
            logger.info(f"Scheduled run: {job_id}")
            try:
                result = pipeline.run()
                logger.info(f"[{job_id}] Completed: {result['status']} in {result['elapsed_seconds']}s")
            except Exception as e:
                logger.error(f"[{job_id}] Failed: {e}")

        self.scheduler.add_job(_run_pipeline, trigger=trigger, id=job_id, replace_existing=True)
        self.pipelines[job_id] = {
            "config_path": config_path,
            "schedule": schedule_desc,
            "status": "scheduled",
        }
        logger.info(f"Scheduled pipeline '{job_id}' — {schedule_desc}")

    def start(self):
        """Start the scheduler (non-blocking)."""
        self.scheduler.start()
        logger.info("Scheduler started. Press Ctrl+C to stop.")

    def stop(self):
        """Stop the scheduler."""
        self.scheduler.shutdown()
        logger.info("Scheduler stopped.")

    def list_jobs(self) -> Dict[str, dict]:
        """List all scheduled pipelines."""
        return self.pipelines

    def remove_pipeline(self, job_id: str):
        """Remove a pipeline from the schedule."""
        self.scheduler.remove_job(job_id)
        self.pipelines.pop(job_id, None)
        logger.info(f"Removed pipeline '{job_id}'")
