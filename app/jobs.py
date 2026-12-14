"""One-at-a-time background job runner with live progress for the browser (Server-Sent Events).

Running a single job at a time is deliberate: it keeps RAM and GPU memory low on small laptops.
"""
from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("flamingo")


class JobCancelled(BaseException):
    """BaseException so generic `except Exception` fallbacks inside pipeline steps don't swallow it."""


@dataclass
class Job:
    id: str
    kind: str
    project_id: str | None
    label: str
    status: str = "queued"          # queued | running | done | error | cancelled
    progress: float = 0.0           # 0..100
    message: str = "Waiting..."
    error: str | None = None
    result: Any = None
    created: float = field(default_factory=time.time)
    cancel_requested: bool = False

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "project_id": self.project_id, "label": self.label,
                "status": self.status, "progress": round(self.progress, 1), "message": self.message,
                "error": self.error, "result": self.result}


class JobContext:
    """Handed to job functions so they can report progress and honour cancellation."""

    def __init__(self, manager: "JobManager", job: Job):
        self._m, self.job = manager, job

    def progress(self, pct: float, message: str | None = None) -> None:
        if self.job.cancel_requested:
            raise JobCancelled()
        self.job.progress = max(0.0, min(100.0, pct))
        if message:
            self.job.message = message
        self._m.publish(self.job)

    def check_cancel(self) -> None:
        if self.job.cancel_requested:
            raise JobCancelled()


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._queue: "queue.Queue[tuple[Job, Callable]]" = queue.Queue()
        self._subscribers: set[asyncio.Queue] = set()
        self._sub_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        threading.Thread(target=self._worker, name="flamingo-worker", daemon=True).start()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def submit(self, kind: str, label: str, fn: Callable[[JobContext], Any], project_id: str | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, label=label, project_id=project_id)
        self.jobs[job.id] = job
        self._queue.put((job, fn))
        self.publish(job)
        # keep the table small
        if len(self.jobs) > 200:
            for old in sorted(self.jobs.values(), key=lambda j: j.created)[:50]:
                if old.status in ("done", "error", "cancelled"):
                    self.jobs.pop(old.id, None)
        return job

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job.status not in ("queued", "running"):
            return False
        job.cancel_requested = True
        if job.status == "queued":
            job.status, job.message = "cancelled", "Cancelled"
            self.publish(job)
        return True

    def active(self) -> list[dict]:
        return [j.public() for j in sorted(self.jobs.values(), key=lambda j: j.created)
                if j.status in ("queued", "running")]

    def _worker(self) -> None:
        while True:
            job, fn = self._queue.get()
            if job.cancel_requested:
                continue
            job.status, job.message = "running", "Starting..."
            self.publish(job)
            try:
                job.result = fn(JobContext(self, job))
                job.status, job.progress = "done", 100.0
                job.message = job.message if job.message and job.message != "Starting..." else "Done"
            except JobCancelled:
                job.status, job.message = "cancelled", "Cancelled"
            except Exception as exc:  # noqa: BLE001 - report every failure to the UI
                log.error("Job %s (%s) failed:\n%s", job.id, job.kind, traceback.format_exc())
                job.status, job.error, job.message = "error", str(exc), f"Failed: {exc}"
            self.publish(job)

    # ---- live updates -------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._sub_lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._sub_lock:
            self._subscribers.discard(q)

    def publish(self, job: Job) -> None:
        payload = job.public()
        with self._sub_lock:
            subs = list(self._subscribers)
        loop = self._loop
        for q in subs:
            if loop and loop.is_running():
                loop.call_soon_threadsafe(_put_nowait, q, payload)


def _put_nowait(q: asyncio.Queue, item) -> None:
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass


jobs = JobManager()
