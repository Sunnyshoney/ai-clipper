"""A tiny on-disk job queue: one worker thread, one folder per job (STUDIO_DATA/jobs/<id>)."""
from __future__ import annotations

import json
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from .core.env import StudioError, data_dir


class JobStore:
    def __init__(self, root: Path | None = None):
        self.root = (root or data_dir()) / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.worker: threading.Thread | None = None
        # Jobs left "running" by a crash or restart can't finish: mark them failed.
        for j in self.list(limit=1000):
            if j["status"] in ("queued", "running"):
                j.update(status="failed", error="The studio restarted before this job finished. Submit it again.")
                self._save(j)

    def folder(self, job_id: str) -> Path:
        if not job_id.isalnum():
            raise StudioError("Bad job id")
        return self.root / job_id

    def _save(self, job: dict) -> None:
        with self.lock:
            p = self.folder(job["id"]) / "job.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
            tmp.replace(p)

    def get(self, job_id: str) -> dict | None:
        try:
            return json.loads((self.folder(job_id) / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, StudioError):
            return None

    def list(self, limit: int = 50) -> list[dict]:
        jobs = []
        for p in self.root.glob("*/job.json"):
            try:
                jobs.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(jobs, key=lambda j: -j.get("created", 0))[:limit]

    def new(self, module: str, instruction: str, inputs: dict) -> dict:
        job_id = uuid.uuid4().hex[:12]
        self.folder(job_id).mkdir(parents=True)
        job = {"id": job_id, "module": module, "instruction": instruction, "inputs": inputs,
               "status": "new", "created": time.time(), "log": [], "outputs": [], "error": None}
        self._save(job)
        return job

    def submit(self, job: dict, runner) -> None:
        """runner(job, folder, log) -> summary dict. Runs on the worker thread."""
        job["status"] = "queued"
        self._save(job)
        self._runners = getattr(self, "_runners", {})
        self._runners[job["id"]] = runner
        self.q.put(job["id"])
        if not self.worker or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._work, daemon=True, name="studio-worker")
            self.worker.start()

    def delete(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job["status"] in ("queued", "running"):
            return False
        shutil.rmtree(self.folder(job_id), ignore_errors=True)
        return True

    def _work(self) -> None:
        while True:
            job_id = self.q.get()
            job = self.get(job_id)
            runner = self._runners.pop(job_id, None)
            if not job or not runner:
                continue
            job.update(status="running", started=time.time())
            self._save(job)

            def log(msg: str, job=job) -> None:
                job["log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
                job["log"] = job["log"][-300:]
                self._save(job)
            try:
                summary = runner(job, self.folder(job_id), log)
                job.update(status="done", outputs=summary.get("outputs", []),
                           summary={k: v for k, v in summary.items() if k != "outputs"})
            except StudioError as e:
                job.update(status="failed", error=str(e))
            except Exception as e:  # noqa: BLE001 - report, keep the worker alive
                job.update(status="failed", error=f"{type(e).__name__}: {e}")
                (self.folder(job_id) / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            job["finished"] = time.time()
            self._save(job)
