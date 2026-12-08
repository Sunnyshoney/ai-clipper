"""Mobile-friendly dashboard + JSON API for the studio.

    python -m studio serve            # http://127.0.0.1:8765 (this machine only)
    STUDIO_TOKEN=secret python -m studio serve --host 0.0.0.0   # LAN/VPN, token required

Private by default: it listens on localhost only, refuses to bind to a public interface
without STUDIO_TOKEN, and has no publish/upload-to-platform feature: you download the MP4s.
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from . import __version__
from .core import llm
from .core.env import StudioError, network_apis_approved, remote_llm_approved
from .core.ingest import IMAGE_EXT, MEDIA_EXT, SUB_EXT, fetch_url, safe_name, ytdlp_available
from .core.transcript import whisper_available
from .core.tts import engines
from .jobs import JobStore

MAX_UPLOAD = 4 * 1024 ** 3


def health() -> dict:
    return {"version": __version__, "tts": engines(), "faster_whisper": whisper_available(),
            "yt_dlp": ytdlp_available(), "llm": llm.status(), "network_apis_approved": network_apis_approved(),
            "remote_llm_approved": remote_llm_approved(), "publishing": "disabled (download only)",
            "paid_apis": "none called"}


def run_job(job: dict, folder: Path, log) -> dict:
    from .core.clip import run_clip
    from .core.create import run_create
    inp = job["inputs"]
    if job["module"] == "clip":
        src = Path(inp["video"]) if inp.get("video") else fetch_url(inp["url"], folder / "input", log)
        subs = Path(inp["subtitles"]) if inp.get("subtitles") else None
        return run_clip(src, job["instruction"], folder / "out", subtitles=subs, log=log)
    return run_create(job["instruction"], folder / "out", media=[Path(m) for m in inp.get("media", [])], log=log)


def create_app(store: JobStore | None = None, runner=run_job) -> Flask:
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
    store = store or JobStore()
    token = os.environ.get("STUDIO_TOKEN", "")

    @app.before_request
    def _auth():
        if not token:
            return None
        given = request.headers.get("X-Studio-Token") or request.cookies.get("studio_token") or request.args.get("token", "")
        if not hmac.compare_digest(given, token):
            abort(401)
        return None

    @app.after_request
    def _cookie(resp):
        if token and request.args.get("token") == token:
            resp.set_cookie("studio_token", token, httponly=True, samesite="Strict")
        resp.headers["X-Robots-Tag"] = "noindex"
        return resp

    @app.errorhandler(StudioError)
    def _studio_err(e):
        return jsonify(error=str(e)), 400

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.get("/api/health")
    def api_health():
        return jsonify(health())

    @app.post("/api/jobs")
    def api_create_job():
        module = request.form.get("module", "")
        instruction = (request.form.get("instruction") or "").strip()
        if module not in ("clip", "create"):
            raise StudioError("module must be 'clip' or 'create'")
        if not instruction:
            raise StudioError("Write an instruction first.")
        if len(instruction) > 8000:
            raise StudioError("The instruction is too long (8000 characters max).")
        url = (request.form.get("url") or "").strip()
        video = request.files.get("video")
        if module == "clip" and not url and not (video and video.filename):
            raise StudioError("Upload a video or paste a link.")
        job = store.new(module, instruction, {})
        inp_dir = store.folder(job["id"]) / "input"
        inp_dir.mkdir()
        inputs: dict = {}

        def save(fs, allowed: set[str]) -> str:
            name = safe_name(fs.filename)
            if Path(name).suffix.lower() not in allowed:
                raise StudioError(f"{name}: unsupported file type")
            dst = inp_dir / name
            fs.save(dst)
            return str(dst)
        try:
            if module == "clip":
                if video and video.filename:
                    inputs["video"] = save(video, MEDIA_EXT)
                else:
                    inputs["url"] = url
                subs = request.files.get("subtitles")
                if subs and subs.filename:
                    inputs["subtitles"] = save(subs, SUB_EXT)
            else:
                inputs["media"] = [save(f, (MEDIA_EXT | IMAGE_EXT) - {".mp3", ".m4a", ".wav"})
                                   for f in request.files.getlist("media") if f.filename][:20]
        except StudioError:
            store.delete(job["id"])
            raise
        job["inputs"] = inputs
        store.submit(job, runner)
        return jsonify(store.get(job["id"])), 201

    @app.get("/api/jobs")
    def api_jobs():
        return jsonify(store.list())

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id):
        job = store.get(job_id)
        if not job:
            abort(404)
        return jsonify(job)

    @app.delete("/api/jobs/<job_id>")
    def api_delete(job_id):
        if not store.delete(job_id):
            raise StudioError("Job not found, or still running.")
        return jsonify(ok=True)

    @app.get("/api/jobs/<job_id>/files/<path:rel>")
    def api_file(job_id, rel):
        job = store.get(job_id)
        if not job:
            abort(404)
        allowed = {o.get(k) for o in job.get("outputs", []) for k in ("file", "srt")}
        if rel not in allowed:
            abort(404)
        return send_from_directory(store.folder(job_id) / "out", rel,
                                   as_attachment=request.args.get("download") == "1")

    return app
