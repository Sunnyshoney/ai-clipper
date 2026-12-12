"""Optional local LLM (Ollama or any OpenAI-compatible server on this machine or LAN).

Never required: every module has a rule-based path. A remote endpoint is refused unless the
owner sets STUDIO_ALLOW_REMOTE_LLM=1, because a hosted model may bill per token.

    STUDIO_LLM_URL=http://127.0.0.1:11434   STUDIO_LLM_MODEL=llama3.1:8b
"""
from __future__ import annotations

import json
import os
import re

from .env import StudioError, is_local_url, remote_llm_approved


def config() -> dict | None:
    url = os.environ.get("STUDIO_LLM_URL", "").strip().rstrip("/")
    if not url:
        return None
    return {"url": url, "model": os.environ.get("STUDIO_LLM_MODEL", "llama3.1:8b"),
            "key": os.environ.get("STUDIO_LLM_KEY", "")}


def status() -> str:
    c = config()
    if not c:
        return "off (rule-based mode)"
    if not is_local_url(c["url"]) and not remote_llm_approved():
        return f"blocked: {c['url']} is not local (set STUDIO_ALLOW_REMOTE_LLM=1 to approve)"
    return f"on ({c['model']} at {c['url']})"


def available() -> bool:
    c = config()
    return bool(c) and (is_local_url(c["url"]) or remote_llm_approved())


def chat(prompt: str, system: str = "Return only valid JSON.", timeout: int = 180) -> str:
    c = config()
    if not c:
        raise StudioError("No local LLM configured (STUDIO_LLM_URL).")
    if not is_local_url(c["url"]) and not remote_llm_approved():
        raise StudioError(f"Refusing to call {c['url']}: not a local address and STUDIO_ALLOW_REMOTE_LLM is off.")
    import requests
    headers = {"Content-Type": "application/json"}
    if c["key"]:
        headers["Authorization"] = f"Bearer {c['key']}"
    body = {"model": c["model"], "temperature": 0.5,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    base = c["url"] if c["url"].endswith("/v1") else c["url"] + "/v1"  # Ollama serves /v1 too
    try:
        r = requests.post(f"{base}/chat/completions", headers=headers, json=body, timeout=timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
    except Exception as e:  # noqa: BLE001 - surface any transport error as a user message
        raise StudioError(f"Local LLM call failed: {e}") from e


def parse_json(text: str):
    """First JSON object/array in an LLM reply (tolerates ```json fences and chatter)."""
    m = re.search(r"(\{.*\}|\[.*\])", text or "", re.S)
    if not m:
        raise StudioError("The LLM reply had no JSON in it.")
    return json.loads(m.group(1))
