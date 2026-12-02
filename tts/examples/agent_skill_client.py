"""Minimal zero-dependency Desktop Agent / Skill client for `umeko-local`.

Demonstrates silent on-demand daemon launch (`umeko-local ensure`) and `/tts` synthesis
using only the Python standard library.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path


def ensure_local_tts(
    engine_bin: str = "umeko-local",
    obs_url: str | None = None,
    data_dir: str | None = None,
) -> dict:
    """Silently ensure the background `umeko-local` daemon is running (no console window)."""
    cmd = [engine_bin, "ensure"]
    if obs_url:
        cmd.extend(["--obs-url", obs_url])
    if data_dir:
        cmd.extend(["--data-dir", data_dir])
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    raw = subprocess.check_output(cmd, text=True, creationflags=creationflags)
    return json.loads(raw)


def synthesize_wav(
    info: dict,
    text: str,
    voice: str | None = None,
    text_lang: str = "zh",
    speed_factor: float = 1.0,
) -> bytes:
    payload = {
        "text": text,
        "text_lang": text_lang,
        "speed_factor": speed_factor,
    }
    if voice:
        payload["voice"] = voice
    headers = {"Content-Type": "application/json"}
    if info.get("token"):
        headers["Authorization"] = f"Bearer {info['token']}"
    req = urllib.request.Request(
        f"{info['url']}/tts",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


if __name__ == "__main__":
    engine = sys.argv[1] if len(sys.argv) > 1 else "umeko-local"
    text = sys.argv[2] if len(sys.argv) > 2 else "你好，这是离线本地语音合成演示。"
    out = Path(sys.argv[3] if len(sys.argv) > 3 else "demo.wav")
    runtime = ensure_local_tts(engine)
    wav_bytes = synthesize_wav(runtime, text)
    out.write_bytes(wav_bytes)
    print(f"Synthesized {len(wav_bytes)} bytes -> {out} (pid={runtime['pid']})")
