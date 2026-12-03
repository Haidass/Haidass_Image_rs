#!/usr/bin/env python3
"""Download and verify the pinned Qwen3-Embedding-4B upstream checkpoint."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ASSETS = json.loads(Path(__file__).with_name("embedding_assets.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(directory, name, expected):
    target = directory / name
    if target.exists() and digest(target) == expected:
        return
    part = target.with_suffix(target.suffix + ".partial")
    repo, version = ASSETS["repo"], ASSETS["revision"]
    source = f"https://huggingface.co/{repo}/resolve/{version}/{name}?download=true"
    subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location",
        "--retry", "5", "--retry-all-errors", "--connect-timeout", "15",
        "--max-time", "900", "--output", str(part), source,
    ], check=True)
    if digest(part) != expected:
        raise ValueError(f"Model checksum mismatch: {name}")
    part.replace(target)
    print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(fetch, directory, name, checksum) for name, checksum in ASSETS["files"].items()]
        for task in tasks:
            task.result()
