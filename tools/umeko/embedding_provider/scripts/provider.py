"""Local Qwen3-Embedding-4B provider. Rust owns all tokenization and inference."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import threading
import time

from umeko_provider_sdk import Provider, ProviderError

PACKAGE = Path(__file__).resolve().parents[1]
BF16_MODEL = "qwen3-embedding-4b-bf16"
INT8_MODEL = "qwen3-embedding-4b-int8"
INFERENCE_TIMEOUT = 300.0
MAX_REQUEST_BYTES = 4 * 1024 * 1024
_INFERENCE_SLOT = threading.Lock()


class QwenEmbeddingProvider(Provider):
    def _limits(self):
        max_tokens = self.context.config.get("max_tokens", 2048)
        threads = self.context.config.get("threads", 0)
        if not 1 <= max_tokens <= 32768:
            raise ProviderError("max_tokens 必须在 1 到 32768 之间")
        if not 0 <= threads <= 128:
            raise ProviderError("threads 必须在 0 到 128 之间")
        return max_tokens, threads

    def _files(self, credentials):
        model_dir = Path(credentials.get("model_directory") or ".").expanduser()
        if not credentials.get("model_directory") or not (model_dir / "tokenizer.json").is_file():
            raise ProviderError("请填写包含 tokenizer.json 的 Qwen3-Embedding-4B 模型目录")

        os_name = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(platform.system())
        machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(
            platform.machine().lower(), platform.machine().lower()
        )
        executable = "haidass-embed.exe" if os_name == "windows" else "haidass-embed"
        bundle = PACKAGE / "engines" / f"{os_name}-{machine}" / executable
        custom = credentials.get("engine_path")
        engine = Path(custom).expanduser() if custom else bundle
        if not engine.is_file():
            raise ProviderError("找不到当前平台的 haidass-embed，请填写自定义引擎路径")

        int8 = credentials.get("int8_file")
        int8_file = Path(int8).expanduser() if int8 else model_dir / "qwen3-embedding-4b-int8.himg"
        if int8 and not int8_file.is_file():
            raise ProviderError("找不到指定的 INT8 .himg 权重")
        choices = {}
        index = model_dir / "model.safetensors.index.json"
        try:
            if (model_dir / "config.json").is_file() and index.is_file() and index.stat().st_size <= 1024 * 1024:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if shards and all(
                    isinstance(name, str)
                    and Path(name).name == name
                    and name.endswith(".safetensors")
                    and (model_dir / name).is_file()
                    for name in shards
                ):
                    choices[BF16_MODEL] = "bf16"
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        if int8_file.is_file():
            choices[INT8_MODEL] = "int8"
        if not choices:
            raise ProviderError("未找到完整的 BF16 权重，或可用的 INT8 .himg")
        return model_dir, engine, int8_file, choices, not custom

    def authenticate(self, credentials):
        self._files(credentials)
        self._limits()
        self.context.secrets.set("local_embedding_files", credentials)
        return {"label": "本地 Qwen3 Embedding"}

    def list_models(self, refresh=False):
        credentials = self.context.secrets.get("local_embedding_files", {})
        if not credentials:
            return []
        _, _, _, choices, _ = self._files(credentials)
        max_tokens, _ = self._limits()
        return [
            {"id": model, "kind": "embedding", "providerContextWindow": max_tokens, "vision": False}
            for model in choices
        ]

    def embeddings(self, model, inputs, parameters):
        dimensions = parameters.get("dimensions", 2560)
        if type(dimensions) is not int or not 32 <= dimensions <= 2560:
            raise ValueError("dimensions must be between 32 and 2560")
        if isinstance(inputs, list) and inputs and not isinstance(inputs[0], int) and len(inputs) > 64:
            raise ValueError("Input batch must contain at most 64 items")
        credentials = self.context.secrets.get("local_embedding_files", {})
        model_dir, engine, int8_file, choices, bundled = self._files(credentials)
        if model not in choices:
            raise ValueError("未知或未配置的 Qwen3 Embedding 模型")
        max_tokens, threads = self._limits()
        if bundled and os.name != "nt" and not os.access(engine, os.X_OK):
            try:
                engine.chmod(0o700)
            except OSError as error:
                raise ProviderError("无法启用 ZIP 内的 Rust 引擎") from error
        command = [
            str(engine.resolve()), "embed", "--model-dir", str(model_dir.resolve()),
            "--precision", choices[model], "--max-tokens", str(max_tokens),
        ]
        if choices[model] == "int8":
            command.extend(("--int8-file", str(int8_file.resolve())))
        if threads:
            command.extend(("--threads", str(threads)))
        payload = json.dumps(
            {"input": inputs, "model": model, **parameters}, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if len(payload) > MAX_REQUEST_BYTES:
            raise ValueError("Embedding 请求不得超过 4 MiB")
        deadline = time.monotonic() + INFERENCE_TIMEOUT
        while not _INFERENCE_SLOT.acquire(timeout=0.2):
            self._check_request(deadline)
        try:
            self._check_request(deadline)
            return self._run(command, payload, deadline)
        finally:
            _INFERENCE_SLOT.release()

    def _check_request(self, deadline):
        if self.context.cancelled.is_set() or self.context.request_cancelled.is_set():
            raise ProviderError("Embedding 请求已取消")
        if time.monotonic() >= deadline:
            raise ProviderError("Embedding 请求超时，请减少每批输入或缩短文本")

    def _run(self, command, payload, deadline):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, creationflags=flags,
            )
        except OSError as exc:
            raise ProviderError("无法启动 haidass-embed，请检查文件权限和引擎架构") from exc
        try:
            while True:
                self._check_request(deadline)
                try:
                    stdout, stderr = process.communicate(payload, timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        if process.returncode:
            message = stderr.decode("utf-8", errors="replace").splitlines()
            if message:
                detail = message[0].removeprefix("Error: ")
                if detail.startswith("Input exceeds the configured limit of "):
                    raise ValueError(detail)
                if detail in {"Invalid Qwen3 token ID", "Text inputs must not be empty"}:
                    raise ValueError(detail)
            raise ProviderError("Qwen3 Embedding 推理失败，请检查权重和可用内存")
        try:
            return json.loads(stdout)
        except (UnicodeError, ValueError) as exc:
            raise ProviderError("Rust 引擎返回了无效的 Embedding 响应") from exc


def create_provider(context):
    return QwenEmbeddingProvider(context)
