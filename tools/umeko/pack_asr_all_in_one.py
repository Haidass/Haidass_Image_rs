"""Build haidass-asr-umeko-provider-latest.zip and umeko-asr.zip from official ASR releases."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import zipfile


REPO = Path(__file__).resolve().parents[2]
PROVIDER_TEMPLATE = Path(__file__).resolve().parent / "asr_provider"
MODEL_ID = "x-asr-zh-en-480ms-punct-int8"

TARGETS = {
    "windows-x86_64": {
        "rustTarget": "x86_64-pc-windows-msvc",
        "label": "Windows x64",
        "archiveExt": ".zip",
        "executable": "haidass-asr.exe",
        "runtimes": [
            "sherpa-onnx-c-api.dll",
            "onnxruntime.dll",
            "onnxruntime_providers_shared.dll",
        ],
    },
    "linux-x86_64": {
        "rustTarget": "x86_64-unknown-linux-gnu",
        "label": "Linux x64",
        "archiveExt": ".tar.gz",
        "executable": "haidass-asr",
        "runtimes": [
            "libsherpa-onnx-c-api.so",
            "libonnxruntime.so",
        ],
    },
    "macos-arm64": {
        "rustTarget": "aarch64-apple-darwin",
        "label": "macOS Apple Silicon (arm64)",
        "archiveExt": ".tar.gz",
        "executable": "haidass-asr",
        "runtimes": [],
    },
    "macos-x86_64": {
        "rustTarget": "x86_64-apple-darwin",
        "label": "macOS Intel (x86-64)",
        "archiveExt": ".tar.gz",
        "executable": "haidass-asr",
        "runtimes": [],
    },
}


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def verify_sha256_file(sha_path: Path, folder: Path) -> None:
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        target = folder / name
        _, actual = sha256_file(target)
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {target}: {actual} != {expected}")


def extract_engine_dir(archive: Path, dest: Path, executable: str) -> tuple[int, str]:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = PurePosixPath(info.filename).parts
                rel = Path(*parts[1:]) if len(parts) > 1 else Path(parts[0])
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parts = PurePosixPath(member.name).parts
                rel = Path(*parts[1:]) if len(parts) > 1 else Path(parts[0])
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                assert src is not None
                with src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    return sha256_file(dest / executable)


def zip_directory(folder: Path, output_zip: Path, executable_names: set[str]) -> None:
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(folder).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 12, 3, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if path.name in executable_names else 0o644
            info.external_attr = (0o100000 | mode) << 16
            with path.open("rb") as src, zf.open(info, "w") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


def build_all(engine_dl: Path, weights_dl: Path, out_dir: Path, engine_tag: str, weights_tag: str) -> None:
    if not engine_tag.startswith("asr-engine-v"):
        raise ValueError(f"Unexpected engine tag: {engine_tag}")
    engine_version = engine_tag.removeprefix("asr-engine-v")

    for sha_file in sorted(engine_dl.glob("*.sha256")):
        verify_sha256_file(sha_file, engine_dl)
    verify_sha256_file(weights_dl / "SHA256SUMS.txt", weights_dl)
    print("Verified all downloaded engine and weights checksums.")

    weights_manifest = json.loads((weights_dl / "weights-manifest.json").read_text(encoding="utf-8"))
    weights_archive_name = weights_manifest["archive"]["file"]
    weights_archive = weights_dl / weights_archive_name
    w_bytes, w_sha = sha256_file(weights_archive)
    assert w_bytes == weights_manifest["archive"]["bytes"]
    assert w_sha == weights_manifest["archive"]["sha256"]

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="umeko-asr-pack-") as tmp_root:
        tmp = Path(tmp_root)
        provider_stage = tmp / "provider_src"
        shutil.copytree(PROVIDER_TEMPLATE, provider_stage)
        aio_stage = tmp / "aio_stage"
        aio_stage.mkdir()

        engines_meta = {}
        for key, spec in TARGETS.items():
            stem = f"haidass-asr-v{engine_version}-{spec['rustTarget']}"
            archive_name = stem + spec["archiveExt"]
            archive_path = engine_dl / archive_name
            arc_bytes, arc_sha = sha256_file(archive_path)
            out_engine_dir = aio_stage / "engines" / key
            exe_bytes, exe_sha = extract_engine_dir(archive_path, out_engine_dir, spec["executable"])
            engines_meta[key] = {
                "label": spec["label"],
                "rustTarget": spec["rustTarget"],
                "archiveStem": stem,
                "archive": archive_name,
                "archiveBytes": arc_bytes,
                "archiveSha256": arc_sha,
                "executable": spec["executable"],
                "executableBytes": exe_bytes,
                "executableSha256": exe_sha,
                "runtimes": spec["runtimes"],
            }

        weights_dest = aio_stage / "weights" / MODEL_ID
        weights_dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(weights_archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                leaf = PurePosixPath(info.filename).name
                with zf.open(info) as src, (weights_dest / leaf).open("wb") as dst:
                    shutil.copyfileobj(src, dst)

        model_files_meta = {}
        for fname in ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt", "bpe.model"):
            fbytes, fsha = sha256_file(weights_dest / fname)
            assert fbytes == weights_manifest["files"][fname]["bytes"]
            assert fsha == weights_manifest["files"][fname]["sha256"]
            model_files_meta[fname] = {"bytes": fbytes, "sha256": fsha}

        assets_json = {
            "schema": 1,
            "engineVersion": engine_version,
            "engineRelease": engine_tag,
            "engineReleaseUrl": f"https://github.com/Haidass/Haidass_rs/releases/download/{engine_tag}/",
            "weightsRelease": weights_tag,
            "weightsReleaseUrl": f"https://github.com/Haidass/Haidass_rs/releases/download/{weights_tag}/",
            "weights": {
                "modelId": MODEL_ID,
                "archive": weights_archive_name,
                "archiveBytes": w_bytes,
                "archiveSha256": w_sha,
                "license": weights_manifest["license"],
                "source": weights_manifest["source"],
                "files": model_files_meta,
            },
            "engines": engines_meta,
        }

        (provider_stage / "assets.json").write_text(
            json.dumps(assets_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        notices_dir = provider_stage / "notices"
        notices_dir.mkdir(exist_ok=True)
        shutil.copyfile(REPO / "licenses/Apache-2.0.txt", notices_dir / "Apache-2.0.txt")
        shutil.copyfile(weights_dest / "NOTICE.txt", notices_dir / "X-ASR-NOTICE.txt")
        shutil.copyfile(aio_stage / "engines/windows-x86_64/THIRD-PARTY-NOTICES.txt", notices_dir / "THIRD-PARTY-NOTICES.txt")

        # Update manifest version to match engine_version
        manifest_path = provider_stage / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["version"] = engine_version
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        provider_zip = out_dir / "haidass-asr-umeko-provider-latest.zip"
        zip_directory(provider_stage, provider_zip, set())
        p_bytes, p_sha = sha256_file(provider_zip)
        (out_dir / f"{provider_zip.name}.sha256").write_text(f"{p_sha}  {provider_zip.name}\n", encoding="ascii")
        print(f"Built {provider_zip.name} ({p_bytes} bytes, sha256={p_sha})")

        aio_provider_dir = aio_stage / "provider"
        aio_provider_dir.mkdir(parents=True)
        shutil.copyfile(provider_zip, aio_provider_dir / provider_zip.name)
        shutil.copyfile(out_dir / f"{provider_zip.name}.sha256", aio_provider_dir / f"{provider_zip.name}.sha256")

        agents_md = f"""# Umeko Desktop 离线实时流语音输入（HAIDASS ASR）部署说明

本目录来自离线完整包 `umeko-asr.zip`，已包含全部 4 平台原生 CPU 引擎、X-ASR 480 ms 中英混合 INT8 权重与 Umeko Provider ZIP，**无需联网下载**。

## 目录结构

- `provider/haidass-asr-umeko-provider-latest.zip`：Umeko Desktop 语音转写 Provider（含实时流式 `open_transcription_stream` 与 WAV 转写 `transcribe_audio`）。
- `engines/windows-x86_64/haidass-asr.exe`（及同目录 3 个 DLL）：Windows x64 引擎。
- `engines/linux-x86_64/haidass-asr`（及同目录 2 个 `.so`）：Linux x64 引擎。
- `engines/macos-arm64/haidass-asr`：macOS Apple Silicon 引擎。
- `engines/macos-x86_64/haidass-asr`：macOS Intel 引擎。
- `weights/{MODEL_ID}/`：已解包校验好的 X-ASR 中英混合 INT8 权重。

## Agent / Umeko 自动配置流程

1. 识别当前操作系统与 CPU 架构，选取对应 `engines/<platform>/haidass-asr`（Windows 为 `haidass-asr.exe`）与 `weights/{MODEL_ID}` 的绝对路径；不要移动引擎与其同目录动态库分离。
2. 在 Umeko Desktop 中导入 `provider/haidass-asr-umeko-provider-latest.zip`（能力为 `transcription`）。
3. 登录该供应商时，填写：
   - `model_directory`：`<本目录绝对路径>/weights/{MODEL_ID}`
   - `engine_path`：`<本目录绝对路径>/engines/<platform>/haidass-asr(.exe)`
   不需要 API Key。
4. 刷新模型并在「多模态模型选项 → 语音转写」中设置：
   - 语音转文字默认模型：`haidass-asr-zh-en`
   - 启用语音输入（`voiceInputEnabled`）：`true`
   - 可选：同时指定一个轻量对话模型作为「文本纠错」模型。
5. 用本机引擎或 Provider 试跑一段 WAV 或实时流式会话确认返回正常中文/英文文本，即可通过聊天输入框麦克风按钮或前台按住**右 Alt** 进行实时流式语音输入。
"""
        (aio_stage / "AGENTS.md").write_text(agents_md, encoding="utf-8")

        readme_md = f"""# Umeko ASR All-in-One Package (HAIDASS ASR v{engine_version})

离线完整包，内置四平台 `haidass-asr` 原生 CPU 引擎（Windows x64 / Linux x64 / macOS ARM64 / macOS Intel）、X-ASR 480 ms 中英混合流式 INT8 权重及 Umeko Desktop Provider ZIP。

## 快速使用

1. 解压本压缩包到任意本机目录（保持 `engines/`、`weights/`、`provider/` 同级结构）。
2. 在 Umeko Desktop 打开「设置 → API 供应商 → 多模态模型选项 → 语音转写 → 添加供应商」，导入 `provider/haidass-asr-umeko-provider-latest.zip`。
3. 点击登录，将 `model_directory` 指向解压后的 `weights/{MODEL_ID}`，`engine_path` 指向对应平台的 `engines/<platform>/haidass-asr(.exe)`，刷新模型并选择 `haidass-asr-zh-en`。
4. 打开 **「启用语音输入」** 开关，回到聊天界面：
   - 点击输入框右侧麦克风按钮开始连续转录，再次点击停止；
   - 或在 Umeko 前台聊天页按住 **右 Alt** 连续说话，松手停止。

## 许可与来源

- `haidass-asr` 引擎与 X-ASR 权重均采用 Apache-2.0 许可；ONNX Runtime 采用 MIT 许可。详见各引擎目录与 `weights/{MODEL_ID}/NOTICE.txt`、`SOURCES.json`。
"""
        (aio_stage / "README.md").write_text(readme_md, encoding="utf-8")

        sources_json = {
            "package": "umeko-asr.zip",
            "provider": {
                "id": "haidass-asr",
                "version": engine_version,
                "file": f"provider/{provider_zip.name}",
                "bytes": p_bytes,
                "sha256": p_sha,
            },
            "engineRelease": {
                "tag": engine_tag,
                "url": f"https://github.com/Haidass/Haidass_rs/releases/tag/{engine_tag}",
                "targets": engines_meta,
            },
            "weightsRelease": {
                "tag": weights_tag,
                "url": f"https://github.com/Haidass/Haidass_rs/releases/tag/{weights_tag}",
                "modelId": MODEL_ID,
                "source": weights_manifest["source"],
                "upstream": weights_manifest["upstream"],
                "license": weights_manifest["license"],
                "archive": weights_archive_name,
                "archiveBytes": w_bytes,
                "archiveSha256": w_sha,
            },
        }
        (aio_stage / "SOURCES.json").write_text(
            json.dumps(sources_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        sum_lines = []
        for path in sorted(aio_stage.rglob("*")):
            if path.is_file():
                rel = path.relative_to(aio_stage).as_posix()
                _, dig = sha256_file(path)
                sum_lines.append(f"{dig}  {rel}\n")
        (aio_stage / "SHA256SUMS.txt").write_text("".join(sum_lines), encoding="ascii")

        aio_zip = out_dir / "umeko-asr.zip"
        zip_directory(aio_stage, aio_zip, {"haidass-asr", "haidass-asr.exe"})
        aio_bytes, aio_sha = sha256_file(aio_zip)
        (out_dir / f"{aio_zip.name}.sha256").write_text(f"{aio_sha}  {aio_zip.name}\n", encoding="ascii")
        print(f"Built {aio_zip.name} ({aio_bytes / (1024 * 1024):.1f} MiB, sha256={aio_sha})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine-tag", default="asr-engine-v0.1.0")
    parser.add_argument("--weights-tag", default="asr-weights-v0.1.0")
    args = parser.parse_args()
    build_all(args.engine_dir, args.weights_dir, args.out, args.engine_tag, args.weights_tag)


if __name__ == "__main__":
    main()
