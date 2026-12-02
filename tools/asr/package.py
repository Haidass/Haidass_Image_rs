"""Build release assets for the HAIDASS ASR engine and its weights."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MODEL_TAG = "asr-weights-v0.1.0"
MODEL_ID = "x-asr-zh-en-480ms-punct-int8"
MODEL_ARCHIVE = "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL_ARCHIVE}.tar.bz2"
MODEL_SHA256 = "fa5f63d618e5a01526e275a358bb7772e403f84808a4769fba52cffd8160bf74"
MODEL_SOURCE = "https://huggingface.co/GilgameshWind/X-ASR-zh-en/tree/689ff18c584d29910da37b6fe904db0c1489c9d1"
MODEL_FILES = ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt", "bpe.model")
ORT_URL = (
    "https://github.com/csukuangfj/onnxruntime-libs/releases/download/v1.28.2/"
    "onnxruntime-linux-x64-glibc2_17-Release-1.28.2.zip"
)
ORT_SHA256 = "c4f8994d56191d9d2c92a961b39fe790459f2c5d155f912b239506ea31359534"
RUNTIMES = {
    "aarch64-apple-darwin": (),
    "x86_64-apple-darwin": (),
    "x86_64-unknown-linux-gnu": ("libsherpa-onnx-c-api.so", "libonnxruntime.so"),
    "x86_64-pc-windows-msvc": (
        "sherpa-onnx-c-api.dll",
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
    ),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_download(url, expected, path):
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=90) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256(temp) != expected:
            raise ValueError(f"SHA-256 mismatch for {url}")
        temp.replace(path)
    elif sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def checksum_line(path):
    return f"{sha256(path)}  {path.name}\n"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def zip_tree(archive, folder):
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                entry = zipfile.ZipInfo(path.relative_to(folder.parent).as_posix())
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = (0o100000 | (path.stat().st_mode & 0o777)) << 16
                with path.open("rb") as src, bundle.open(entry, "w") as dst:
                    shutil.copyfileobj(src, dst)


def read_model_member(archive, name, dest):
    member = archive.getmember(f"{MODEL_ARCHIVE}/{name}")
    if not member.isfile():
        raise ValueError(f"unexpected file type for {name}")
    with archive.extractfile(member) as src, dest.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def copy_rust_licenses(target, folder):
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--locked", "--format-version", "1",
        "--manifest-path", str(ROOT / "asr/Cargo.toml"), "--filter-platform", target,
    ]))
    packages = {package["id"]: package for package in metadata["packages"]}
    graph = {node["id"]: node["deps"] for node in metadata["resolve"]["nodes"]}
    root = metadata["resolve"]["root"]
    seen = {root}
    pending = [root]
    while pending:
        node = pending.pop()
        for dep in graph[node]:
            if dep["pkg"] in seen or not any(kind["kind"] is None for kind in dep["dep_kinds"]):
                continue
            seen.add(dep["pkg"])
            pending.append(dep["pkg"])
            package = packages[dep["pkg"]]
            source = Path(package["manifest_path"]).parent
            destination = folder / f'{package["name"]}-{package["version"]}'
            for path in source.iterdir():
                if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
                    destination.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination / path.name)


def package_weights(args):
    if args.tag and args.tag != MODEL_TAG:
        raise ValueError(f"weights tag must be {MODEL_TAG}")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        upstream = verified_download(MODEL_URL, MODEL_SHA256, args.upstream or work / "upstream.tar.bz2")
        folder = work / MODEL_ID
        folder.mkdir()
        with tarfile.open(upstream, "r:bz2") as source:
            for name in MODEL_FILES:
                read_model_member(source, name, folder / name)
            if args.fixture:
                args.fixture.parent.mkdir(parents=True, exist_ok=True)
                read_model_member(source, "test_wavs/0.wav", args.fixture)
        shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", folder / "LICENSE.txt")
        (folder / "NOTICE.txt").write_text(
            "X-ASR-zh-en by Gilgamesh-J and the X-ASR contributors. Apache-2.0.\n"
            f"Model source: {MODEL_SOURCE}\n"
            f"ONNX INT8 export distributed by sherpa-onnx: {MODEL_URL}\n"
            "The selected model files are repackaged byte-for-byte.\n",
            encoding="utf-8",
        )
        manifest = {
            "schema": 1,
            "release": MODEL_TAG,
            "model": MODEL_ID,
            "format": "sherpa-onnx-streaming-zipformer2",
            "engine_min_version": "0.1.0",
            "languages": ["zh", "en"],
            "license": "Apache-2.0",
            "source": MODEL_SOURCE,
            "upstream": {"url": MODEL_URL, "sha256": MODEL_SHA256},
            "files": {
                name: {"bytes": (folder / name).stat().st_size, "sha256": sha256(folder / name)}
                for name in (*MODEL_FILES, "LICENSE.txt", "NOTICE.txt")
            },
        }
        write_json(folder / "weights-manifest.json", manifest)
        archive = args.out / f"haidass-asr-{MODEL_TAG.removeprefix('asr-')}-{MODEL_ID}.zip"
        zip_tree(archive, folder)
        manifest["archive"] = {"file": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)}
        manifest_path = args.out / "weights-manifest.json"
        write_json(manifest_path, manifest)
        (args.out / "SHA256SUMS.txt").write_bytes(
            (checksum_line(archive) + checksum_line(manifest_path)).encode("ascii")
        )
        print(archive)


def package_engine(args):
    with (ROOT / "asr/Cargo.toml").open("rb") as config:
        version = tomllib.load(config)["package"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or (args.tag and args.tag != f"asr-engine-v{version}"):
        raise ValueError("ASR engine tag must match the Cargo package version")
    stem = f"haidass-asr-v{version}-{args.target}"
    windows = args.target.endswith("-msvc")
    executable = "haidass-asr.exe" if windows else "haidass-asr"
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        folder = work / stem
        folder.mkdir()
        for file in (executable, *RUNTIMES[args.target]):
            shutil.copy2(args.bin_dir / file, folder / file)
        (folder / executable).chmod(0o755)
        shutil.copyfile(ROOT / "asr/README.md", folder / "README.md")
        shutil.copyfile(ROOT / "asr/Cargo.lock", folder / "Cargo.lock")
        shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", folder / "Apache-2.0.txt")
        copy_rust_licenses(args.target, folder / "licenses")
        (folder / "THIRD-PARTY-NOTICES.txt").write_text(
            "sherpa-onnx v2.0.3 (Apache-2.0), Copyright (c) Xiaomi Corporation and contributors.\n"
            "https://github.com/k2-fsa/sherpa-onnx/tree/v2.0.3\n"
            "ONNX Runtime 1.28.2 (MIT). See the bundled LICENSE and ThirdPartyNotices.\n"
            "https://github.com/csukuangfj/onnxruntime-libs/releases/tag/v1.28.2\n"
            "See Cargo.lock for the Rust dependency versions.\n",
            encoding="utf-8",
        )
        # The native runtime archives from sherpa-onnx omit upstream notices.
        ort = verified_download(ORT_URL, ORT_SHA256, args.ort or work / "ort.zip")
        with zipfile.ZipFile(ort) as source:
            for name in ("LICENSE", "ThirdPartyNotices.txt"):
                member = f"onnxruntime-linux-x64-glibc2_17-Release-1.28.2/{name}"
                (folder / f"onnxruntime-{name}").write_bytes(source.read(member))
        (folder / "BUILD-INFO.txt").write_text(
            f"Version: {version}\nTarget: {args.target}\nSource revision: {args.revision}\n",
            encoding="ascii",
        )
        if windows:
            archive = args.out / f"{stem}.zip"
            zip_tree(archive, folder)
        else:
            archive = args.out / f"{stem}.tar.gz"
            with archive.open("wb") as output:
                with gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w|") as bundle:
                        for path in sorted(folder.rglob("*")):
                            if not path.is_file():
                                continue
                            name = path.relative_to(folder.parent).as_posix()
                            info = bundle.gettarinfo(str(path), arcname=name)
                            info.uid = info.gid = info.mtime = 0
                            info.uname = info.gname = ""
                            with path.open("rb") as src:
                                bundle.addfile(info, src)
        (args.out / f"{archive.name}.sha256").write_bytes(checksum_line(archive).encode("ascii"))
        print(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    weights = commands.add_parser("weights")
    weights.set_defaults(run=package_weights)
    weights.add_argument("--upstream", type=Path)
    weights.add_argument("--fixture", type=Path)
    engine = commands.add_parser("engine")
    engine.set_defaults(run=package_engine)
    engine.add_argument("--target", choices=RUNTIMES, required=True)
    engine.add_argument("--bin-dir", type=Path, required=True)
    engine.add_argument("--revision", default="local")
    engine.add_argument("--ort", type=Path)
    for command in (weights, engine):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--tag")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
