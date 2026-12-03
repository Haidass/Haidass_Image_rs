#!/usr/bin/env python3
"""Build an offline Umeko embedding bundle or split its ZIP byte stream for GitHub Releases."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ASSETS = json.loads((HERE / "embedding_assets.json").read_text(encoding="utf-8"))
INT8_FILE = "qwen3-embedding-4b-int8.himg"
INT8_SUPPORT = ("tokenizer.json", "tokenizer_config.json")
BUFFER = 8 * 1024 * 1024


class ArchiveOutput(io.RawIOBase):
    """Writes a single ZIP stream to one file or to bounded consecutive release assets."""

    def __init__(self, path, limit):
        super().__init__()
        self.path = path
        self.limit = limit
        self.offset = 0
        self.part_bytes = 0
        self.part = None
        self.part_hash = None
        self.archive_hash = hashlib.sha256()
        self.parts = {}

    def writable(self):
        return True

    def tell(self):
        return self.offset

    def _open_part(self):
        name = self.path.name
        if self.limit is not None:
            name += f".part-{len(self.parts) + 1:03}"
        self.part = self.path.with_name(name).open("xb")
        self.part_hash = hashlib.sha256()
        self.part_bytes = 0

    def _finish_part(self):
        if self.part is not None:
            self.part.close()
            self.parts[Path(self.part.name).name] = self.part_hash.hexdigest()
            self.part = None

    def write(self, data):
        view = memoryview(data)
        size = len(view)
        self.archive_hash.update(view)
        while view:
            if self.part is None:
                self._open_part()
            remaining = self.limit - self.part_bytes if self.limit is not None else len(view)
            chunk = view[:remaining]
            self.part.write(chunk)
            self.part_hash.update(chunk)
            self.offset += len(chunk)
            self.part_bytes += len(chunk)
            if self.limit == self.part_bytes:
                self._finish_part()
            view = view[len(chunk):]
        return size

    def flush(self):
        if self.part is not None:
            self.part.flush()

    def close(self):
        self._finish_part()
        super().close()


def write_file(archive, source, name):
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    digest = hashlib.sha256()
    with source.open("rb") as stream, archive.open(info, "w", force_zip64=True) as target:
        while chunk := stream.read(BUFFER):
            digest.update(chunk)
            target.write(chunk)
    return digest.hexdigest()


def provider_paths(directory):
    providers = sorted(directory.glob("haidass-qwen3-embedding-*.zip"))
    if not providers:
        raise ValueError("No matching embedding Provider ZIPs found")
    for provider in providers:
        platform = provider.stem.removeprefix("haidass-qwen3-embedding-")
        executable = "haidass-embed.exe" if platform.startswith("windows-") else "haidass-embed"
        with zipfile.ZipFile(provider) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if (manifest.get("id") != "haidass-qwen3-embedding"
                    or manifest.get("generationCapabilities") != ["embedding"]
                    or f"engines/{platform}/{executable}" not in archive.namelist()):
                raise ValueError(f"Unexpected Provider layout: {provider.name}")
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt Provider ZIP: {provider.name}")
    return providers


def sums(mapping):
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(mapping.items()))


def build(args):
    weights = ASSETS["files"] if args.precision == "bf16" else INT8_SUPPORT
    inputs = {f"weights/{name}": args.model_dir / name for name in weights}
    if args.precision == "int8":
        if args.int8_file is None or not args.int8_file.is_file():
            raise ValueError("An existing --int8-file is required with --precision int8")
        inputs[f"weights/{INT8_FILE}"] = args.int8_file
    for provider in provider_paths(args.provider_dir):
        inputs[f"provider/{provider.name}"] = provider
    inputs["licenses/Apache-2.0.txt"] = REPO / "licenses/Apache-2.0.txt"
    inputs["THIRD_PARTY_NOTICES.md"] = REPO / "THIRD_PARTY_NOTICES.md"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".embedding-package-", dir=args.output.parent) as stage:
        path = Path(stage) / args.output.name
        with ArchiveOutput(path, args.part_mib * 1024**2 if args.part_mib else None) as output:
            with zipfile.ZipFile(output, "w") as archive:
                checks = {}
                for name, source in inputs.items():
                    digest = write_file(archive, source, name)
                    expected = ASSETS["files"].get(source.name) if name.startswith("weights/") else None
                    if expected is not None and digest != expected:
                        raise ValueError(f"Model checksum mismatch: {source.name}")
                    checks[name] = digest
                archive.writestr("SHA256SUMS.txt", sums(checks))
                archive.writestr("SOURCES.json", json.dumps({
                    "model": ASSETS["repo"], "revision": ASSETS["revision"],
                    "license": ASSETS["license"], "precision": args.precision,
                    "engine_release": args.engine_tag, "files": checks,
                }, indent=2) + "\n")
                archive.writestr("README.md", (HERE / "embedding_offline_setup.md").read_text(encoding="utf-8"))
        path.with_name(path.name + ".sha256").write_text(
            sums({path.name: output.archive_hash.hexdigest()}), encoding="ascii"
        )
        if args.part_mib:
            path.with_name(path.name + ".parts.sha256").write_text(sums(output.parts), encoding="ascii")
        ready = sorted(file for file in Path(stage).iterdir() if not file.name.startswith("._"))
        for file in ready:
            destination = args.output.parent / file.name
            if destination.exists():
                raise ValueError(f"Output already exists: {destination}")
        for file in ready:
            destination = args.output.parent / file.name
            file.rename(destination)
            print(f"{destination.name} ({destination.stat().st_size} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "int8"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--int8-file", type=Path)
    parser.add_argument("--provider-dir", type=Path, required=True)
    parser.add_argument("--engine-tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part-mib", type=int, default=0, help="Split into parts of this size for GitHub")
    args = parser.parse_args()
    if args.output.suffix != ".zip" or not 0 <= args.part_mib < 2048:
        parser.error("Use a .zip output and a part size smaller than 2048 MiB")
    build(args)


if __name__ == "__main__":
    main()
