"""Build the SPEC v1 OBS manifest from a staging root."""

import argparse
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pack import Package, RefCache, member_name, read_json, sha256, voice_metadata, write_json

BINARIES = {
    "windows-x86_64": "umeko-local-win-x64.exe",
    "darwin-aarch64": "umeko-local-macos-arm64",
    "linux-x86_64": "umeko-local-linux-x64",
}


def build(root, engine_version=None):
    def record(file):
        return {"path": file.relative_to(root).as_posix(), "size": file.stat().st_size, "sha256": sha256(file)}

    base, engines, langs, voices = {}, {}, {}, {}
    for platform, name in BINARIES.items():
        artifact = root / "bin" / name
        if artifact.is_file():
            if not engine_version:
                raise ValueError("--engine-version is required when engine binaries are present")
            engines[platform] = {"version": engine_version, **record(artifact)}
    for key, name in (("bert_zh", "bert-zh-int8.gsvpack"), ("symbols_v2", "symbols_v2.json")):
        artifact = root / "base" / name
        if artifact.is_file():
            if key == "symbols_v2":
                symbols = read_json(artifact)
                if len(symbols) != 732 or len(set(symbols)) != 732 or not all(isinstance(s, str) for s in symbols):
                    raise ValueError(f"Invalid phoneme table {artifact}")
            else:
                with Package(artifact) as package:
                    if not {"bert-zh-int8.onnx", "bert-zh-tokenizer.json"} <= package.names:
                        raise ValueError(f"Invalid BERT package {artifact}")
            base[key] = record(artifact)
    for artifact in sorted((root / "langs").glob("lang-*.gsvpack")):
        with Package(artifact) as package:
            metadata = package.json("lang_manifest.json")
            code = metadata["lang"]
            if metadata["schema_version"] != 1 or artifact.stem != f"lang-{code}":
                raise ValueError(f"Invalid language manifest {artifact}")
            for path in metadata["files"].values():
                member_name(path)
                if path not in package.names and not any(name.startswith(path + "/") for name in package.names):
                    raise ValueError(f"Missing language resource {path} in {artifact}")
        langs[code] = record(artifact)
    inventory = {}
    artifacts = [*(root / "voices").glob("*.gsvpack"), *(root / "voices").glob("*.refpack")]
    for artifact in sorted(artifacts):
        with Package(artifact) as package:
            meta = voice_metadata(package)
            slug = meta["slug"]
            if artifact.stem != slug or slug in inventory or (artifact.suffix == ".refpack") != bool(meta["base_pack"]):
                raise ValueError(f"Invalid slug or file extension for {artifact}")
            if "ref_cache.bin" in package.names and RefCache.from_bytes(package.read("ref_cache.bin")).ge.size != meta["ge_dim"]:
                raise ValueError(f"Mismatched ge_dim in {artifact}")
            inventory[slug] = (meta, artifact)
    for meta, artifact in inventory.values():
        if meta["is_base_only"]:
            continue
        base_path = None
        if meta["base_pack"]:
            item = inventory.get(meta["base_pack"])
            if not item or not item[0]["is_base_only"] or any(item[0][k] != meta[k] for k in ("arch", "ge_dim", "quantization")):
                raise ValueError(f"{artifact} references an absent or incompatible base: {meta['base_pack']}")
            base_path = item[1].relative_to(root).as_posix()
        name = meta["name"]
        if name in voices:
            raise ValueError(f"Duplicate voice display name {name!r}")
        voices[name] = {key: meta[key] for key in ("slug", "arch", "ref_lang", "is_default")}
        voices[name].update(base_pack=base_path, **record(artifact))
    return {
        "schema_version": 1, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "engines": engines, "base": base, "langs": langs, "voices": voices,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--engine-version")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("staging root must exist")
    result = build(args.root, args.engine_version)
    with tempfile.TemporaryDirectory(dir=args.root) as scratch:
        temporary = Path(scratch) / "manifest.json"
        write_json(temporary, result)
        os.replace(temporary, args.root / "manifest.json")
    print(args.root / "manifest.json")


if __name__ == "__main__":
    main()
