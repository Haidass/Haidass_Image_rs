#!/usr/bin/env python3
"""Strip large weight payloads from Haidass Core ML packages for offline rebuilding."""

import argparse
import base64
import json
from pathlib import Path
import re
import shutil
import struct


BLOB = re.compile(r"\b(\w+) = const\(\).*BLOBFILE\(path = string\(\"@model_path/weights/weight.bin\"\), offset = uint64\((\d+)\)\)")
TENSOR = re.compile(r"block_(\d+)_(qkv_weight|out_proj_weight|gate_up_weight|mlp_out_weight|q_rms_y|k_rms_y)_\d+")
NAME = {
    "qkv_weight": "qkv", "out_proj_weight": "to_out", "gate_up_weight": "gate_up",
    "mlp_out_weight": "mlp_out", "q_rms_y": "norm_q", "k_rms_y": "norm_k",
}


def encoded(value):
    return base64.b64encode(value).decode("ascii")


def build_templates(exported, output):
    manifest = json.loads((exported / "manifest.json").read_text())
    if (manifest["tokens"], manifest["prefix_tokens"], manifest["batch"]) != (1024, 256, 2):
        raise ValueError("Expected the Umeko 512-pixel, 256-prefix, two-stream export")
    manifest.pop("sha256")
    manifest.pop("prefix")
    output.mkdir(parents=True)
    for stage in manifest["stages"]:
        stem = f"stage-{stage['start']:02d}"
        package = exported / (stem + ".mlpackage")
        compiled = exported / (stem + ".mlmodelc")
        original = package / "Data/com.apple.CoreML/weights/weight.bin"
        contents = original.read_bytes()
        if (compiled / "weights/weight.bin").read_bytes() != contents:
            raise ValueError(f"Compiled and uncompiled blob layout differs in {stem}")
        references = {}
        for name, offset in BLOB.findall((compiled / "model.mil").read_text()):
            references.setdefault(int(offset), []).append(name)
        if not references or len(references) != struct.unpack_from("<I", contents)[0]:
            raise ValueError(f"Unexpected blob reference count in {stem}")

        output_package = output / package.name
        shutil.copytree(package, output_package, ignore=shutil.ignore_patterns("weight.bin", "._*"))
        records = []
        rebuilt = set()
        for offset, names in sorted(references.items()):
            header = contents[offset:offset + 64]
            sentinel, dtype, size, start = struct.unpack_from("<IIQQ", header)
            if sentinel != 0xDEADBEEF or start + size > len(contents):
                raise ValueError(f"Invalid blob header in {stem}: {names}")
            record = {"offset": offset, "start": start, "size": size, "header": encoded(header)}
            weights = {f"blocks.{match[1]}.{NAME[match[2]]}"
                       for name in names if (match := TENSOR.fullmatch(name))}
            if weights:
                if len(weights) != 1 or dtype != 1:
                    raise ValueError(f"Unexpected shared or non-FP16 model tensor in {stem}: {names}")
                record["tensor"] = next(iter(weights))
                rebuilt.update(weights)
            else:
                if size > 32768:
                    raise ValueError(f"Unrecognised large weight in {stem}: {names}")
                record["constant"] = encoded(contents[start:start + size])
            records.append(record)
        expected = {f"blocks.{layer}.{name}"
                    for layer in range(stage["start"], stage["start"] + stage["layers"])
                    for name in NAME.values()}
        if rebuilt != expected:
            raise ValueError(f"Incomplete tensor mapping for {stem}: {expected - rebuilt}")
        layout = {"length": len(contents), "header": encoded(contents[:64]), "records": records}
        (output / (stem + ".json")).write_text(json.dumps(layout, separators=(",", ":")) + "\n")
        print(stem, len(rebuilt), "weight tensors", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exported", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_templates(args.exported, args.output)
