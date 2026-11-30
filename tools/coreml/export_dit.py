#!/usr/bin/env python3
"""Export image-token DiT blocks from a local .himg as Core ML programs."""

import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
from coremltools.models.utils import compile_model
import numpy as np

LAYERS = 34
BATCH = 2
HEADS = 9
HEAD_DIM = 128
WIDTH = HEADS * HEAD_DIM
MLP = WIDTH * 3
EPS = np.float16(1e-6)


class Himg:
    def __init__(self, path):
        with path.open("rb") as handle:
            self.data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.data) < 16 or self.data[:8] != b"HIMG0001":
            raise ValueError("Invalid HIMG header")
        length = struct.unpack_from("<Q", self.data, 8)[0]
        if length > len(self.data) - 16:
            raise ValueError("Truncated HIMG header")
        header = json.loads(self.data[16:16 + length])
        if header["version"] != 1:
            raise ValueError("Unsupported HIMG version")
        self.tensors = {item["name"]: item for item in header["tensors"]}
        if len(self.tensors) != len(header["tensors"]):
            raise ValueError("Duplicate tensor names in HIMG")

    def weight(self, name, shape):
        item = self.tensors[name]
        start, length = item["offset"], item["nbytes"]
        if (tuple(item["shape"]) != shape or start < 0 or length < 0
                or start + length > len(self.data)):
            raise ValueError(f"Invalid layout for {name}")
        raw = memoryview(self.data)[start:start + length]
        if item["dtype"] == "F32":
            if length != 4 * int(np.prod(shape)):
                raise ValueError(f"Invalid F32 payload for {name}")
            weight = np.frombuffer(raw, "<f4").reshape(shape)
        elif item["dtype"] == "BF16":
            if length != 2 * int(np.prod(shape)):
                raise ValueError(f"Invalid BF16 payload for {name}")
            u32 = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
            weight = u32.view("<f4").reshape(shape)
        elif item["dtype"] in ("Q8K128", "Q4K128") and len(shape) == 2:
            n, k = shape
            tiles = (n + 15) // 16
            groups = (k + 127) // 128
            is_q8 = item["dtype"] == "Q8K128"
            payload = 2048 if is_q8 else 1024
            stride = payload + 128
            if length != tiles * groups * stride:
                raise ValueError(f"Invalid packed payload for {name}")
            blocks = np.frombuffer(raw, np.uint8).reshape(tiles, groups, stride)
            scales = blocks[:, :, payload + 64:].copy().view("<f4")
            if is_q8:
                ints = blocks[:, :, :payload].view(np.int8).reshape(tiles, groups, 32, 16, 4)
            else:
                packed = blocks[:, :, :payload].reshape(tiles, groups, 16, 16, 4)
                unpacked = np.stack((packed & 15, packed >> 4), axis=3)
                ints = (unpacked.astype(np.int8) - 8).reshape(tiles, groups, 32, 16, 4)
            ints = ints.transpose(0, 3, 1, 2, 4)
            weight = (ints * scales.transpose(0, 2, 1)[..., None, None])
            weight = weight.reshape(tiles * 16, groups * 128)[:n, :k]
        else:
            raise ValueError(f"Unsupported tensor dtype for {name}: {item['dtype']}")
        result = np.ascontiguousarray(weight, dtype=np.float16)
        if not np.all(np.isfinite(result)):
            raise ValueError(f"Non-finite FP16 weights in {name}")
        return result


def modulate(x, scale, name):
    norm = mb.layer_norm(x=x, axes=[-1], epsilon=EPS, name=f"{name}_norm")
    multiplier = mb.add(x=scale, y=np.float16(1.0))
    return mb.mul(x=norm, y=multiplier, name=f"{name}_modulate")


def project(x, weight, name):
    return mb.linear(x=x, weight=weight, name=name)


def norm_rope(x, weight, cos, sin, name):
    mean = mb.reduce_mean(x=mb.square(x=x), axes=[-1], keep_dims=True)
    inv = mb.rsqrt(x=mb.add(x=mean, y=EPS))
    x = mb.mul(x=mb.mul(x=x, y=inv), y=weight, name=f"{name}_rms")
    neighbor = mb.gather(x=x, indices=np.arange(HEAD_DIM, dtype=np.int32) ^ 1, axis=-1)
    return mb.add(x=mb.mul(x=x, y=cos), y=mb.mul(x=neighbor, y=sin), name=f"{name}_rope")


def image_block(x, mods, cos, sin, prefix_k, prefix_v, mask, weights, label, tokens):
    scale1, gate1, scale2, gate2 = mods
    qkv = project(modulate(x, scale1, label + "_pre_attn"), weights["qkv"], label + "_qkv")
    q, k, v = mb.split(x=qkv, num_splits=3, axis=-1)

    def heads(value):
        return mb.transpose(x=mb.reshape(x=value, shape=[BATCH, tokens, HEADS, HEAD_DIM]),
                            perm=[0, 2, 1, 3])

    q = norm_rope(heads(q), weights["norm_q"], cos, sin, label + "_q")
    k = norm_rope(heads(k), weights["norm_k"], cos, sin, label + "_k")
    k = mb.concat(values=[prefix_k, k], axis=2, name=label + "_key")
    v = mb.concat(values=[prefix_v, heads(v)], axis=2, name=label + "_value")
    attended = mb.scaled_dot_product_attention(
        query=q, key=k, value=v, attn_mask=mask, name=label + "_attention")
    tokens_out = mb.reshape(x=mb.transpose(x=attended, perm=[0, 2, 1, 3]),
                            shape=[BATCH, tokens, WIDTH])
    out = project(tokens_out, weights["to_out"], label + "_out_proj")
    x = mb.add(x=x, y=mb.mul(x=out, y=gate1), name=label + "_post_attn")
    gu = project(modulate(x, scale2, label + "_pre_mlp"), weights["gate_up"], label + "_gate_up")
    gate, up = mb.split(x=gu, num_splits=2, axis=-1)
    gated = mb.mul(x=mb.silu(x=gate), y=up, name=label + "_swiglu")
    out = project(gated, weights["mlp_out"], label + "_mlp_out")
    return mb.add(x=x, y=mb.mul(x=out, y=gate2), name=label + "_post_mlp")


def export_stage(himg, prefix, start, count, tokens, text, package):
    weights = []
    for layer in range(start, start + count):
        root = f"{prefix}.blocks.{layer}."
        weights.append({
            name: himg.weight(root + name, shape)
            for name, shape in {
                "norm_q": (HEAD_DIM,), "norm_k": (HEAD_DIM,),
                "qkv": (3 * WIDTH, WIDTH), "to_out": (WIDTH, WIDTH),
                "gate_up": (2 * MLP, WIDTH), "mlp_out": (WIDTH, MLP),
            }.items()
        })
    inputs = [
        (BATCH, tokens, WIDTH),
        (4, WIDTH),
        (BATCH, 1, tokens, HEAD_DIM),
        (BATCH, 1, tokens, HEAD_DIM),
        (count, BATCH, HEADS, text, HEAD_DIM),
        (count, BATCH, HEADS, text, HEAD_DIM),
        (BATCH, 1, 1, text + tokens),
    ]

    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16) for shape in inputs],
                opset_version=ct.target.macOS15)
    def program(x, modulation, cos, sin, prefix_k, prefix_v, mask):
        mods = [
            mb.squeeze(x=part, axes=[0]) for part in mb.split(x=modulation, num_splits=4, axis=0)
        ]
        for index, layer in enumerate(weights):
            k = mb.gather(x=prefix_k, indices=np.int32(index), axis=0)
            v = mb.gather(x=prefix_v, indices=np.int32(index), axis=0)
            x = image_block(x, mods, cos, sin, k, v, mask, layer,
                            f"block_{start + index}", tokens)
        return mb.identity(x=x, name="x_out")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       outputs=[ct.TensorType(name="x_out", dtype=np.float16)], skip_model_load=True)
    model.save(str(package))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix", choices=("dit", "dit_writing"), default="dit")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--prefix-tokens", type=int, default=64)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stage-layers", type=int, default=4)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if (not 0 <= args.start < LAYERS or not 0 < args.layers <= LAYERS - args.start
            or min(args.tokens, args.prefix_tokens, args.stage_layers) <= 0):
        parser.error("Invalid layer range or model dimensions")
    args.output.mkdir(parents=True, exist_ok=False)
    himg = Himg(args.model)
    stages = []
    for start in range(args.start, args.start + args.layers, args.stage_layers):
        count = min(args.stage_layers, args.start + args.layers - start)
        package = args.output / f"stage-{start:02d}.mlpackage"
        export_stage(himg, args.prefix, start, count, args.tokens, args.prefix_tokens, package)
        if args.compile:
            compiled = package.with_suffix(".mlmodelc")
            compile_model(str(package), str(compiled))
            stages.append({"start": start, "layers": count})
        print(f"Exported {package}", flush=True)
    if args.compile and args.start == 0 and args.layers == LAYERS:
        digest = hashlib.sha256(himg.data).hexdigest()
        manifest = dict(version=1, prefix=args.prefix, sha256=digest, batch=BATCH,
                        tokens=args.tokens, prefix_tokens=args.prefix_tokens, stages=stages)
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
