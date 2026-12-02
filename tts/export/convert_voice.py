"""Convert a local voice archive or directory to SPEC v1 voice packages."""

import argparse
import shutil
import tempfile
import time
from pathlib import Path

from pack import MODELS, Package, checked_slug, passthrough, publish, raw_voice, read_json, sha256, voice_metadata, write_json

WEIGHTS = ("gpt_weights.ckpt", "sovits_weights.pth")


def weight_hashes(directory):
    return {name: sha256(directory / name) for name in WEIGHTS}


def stage_voice(stage, directory, metadata, cache, model_dir=None):
    stage.mkdir()
    if cache is not None:
        cache.write(stage / "ref_cache.bin")
    if model_dir is not None:
        for name in MODELS:
            shutil.copyfile(model_dir / f"{name}.onnx", stage / f"{name}.onnx")
    metadata = dict(metadata, sha256={file.name: sha256(file) for file in sorted(stage.iterdir())})
    if directory is not None:
        for source in directory.rglob("*"):
            name = source.relative_to(directory).as_posix()
            if source.is_symlink():
                continue
            if source.is_file() and passthrough(name):
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
    write_json(stage / "voice.json", metadata)
    with Package(stage) as check:
        voice_metadata(check, verify_hashes=False)


def convert(args):
    import torch
    from graphs import export_voice, quantize
    from gsv_source import TextFeatures, load_models, reference_features, upstream

    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    source = args.source.resolve()
    output = args.output.resolve()
    fp32_dir = args.fp32_dir.resolve() if args.fp32_dir else None
    slug = checked_slug(args.slug or source.stem)
    base_slug = checked_slug(args.shared_base) if args.shared_base else None
    if base_slug == slug:
        raise ValueError("Voice slug and base slug must differ")
    base_zip = output / f"{base_slug}.gsvpack" if base_slug else None
    quantization = dict.fromkeys(MODELS, "fp32")
    if not args.fp32:
        quantization.update(t2s_fsdec="int8", t2s_sdec="int8")
    if args.quantize_vits:
        quantization["vits"] = "int8"
    with raw_voice(source) as raw, tempfile.TemporaryDirectory(prefix="gsv-export-") as work:
        stage = Path(work)
        meta = read_json(raw / "voice.json")
        # Keep the server fields and add only engine metadata. Original paths in
        # server-specific fields have no function in the converted package.
        meta = {
            "name": meta["name"], "description": meta.get("description", ""),
            "ref_text": meta["ref_text"], "ref_lang": meta["ref_lang"],
            "is_default": meta.get("is_default", False),
        }
        hashes = weight_hashes(raw)
        existing_base = None
        if base_zip is not None and base_zip.exists():
            with Package(base_zip) as package:
                existing_base = voice_metadata(package)
            if (
                not existing_base["is_base_only"] or existing_base["slug"] != base_slug
                or hashes != existing_base.get("source_weight_sha256")
                or quantization != existing_base["quantization"]
            ):
                raise ValueError(f"Shared base {base_zip} does not match the source weights or quantization")
        with upstream(args.gsv_root, args.bert_dir) as pretrained:
            t2s, model, arch, data = load_models(raw, args.arch)
            bert_dir = args.bert_dir or pretrained / "chinese-roberta-wwm-ext-large"
            hubert_dir = args.hubert_dir or pretrained / "chinese-hubert-base"
            ref_ids, ref_bert, _, _ = TextFeatures(bert_dir)(meta["ref_text"], meta["ref_lang"])
            cache, _, _ = reference_features(raw / "ref_audio.wav", model, data, ref_ids, ref_bert, hubert_dir, args.sv_checkpoint)
        meta.update(
            schema_version=1, slug=slug, is_base_only=False, base_pack=base_slug, arch=arch,
            sample_rate=32000, semantic_hz=50, eos_token=1024, t2s_num_layers=24, t2s_hidden_dim=512,
            ge_dim=cache.ge.size, default_noise_scale=0.5, default_repetition_penalty=1.35,
            quantization=quantization,
        )
        fp32_metadata = dict(meta, quantization=dict.fromkeys(MODELS, "fp32"), base_pack=None)
        if existing_base and any(meta[key] != existing_base[key] for key in ("arch", "ge_dim")):
            raise ValueError(f"Shared base {base_zip} has incompatible architecture")
        if not existing_base or fp32_dir:
            fp32_models = stage / "fp32"
            fp32_models.mkdir()
            print(f"Exporting {slug} ({arch}, ge_dim={cache.ge.size})", flush=True)
            with torch.no_grad():
                export_voice(t2s, model, fp32_models)
            if fp32_dir:
                stage_voice(stage / "reference-fp32", raw, fp32_metadata, cache, fp32_models)
            if not existing_base:
                for name, precision in quantization.items():
                    if precision == "int8":
                        src = fp32_models / f"{name}.onnx"
                        dst = stage / src.name
                        print(f"Quantizing {name}", flush=True)
                        quantize(src, dst, include_convolutions=(name == "vits"))
                        dst.replace(src)
            model_dir = fp32_models
        else:
            model_dir = None

        if base_zip is not None and not existing_base:
            base_meta = dict(
                meta, name=base_slug, slug=base_slug, ref_text="", description="",
                is_default=False, is_base_only=True, base_pack=None, source_weight_sha256=hashes,
            )
            stage_voice(stage / "base", raw, base_meta, None, model_dir)
        suffix = ".refpack" if base_zip else ".gsvpack"
        target = output / f"{slug}{suffix}"
        stage_voice(stage / "voice", raw, meta, cache, None if base_zip else model_dir)
        if args.unpack_dir:
            for archive in (target, base_zip if not existing_base else None):
                if archive is not None and archive.with_suffix("").exists():
                    raise FileExistsError(archive.with_suffix(""))
        if base_zip is not None and not existing_base:
            publish(stage / "base", base_zip, args.unpack_dir)
        publish(stage / "voice", target, args.unpack_dir)
        if fp32_dir:
            publish(stage / "reference-fp32", fp32_dir / f"{slug}.gsvpack")
    print(f"{target} ({target.stat().st_size:,} bytes)", flush=True)


def main():
    from gsv_source import source_options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raw .zip or unpacked directory")
    parser.add_argument("--output", type=Path, required=True, help="Output voice package directory")
    parser.add_argument("--slug")
    parser.add_argument("--shared-base", metavar="SLUG")
    parser.add_argument("--fp32-dir", type=Path, help="Keep a full FP32 package here for comparison")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp32", action="store_true", help="Disable quantization")
    precision.add_argument("--quantize-vits", action="store_true", help="Experimentally quantize VITS Conv and MatMul weights")
    parser.add_argument("--unpack-dir", action="store_true", help="Also write the sibling directory without the extension")
    source_options(parser)
    args = parser.parse_args()
    for name in ("gsv_root", "bert_dir", "hubert_dir", "sv_checkpoint"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if args.fp32_dir and args.fp32_dir.resolve() == args.output.resolve():
        parser.error("--fp32-dir must differ from --output")
    started = time.perf_counter()
    convert(args)
    print(f"Conversion: {time.perf_counter() - started:.2f} s", flush=True)


if __name__ == "__main__":
    main()
