"""Create a GPT-SoVITS reference voice pack from an audio clip and transcript."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from convert_voice import stage_voice
from pack import LANGUAGES, Package, checked_slug, publish, sha256, voice_metadata


def matching_base(path, sovits):
    with Package(path) as package:
        meta = voice_metadata(package, verify_hashes=False)
        if not meta["is_base_only"]:
            raise ValueError("--base-pack must be a shared base produced by convert_voice.py --shared-base")
        hashes = meta.get("source_weight_sha256")
        expected = hashes.get("sovits_weights.pth") if isinstance(hashes, dict) else None
        if not expected:
            raise ValueError("Shared base has no SoVITS source checksum. Re-export it from the original checkpoints.")
        if sha256(sovits) != expected:
            raise ValueError("SoVITS checkpoint SHA-256 does not match the selected shared base")
        package.hash_members(meta["sha256"])
    return meta


def validate_audio(path):
    import soundfile

    with soundfile.SoundFile(path) as source:
        if not 3 * source.samplerate <= source.frames <= 10 * source.samplerate:
            raise ValueError("Reference audio must be 3 to 10 seconds long")
        mono = source.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(mono).all() or not np.any(np.abs(mono) >= 1e-5):
        raise ValueError("Reference audio must contain a finite, non-silent signal after downmixing")


def clone(args):
    import torch
    from gsv_source import TextFeatures, load_sovits, reference_features, upstream

    output = args.output.parent.resolve() / args.output.name
    if output.suffix != ".refpack":
        raise ValueError("--output must end in .refpack")
    slug = checked_slug(output.stem)
    for sibling in (output, output.with_suffix(".gsvpack"), output.with_suffix("")):
        if sibling.exists() or sibling.is_symlink():
            raise FileExistsError(f"Voice destination already exists: {sibling}")
    name = args.name.strip() if args.name is not None else slug
    ref_text = args.ref_text.strip()
    if not name or not ref_text:
        raise ValueError("Voice name and reference transcript must be non-empty")
    if args.threads < 1:
        raise ValueError("--threads must be positive")

    validate_audio(args.reference)
    base = matching_base(args.base_pack, args.sovits)
    if base["slug"] == slug:
        raise ValueError("Voice slug and base slug must differ")
    if args.arch and args.arch != base["arch"]:
        raise ValueError("--arch must match the selected shared base")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with upstream(args.gsv_root, args.bert_dir) as pretrained:
        model, _, data = load_sovits(args.sovits, base["arch"])
        bert_dir = args.bert_dir or pretrained / "chinese-roberta-wwm-ext-large"
        hubert_dir = args.hubert_dir or pretrained / "chinese-hubert-base"
        ids, bert, _, _ = TextFeatures(bert_dir)(ref_text, args.ref_lang)
        cache, _, _ = reference_features(args.reference, model, data, ids, bert, hubert_dir, args.sv_checkpoint)

    if cache.ge.size != base["ge_dim"]:
        raise ValueError("Reference feature dimensions do not match the selected shared base")
    meta = dict(base, slug=slug, name=name, description="", ref_text=ref_text, ref_lang=args.ref_lang,
                is_default=False, is_base_only=False, base_pack=base["slug"], voice_type="zero_shot_reference")
    with tempfile.TemporaryDirectory(prefix="gsv-clone-") as scratch:
        stage = Path(scratch) / "voice"
        stage_voice(stage, None, meta, cache)
        publish(stage, output)
    return output


def main():
    from gsv_source import source_options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="3 to 10 seconds of speech, preferably in a PCM WAV")
    parser.add_argument("--ref-text", required=True, help="Transcript of the reference speech")
    parser.add_argument("--ref-lang", required=True, choices=LANGUAGES)
    parser.add_argument("--base-pack", required=True, type=Path, help="Compatible shared .gsvpack or unpacked base directory")
    parser.add_argument("--sovits", required=True, type=Path, help="Original SoVITS checkpoint used to export the shared base")
    parser.add_argument("--output", required=True, type=Path, help="Destination .refpack. The filename stem is the voice slug.")
    parser.add_argument("--name", help="Voice display name. Defaults to the slug.")
    source_options(parser)
    args = parser.parse_args()
    for name in ("reference", "base_pack", "sovits", "gsv_root", "bert_dir", "hubert_dir", "sv_checkpoint"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    try:
        result = clone(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(f"{result} ({result.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
