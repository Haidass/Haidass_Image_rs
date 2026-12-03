"""Export the optional ONNX reference encoders for umeko-local clone."""

import argparse
import tempfile
from pathlib import Path

import torch
from torch import nn
from transformers import HubertModel

from clone_voice import matching_base
from graphs import export, quantize
from gsv_source import load_sovits, upstream
from pack import publish, sha256, write_json


class SemanticEncoder(nn.Module):
    def __init__(self, hubert, sovits):
        super().__init__()
        self.hubert = hubert
        self.sovits = sovits

    def forward(self, audio16):
        features = self.hubert(audio16).last_hidden_state.transpose(1, 2)
        return self.sovits.extract_latent(features)[0, 0]


class StyleEncoder(nn.Module):
    def __init__(self, sovits, speaker=None):
        super().__init__()
        self.sovits = sovits
        self.speaker = speaker

    def forward(self, spectrum, fbank=None):
        mask = torch.ones_like(spectrum[:, :1])
        ge = self.sovits.ref_enc(spectrum, mask)
        if self.speaker is not None:
            voice = self.speaker.forward3(fbank)
            ge = self.sovits.prelu(ge + self.sovits.sv_emb(voice).unsqueeze(-1))
        return ge.flatten()


def export_pack(args):
    base = matching_base(args.base_pack, args.sovits)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory(prefix="gsv-clone-encoder-") as scratch:
        work = Path(scratch)
        stage = work / "pack"
        stage.mkdir()
        with upstream(args.gsv_root) as pretrained, torch.no_grad():
            sovits, arch, data = load_sovits(args.sovits, base["arch"])
            hubert = HubertModel.from_pretrained(
                args.hubert_dir or pretrained / "chinese-hubert-base", local_files_only=True,
                attn_implementation="eager",
            ).eval()
            semantic_model = stage / "semantic.onnx"
            semantic_fp32 = semantic_model if args.fp32 else work / "semantic-fp32.onnx"
            export(SemanticEncoder(hubert, sovits), (torch.zeros(1, 73_600),), semantic_fp32,
                   ["audio16"], ["semantic"], {"audio16": {1: "samples"}, "semantic": {0: "tokens"}})
            del hubert
            if not args.fp32:
                quantize(semantic_fp32, semantic_model)

            speaker = None
            if sovits.is_v2pro:
                from sv import ERes2NetV2

                speaker = ERes2NetV2(baseWidth=24, scale=4, expansion=4).eval()
                checkpoint = args.sv_checkpoint or pretrained / "sv/pretrained_eres2netv2w24s4ep4.ckpt"
                speaker.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            bins = min(704, data["filter_length"] // 2 + 1)
            spectrum = torch.zeros(1, bins, 200)
            axes = {"spectrum": {2: "frames"}}
            inputs = ["spectrum"]
            examples = (spectrum,)
            if speaker is not None:
                inputs.append("fbank")
                axes["fbank"] = {1: "mel_frames"}
                examples += (torch.zeros(1, 398, 80),)
            export(StyleEncoder(sovits, speaker), examples, stage / "style.onnx", inputs, ["ge"], axes,
                   [(base["ge_dim"],)])
        write_json(stage / "clone.json", {
            "schema_version": 1, "arch": arch, "ge_dim": base["ge_dim"],
            "sovits_sha256": base["source_weight_sha256"]["sovits_weights.pth"],
            **{k: data[k] for k in ("filter_length", "hop_length", "win_length")},
            "semantic_precision": "fp32" if args.fp32 else "int8",
            "sha256": {name: sha256(stage / name) for name in ("semantic.onnx", "style.onnx")},
        })
        publish(stage, args.output)
    print(f"{args.output} ({args.output.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsv-root", type=Path, required=True)
    parser.add_argument("--base-pack", type=Path, required=True)
    parser.add_argument("--sovits", type=Path, required=True)
    parser.add_argument("--hubert-dir", type=Path)
    parser.add_argument("--sv-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fp32", action="store_true", help="Keep the semantic encoder in FP32")
    args = parser.parse_args()
    for key in ("gsv_root", "base_pack", "sovits", "hubert_dir", "sv_checkpoint", "output"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if args.threads < 1 or args.output.suffix != ".clonepack":
        parser.error("--threads must be positive and --output must end in .clonepack")
    export_pack(args)


if __name__ == "__main__":
    main()
