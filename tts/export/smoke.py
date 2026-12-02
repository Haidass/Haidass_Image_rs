"""Exercise the actual export/quantization adapters with generated weights."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build_manifest import build
from convert_voice import stage_voice
from export_base import export_bert_graph, export_language
from graphs import export_voice, quantize
from pack import MODELS, Package, RefCache, publish, voice_metadata, write_json
from verify_onnx import OrtVoice, Sampling, ort_text, run_command


class Position(nn.Module):
    embedding_dim = 512
    x_scale = 1.0

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))


class Quantizer(nn.Embedding):
    def decode(self, tokens):
        return self(tokens[:, 0]).transpose(1, 2)


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(732, 8)
        self.proj = nn.Conv1d(8, 16, 1)

    def forward(self, quantized, lengths, text, text_lengths, ge):
        active = torch.arange(quantized.shape[-1]) < lengths[:, None]
        enabled = torch.arange(text.shape[-1]) < text_lengths[:, None]
        hidden = quantized + ge[:, :8] + (self.embedding(text) * enabled[..., None]).mean(1).unsqueeze(-1)
        return hidden, None, None, active[:, None].to(hidden.dtype), None, None


class Flow(nn.Module):
    def forward(self, latent, mask, g, reverse):
        return (latent + g[:, :8]) * mask


class Decoder(nn.Module):
    def forward(self, latent, g):
        return F.interpolate((latent[:, :1] + g[:, :1]).tanh(), scale_factor=640, mode="nearest")


class BertFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(5, 32)
        self.output = nn.Linear(32, 1024)

    def forward(self, input_ids, attention_mask, token_type_ids):
        features = self.embeddings(input_ids + token_type_ids)
        return SimpleNamespace(last_hidden_state=self.output(features) * attention_mask[..., None])


def bert_smoke(root):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    stage = root / "bert"
    stage.mkdir()
    tokenizer = Tokenizer(WordPiece({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "x": 3, "y": 4}))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer.save(str(stage / "bert-zh-tokenizer.json"))
    ids = torch.tensor([[1, 3, 2]])
    export_bert_graph(
        BertFixture(), dict(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=torch.zeros_like(ids)),
        root / "bert-fp32.onnx", stage / "bert-zh-int8.onnx",
    )
    package = publish(stage, root / "obs" / "base" / "bert-zh-int8.gsvpack", True)
    result = ort_text(package, "x y", [2, 1], 2)
    assert result.shape == (1024, 3)
    assert np.isfinite(result).all() and np.array_equal(result[:, 0], result[:, 1])


def models():
    t2s = nn.Module()
    t2s.ar_text_embedding = nn.Embedding(732, 512)
    t2s.ar_audio_embedding = nn.Embedding(1025, 512)
    t2s.bert_proj = nn.Linear(1024, 512)
    t2s.ar_text_position = Position()
    t2s.ar_audio_position = Position()
    t2s.ar_predict_layer = nn.Linear(512, 1025, bias=False)
    t2s.num_head = 8
    t2s.h = nn.Module()
    # One shared set of tiny feed-forward weights exercises all 24 cache slices.
    layer = nn.TransformerEncoderLayer(512, 8, dim_feedforward=16, batch_first=True)
    t2s.h.layers = nn.ModuleList([layer] * 24)
    vits = nn.Module()
    vits.gin_channels = 512
    vits.is_v2pro = True
    vits.ge_to512 = nn.Linear(512, 512)
    vits.quantizer = Quantizer(1024, 8)
    vits.enc_p = Prior()
    vits.flow = Flow()
    vits.dec = Decoder()
    return t2s.eval(), vits.eval()


@torch.no_grad()
def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory(prefix="gsv-smoke-") as scratch:
        root = Path(scratch)
        fp32, int8 = root / "fp32", root / "int8"
        fp32.mkdir()
        int8.mkdir()
        export_voice(*models(), fp32)
        for name in ("t2s_fsdec", "t2s_sdec"):
            quantize(fp32 / f"{name}.onnx", int8 / f"{name}.onnx")
        for name in ("t2s_encoder", "vits"):
            (int8 / f"{name}.onnx").write_bytes((fp32 / f"{name}.onnx").read_bytes())
        shared = "base-v2proplus"
        meta = {
            "name": "Synthetic test voice", "description": "", "slug": "synthetic", "schema_version": 1,
            "ref_text": "Test.", "ref_lang": "en", "is_default": True, "is_base_only": False, "base_pack": shared,
            "arch": "v2ProPlus", "sample_rate": 32000, "semantic_hz": 50, "eos_token": 1024, "ge_dim": 512,
            "t2s_num_layers": 24, "t2s_hidden_dim": 512, "default_noise_scale": 0.5,
            "default_repetition_penalty": 1.35,
            "quantization": dict(t2s_encoder="fp32", t2s_fsdec="int8", t2s_sdec="int8", vits="fp32"),
        }
        cache = RefCache(np.arange(5), np.zeros((1024, 5), np.float32),
                         np.arange(3), rng.normal(size=512).astype(np.float32))
        directory = root / "obs" / "voices"
        stage_voice(root / "ref", None, meta, cache)
        stage_voice(root / "base", None, dict(meta, name=shared, slug=shared, base_pack=None, is_base_only=True), None, int8)
        stage_voice(root / "full", None, dict(meta, base_pack=None, quantization=dict.fromkeys(MODELS, "fp32")), cache, fp32)
        ref = publish(root / "ref", directory / "synthetic.refpack", True)
        publish(root / "base", directory / f"{shared}.gsvpack", True)
        full = publish(root / "full", root / "synthetic-fp32.gsvpack")
        with Package(ref) as package:
            with Package(directory / "synthetic") as unpacked_package:
                assert voice_metadata(package) == voice_metadata(unpacked_package)
            data = package.read("ref_cache.bin")
            assert np.array_equal(cache.ge, RefCache.from_bytes(data).ge)
            try:
                RefCache.from_bytes(data[:-1])
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted truncated reference cache")
        assert ref.stat().st_size < 200_000
        bert_smoke(root)
        for lang in ("zh", "en", "ja"):
            export_language(lang, None, root / "obs" / "langs", True)
        manifest = build(root / "obs")
        assert manifest["voices"][meta["name"]]["base_pack"] == f"voices/{shared}.gsvpack"
        fixture = root / "fixture"
        fixture.mkdir()
        phones = np.array([12, 21, 32, 41], dtype=np.int64)
        write_json(fixture / "golden_input.json", dict(phones=phones.tolist(), max_sec=0.08, speed_factor=1.25, noise_scale=0.0))
        run_command("verify_onnx.py", "infer", ref, fixture, root / "infer", "--threads", 2)
        assert 1 <= np.load(root / "infer" / "semantic.npy").size <= 25
        engine = OrtVoice(full, None, 2)
        unpacked = OrtVoice(directory / "synthetic", None, 2)
        tokens = np.array([1, 2, 3, 4], dtype=np.int64)
        baseline = engine.vocode(tokens, phones, Sampling(noise_scale=0))
        assert baseline.size == 8 * 640
        resized = unpacked.vocode(tokens, phones, Sampling(speed_factor=0.75, noise_scale=0))
        assert resized.size == 11 * 640
        assert np.isfinite(resized).all()
    print("Synthetic smoke passed (FP32/INT8 voice and BERT export, dynamic KV and speed, ZIP and directory, ORT-only synthesis, manifest).")
