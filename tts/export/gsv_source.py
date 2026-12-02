"""Load CPU models and preprocessing from a local GPT-SoVITS checkout."""

import hashlib
import io
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from pack import ARCHES, LANGUAGES, RefCache

PRO_HEADERS = {b"05": "v2Pro", b"06": "v2ProPlus"}
OFFICIAL_PRO_SIGNATURES = {
    "c7e9fce2223f3db685cdfa1e6368728a": "v2Pro",
    "66b313e39455b57ab1b0bc0b239c9d0a": "v2ProPlus",
}


@contextmanager
def upstream(root, bert=None):
    root = Path(root).resolve()
    if not (root / "GPT_SoVITS" / "text" / "symbols2.py").is_file():
        raise ValueError(f"Expected a GPT-SoVITS repository checkout: {root}")
    old_cwd, old_path = Path.cwd(), sys.path[:]
    previous_env = {key: os.environ.get(key) for key in ("bert_path", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    if bert is not None:
        os.environ["bert_path"] = str(Path(bert).resolve())
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path[:0] = [str(root / "GPT_SoVITS"), str(root)]
    os.chdir(root)
    try:
        yield root / "GPT_SoVITS" / "pretrained_models"
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def source_options(parser):
    parser.add_argument("--gsv-root", type=Path, required=True)
    parser.add_argument("--bert-dir", type=Path)
    parser.add_argument("--hubert-dir", type=Path)
    parser.add_argument("--sv-checkpoint", type=Path)
    parser.add_argument("--arch", choices=ARCHES, help="Disambiguate custom Pro checkpoints with a plain ZIP header")
    parser.add_argument("--threads", type=int, default=4)


def load_checkpoint(path, sovits=False):
    def read(source):
        if not sovits:
            return torch.load(source, map_location="cpu", weights_only=True)
        from utils import HParams

        with torch.serialization.safe_globals([HParams]):
            return torch.load(source, map_location="cpu", weights_only=True)

    with path.open("rb") as stream:
        header = stream.read(2)
        if sovits and header in PRO_HEADERS:
            return read(io.BytesIO(b"PK" + stream.read())), header
    if sovits and header != b"PK":
        raise ValueError(f"Unsupported SoVITS checkpoint header {header!r}: {path}")
    return read(path), header


def load_models(directory, arch_override=None):
    from AR.models.t2s_model import Text2SemanticDecoder

    s1, _ = load_checkpoint(directory / "gpt_weights.ckpt")
    t2s = Text2SemanticDecoder(s1["config"]).eval()
    t2s.load_state_dict({key.removeprefix("model."): value for key, value in s1["weight"].items()})
    if (t2s.num_layers, t2s.model_dim, t2s.embedding_dim, t2s.EOS) != (24, 512, 512, 1024):
        raise ValueError("Incompatible T2S model dimensions")

    model, arch, data = load_sovits(directory / "sovits_weights.pth", arch_override)
    return t2s, model, arch, data


def load_sovits(path, arch_override=None):
    from module.models import SynthesizerTrn

    s2, header = load_checkpoint(path, sovits=True)
    config, weights = s2["config"], s2["weight"]
    def fields(config_section):
        return dict(config_section.items()) if hasattr(config_section, "items") else vars(config_section).copy()

    model_config = fields(config["model"])
    with path.open("rb") as stream:
        signature = hashlib.md5(stream.read(8192), usedforsecurity=False).hexdigest()
    tagged = PRO_HEADERS.get(header) or OFFICIAL_PRO_SIGNATURES.get(signature)
    declared = model_config.get("version")
    pro_weights = "sv_emb.weight" in weights
    if declared not in PRO_HEADERS.values():
        declared = None
    arch = tagged or arch_override or declared or ("v2" if not pro_weights else None)
    if (
        arch not in ARCHES or (arch_override and arch_override != arch)
        or (arch != "v2") != pro_weights or weights["enc_p.text_embedding.weight"].shape[0] != 732
    ):
        raise ValueError("Unsupported or ambiguous SoVITS architecture. Supply --arch for untagged Pro weights.")
    data = fields(config["data"])
    if data["sampling_rate"] != 32000 or data["hop_length"] != 640:
        raise ValueError("Expected a 32 kHz SoVITS model with hop length 640")
    model_config.update(version=arch, semantic_frame_rate="25hz")
    model = SynthesizerTrn(
        data["filter_length"] // 2 + 1,
        config["train"]["segment_size"] // data["hop_length"],
        n_speakers=data["n_speakers"],
        **model_config,
    ).eval()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [key for key in missing if not key.startswith("enc_q.")]
    if missing or unexpected:
        raise ValueError(f"Incompatible SoVITS weights: missing {missing}, unexpected {unexpected}")
    return model, arch, data


class TextFeatures:
    def __init__(self, bert_dir):
        self.bert_dir = bert_dir
        self.bert = None

    @torch.inference_mode()
    def __call__(self, text, lang):
        from text import cleaned_text_to_sequence
        from text.cleaner import clean_text

        if lang not in LANGUAGES or not text.strip():
            raise ValueError(f"Invalid {lang!r} text: {text!r}")
        if lang == "zh" and not Path("GPT_SoVITS/text/G2PWModel").is_dir():
            raise FileNotFoundError("Prepare GPT_SoVITS/text/G2PWModel for offline Chinese preprocessing")
        phones, word2ph, normalized = clean_text(text.strip(), lang, "v2")
        ids = np.asarray(cleaned_text_to_sequence(phones, "v2"), dtype=np.int64)
        if not ids.size:
            raise ValueError(f"Text produced no phonemes: {text!r}")
        features = np.zeros((1024, len(phones)), dtype=np.float32)
        if lang == "zh":
            from transformers import AutoTokenizer, BertModel

            if self.bert is None:
                self.tokenizer = AutoTokenizer.from_pretrained(self.bert_dir, local_files_only=True)
                self.bert = BertModel.from_pretrained(self.bert_dir, local_files_only=True, add_pooling_layer=False).eval()
            inputs = self.tokenizer(normalized, return_tensors="pt")
            char_features = self.bert(**inputs, output_hidden_states=True).hidden_states[-3][0, 1:-1]
            if len(word2ph) != char_features.shape[0]:
                raise ValueError("Chinese tokenizer and official G2P disagree on character count")
            features = np.repeat(char_features.numpy(), word2ph, axis=0).T.copy()
        return ids, features, word2ph, normalized


@torch.inference_mode()
def reference_features(path, model, data, ids, bert, hubert_dir, sv_checkpoint):
    import resampy
    import torchaudio
    from module.mel_processing import spectrogram_torch
    from transformers import HubertModel

    audio, sample_rate = torchaudio.load(str(path))
    audio = audio.mean(0, keepdim=True)
    wav16 = audio[0].numpy()
    if sample_rate != 16000:
        wav16 = resampy.resample(wav16, sample_rate, 16000, filter="kaiser_best")
    # Upstream TTS pads 0.3 seconds measured at the model's output sample rate.
    padded = torch.from_numpy(np.pad(wav16, (0, int(data["sampling_rate"] * 0.3)))).unsqueeze(0)
    hubert = HubertModel.from_pretrained(hubert_dir, local_files_only=True).eval()
    prompt = model.extract_latent(hubert(padded).last_hidden_state.transpose(1, 2))[0, 0]

    audio = torchaudio.functional.resample(audio, sample_rate, data["sampling_rate"])
    peak = float(audio.abs().max())
    if peak > 1:
        audio = audio / min(peak, 2)
    spec = spectrogram_torch(
        audio, data["filter_length"], data["sampling_rate"], data["hop_length"], data["win_length"], center=False,
    )
    mask = torch.ones_like(spec[:, :1])
    ge = model.ref_enc(spec[:, :704] * mask, mask)
    speaker = None
    if model.is_v2pro:
        from sv import SV
        import sv

        if sv_checkpoint is not None:
            sv.sv_path = str(sv_checkpoint)
        encoder = SV("cpu", False)
        speaker = encoder.compute_embedding3(torchaudio.functional.resample(audio, data["sampling_rate"], 16000))
        ge = model.prelu(ge + model.sv_emb(speaker).unsqueeze(-1))
    return RefCache(ids, bert, prompt.numpy(), ge.flatten().numpy()), spec, speaker
