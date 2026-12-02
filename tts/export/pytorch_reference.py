"""Isolated upstream PyTorch baseline for verify_onnx.py compare."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from gsv_source import TextFeatures, load_models, reference_features, source_options, upstream
from pack import Package, RefCache, raw_voice, voice_metadata, write_json
from verify_onnx import Sampling, decode, input_arrays, run_backend


class TorchVoice:
    def __init__(self, t2s, vits, meta, spec, speaker):
        self.t2s, self.vits, self.meta = t2s, vits, meta
        self.spec, self.speaker = spec, speaker

    def encoder(self, phones, bert):
        model = self.t2s
        return model.ar_text_position(model.ar_text_embedding(torch.from_numpy(phones))
                                      + model.bert_proj(torch.from_numpy(bert).transpose(1, 2)))

    def prefill(self, x, prompts):
        model = self.t2s
        y = model.ar_audio_position(model.ar_audio_embedding(torch.tensor(prompts)))
        x_length, y_length = x.shape[1], y.shape[1]
        text = torch.nn.functional.pad(torch.zeros((x_length, x_length), dtype=torch.bool), (0, y_length), value=True)
        audio = torch.nn.functional.pad(torch.ones((y_length, y_length), dtype=torch.bool).triu(1), (x_length, 0))
        mask = torch.cat((text, audio)).unsqueeze(0).unsqueeze(0)
        hidden, k, v = model.t2s_transformer.process_prompt(torch.cat((x, y), dim=1), mask)
        return model.ar_predict_layer(hidden[:, -1]).numpy(), (k, v)

    def step(self, token, pos, state):
        model = self.t2s
        audio = model.ar_audio_embedding(torch.tensor([[token]]))
        p = model.ar_audio_position
        if pos >= p.pe.shape[1]:
            p.extend_pe(torch.zeros(1, pos + 1))
        hidden = audio * p.x_scale + p.alpha * p.pe[:, pos:pos + 1]
        hidden, k, v = model.t2s_transformer.decode_next_token(hidden, *state)
        return model.ar_predict_layer(hidden[:, 0]).numpy(), (k, v)

    def vocode(self, semantic, phones, settings):
        audio = self.vits.decode(
            torch.tensor(semantic).reshape(1, 1, -1), torch.from_numpy(phones[None, :]), self.spec,
            noise_scale=settings.noise_scale, speed=settings.speed_factor, sv_emb=self.speaker,
        )
        return audio[0, 0].numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("voice", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Prepare and verify reference and target features")
    parser.add_argument("--text", required=True)
    parser.add_argument("--text-lang", required=True)
    parser.add_argument("--max-sec", type=float, required=True)
    parser.add_argument("--speed-factor", type=float, required=True)
    parser.add_argument("--noise-scale", type=float, required=True)
    source_options(parser)
    args = parser.parse_args()
    source, target = args.source.resolve(), args.output.resolve()
    for option in ("bert_dir", "hubert_dir", "sv_checkpoint"):
        value = getattr(args, option)
        if value is not None:
            setattr(args, option, value.resolve())
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with Package(args.voice) as pack:
        meta = voice_metadata(pack, verify_hashes=False)
        cache = RefCache.from_bytes(pack.read("ref_cache.bin"))
    settings = Sampling(max_sec=args.max_sec, noise_scale=args.noise_scale,
                        speed_factor=args.speed_factor, repetition_penalty=meta["default_repetition_penalty"])
    torch.manual_seed(settings.seed)
    with raw_voice(source) as raw, upstream(args.gsv_root, args.bert_dir) as pretrained:
        started = time.perf_counter()
        t2s, vits, arch, data = load_models(raw, args.arch)
        init = time.perf_counter() - started
        if meta["arch"] != arch:
            raise ValueError("Raw checkpoint architecture differs from package")
        if args.prepare:
            features = TextFeatures(args.bert_dir or pretrained / "chinese-roberta-wwm-ext-large")
            phones, bert, word2ph, normalized = features(args.text, args.text_lang)
            ref_phones, ref_bert, _, _ = features(meta["ref_text"], meta["ref_lang"])
            actual, spec, speaker = reference_features(
                raw / "ref_audio.wav", vits, data, ref_phones, ref_bert,
                args.hubert_dir or pretrained / "chinese-hubert-base", args.sv_checkpoint,
            )
            for key in ("phones", "semantic", "bert", "ge"):
                np.testing.assert_allclose(getattr(cache, key), getattr(actual, key), rtol=1e-4, atol=1e-5, err_msg=f"ref_cache {key}")
            write_json(target / "golden_input.json", dict(
                text=args.text, text_lang=args.text_lang, normalized_text=normalized, phones=phones.tolist(),
                word2ph=word2ph, **vars(settings),
            ))
            np.save(target / "golden_bert.npy", bert)
            np.save(target / "ref_spec.npy", spec.numpy())
            if speaker is not None:
                np.save(target / "speaker.npy", speaker.numpy())
            return
        phones, bert, settings = input_arrays(target)
        spec = torch.from_numpy(np.load(target / "ref_spec.npy", allow_pickle=False))
        speaker_path = target / "speaker.npy"
        speaker = torch.from_numpy(np.load(speaker_path, allow_pickle=False)) if speaker_path.exists() else None
        engine = TorchVoice(t2s, vits, meta, spec, speaker)
        # Measure generation on its own history, then capture teacher-forced logits for comparison.
        size = source.stat().st_size if source.is_file() else sum(
            file.stat().st_size for file in raw.rglob("*") if file.is_file() and file.name != "preview.wav"
        )
        run_backend(engine, cache, phones, bert, settings, init, target, size)
        semantic = np.load(target / "semantic.npy")
        _, logits = decode(engine, cache, phones, bert, settings, forced=semantic)
        np.save(target / "logits.npy", logits)


if __name__ == "__main__":
    main()
