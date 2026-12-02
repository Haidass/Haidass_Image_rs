"""Run SPEC v1 voice inference on CPU with ONNX Runtime, without PyTorch."""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

from pack import MODELS, Package, RefCache, read_json, voice_metadata, write_json


@dataclass
class Sampling:
    seed: int = 42
    top_k: int = 1
    top_p: float = 1.0
    temperature: float = 1.0
    repetition_penalty: float = 1.35
    speed_factor: float = 1.0
    noise_scale: float = 0.5
    max_sec: float = 10.0

    def validate(self):
        if (
            not all(math.isfinite(number) for number in vars(self).values())
            or self.seed < 0 or self.top_k < 0 or not 0 < self.top_p <= 1
            or min(self.temperature, self.repetition_penalty, self.speed_factor, self.max_sec) <= 0
            or self.noise_scale < 0
        ):
            raise ValueError("Invalid sampling or vocoder parameters")


def probabilities(values):
    weights = np.exp(values - values.max())
    return weights / weights.sum()


def sample(logits, history, settings, rng, eos, allow_eos):
    values = logits.reshape(-1).astype(np.float32, copy=True)
    prior = np.unique(np.asarray(history, dtype=np.int64))
    prior = prior[(prior >= 0) & (prior < len(values)) & (prior != eos)]
    values[prior] = np.where(values[prior] < 0,
                             values[prior] * settings.repetition_penalty,
                             values[prior] / settings.repetition_penalty)
    if not allow_eos:
        values[eos] = -np.inf
    argmax = int(np.argmax(values))
    if argmax == eos or settings.top_k <= 1:
        return argmax
    values /= max(settings.temperature, 0.05)
    ranking = np.argsort(-values, kind="stable")[:settings.top_k]
    ranking = ranking[np.isfinite(values[ranking])]
    probs = probabilities(values[ranking])
    if settings.top_p < 1:
        keep = np.searchsorted(np.cumsum(probs), settings.top_p) + 1
        ranking, probs = ranking[:keep], probs[:keep]
    cumulative = np.cumsum(probs)
    index = np.searchsorted(cumulative, rng.random() * cumulative[-1])
    return int(ranking[min(index, len(ranking) - 1)])


def decode(engine, cache, phones, bert, settings, forced=None):
    phonemes = np.r_[cache.phones, phones][None, :]
    features = np.concatenate((cache.bert, bert), axis=1)[None, :, :]
    prompts = cache.semantic[None, :]
    eos = engine.meta["eos_token"]
    limit = min(1500, max(25, int(settings.max_sec * engine.meta["semantic_hz"] + 0.5)))
    rng = np.random.default_rng(settings.seed)
    hidden = engine.encoder(phonemes, features)
    logits, state = engine.prefill(hidden, prompts)
    generated, trace = [], [logits.reshape(-1).copy()]
    if forced is not None:
        for index, token in enumerate(forced):
            logits, state = engine.step(int(token), prompts.size + index, state)
            trace.append(logits.reshape(-1).copy())
        return np.asarray(forced, dtype=np.int64), np.asarray(trace)
    for index in range(limit):
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite decoder logits")
        token = sample(logits, generated, settings, rng, eos, index > 0)
        if token == eos:
            break
        generated.append(token)
        if index + 1 < limit:
            logits, state = engine.step(token, prompts.size + index, state)
            trace.append(logits.reshape(-1).copy())
    return np.asarray(generated or [1], dtype=np.int64), np.asarray(trace)


def session_options(threads):
    if threads <= 0:
        raise ValueError("--threads must be positive")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return options


def session(package, name, threads):
    source = package.read(name) if package.archive is not None else str(package.path / name)
    return ort.InferenceSession(source, sess_options=session_options(threads), providers=["CPUExecutionProvider"])


def check_signature(graph, inputs, outputs):
    for nodes, expected in ((graph.get_inputs(), inputs), (graph.get_outputs(), outputs)):
        if [node.name for node in nodes] != list(expected):
            raise ValueError(f"Invalid ONNX signature: {[node.name for node in nodes]}")
        for node, (dtype, shape) in zip(nodes, expected.values()):
            if node.type != f"tensor({dtype})" or len(node.shape) != len(shape):
                raise ValueError(f"Invalid type or rank for {node.name}: {node.type} {node.shape}")
            for actual, dimension in zip(node.shape, shape):
                if dimension is None:
                    if isinstance(actual, int):
                        raise ValueError(f"Expected dynamic dimension on {node.name}, got {node.shape}")
                elif actual != dimension:
                    raise ValueError(f"Wrong shape for {node.name}: {node.shape}, expected {shape}")


class OrtVoice:
    def __init__(self, voice, base, threads):
        with ExitStack() as stack:
            package = stack.enter_context(Package(voice))
            self.meta = voice_metadata(package)
            if self.meta["is_base_only"]:
                raise ValueError("Select a full voice or a reference package")
            self.cache = RefCache.from_bytes(package.read("ref_cache.bin"))
            if self.cache.ge.size != self.meta["ge_dim"]:
                raise ValueError("Reference cache and voice ge_dim differ")
            if self.meta["ref_lang"] != "zh" and np.any(self.cache.bert):
                raise ValueError("Non-Chinese reference cache contains nonzero BERT values")
            self.pack_bytes = self.size(voice)
            model_package = package
            if self.meta["base_pack"]:
                slug = self.meta["base_pack"]
                if base is None:
                    base = voice.parent / f"{slug}.gsvpack"
                    if not base.exists():
                        base = voice.parent / slug
                model_package = stack.enter_context(Package(base))
                meta = voice_metadata(model_package)
                if (
                    meta["slug"] != slug or not meta["is_base_only"]
                    or any(meta[key] != self.meta[key] for key in ("arch", "ge_dim", "quantization"))
                ):
                    raise ValueError(f"Incompatible shared base {base}")
                self.pack_bytes += self.size(base)
            self.models = {name: session(model_package, f"{name}.onnx", threads) for name in MODELS}
        f, i = "float", "int64"
        cache = (f, (24, 1, None, 512))
        logits = (f, (1, 1025))
        x = (f, (1, None, 512))
        check_signature(self.models["t2s_encoder"], {"phoneme_ids": (i, (1, None)), "bert_features": (f, (1, 1024, None))}, {"x": x})
        check_signature(self.models["t2s_fsdec"], {"x": x, "prompts": (i, (1, None))},
                        {"logits": logits, "k_cache": cache, "v_cache": cache})
        check_signature(self.models["t2s_sdec"], {"next_token": (i, (1, 1)), "y_pos": (i, (1,)), "k_cache": cache, "v_cache": cache},
                        {"logits": logits, "new_k_cache": cache, "new_v_cache": cache})
        check_signature(self.models["vits"], {"pred_semantic": (i, (1, 1, None)), "text_seq": (i, (1, None)),
                        "ge": (f, (1, self.meta["ge_dim"], 1)), "speed": (f, (1,)), "noise_scale": (f, (1,))},
                        {"audio": (f, (1, 1, None))})

    @staticmethod
    def size(path):
        return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) if path.is_dir() else path.stat().st_size

    def encoder(self, phones, bert):
        return self.models["t2s_encoder"].run(None, {"phoneme_ids": phones, "bert_features": bert})[0]

    def prefill(self, x, prompts):
        logits, keys, values = self.models["t2s_fsdec"].run(None, {"x": x, "prompts": prompts})
        self.check_cache(keys, values, x.shape[1] + prompts.shape[1])
        return logits, (keys, values)

    def step(self, token, position, state):
        logits, keys, values = self.models["t2s_sdec"].run(None, {
            "next_token": np.array([[token]], dtype=np.int64), "y_pos": np.array([position], dtype=np.int64),
            "k_cache": state[0], "v_cache": state[1],
        })
        self.check_cache(keys, values, state[0].shape[2] + 1)
        return logits, (keys, values)

    @staticmethod
    def check_cache(keys, values, length):
        if keys.shape != (24, 1, length, 512) or values.shape != keys.shape:
            raise ValueError(f"Invalid KV cache shapes: {keys.shape}, {values.shape}, expected T={length}")

    def vocode(self, semantic, phones, settings):
        return self.models["vits"].run(None, {
            "pred_semantic": semantic.reshape(1, 1, -1), "text_seq": phones[None, :],
            "ge": self.cache.ge.reshape(1, -1, 1), "speed": np.array([settings.speed_factor], dtype=np.float32),
            "noise_scale": np.array([settings.noise_scale], dtype=np.float32),
        })[0][0, 0]


def write_wav(path, signal, rate):
    if not signal.size or not np.isfinite(signal).all():
        raise ValueError("Empty or nonfinite synthesized audio")
    peak = float(np.max(np.abs(signal)))
    if peak > 1.0:
        signal = signal / peak
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(signal * 32767).astype("<i2").tobytes())


def run_backend(engine, cache, phones, bert, settings, init_seconds, target, pack_bytes, forced=None):
    settings.validate()
    if phones.ndim != 1 or not phones.size or np.any((phones < 0) | (phones >= 732)):
        raise ValueError("Expected a nonempty array of SPEC v1 phone IDs")
    if bert.shape != (1024, len(phones)) or not np.isfinite(bert).all():
        raise ValueError("Expected a finite BERT matrix of shape [1024, L_text]")
    started = time.perf_counter()
    semantic, logits = decode(engine, cache, phones, bert, settings)
    audio = engine.vocode(semantic, phones, settings)
    elapsed = time.perf_counter() - started
    ram = psutil.Process().memory_info()
    rss = getattr(ram, "peak_wset", None)
    if rss is None:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss *= 1 if sys.platform == "darwin" else 1024
    rate = engine.meta["sample_rate"]
    duration = audio.size / rate
    write_wav(target / "audio.wav", audio, rate)
    np.save(target / "audio.npy", audio)
    np.save(target / "semantic.npy", semantic)
    if forced is not None:
        _, logits = decode(engine, cache, phones, bert, settings, forced=forced)
        if settings.noise_scale == 0 and not np.array_equal(semantic, forced):
            np.save(target / "aligned_audio.npy", engine.vocode(forced, phones, settings))
    np.save(target / "logits.npy", logits)
    result = {
        "model_load_s": init_seconds, "synthesis_s": elapsed, "first_sentence_s": init_seconds + elapsed,
        "audio_s": duration, "rtf": elapsed / duration, "peak_rss_bytes": rss,
        "pack_bytes": pack_bytes, "semantic_tokens": semantic.size,
        "waveform_peak": float(np.max(np.abs(audio))), "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
    }
    write_json(target / "metrics.json", result)


def input_arrays(fixture):
    data = read_json(fixture / "golden_input.json")
    phones = np.asarray(data["phones"], dtype=np.int64)
    feature = fixture / "golden_bert.npy"
    bert = np.load(feature, allow_pickle=False).astype(np.float32, copy=False) if feature.exists() else np.zeros((1024, phones.size), dtype=np.float32)
    settings = Sampling(**{key: data[key] for key in vars(Sampling()) if key in data})
    return phones, bert, settings


def ort_worker(args):
    phones, bert, settings = input_arrays(args.fixture)
    ort.set_seed(settings.seed)
    started = time.perf_counter()
    engine = OrtVoice(args.voice, args.base, args.threads)
    init = time.perf_counter() - started
    forced = np.load(args.forced, allow_pickle=False) if args.forced else None
    run_backend(engine, engine.cache, phones, bert, settings, init, args.target, engine.pack_bytes, forced)
    if "torch" in sys.modules:
        raise RuntimeError("The ONNX-only validation process imported PyTorch")


def ort_text(base, input_text, word2ph, threads):
    from tokenizers import Tokenizer

    with Package(base) as package:
        tokenizer = Tokenizer.from_str(package.read("bert-zh-tokenizer.json").decode("utf-8"))
        encoded = tokenizer.encode(input_text)
        graph = session(package, "bert-zh-int8.onnx", threads)
    check_signature(
        graph, {key: ("int64", (1, None)) for key in ("input_ids", "attention_mask", "token_type_ids")},
        {"hidden_state": ("float", (1, None, 1024))},
    )
    hidden = graph.run(["hidden_state"], {
        "input_ids": np.array([encoded.ids], dtype=np.int64),
        "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
    })[0][0, 1:-1]
    if len(word2ph) != len(hidden):
        raise ValueError("BERT tokenizer and word2ph lengths differ")
    return np.repeat(hidden, word2ph, axis=0).T.copy()


def run_command(script, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *map(str, args)], check=True)


def compare(args):
    import shutil

    with Package(args.voice) as package, Package(args.fp32_pack) as baseline:
        meta = voice_metadata(package, verify_hashes=False)
        fp32_meta = voice_metadata(baseline, verify_hashes=False)
    if (
        any(meta[key] != fp32_meta[key] for key in ("slug", "arch", "ge_dim"))
        or meta["sha256"].get("ref_cache.bin") != fp32_meta["sha256"].get("ref_cache.bin")
        or set(fp32_meta["quantization"].values()) != {"fp32"}
        or any(meta["quantization"][key] != "int8" for key in ("t2s_fsdec", "t2s_sdec"))
    ):
        raise ValueError("Compare requires matched reference features in an INT8 voice and its FP32 package")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gsv-benchmark-") as scratch:
        scratch = Path(scratch)
        pytorch, fp32, int8 = (scratch / key for key in ("pytorch", "onnx_fp32", "onnx_int8"))
        for target in (pytorch, fp32, int8):
            target.mkdir()
        options = []
        for name in ("bert_dir", "hubert_dir", "sv_checkpoint", "arch"):
            value = getattr(args, name)
            if value:
                options.extend((f"--{name.replace('_', '-')}", value))
        torch_args = (
            args.source, args.voice, pytorch, "--gsv-root", args.gsv_root,
            "--threads", args.threads, "--text", args.text, "--text-lang", args.text_lang,
            "--max-sec", args.max_sec, "--speed-factor", args.speed_factor, "--noise-scale", args.noise_scale, *options,
        )
        run_command("pytorch_reference.py", *torch_args, "--prepare")
        run_command("pytorch_reference.py", *torch_args)
        for voice, target in ((args.fp32_pack, fp32), (args.voice, int8)):
            run_command("verify_onnx.py", "_worker", voice, pytorch, target, "--threads", args.threads,
                        "--forced", pytorch / "semantic.npy",
                        *(("--base", args.base) if args.base and voice == args.voice else ()))
        reference = np.load(pytorch / "logits.npy")
        golden = np.load(pytorch / "semantic.npy")
        wave_ref = np.load(pytorch / "audio.npy")
        rows = {directory.name: read_json(directory / "metrics.json") for directory in (pytorch, fp32, int8)}
        for directory in (fp32, int8):
            delta = np.abs(reference - np.load(directory / "logits.npy"))
            tokens = np.load(directory / "semantic.npy")
            audio = np.load(directory / "audio.npy")
            row = rows[directory.name]
            row["logits"] = {
                "max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
                "prefill_max_abs": float(delta[0].max()), "step_max_abs": float(delta[1:].max()) if len(delta) > 1 else None,
            }
            row["greedy_matches_pytorch"] = bool(np.array_equal(tokens, golden))
            row["greedy_matching_positions"] = int(np.sum(tokens[:min(len(tokens), len(golden))] == golden[:min(len(tokens), len(golden))]))
            if np.array_equal(tokens, golden) and audio.shape == wave_ref.shape:
                row["waveform_mae"] = float(np.mean(np.abs(wave_ref - audio)))
            aligned_audio = directory / "aligned_audio.npy"
            if aligned_audio.is_file():
                aligned = np.load(aligned_audio)
                if aligned.shape == wave_ref.shape:
                    row["fixed_semantic_waveform_mae"] = float(np.mean(np.abs(wave_ref - aligned)))
        target = args.output / meta["slug"]
        target.mkdir(exist_ok=True)
        for source, name in ((pytorch / "golden_input.json", "golden_input.json"),
                             (pytorch / "golden_bert.npy", "golden_bert.npy"),
                             (pytorch / "audio.wav", "golden_pytorch.wav"),
                             (fp32 / "audio.wav", "golden_onnx.wav"),
                             (int8 / "audio.wav", "onnx_int8.wav")):
            shutil.copyfile(source, target / name)
        np.save(target / "golden_semantic.npy", golden.reshape(1, 1, -1))
        write_json(target / "benchmark.json", {"threads": args.threads, "backends": rows})
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        if not rows["onnx_fp32"]["greedy_matches_pytorch"] or rows["onnx_fp32"]["logits"]["max_abs"] > 0.01:
            raise ValueError(f"FP32 numerical parity failed; see {target / 'benchmark.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    infer = sub.add_parser("infer", help="Run a voice using preprocessed phone IDs and BERT from a fixture")
    infer.add_argument("voice", type=Path)
    infer.add_argument("fixture", type=Path)
    infer.add_argument("target", type=Path)
    infer.add_argument("--bert-pack", type=Path, help="Compute BERT via ORT from fixture normalized_text and word2ph")
    worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("voice", type=Path)
    worker.add_argument("fixture", type=Path)
    worker.add_argument("target", type=Path)
    worker.add_argument("--forced", type=Path)
    benchmark = sub.add_parser("compare", help="Benchmark isolated CPU backends and generate golden fixtures")
    benchmark.add_argument("voice", type=Path)
    benchmark.add_argument("--source", type=Path, required=True)
    benchmark.add_argument("--fp32-pack", type=Path, required=True)
    benchmark.add_argument("--gsv-root", type=Path, required=True)
    benchmark.add_argument("--bert-dir", type=Path)
    benchmark.add_argument("--hubert-dir", type=Path)
    benchmark.add_argument("--sv-checkpoint", type=Path)
    benchmark.add_argument("--arch")
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--text", default="今天的天气很好。")
    benchmark.add_argument("--text-lang", default="zh")
    benchmark.add_argument("--max-sec", type=float, default=8.0)
    benchmark.add_argument("--speed-factor", type=float, default=1.0)
    benchmark.add_argument("--noise-scale", type=float, default=0.0)
    for subparser in (infer, worker, benchmark):
        subparser.add_argument("--base", type=Path)
        subparser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args)
    elif args.command == "_worker":
        ort_worker(args)
    else:
        args.target.mkdir(parents=True, exist_ok=True)
        args.forced = None
        if args.bert_pack is None:
            ort_worker(args)
        else:
            phones, _, settings = input_arrays(args.fixture)
            data = read_json(args.fixture / "golden_input.json")
            ort.set_seed(settings.seed)
            started = time.perf_counter()
            engine = OrtVoice(args.voice, args.base, args.threads)
            init = time.perf_counter() - started
            bert = ort_text(args.bert_pack, data["normalized_text"], data["word2ph"], args.threads)
            run_backend(engine, engine.cache, phones, bert, settings, init, args.target, engine.pack_bytes)


if __name__ == "__main__":
    main()
