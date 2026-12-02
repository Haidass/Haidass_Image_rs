"""Export the public BERT, vocabulary and language packages for OBS."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from pack import member_name, publish, write_json


def export_bert_graph(model, examples, fp32, int8):
    import torch
    from graphs import export, quantize

    class HiddenState(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state

    inputs = ["input_ids", "attention_mask", "token_type_ids"]
    with torch.no_grad():
        export(HiddenState(model), tuple(examples[key] for key in inputs), fp32, inputs, ["hidden_state"],
               {key: {1: "S"} for key in (*inputs, "hidden_state")}, [(1, None, 1024)])
    quantize(fp32, int8)


def export_bert(model_dir, output, unpack_dir=False):
    from transformers import AutoTokenizer, BertModel

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gsv-bert-") as work:
        stage = Path(work) / "package"
        stage.mkdir()
        model = BertModel.from_pretrained(
            model_dir, local_files_only=True, attn_implementation="eager", add_pooling_layer=False,
        ).eval()
        if model.config.hidden_size != 1024 or len(model.encoder.layer) != 24:
            raise ValueError("Expected the 24-layer chinese-roberta-wwm-ext-large model")
        model.encoder.layer = model.encoder.layer[:-2]
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
        tokenizer.backend_tokenizer.save(str(stage / "bert-zh-tokenizer.json"))
        examples = tokenizer("今天是晴天。", return_tensors="pt")
        export_bert_graph(model, examples, Path(work) / "bert-zh.onnx", stage / "bert-zh-int8.onnx")
        publish(stage, output / "bert-zh-int8.gsvpack", unpack_dir)


def export_symbols(gsv_root, output):
    import runpy

    source = gsv_root / "GPT_SoVITS" / "text" / "symbols2.py"
    symbols = runpy.run_path(str(source))["symbols"]
    if len(symbols) != 732 or len(set(symbols)) != 732:
        raise ValueError(f"Expected 732 unique official symbols, got {len(symbols)}")
    output.mkdir(parents=True, exist_ok=True)
    # Canonical UTF-8 bytes used for the Phase 2 built-in vocabulary digest.
    (output / "symbols_v2.json").write_text(json.dumps(symbols, ensure_ascii=False), encoding="utf-8")


def export_language(lang, source, output, unpack_dir=False):
    optional = {
        "zh": {"dict": "dict.tsv", "g2pw_onnx": "g2pW.onnx", "g2pw_vocab": "g2pW_vocab.json"},
        "en": {"dict": "cmudict.tsv", "g2p_en_onnx": "g2p_en.onnx"},
        "ja": {"dict": "naist-jdic"},
    }[lang]
    with tempfile.TemporaryDirectory(prefix=f"gsv-lang-{lang}-") as scratch:
        directory = Path(scratch)
        if source is not None:
            if not source.is_dir():
                raise FileNotFoundError(source)
            for src in source.rglob("*"):
                if src.is_file() and src.name != "lang_manifest.json":
                    rel = member_name(src.relative_to(source).as_posix())
                    dst = directory.joinpath(*rel.parts)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
        write_json(directory / "lang_manifest.json", {
            "schema_version": 1, "lang": lang, "version": "1.0.0", "engine": f"builtin_{lang}",
            "files": {key: value for key, value in optional.items() if (directory / value).exists()},
        })
        return publish(directory, output / f"lang-{lang}.gsvpack", unpack_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsv-root", type=Path, required=True)
    parser.add_argument("--bert-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="OBS staging root")
    parser.add_argument("--lang-assets", type=Path, help="Optional directory containing zh/, en/ and ja/ assets")
    parser.add_argument("--skip-bert", action="store_true")
    parser.add_argument("--unpack-dir", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    export_symbols(args.gsv_root, args.output / "base")
    if not args.skip_bert:
        import torch

        torch.set_num_threads(args.threads)
        bert_dir = args.bert_dir or args.gsv_root / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
        export_bert(bert_dir, args.output / "base", args.unpack_dir)
    for lang in ("zh", "en", "ja"):
        directory = args.lang_assets / lang if args.lang_assets else None
        export_language(lang, directory if directory and directory.is_dir() else None, args.output / "langs", args.unpack_dir)
    print(f"Public packages: {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
