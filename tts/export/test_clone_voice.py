import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from clone_voice import clone, matching_base
from convert_voice import stage_voice
from pack import MODELS, Package, RefCache, publish, sha256, voice_metadata


class CloneVoiceTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.directory = Path(self.scratch.name)
        self.sovits = self.directory / "sovits.pth"
        self.sovits.write_bytes(b"fixture checkpoint")
        model_dir = self.directory / "model-files"
        model_dir.mkdir()
        for name in MODELS:
            (model_dir / f"{name}.onnx").write_bytes(name.encode())
        metadata = dict(
            schema_version=1, name="base", slug="base", ref_text="", ref_lang="en",
            description="", is_default=False, is_base_only=True, base_pack=None, arch="v2",
            sample_rate=32000, semantic_hz=50, eos_token=1024, t2s_num_layers=24,
            t2s_hidden_dim=512, ge_dim=2, quantization=dict.fromkeys(MODELS, "fp32"),
            source_weight_sha256={"sovits_weights.pth": sha256(self.sovits)},
        )
        staged = self.directory / "shared-base"
        stage_voice(staged, None, metadata, None, model_dir)
        self.base = publish(staged, self.directory / "base.gsvpack")

    def test_requires_the_original_sovits_checkpoint(self):
        self.assertEqual(matching_base(self.base, self.sovits)["slug"], "base")
        self.sovits.write_bytes(b"different checkpoint")
        with self.assertRaisesRegex(ValueError, "SHA-256 does not match"):
            matching_base(self.base, self.sovits)

    def test_exports_only_the_transcript_and_reference_features(self):
        cache = RefCache(np.array([1]), np.zeros((1024, 1)), np.array([2]), np.ones(2))
        load_sovits = Mock(return_value=(object(), "v2", {}))
        torch = SimpleNamespace(set_num_threads=Mock(), set_num_interop_threads=Mock())
        gsv = SimpleNamespace(
            upstream=lambda *_: nullcontext(self.directory), load_sovits=load_sovits,
            TextFeatures=lambda _: lambda *_: (cache.phones, cache.bert, None, None),
            reference_features=lambda *_: (cache, None, None),
        )
        audio = self.directory / "sample.wav"
        args = SimpleNamespace(
            reference=audio, ref_text="Reference sentence.", ref_lang="en", name="My Voice",
            output=self.directory / "my_voice.refpack", base_pack=self.base, sovits=self.sovits,
            gsv_root=self.directory, bert_dir=None, hubert_dir=None, sv_checkpoint=None, arch=None,
            threads=1,
        )
        with patch.dict(sys.modules, {"torch": torch, "gsv_source": gsv}), patch("clone_voice.validate_audio"):
            result = clone(args)
            with self.assertRaises(FileExistsError):
                clone(args)
        load_sovits.assert_called_once_with(self.sovits, "v2")
        with Package(result) as pack:
            self.assertEqual(pack.names, {"voice.json", "ref_cache.bin"})
            meta = voice_metadata(pack)
            self.assertEqual((meta["slug"], meta["base_pack"], meta["ref_text"]), ("my_voice", "base", args.ref_text))
            np.testing.assert_array_equal(RefCache.from_bytes(pack.read("ref_cache.bin")).ge, cache.ge)


if __name__ == "__main__":
    unittest.main()
