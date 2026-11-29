"""Use Core ML for Umeko's default 512px Apple Silicon generation."""

import hashlib
from pathlib import Path
import platform
import re
import shutil
import tempfile

from .provider import HaidassProvider, _target
from .weights import ASSETS, PACKAGE


QUOTES = re.compile(r'''"([^"\n]+)"|“([^”\n]+)”|「([^」\n]+)」|『([^』\n]+)』|'([^'\n]+)'|‘([^’\n]+)’''')


def writing_prompt(prompt):
    """Match the Rust engine's writing-LoRA routing, including word apostrophes."""
    def word(char):
        return char.isalnum() or char == "_"

    for match in QUOTES.finditer(prompt):
        start, end = match.span()
        text = match[0]
        if text[0] == "'" and (
            (start and word(prompt[start - 1])) or (end < len(prompt) and word(prompt[end]))
        ):
            continue
        if text[1:-1].strip():
            return True
    return False


def supports_coreml(resolution):
    if resolution != 512 or _target() != "macos-arm64":
        return False
    major = platform.mac_ver()[0].partition(".")[0]
    return major.isdigit() and int(major) >= 15


class CoreMLHaidassProvider(HaidassProvider):
    def __init__(self, context):
        super().__init__(context)
        self._compiled_dit = None

    def prepare_coreml(self, prompt):
        writing = writing_prompt(prompt)
        weight = self.weights.path(ASSETS["weights"][int(writing)])
        prefix = "dit_writing" if writing else "dit"
        config = ASSETS["coreml"]
        assets = PACKAGE / "coreml"
        cache = self.context.state_dir / config["cache"]
        compiled = cache / prefix
        if (compiled / "manifest.json").is_file():
            return compiled

        helper = assets / "prepare-coreml"
        if hashlib.sha256(helper.read_bytes()).hexdigest() != config["helperSha256"]:
            raise OSError("Core ML helper checksum does not match the Provider")
        cache.mkdir(parents=True, exist_ok=True)
        self.weights.status("正在离线编译 Core ML 模型（首次使用）",
                            "Compiling the Core ML model locally for first use")
        with tempfile.TemporaryDirectory(prefix=".compile-", dir=cache) as workspace:
            temporary = Path(workspace)
            executable = temporary / helper.name
            shutil.copyfile(helper, executable)
            executable.chmod(0o700)
            output = temporary / "model"
            args = [str(executable), str(assets / "templates"), str(weight), prefix, str(output)]
            if super().run_engine(args) or not (output / "manifest.json").is_file():
                raise OSError("Core ML preparation failed")
            if compiled.exists():
                compiled.rename(temporary / "previous")
            output.rename(compiled)
        return compiled

    def render(self, prompt, resolution, preset, threads, count):
        if supports_coreml(resolution):
            try:
                self._compiled_dit = self.prepare_coreml(prompt)
            except OSError:
                self.weights.status("Core ML 准备失败，改用 CPU",
                                    "Core ML preparation failed; using the CPU")
        try:
            return super().render(prompt, resolution, preset, threads, count)
        finally:
            self._compiled_dit = None

    def run_engine(self, command):
        if self._compiled_dit is not None:
            prompt_index = command.index("--")
            options = ["--coreml-dit", str(self._compiled_dit)]
            code = super().run_engine(command[:prompt_index] + options + command[prompt_index:])
            if code == 0:
                return code
            self.weights.status("Core ML 运行失败，改用 CPU",
                                "Core ML inference failed; using the CPU")
            self._compiled_dit = None
        return super().run_engine(command)


def create_provider(context):
    return CoreMLHaidassProvider(context)
