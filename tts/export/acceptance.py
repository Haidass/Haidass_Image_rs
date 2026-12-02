"""Fetch checksum-pinned release voices, convert them and run CPU acceptance."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

from pack import sha256

RELEASE = "https://github.com/umeiko/umeko-tts-server/releases/download/voices-v1.0.0"
DIGESTS = {
    "takamatsu_tomori": "628231e168bfe6ad9ae951657ac184d84dde5549f9dfbd490bed7d9faec86d79",
    "nina": "23e9c5afeb5c52966db45bb893311d14393923ed0332a360b173b80ae6fcf284",
    "narrator_female": "4fc5a1cf6f1793af37cda44deb834ccf29f3f1453593e0d5436b91b6afc56848",
    "narrator_male": "54b972a9840f46ef7bcbeaff72535c623b807d0fa981e312dc259a341cc875ab",
}


def fetch(directory, slug):
    archive = directory / f"{slug}.zip"
    if archive.exists():
        if sha256(archive) != DIGESTS[slug]:
            raise ValueError(f"Release checksum mismatch: {archive}")
        return archive
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".download-") as scratch:
        target = Path(scratch) / archive.name
        print(f"Downloading {archive.name}", flush=True)
        with urlopen(f"{RELEASE}/{archive.name}", timeout=90) as source, target.open("wb") as dest:
            shutil.copyfileobj(source, dest, 1024 * 1024)
        if sha256(target) != DIGESTS[slug]:
            raise ValueError(f"Release checksum mismatch: {archive.name}")
        target.replace(archive)
    return archive


def run(script, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsv-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--downloads", type=Path, default=Path("downloads"))
    parser.add_argument("--v2", choices=("takamatsu_tomori", "nina"), default="nina")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--skip-base-export", action="store_true")
    args = parser.parse_args()
    if args.synthetic_smoke:
        from smoke import smoke

        smoke()
        return
    if args.gsv_root is None:
        parser.error("--gsv-root is required for real voice acceptance")
    options = ("--gsv-root", args.gsv_root, "--threads", args.threads)
    release, fp32 = args.output / "obs", args.output / "fp32"
    voicedir = release / "voices"
    if not args.skip_base_export:
        run("export_base.py", *options, "--output", release)
    for slug in (args.v2, "narrator_female", "narrator_male"):
        archive = fetch(args.downloads, slug)
        pro = ("--shared-base", "base-v2proplus", "--arch", "v2ProPlus") if slug.startswith("narrator_") else ("--arch", "v2")
        run("convert_voice.py", archive, *options, "--output", voicedir, *pro,
            *(("--fp32-dir", fp32) if slug != "narrator_male" else ()))
        if slug != "narrator_male":
            extension = "refpack" if slug.startswith("narrator_") else "gsvpack"
            run("verify_onnx.py", "compare", voicedir / f"{slug}.{extension}", *options,
                "--source", archive, "--fp32-pack", fp32 / f"{slug}.gsvpack", "--output", args.output / "golden",
                "--text-lang", "zh" if slug.startswith("narrator_") else "ja",
                "--text", "今天的天气很好。" if slug.startswith("narrator_") else "今日は良い天気ですね。")
    run("build_manifest.py", release)


if __name__ == "__main__":
    main()
