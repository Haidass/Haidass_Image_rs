"""Package umeko-tts v0.2.0 clone-capable engines, updated provider ZIP, and haidass-voice-clone skill."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


REPO = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO / "skills" / "haidass-voice-clone"

LEGACY_ENGINE_SHA = {
    "win": "aaa52fa4ddcc93c0eb5222a8fada541afae292315447c12b4486b2932b62fdae",
    "mac": "fb4c1bffb8333451d560de9d533bbe6639ce5d38be290d95c1451b916f186460",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256(path: Path) -> str:
    digest = sha256_file(path)
    (path.parent / f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
    return digest


def zip_dir(folder: Path, out_zip: Path, *, root_prefix: str = "", exec_names: set[str] | None = None) -> str:
    exec_names = exec_names or set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(folder).as_posix()
            arcname = f"{root_prefix}/{rel}" if root_prefix else rel
            info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 3, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if path.name in exec_names else 0o644
            info.external_attr = (0o100000 | mode) << 16
            with path.open("rb") as src, zf.open(info, "w") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    return write_sha256(out_zip)


def pack_skill(out_dir: Path) -> tuple[Path, str]:
    out_zip = out_dir / "haidass-voice-clone-skill.zip"
    digest = zip_dir(SKILL_DIR, out_zip, root_prefix="haidass-voice-clone")
    print(f"Built {out_zip.name} ({out_zip.stat().st_size} bytes, sha256={digest})")
    return out_zip, digest


def pack_engine(binary: Path, platform_name: str, version: str, out_dir: Path) -> tuple[Path, str, str]:
    exe_sha = sha256_file(binary)
    exe_name = "umeko-local.exe" if platform_name == "win-x64" else "umeko-local"
    out_zip = out_dir / f"umeko-tts-engine-{platform_name}-v{version}.zip"
    with tempfile.TemporaryDirectory(prefix="tts-engine-pack-") as tmp:
        stage = Path(tmp)
        shutil.copy2(binary, stage / exe_name)
        shutil.copyfile(REPO / "tts" / "README.md", stage / "README.md")
        shutil.copyfile(REPO / "THIRD_PARTY_NOTICES.md", stage / "THIRD_PARTY_NOTICES.md")
        (stage / "BUILD-INFO.txt").write_text(
            f"Version: {version}\nPlatform: {platform_name}\nNative clone: supported\nSHA-256 ({exe_name}): {exe_sha}\n",
            encoding="ascii",
        )
        zip_sha = zip_dir(stage, out_zip, exec_names={"umeko-local", "umeko-local.exe"})
    print(f"Built {out_zip.name} ({out_zip.stat().st_size} bytes, zip_sha={zip_sha}, exe_sha={exe_sha})")
    return out_zip, zip_sha, exe_sha


def update_tts_provider(
    base_provider_zip: Path,
    out_dir: Path,
    version: str,
    win_engine: tuple[str, str, str],
    mac_engine: tuple[str, str, str],
) -> tuple[Path, str]:
    """Update umeko-tts-provider-latest.zip to accept both v0.2.0 (clone-capable) and v0.1.0 engines."""
    win_pkg, win_zip_sha, win_exe_sha = win_engine
    mac_pkg, mac_zip_sha, mac_exe_sha = mac_engine

    with tempfile.TemporaryDirectory(prefix="tts-provider-upd-") as tmp:
        stage = Path(tmp)
        with zipfile.ZipFile(base_provider_zip) as zf:
            zf.extractall(stage)

        manifest_path = stage / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["version"] = version
        manifest["description"] = (
            "Offline GPT-SoVITS for macOS Apple Silicon and Windows x64, with five built-in voices "
            "and native reference voice cloning support."
        )
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        provider_py = stage / "scripts" / "provider.py"
        code = provider_py.read_text(encoding="utf-8")
        old_platforms = '''PLATFORMS = {
    "win": {"label": "Windows x64", "engine": "umeko-local.exe",
            "engine_sha256": "aaa52fa4ddcc93c0eb5222a8fada541afae292315447c12b4486b2932b62fdae",
            "engine_package": ('umeko-tts-engine-win-x64-v0.1.0.zip', 'fa072f0e19ca3a07955925e72f7ab1a74dd727303cca70a711b5573b8f0af419')},
    "mac": {"label": "macOS Apple Silicon", "engine": "umeko-local",
            "engine_sha256": "fb4c1bffb8333451d560de9d533bbe6639ce5d38be290d95c1451b916f186460",
            "engine_package": ('umeko-tts-engine-macos-arm64-v0.1.0.zip', '1728a41fee0878aa42cc113190a3d1ba3a653d980d299d1a3d547260b87e3456')},
}'''
        new_platforms = f'''PLATFORMS = {{
    "win": {{"label": "Windows x64", "engine": "umeko-local.exe",
            "engine_sha256": "{win_exe_sha}",
            "accepted_engine_sha256": ("{win_exe_sha}", "{LEGACY_ENGINE_SHA['win']}"),
            "engine_package": ('{win_pkg}', '{win_zip_sha}')}},
    "mac": {{"label": "macOS Apple Silicon", "engine": "umeko-local",
            "engine_sha256": "{mac_exe_sha}",
            "accepted_engine_sha256": ("{mac_exe_sha}", "{LEGACY_ENGINE_SHA['mac']}"),
            "engine_package": ('{mac_pkg}', '{mac_zip_sha}')}},
}}'''
        if old_platforms not in code:
            raise RuntimeError("Could not find expected PLATFORMS block in base umeko-tts-provider-latest.zip")
        code = code.replace(old_platforms, new_platforms, 1)

        old_check = 'if digest != target["engine_sha256"]:'
        new_check = 'if digest not in target.get("accepted_engine_sha256", (target["engine_sha256"],)):'
        if old_check not in code:
            raise RuntimeError("Could not find expected engine_sha256 check in base umeko-tts-provider-latest.zip")
        code = code.replace(old_check, new_check, 1)
        code = code.replace(
            'RELEASE = "https://github.com/Haidass/Haidass_Image_rs/releases/download/umeko-provider/"',
            'RELEASE = "https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/"',
        )
        provider_py.write_text(code, encoding="utf-8")

        out_zip = out_dir / "umeko-tts-provider-latest.zip"
        digest = zip_dir(stage, out_zip)
    print(f"Built {out_zip.name} ({out_zip.stat().st_size} bytes, sha256={digest})")
    return out_zip, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_skill = sub.add_parser("skill")
    p_skill.add_argument("--out", type=Path, required=True)

    p_all = sub.add_parser("all")
    p_all.add_argument("--win-bin", type=Path, required=True)
    p_all.add_argument("--mac-bin", type=Path, required=True)
    p_all.add_argument("--base-provider", type=Path, required=True)
    p_all.add_argument("--version", default="0.2.0")
    p_all.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "skill":
        pack_skill(args.out)
        return

    pack_skill(args.out)
    win_zip, win_zsha, win_esha = pack_engine(args.win_bin, "win-x64", args.version, args.out)
    mac_zip, mac_zsha, mac_esha = pack_engine(args.mac_bin, "macos-arm64", args.version, args.out)
    update_tts_provider(
        args.base_provider,
        args.out,
        args.version,
        (win_zip.name, win_zsha, win_esha),
        (mac_zip.name, mac_zsha, mac_esha),
    )


if __name__ == "__main__":
    main()
