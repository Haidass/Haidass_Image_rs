"""SPEC v1 container, integrity and reference feature I/O."""

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

MODELS = ("t2s_encoder", "t2s_fsdec", "t2s_sdec", "vits")
ARCHES = ("v2", "v2Pro", "v2ProPlus")
LANGUAGES = ("zh", "en", "ja", "ko", "yue")
HEADER = struct.Struct("<4s7I")


def checked_slug(slug):
    if not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", slug):
        raise ValueError(f"Invalid slug: {slug!r}")
    return slug


def member_name(name):
    path = PurePosixPath(name)
    if (
        not path.parts or path.is_absolute() or path.as_posix() != name
        or ".." in path.parts or "\\" in name or ":" in name
    ):
        raise ValueError(f"Invalid package path: {name!r}")
    return path


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def passthrough(name):
    return name in {"PROVENANCE.json", "README.md"} or name.startswith("LICENSES/")


@contextmanager
def raw_voice(source):
    source = Path(source).resolve()
    if source.is_dir():
        yield source
        return
    required = {"gpt_weights.ckpt", "sovits_weights.pth", "ref_audio.wav", "voice.json"}
    with tempfile.TemporaryDirectory(prefix="raw-voice-") as scratch, ZipFile(source) as container:
        directory = Path(scratch)
        names = set()
        for info in container.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name not in required and not passthrough(name):
                continue
            relative = member_name(name)
            if name.casefold() in names:
                raise ValueError(f"Duplicate source file: {name}")
            names.add(name.casefold())
            target = directory.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with container.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if not required <= names:
            raise ValueError(f"Missing source files: {sorted(required - names)}")
        yield directory


def publish(directory, output, unpack_dir=False):
    """Publish deterministic ZIP bytes and optionally a sibling directory."""
    directory, output = Path(directory), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    unpacked = output.with_suffix("")
    if unpack_dir and unpacked.exists():
        raise FileExistsError(f"Unpacked destination already exists: {unpacked}")
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        with ZipFile(staged, "w", compression=ZIP_STORED) as archive:
            for file in sorted(directory.rglob("*")):
                if file.is_file():
                    name = file.relative_to(directory).as_posix()
                    member_name(name)
                    info = ZipInfo(name)
                    info.file_size = file.stat().st_size
                    with archive.open(info, "w", force_zip64=info.file_size >= 2**31) as dst, file.open("rb") as src:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
        if unpack_dir:
            staged_dir = Path(scratch) / unpacked.name
            shutil.copytree(directory, staged_dir)
            staged_dir.rename(unpacked)
        os.replace(staged, output)
    return output


class Package:
    def __init__(self, path):
        self.path = Path(path)
        self.archive = None

    def __enter__(self):
        if self.path.is_dir():
            self.names = {p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()}
        else:
            self.archive = ZipFile(self.path)
            try:
                files = [entry for entry in self.archive.infolist() if not entry.is_dir()]
                self.names = {entry.filename for entry in files}
                if len({name.casefold() for name in self.names}) != len(files):
                    raise ValueError(f"Duplicate ZIP members in {self.path}")
                if any(entry.compress_type != ZIP_STORED or entry.flag_bits & 1 for entry in files):
                    raise ValueError(f"ZIP must contain unencrypted ZIP_STORED members: {self.path}")
                for name in self.names:
                    member_name(name)
            except Exception:
                self.archive.close()
                raise
        return self

    def __exit__(self, *_):
        if self.archive is not None:
            self.archive.close()

    def open(self, name):
        if name not in self.names:
            raise ValueError(f"{self.path}: missing {name}")
        if self.archive is not None:
            return self.archive.open(name)
        return (self.path / name).open("rb")

    def read(self, name):
        with self.open(name) as source:
            return source.read()

    def json(self, name):
        return json.loads(self.read(name))

    def hash_members(self, expected):
        for name, digest in expected.items():
            with self.open(name) as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
                if actual != digest:
                    raise ValueError(f"{self.path}: SHA256 mismatch for {name}")


def voice_metadata(package, *, verify_hashes=True):
    meta = package.json("voice.json")
    checked_slug(meta["slug"])
    base = meta["base_pack"]
    if base is not None:
        checked_slug(base)
    if (
        meta["schema_version"] != 1 or meta["arch"] not in ARCHES
        or meta["ref_lang"] not in LANGUAGES or type(meta["is_default"]) is not bool
        or type(meta["is_base_only"]) is not bool or meta["ge_dim"] <= 0
        or not isinstance(meta["name"], str) or not meta["name"].strip()
        or not isinstance(meta["ref_text"], str) or not isinstance(meta["description"], str)
        or (meta["is_base_only"] and base is not None) or base == meta["slug"]
        or [meta[k] for k in ("sample_rate", "semantic_hz", "eos_token", "t2s_num_layers", "t2s_hidden_dim")]
        != [32000, 50, 1024, 24, 512]
    ):
        raise ValueError(f"Invalid voice metadata in {package.path}")
    quantization = meta["quantization"]
    if set(quantization) != set(MODELS) or any(q not in {"fp32", "int8"} for q in quantization.values()):
        raise ValueError(f"Invalid quantization metadata in {package.path}")
    models = {f"{key}.onnx" for key in MODELS}
    expected = {"ref_cache.bin"} if not meta["is_base_only"] else set()
    if base is None:
        expected |= models
    elif models & package.names:
        raise ValueError(f"Reference package contains model files: {package.path}")
    if meta["is_base_only"] and "ref_cache.bin" in package.names:
        expected.add("ref_cache.bin")
    if set(meta["sha256"]) != expected or not expected <= package.names:
        raise ValueError(f"Invalid file or hash inventory in {package.path}")
    if verify_hashes:
        package.hash_members(meta["sha256"])
    return meta


@dataclass
class RefCache:
    phones: np.ndarray
    bert: np.ndarray
    semantic: np.ndarray
    ge: np.ndarray

    def validate(self):
        if (
            self.phones.ndim != 1 or self.semantic.ndim != 1 or self.ge.ndim != 1
            or min(self.phones.size, self.semantic.size, self.ge.size) <= 0
            or self.bert.shape != (1024, self.phones.size)
            or not np.isfinite(self.bert).all() or not np.isfinite(self.ge).all()
            or not np.issubdtype(self.phones.dtype, np.integer)
            or not np.issubdtype(self.semantic.dtype, np.integer)
            or np.any((self.phones < 0) | (self.phones >= 732))
            or np.any((self.semantic < 0) | (self.semantic >= 1024))
        ):
            raise ValueError("Invalid GSVC v1 reference features")

    def write(self, path):
        self.validate()
        with Path(path).open("wb") as target:
            target.write(HEADER.pack(b"GSVC", 1, self.phones.size, 1024, self.semantic.size, self.ge.size, 0, 0))
            for array, dtype in zip((self.phones, self.bert, self.semantic, self.ge), ("<i8", "<f4", "<i8", "<f4")):
                target.write(np.ascontiguousarray(array, dtype=dtype).tobytes())

    @classmethod
    def from_bytes(cls, data):
        if len(data) < HEADER.size:
            raise ValueError("Truncated GSVC header")
        magic, version, phones, bert, semantic, ge, flags, reserved = HEADER.unpack_from(data)
        expected = HEADER.size + phones * (8 + 4 * bert) + semantic * 8 + ge * 4
        if (magic, version, bert, flags, reserved) != (b"GSVC", 1, 1024, 0, 0) or len(data) != expected:
            raise ValueError("Invalid GSVC version, dimensions or payload length")
        offset = HEADER.size
        arrays = []
        for dtype, size in (("<i8", phones), ("<f4", bert * phones), ("<i8", semantic), ("<f4", ge)):
            arrays.append(np.frombuffer(data, dtype=dtype, count=size, offset=offset))
            offset += arrays[-1].nbytes
        arrays[1] = arrays[1].reshape(bert, phones)
        result = cls(*arrays)
        result.validate()
        return result
