"""Explicit local model registry with pinned revisions and SHA-256 verification."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


SAFE_SUFFIXES = {
    ".bin", ".onnx", ".safetensors", ".json", ".txt", ".yaml", ".yml",
    ".vocab", ".model", ".tiktoken", ".merges", ".spm", ".ini", ".csv",
    ".gguf",
}
FORBIDDEN_SUFFIXES = {".pkl", ".pickle", ".pt", ".pth", ".joblib", ".pyc"}


class ModelRegistryError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Register staged local models only after exact caller-supplied hash checks."""

    def __init__(self, root: str | Path, *, max_bytes: int = 20 * 1024**3):
        self.root = Path(root).expanduser().resolve()
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = int(max_bytes)
        self.root.mkdir(parents=True, exist_ok=True)

    def _model_dir(self, name: str) -> Path:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
            raise ValueError("model name must be a safe 1-64 character identifier")
        path = self.root / name
        if path.parent != self.root or path.is_symlink():
            raise ModelRegistryError("model path is unsafe")
        return path

    def _manifest(self, name: str) -> dict:
        path = self._model_dir(name) / "manifest.json"
        if path.is_symlink():
            raise ModelRegistryError("registry manifest may not be a symlink")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelRegistryError(f"model {name!r} has no valid registry manifest") from exc

    def used_bytes(self) -> int:
        total = 0
        for manifest_path in self.root.glob("*/manifest.json"):
            if manifest_path.is_symlink() or manifest_path.parent.is_symlink():
                raise ModelRegistryError("registry contains a symlink")
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                total += int(manifest.get("total_bytes", 0))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                raise ModelRegistryError(f"invalid manifest: {manifest_path.name}")
        return total

    def register_local(
        self,
        name: str,
        source_dir: str | Path,
        *,
        revision: str,
        license_id: str,
        provenance: str,
        expected_hashes: dict[str, str],
    ) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
            raise ValueError("model name must be a safe 1-64 character identifier")
        if not all(isinstance(v, str) and v.strip() for v in (revision, license_id, provenance)):
            raise ValueError("revision, license_id and provenance are required")
        source = Path(source_dir).expanduser()
        if not source.is_dir() or source.is_symlink():
            raise ModelRegistryError("source must be a real local directory")
        files = {}
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ModelRegistryError("model directories may not contain symlinks")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ModelRegistryError("model directory contains a non-regular file")
            relative = path.relative_to(source).as_posix()
            suffix = path.suffix.lower()
            if suffix in FORBIDDEN_SUFFIXES or suffix not in SAFE_SUFFIXES:
                raise ModelRegistryError(f"unsupported or unsafe model artifact: {relative}")
            if suffix == ".gguf":
                # GGUF is a data container, not proof of trust. Check only its
                # format signature here; hashes, provenance and runtime review
                # remain independent mandatory gates.
                with path.open("rb") as stream:
                    if stream.read(4) != b"GGUF":
                        raise ModelRegistryError(f"invalid GGUF header: {relative}")
            files[relative] = {"sha256": sha256_file(path), "size": path.stat().st_size}
        if not files:
            raise ModelRegistryError("model directory contains no supported files")
        if not isinstance(expected_hashes, dict) or set(expected_hashes) != set(files):
            raise ModelRegistryError("expected_hashes must list every model file exactly")
        for relative, details in files.items():
            expected = expected_hashes[relative]
            if not re.fullmatch(r"[0-9a-fA-F]{64}", str(expected)):
                raise ValueError(f"invalid expected SHA-256 for {relative}")
            if details["sha256"] != expected.lower():
                raise ModelRegistryError(f"SHA-256 mismatch for {relative}")
        total = sum(item["size"] for item in files.values())
        if self.used_bytes() + total > self.max_bytes:
            raise ModelRegistryError("model storage quota would be exceeded")
        destination = self.root / name
        if destination.exists():
            raise ModelRegistryError("model name is already registered")
        temp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.root))
        try:
            for relative in files:
                target = temp / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / relative, target)
            manifest = {
                "schema_version": 1,
                "name": name,
                "revision": revision,
                "license": license_id,
                "provenance": provenance,
                "installed_at": datetime.now(timezone.utc).isoformat(),
                "total_bytes": total,
                "files": files,
            }
            (temp / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            os.replace(temp, destination)
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            raise
        return manifest

    def verify(self, name: str) -> dict:
        manifest = self._manifest(name)
        directory = self._model_dir(name)
        for relative, expected in manifest.get("files", {}).items():
            rel = Path(relative)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                raise ModelRegistryError(f"unsafe manifest path: {relative}")
            path = directory / rel
            parent = directory
            for part in rel.parts[:-1]:
                parent = parent / part
                if parent.is_symlink():
                    raise ModelRegistryError(f"model path contains a symlink: {relative}")
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(directory):
                raise ModelRegistryError(f"model file missing or unsafe: {relative}")
            if path.stat().st_size != expected["size"]:
                raise ModelRegistryError(f"model file size mismatch: {relative}")
            if sha256_file(path) != expected["sha256"]:
                raise ModelRegistryError(f"model SHA-256 mismatch: {relative}")
        return manifest

    def resolve(self, name: str) -> Path:
        self.verify(name)
        return (self.root / name).resolve()

    def list_models(self) -> list[dict]:
        result = []
        for path in sorted(self.root.iterdir()):
            if path.is_dir() and (path / "manifest.json").is_file():
                manifest = self._manifest(path.name)
                result.append({
                    "name": path.name, "revision": manifest.get("revision"),
                    "license": manifest.get("license"),
                    "total_bytes": manifest.get("total_bytes"),
                })
        return result

    def remove(self, name: str) -> bool:
        path = self._model_dir(name)
        if not path.is_dir():
            return False
        # Explicit deletion remains possible even when integrity verification fails.
        shutil.rmtree(path)
        return True
