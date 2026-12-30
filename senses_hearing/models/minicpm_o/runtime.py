"""Pinned local runtime build verification for MiniCPM-o 5.5."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


class RuntimeVerificationError(RuntimeError):
    """The runtime binary is missing, modified, or not tied to the pinned source."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_symlink_component(path: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            return True
    return False


def verify_runtime_build(
    binary_path: str | Path,
    *,
    expected_revision: str,
    build_manifest_path: str | Path | None = None,
) -> dict:
    binary_input = Path(binary_path).expanduser()
    if _has_symlink_component(binary_input):
        raise RuntimeVerificationError("runtime binary path contains a symlink")
    if not binary_input.is_file() or not os.access(binary_input, os.X_OK):
        raise RuntimeVerificationError("runtime binary is missing or not executable")
    binary = binary_input.resolve(strict=True)

    sidecar_input = (
        Path(build_manifest_path).expanduser()
        if build_manifest_path
        else binary.with_name(binary.name + ".build.json")
    )
    if _has_symlink_component(sidecar_input) or not sidecar_input.is_file():
        raise RuntimeVerificationError("runtime build manifest is missing or unsafe")
    sidecar = sidecar_input.resolve(strict=True)
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeVerificationError(f"runtime build manifest is invalid: {exc}") from exc

    if data.get("runtime_repository") != "OpenBMB/llama.cpp-omni":
        raise RuntimeVerificationError("runtime repository does not match the approved upstream")
    if data.get("runtime_revision") != expected_revision:
        raise RuntimeVerificationError("runtime source revision does not match the immutable manifest")
    if data.get("runtime_pipeline") != "MiniCPM-o-5_5":
        raise RuntimeVerificationError("runtime build does not declare the MiniCPM-o 5.5 pipeline")
    if data.get("binary_name") != binary.name:
        raise RuntimeVerificationError("runtime build manifest names a different binary")
    expected_hash = data.get("binary_sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise RuntimeVerificationError("runtime build manifest has no valid binary SHA-256")
    actual_hash = _sha256(binary)
    if actual_hash != expected_hash:
        raise RuntimeVerificationError("runtime binary SHA-256 does not match its build manifest")

    relative_source = data.get("source_root_relative")
    if not isinstance(relative_source, str) or not relative_source:
        raise RuntimeVerificationError("runtime build manifest has no source checkout reference")
    source_input = binary.parent / relative_source
    if _has_symlink_component(source_input):
        raise RuntimeVerificationError("runtime source checkout path contains a symlink")
    try:
        source_root = source_input.resolve(strict=True)
    except OSError as exc:
        raise RuntimeVerificationError(f"runtime source checkout is unavailable: {exc}") from exc
    if (source_root / ".git").is_symlink() or not (source_root / ".git").exists():
        raise RuntimeVerificationError("runtime source checkout has no safe Git metadata")

    try:
        revision = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(source_root), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeVerificationError(f"cannot verify runtime source checkout: {exc}") from exc
    if revision != expected_revision:
        raise RuntimeVerificationError("runtime source checkout is not at the pinned commit")
    if dirty:
        raise RuntimeVerificationError("runtime source checkout is dirty")

    return {
        "binary_path": str(binary),
        "binary_sha256": actual_hash,
        "build_manifest_path": str(sidecar),
        "build_manifest_sha256": _sha256(sidecar),
        "runtime_repository": data["runtime_repository"],
        "runtime_revision": revision,
        "runtime_pipeline": data["runtime_pipeline"],
        "source_root": str(source_root),
        "build_profile": data.get("build_profile"),
        "build_type": data.get("build_type"),
        "gpu_backend": data.get("gpu_backend"),
        "compiler": data.get("compiler"),
        "platform": data.get("platform"),
        "attestation_level": data.get("attestation_level", "UNSPECIFIED"),
        "attestation_is_signed": False,
    }
