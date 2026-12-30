"""Immutable upstream artifact verification for MiniCPM-o 5.5.

This module verifies local data files only. It never downloads artifacts or
imports/executes code from a model directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath


class ManifestError(RuntimeError):
    """The pinned manifest is malformed or violates a path/integrity invariant."""


def _has_symlink_component(path: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            return True
    return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(manifest_path: str | Path) -> dict:
    manifest_file = Path(manifest_path).expanduser()
    if _has_symlink_component(manifest_file) or not manifest_file.is_file():
        raise ManifestError("upstream manifest path must contain no symlinks and end in a regular file")
    manifest_file = manifest_file.resolve(strict=True)
    root = manifest_file.parent

    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read upstream manifest: {exc}") from exc

    model = data.get("model") or {}
    runtime = data.get("runtime") or {}
    if model.get("repository") != "https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf":
        raise ManifestError("model repository is not the approved upstream")
    if runtime.get("repository") != "https://github.com/OpenBMB/llama.cpp-omni":
        raise ManifestError("runtime repository is not the approved upstream")
    revision = model.get("immutable_revision")
    runtime_revision = runtime.get("immutable_revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ManifestError("model immutable_revision must be a full 40-character commit")
    if not isinstance(runtime_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", runtime_revision):
        raise ManifestError("runtime immutable_revision must be a full 40-character commit")

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 10:
        raise ManifestError("MiniCPM-o 5.5 manifest must declare exactly ten artifacts")

    declared_totals = data.get("artifact_totals") or {}
    declared_bytes = declared_totals.get("total_bytes")
    if declared_totals.get("file_count") != 10 or not isinstance(declared_bytes, int):
        raise ManifestError("artifact_totals must declare ten files and total_bytes")

    verified = []
    missing = []
    failures = []
    total_bytes = 0
    hashes = {}

    for item in artifacts:
        if not isinstance(item, dict):
            raise ManifestError("artifact entries must be objects")
        relative = item.get("path")
        expected_size = item.get("size_bytes")
        expected_hash = item.get("sha256")
        if not isinstance(relative, str) or not relative or "\\" in relative:
            raise ManifestError("artifact path is invalid")
        rel = PurePosixPath(relative)
        if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
            raise ManifestError(f"unsafe artifact path: {relative}")
        if not isinstance(expected_size, int) or expected_size <= 0:
            raise ManifestError(f"invalid expected size for {relative}")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ManifestError(f"invalid expected SHA-256 for {relative}")

        target = root
        for part in rel.parts:
            target = target / part
            if target.is_symlink():
                failures.append({"path": relative, "reason": "symlink is not permitted"})
                break
        if failures and failures[-1]["path"] == relative:
            continue
        if not target.exists():
            missing.append(relative)
            continue
        if not target.is_file():
            failures.append({"path": relative, "reason": "artifact is not a regular file"})
            continue
        try:
            resolved = target.resolve(strict=True)
            if not resolved.is_relative_to(root):
                failures.append({"path": relative, "reason": "artifact escaped model root"})
                continue
            actual_size = resolved.stat().st_size
            if actual_size != expected_size:
                failures.append({
                    "path": relative,
                    "reason": "size mismatch",
                    "expected": expected_size,
                    "actual": actual_size,
                })
                continue
            if resolved.suffix.lower() == ".gguf":
                with resolved.open("rb") as stream:
                    if stream.read(4) != b"GGUF":
                        failures.append({"path": relative, "reason": "invalid GGUF magic"})
                        continue
            actual_hash = sha256_file(resolved)
            if actual_hash != expected_hash:
                failures.append({
                    "path": relative,
                    "reason": "SHA-256 mismatch",
                    "expected": expected_hash,
                    "actual": actual_hash,
                })
                continue
        except OSError as exc:
            failures.append({"path": relative, "reason": f"cannot verify artifact: {exc}"})
            continue

        total_bytes += actual_size
        hashes[relative] = actual_hash
        verified.append({"path": relative, "size_bytes": actual_size, "sha256": actual_hash})

    if total_bytes and total_bytes != declared_bytes and not missing and not failures:
        failures.append({
            "path": "<artifact_totals>",
            "reason": "total byte count mismatch",
            "expected": declared_bytes,
            "actual": total_bytes,
        })

    license_status = str(model.get("license_review_status", "REVIEW_REQUIRED"))
    if failures:
        status = "FAILED"
    elif missing:
        status = "BLOCKED"
    elif license_status != "APPROVED":
        status = "REVIEW_REQUIRED"
    else:
        status = "VERIFIED"

    return {
        "status": status,
        "model_name": model.get("name"),
        "model_revision": revision,
        "runtime_name": runtime.get("name"),
        "runtime_revision": runtime_revision,
        "license": model.get("license"),
        "license_review_status": license_status,
        "quantization": model.get("quantization"),
        "manifest_path": str(manifest_file),
        "model_root": str(root),
        "declared_artifact_count": len(artifacts),
        "declared_total_bytes": declared_bytes,
        "verified_total_bytes": total_bytes,
        "artifact_hashes": hashes,
        "verified_artifacts": verified,
        "missing_artifacts": missing,
        "failures": failures,
        "downloaded_code_executed": False,
        "remote_fallback_allowed": False,
    }
