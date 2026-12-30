import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path

from senses_hearing.models.minicpm_o.adapter import MiniCPMOAdapter
from senses_hearing.models.minicpm_o.manifest import ManifestError, verify_manifest
from senses_hearing.models.minicpm_o.runtime import RuntimeVerificationError, verify_runtime_build
from senses_hearing.acceptance import main as acceptance_main


MODEL_REVISION = "409762fc4236f3ed9b1e32bbcd68522a6ca4817f"
RUNTIME_REVISION = "151327f1755f0f63c5dd5e3b7ad1245d160ae09f"


def write_wav(path):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 1600)


def make_manifest(root, *, license_status="REVIEW_REQUIRED", missing=False):
    artifacts = []
    total = 0
    for index in range(10):
        relative = f"component-{index}.gguf"
        data = b"GGUF" + bytes([index]) * 8
        path = root / relative
        if not (missing and index == 9):
            path.write_bytes(data)
        artifacts.append({
            "path": relative,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
        total += len(data)
    manifest = {
        "schema_version": 1,
        "model": {
            "name": "MiniCPM-o 5.5",
            "repository": "https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf",
            "immutable_revision": MODEL_REVISION,
            "license": "Apache-2.0",
            "license_review_status": license_status,
            "quantization": "Q4_K_M language model; F16 modality components",
        },
        "runtime": {
            "name": "llama.cpp-omni",
            "repository": "https://github.com/OpenBMB/llama.cpp-omni",
            "immutable_revision": RUNTIME_REVISION,
        },
        "artifacts": artifacts,
        "artifact_totals": {"file_count": 10, "total_bytes": total},
    }
    manifest_path = root / "upstream-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class MiniCPMOManifestTests(unittest.TestCase):
    def test_all_ten_hashes_are_verified_but_license_gate_remains(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = make_manifest(root)
            result = verify_manifest(manifest)
            self.assertEqual(result["status"], "REVIEW_REQUIRED")
            self.assertEqual(len(result["verified_artifacts"]), 10)
            self.assertEqual(len(result["artifact_hashes"]), 10)
            self.assertEqual(result["model_revision"], MODEL_REVISION)

    def test_missing_artifact_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            result = verify_manifest(make_manifest(Path(temp), missing=True))
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(len(result["missing_artifacts"]), 1)

    def test_hash_mismatch_is_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = make_manifest(root)
            target = root / "component-0.gguf"
            target.write_bytes(b"GGUFtampered")
            result = verify_manifest(manifest)
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("SHA-256 mismatch" in item["reason"] for item in result["failures"]))

    def test_symlink_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = make_manifest(root)
            outside = root.parent / (root.name + "-outside.gguf")
            outside.write_bytes(b"GGUFoutside")
            (root / "component-0.gguf").unlink()
            (root / "component-0.gguf").symlink_to(outside)
            try:
                result = verify_manifest(manifest)
                self.assertEqual(result["status"], "FAILED")
                self.assertTrue(any("symlink" in item["reason"] for item in result["failures"]))
            finally:
                outside.unlink(missing_ok=True)

    def test_manifest_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = make_manifest(root)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["artifacts"][0]["path"] = "../outside.gguf"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ManifestError):
                verify_manifest(manifest_path)


class MiniCPMORuntimeTests(unittest.TestCase):
    def test_missing_build_sidecar_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "fake-runtime"
            binary.write_text("not a runtime", encoding="utf-8")
            binary.chmod(0o755)
            with self.assertRaises(RuntimeVerificationError):
                verify_runtime_build(binary, expected_revision=RUNTIME_REVISION)

    def test_mock_binary_without_pinned_git_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "fake-runtime"
            binary.write_text("mock output", encoding="utf-8")
            binary.chmod(0o755)
            source = root / "src"
            source.mkdir()
            upstream_cli = root / "llama-omni-cli"
            upstream_cli.write_text("mock upstream CLI", encoding="utf-8")
            upstream_cli.chmod(0o755)
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            upstream_digest = hashlib.sha256(upstream_cli.read_bytes()).hexdigest()
            sidecar = {
                "runtime_repository": "OpenBMB/llama.cpp-omni",
                "runtime_revision": RUNTIME_REVISION,
                "runtime_pipeline": "MiniCPM-o-5_5",
                "binary_name": binary.name,
                "binary_sha256": digest,
                "upstream_cli_name": upstream_cli.name,
                "upstream_cli_sha256": upstream_digest,
                "source_root_relative": "src",
                "attestation_level": "LOCAL_UNSIGNED_BUILD_RECORD",
                "model_weights_downloaded": False,
            }
            sidecar_path = binary.with_name(binary.name + ".build.json")
            sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
            with self.assertRaises(RuntimeVerificationError):
                verify_runtime_build(binary, expected_revision=RUNTIME_REVISION)


class MiniCPMOAdapterGateTests(unittest.TestCase):
    def test_test_mode_can_never_produce_acceptance(self):
        old = os.environ.get("SENSES_HEARING_MINICPM_O_TEST_MODE")
        os.environ["SENSES_HEARING_MINICPM_O_TEST_MODE"] = "1"
        try:
            adapter = MiniCPMOAdapter(manifest_path="/missing/manifest.json")
            result = adapter.infer("/missing/audio.wav", offline=True)
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIn("test mode", result["reason"])
        finally:
            if old is None:
                os.environ.pop("SENSES_HEARING_MINICPM_O_TEST_MODE", None)
            else:
                os.environ["SENSES_HEARING_MINICPM_O_TEST_MODE"] = old

    def test_review_required_license_prevents_runtime_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = make_manifest(root, license_status="REVIEW_REQUIRED")
            audio = root / "sample.wav"
            write_wav(audio)
            fake_runtime = root / "fake-runtime"
            fake_runtime.write_text("mock runtime", encoding="utf-8")
            fake_runtime.chmod(0o755)
            adapter = MiniCPMOAdapter(manifest_path=manifest, runtime_path=fake_runtime)
            result = adapter.infer(audio, offline=True)
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIn("license approval", result["reason"])
            self.assertIsNone(result["runtime_verification"])

    def test_offline_mode_is_mandatory(self):
        adapter = MiniCPMOAdapter(manifest_path="/missing/manifest.json")
        result = adapter.infer("/missing/audio.wav", offline=False)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIn("--offline", result["reason"])

    def test_acceptance_cli_accepts_minicpm_o_and_writes_blocked_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = make_manifest(root, license_status="REVIEW_REQUIRED")
            audio = root / "sample.wav"
            write_wav(audio)
            output = root / "reports"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = acceptance_main([
                    "--model-type", "minicpm-o",
                    "--model-name", "minicpm-o-5.5",
                    "--manifest", str(manifest),
                    "--audio", str(audio),
                    "--offline",
                    "--report-dir", str(output),
                ])
            self.assertEqual(code, 1)
            report_path = next(output.glob("acceptance-*.json"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "BLOCKED")
            self.assertEqual(report["model_type"], "minicpm-o")


if __name__ == "__main__":
    unittest.main()
