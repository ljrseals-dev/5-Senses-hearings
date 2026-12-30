import json
import tempfile
import unittest
from pathlib import Path

from senses_hearing.model_registry import ModelRegistry, ModelRegistryError, sha256_file


class ModelRegistryTests(unittest.TestCase):
    def test_register_verify_resolve_and_remove_local_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "registry"
            source = Path(folder) / "staged-model"
            source.mkdir()
            model_file = source / "model.onnx"
            model_file.write_bytes(b"onnx-model-fixture")
            config = source / "config.json"
            config.write_text('{"model_type":"fixture"}', encoding="utf-8")
            hashes = {
                "model.onnx": sha256_file(model_file),
                "config.json": sha256_file(config),
            }
            registry = ModelRegistry(root, max_bytes=1024)
            manifest = registry.register_local(
                "speaker-fixture", source, revision="rev-001",
                license_id="MIT", provenance="local approved test fixture",
                expected_hashes=hashes,
            )
            self.assertEqual(manifest["revision"], "rev-001")
            self.assertEqual(registry.verify("speaker-fixture")["license"], "MIT")
            self.assertTrue(registry.resolve("speaker-fixture").is_dir())
            self.assertEqual(registry.list_models()[0]["name"], "speaker-fixture")
            self.assertTrue(registry.remove("speaker-fixture"))
            self.assertFalse(registry.list_models())

    def test_tampered_manifest_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            model = source / "model.onnx"
            model.write_bytes(b"model")
            registry = ModelRegistry(Path(folder) / "registry")
            registry.register_local(
                "manifest-test", source, revision="rev", license_id="MIT",
                provenance="fixture", expected_hashes={"model.onnx": sha256_file(model)},
            )
            manifest_path = registry.root / "manifest-test" / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"] = {"../outside": {"sha256": "0" * 64, "size": 1}}
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ModelRegistryError, "unsafe manifest path"):
                registry.verify("manifest-test")

    def test_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            (source / "weights.safetensors").write_bytes(b"weights")
            registry = ModelRegistry(Path(folder) / "registry")
            with self.assertRaisesRegex(ModelRegistryError, "SHA-256 mismatch"):
                registry.register_local(
                    "bad", source, revision="rev", license_id="MIT",
                    provenance="fixture", expected_hashes={
                        "weights.safetensors": "0" * 64,
                    },
                )

    def test_unsafe_pickle_and_unknown_extensions_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            (source / "model.pkl").write_bytes(b"not loaded")
            registry = ModelRegistry(Path(folder) / "registry")
            with self.assertRaisesRegex(ModelRegistryError, "unsafe"):
                registry.register_local(
                    "unsafe", source, revision="rev", license_id="MIT",
                    provenance="fixture", expected_hashes={"model.pkl": "0" * 64},
                )

    def test_registry_rejects_path_traversal_names(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = ModelRegistry(Path(folder) / "registry")
            with self.assertRaises(ValueError):
                registry.verify("../outside")
            with self.assertRaises(ValueError):
                registry.remove("../outside")

    def test_storage_quota_is_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            file = source / "model.onnx"
            file.write_bytes(b"more than a tiny quota")
            registry = ModelRegistry(Path(folder) / "registry", max_bytes=4)
            with self.assertRaisesRegex(ModelRegistryError, "quota"):
                registry.register_local(
                    "too-large", source, revision="rev", license_id="MIT",
                    provenance="fixture", expected_hashes={
                        "model.onnx": sha256_file(file),
                    },
                )

    def test_tampered_registered_model_fails_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            file = source / "model.safetensors"
            file.write_bytes(b"good")
            registry = ModelRegistry(Path(folder) / "registry")
            registry.register_local(
                "tamper", source, revision="rev", license_id="MIT",
                provenance="fixture", expected_hashes={"model.safetensors": sha256_file(file)},
            )
            (registry.root / "tamper" / "model.safetensors").write_bytes(b"evil")
            with self.assertRaisesRegex(ModelRegistryError, "SHA-256 mismatch"):
                registry.verify("tamper")
            self.assertTrue(registry.remove("tamper"))

    def test_gguf_container_is_registered_after_header_and_hash_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            model = source / "model.gguf"
            model.write_bytes(b"GGUF" + b"fixture-payload")
            registry = ModelRegistry(Path(folder) / "registry")
            manifest = registry.register_local(
                "minicpm-gguf-fixture", source, revision="immutable-fixture-rev",
                license_id="REVIEW_REQUIRED", provenance="synthetic test fixture only",
                expected_hashes={"model.gguf": sha256_file(model)},
            )
            self.assertEqual(manifest["files"]["model.gguf"]["sha256"], sha256_file(model))
            self.assertEqual(registry.verify("minicpm-gguf-fixture")["revision"], "immutable-fixture-rev")

    def test_gguf_extension_rejects_invalid_header_before_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            model = source / "model.gguf"
            model.write_bytes(b"NOPE" + b"not-a-gguf")
            registry = ModelRegistry(Path(folder) / "registry")
            with self.assertRaisesRegex(ModelRegistryError, "invalid GGUF header"):
                registry.register_local(
                    "invalid-gguf", source, revision="rev", license_id="REVIEW_REQUIRED",
                    provenance="synthetic invalid fixture",
                    expected_hashes={"model.gguf": sha256_file(model)},
                )


if __name__ == "__main__":
    unittest.main()
