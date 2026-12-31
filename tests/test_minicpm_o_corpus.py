import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_minicpm_o_corpus import (
    FIXTURES_DIR,
    generate_synthetic_assets,
    load_fixtures,
    safe_relative_path,
    safe_target_path,
    read_pcm16_wav,
    sha256_file,
    write_pcm16_wav,
)
from scripts.run_minicpm_o_corpus import compute_der_approx, output_kind_for_model


class MiniCPMOAudioCorpusTests(unittest.TestCase):
    def test_corpus_manifest_pins_revision_and_required_augmentation_classes(self):
        manifest = json.loads((FIXTURES_DIR / "corpus.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["dataset"]["revision"], "6e1c1eced6e68bb35b1f1d89c56478229201a2f7")
        self.assertEqual(manifest["dataset"]["metadata_source_commit"], "45036fcc6ee2b31e8240b712be92c987b781db0a")
        kinds = {item["kind"] for item in manifest["synthetic_augmentations"]}
        self.assertTrue({"silence", "white_noise", "original_synthetic_music", "synthetic_environmental_rain"} <= kinds)
        self.assertEqual(manifest["fixtures"]["expected_count"], 26)

    def test_pinned_corpus_has_26_attributed_multilingual_fixtures(self):
        fixtures = load_fixtures()
        self.assertEqual(len(fixtures), 26)
        self.assertEqual({item["language"] for item in fixtures}, {"en", "es", "fr"})
        for item in fixtures:
            self.assertEqual(item["license"], "CC-BY-4.0")
            self.assertTrue(item["source_url"])
            self.assertTrue(item["attribution"])
            self.assertTrue(item["modifications"])
            self.assertTrue(item["expected_text"])
            self.assertTrue(item["audio_file"].startswith(item["language"] + "/"))

    def test_corpus_covers_short_long_and_two_speaker_audio(self):
        fixtures = load_fixtures()
        self.assertTrue(any("short" in item.get("patterns", []) for item in fixtures))
        self.assertTrue(any("long" in item.get("patterns", []) for item in fixtures))
        self.assertTrue(any(item.get("expected_speaker_count", 1) > 1 for item in fixtures))
        self.assertTrue(any(item["duration_sec"] > 480 for item in fixtures))

    def test_minicpm_description_never_receives_transcript_metrics(self):
        self.assertEqual(output_kind_for_model("minicpm-o"), "audio_understanding_description")
        self.assertEqual(output_kind_for_model("whisper"), "transcript")
        self.assertNotEqual(output_kind_for_model("minicpm-o"), output_kind_for_model("whisper"))

    def test_approximate_der_is_zero_for_identical_turns(self):
        turns = [{"start": 0.0, "end": 1.0, "speaker": "A"},
                 {"start": 1.0, "end": 2.0, "speaker": "B"}]
        self.assertEqual(compute_der_approx(turns, turns), 0.0)

    def test_synthetic_augmentations_are_deterministic_and_pcm16(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.wav"
            second = root / "second.wav"
            write_pcm16_wav(base, [0.1] * 32000)
            write_pcm16_wav(second, [0.05] * 24000)
            one = root / "one"
            two = root / "two"
            assets_one = generate_synthetic_assets(one, base, second, seed=42)
            assets_two = generate_synthetic_assets(two, base, second, seed=42)
            hashes_one = {item["id"]: item["sha256"] for item in assets_one}
            hashes_two = {item["id"]: item["sha256"] for item in assets_two}
            self.assertEqual(hashes_one, hashes_two)
            silence = one / "synthetic" / "silence_10s.wav"
            self.assertEqual(len(read_pcm16_wav(silence)), 16000 * 10)
            self.assertEqual(sha256_file(silence), hashes_one["silence_10s"])

    def test_metadata_directory_is_inside_repository(self):
        self.assertTrue(FIXTURES_DIR.is_dir())

    def test_audio_path_traversal_is_rejected(self):
        with self.assertRaises(ValueError):
            safe_relative_path("../outside.wav")

    def test_symlink_directory_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "corpus"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            link = root / "en"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation unavailable")
            with self.assertRaises(ValueError):
                safe_target_path(root, "en/audio.wav")


if __name__ == "__main__":
    unittest.main()
