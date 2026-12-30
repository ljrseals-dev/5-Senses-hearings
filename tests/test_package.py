import unittest
from importlib.resources import files

from senses_hearing.cli import build_parser


class PackageTests(unittest.TestCase):
    def test_installed_web_and_vendored_codec_resources_exist(self):
        package = files("senses_hearing")
        self.assertTrue(package.joinpath("page.html").is_file())
        self.assertTrue(package.joinpath("app.html").is_file())
        self.assertTrue(package.joinpath("_vendor/perception_codec_5_6.py").is_file())
        self.assertTrue(package.joinpath("_vendor/LICENSE").is_file())

    def test_recognition_cli_parses_local_whisper_options(self):
        args = build_parser().parse_args([
            "recognize", "speech.wav", "--backend", "faster-whisper",
            "--model", "/models/whisper", "--language", "en",
        ])
        self.assertEqual(args.backend, "faster-whisper")
        self.assertEqual(args.model, "/models/whisper")
        self.assertEqual(args.language, "en")

    def test_recall_cli_parses_session_filters(self):
        args = build_parser().parse_args([
            "recall", "north", "gate", "--session", "session-a",
            "--database", "memory.db",
        ])
        self.assertEqual(args.query, ["north", "gate"])
        self.assertEqual(args.session, "session-a")


if __name__ == "__main__":
    unittest.main()
