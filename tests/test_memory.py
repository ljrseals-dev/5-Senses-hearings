import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from senses_hearing import HearingMemory


class MemoryTests(unittest.TestCase):
    def test_add_recall_forget_backward_compatibility(self):
        memory = HearingMemory()
        self.assertTrue(memory.add({"start": 0, "end": 1, "text": "open north gate"}, "s1"))
        self.assertEqual(memory.recall("north gate")[0]["session"], "s1")
        self.assertEqual(memory.forget("s1"), 1)
        self.assertEqual(memory.recall("gate"), [])
        memory.close()

    def test_duplicate_detection_is_idempotent(self):
        memory = HearingMemory()
        segment = {"start": 1, "end": 2, "text": "hello", "speaker": "speaker-a"}
        self.assertTrue(memory.add(segment, "s1"))
        self.assertFalse(memory.add(segment, "s1"))
        self.assertEqual(memory.sessions()[0]["segment_count"], 1)
        memory.close()

    def test_transcript_kinds_and_filters_remain_distinct(self):
        memory = HearingMemory()
        memory.add({
            "start": 0, "end": 1, "text": "recognized phrase",
            "transcript_kind": "recognized", "language": "en",
            "speaker": "speaker-a", "raw_confidence": -0.2,
            "source": "microphone", "provenance": {"engine": "whisper"},
        }, "s1")
        memory.add({
            "start": 2, "end": 3, "text": "corrected phrase",
            "transcript_kind": "corrected", "language": "en",
            "speaker": "speaker-b", "provenance": {"corrected_by": "operator"},
        }, "s1")
        hit = memory.recall("phrase", transcript_kind="corrected", speaker="speaker-b")[0]
        self.assertEqual(hit["text"], "corrected phrase")
        self.assertEqual(hit["provenance"]["corrected_by"], "operator")
        self.assertEqual(
            memory.recall("phrase", transcript_kind="recognized")[0]["raw_confidence"],
            -0.2,
        )
        self.assertEqual(memory.recall("phrase", language="fr"), [])
        memory.close()

    def test_legacy_heard_database_migrates_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.db"
            db = sqlite3.connect(path)
            db.execute(
                "CREATE VIRTUAL TABLE heard USING fts5(text, speaker UNINDEXED, "
                "session UNINDEXED, start UNINDEXED, end UNINDEXED)"
            )
            db.execute("INSERT INTO heard VALUES(?,?,?,?,?)",
                       ("legacy gate phrase", None, "old-session", 0.0, 1.5))
            db.commit()
            db.close()
            memory = HearingMemory(path)
            hits = memory.recall("legacy gate")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["session"], "old-session")
            self.assertEqual(hits[0]["provenance"]["migration"], "legacy-heard")
            self.assertEqual(memory.db.execute("SELECT COUNT(*) FROM heard").fetchone()[0], 1)
            memory.close()
            memory = HearingMemory(path)
            self.assertEqual(len(memory.recall("legacy gate")), 1)
            memory.close()

    def test_recording_references_are_provenance_records(self):
        memory = HearingMemory()
        digest = "a" * 64
        memory.add_recording_reference(
            "s1", "audio/session.wav", sha256=digest,
            provenance={"origin": "local-microphone"},
        )
        ref = memory.recording_references("s1")[0]
        self.assertEqual(ref["sha256"], digest)
        self.assertTrue(ref["retained"])
        self.assertEqual(ref["provenance"]["origin"], "local-microphone")
        memory.close()

    def test_jsonl_export_import_and_duplicate_skip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.jsonl"
            first = HearingMemory()
            first.add({
                "start": 0.25, "end": 1.5, "text": "export this",
                "transcript_kind": "user_confirmed", "provenance": {"reviewed": True},
            }, "s1")
            first.add_recording_reference("s1", "audio/a.wav", sha256="b" * 64)
            self.assertEqual(first.export_jsonl(path), 2)
            second = HearingMemory()
            result = second.import_jsonl(path)
            self.assertEqual(result, {"added": 2, "skipped_duplicates": 0})
            self.assertEqual(second.recall("export")[0]["transcript_kind"], "user_confirmed")
            self.assertEqual(second.import_jsonl(path)["skipped_duplicates"], 1)
            self.assertEqual(len(second.recording_references("s1")), 2)
            first.close()
            second.close()

    def test_backup_restore_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.db"
            backup = Path(folder) / "backup.db"
            restored = Path(folder) / "restored.db"
            memory = HearingMemory(source)
            memory.add({"start": 0, "end": 1, "text": "recoverable memory"}, "s1")
            self.assertEqual(memory.integrity_check(), "ok")
            memory.backup(backup)
            memory.close()
            HearingMemory.restore(backup, restored)
            recovered = HearingMemory(restored)
            self.assertEqual(recovered.recall("recoverable")[0]["session"], "s1")
            self.assertEqual(recovered.integrity_check(), "ok")
            recovered.close()

    def test_session_deletion_removes_transcript_and_recording_reference(self):
        memory = HearingMemory()
        memory.add({"start": 0, "end": 1, "text": "delete me"}, "s1")
        memory.add_recording_reference("s1", "audio/s1.wav")
        self.assertEqual(memory.delete_session("s1"), 1)
        self.assertEqual(memory.recall("delete"), [])
        self.assertEqual(memory.recording_references("s1"), [])
        self.assertEqual(memory.sessions(), [])
        memory.close()

    def test_rejects_invalid_transcript_kind_and_nonfinite_confidence(self):
        memory = HearingMemory()
        with self.assertRaisesRegex(ValueError, "transcript_kind"):
            memory.add({"start": 0, "end": 1, "text": "bad",
                        "transcript_kind": "trusted"}, "s1")
        with self.assertRaisesRegex(ValueError, "raw_confidence"):
            memory.add({"start": 0, "end": 1, "text": "bad",
                        "raw_confidence": float("nan")}, "s1")
        memory.close()

    def test_retention_purge(self):
        memory = HearingMemory()
        memory.add({"start": 0, "end": 1, "text": "retention phrase"}, "s1")
        self.assertEqual(memory.purge_before("2999-01-01T00:00:00+00:00"), 1)
        self.assertEqual(memory.recall("retention"), [])
        memory.close()


if __name__ == "__main__":
    unittest.main()
