"""SQLite/FTS5 auditory memory with provenance-preserving transcript records."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRANSCRIPT_KINDS = {"recognized", "corrected", "inferred", "user_confirmed"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class HearingMemory:
    """Persist timestamped auditory records in SQLite and search them with FTS5.

    Existing add, recall and forget calls remain supported. Legacy heard FTS rows
    are migrated once into normalized tables while the old table is retained for
    compatibility with older readers.
    """

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self._schema()

    def _schema(self) -> None:
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS hearing_sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS hearing_segments (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES hearing_sessions(session_id)
                    ON DELETE CASCADE,
                start_seconds REAL NOT NULL,
                end_seconds REAL NOT NULL,
                text TEXT NOT NULL,
                transcript_kind TEXT NOT NULL
                    CHECK (transcript_kind IN
                    ('recognized','corrected','inferred','user_confirmed')),
                speaker TEXT,
                language TEXT,
                raw_confidence REAL,
                source TEXT,
                provenance_json TEXT NOT NULL DEFAULT '{}',
                duplicate_key TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS hearing_segments_session_time
                ON hearing_segments(session_id, start_seconds, end_seconds);
            CREATE INDEX IF NOT EXISTS hearing_segments_speaker
                ON hearing_segments(speaker);
            CREATE TABLE IF NOT EXISTS hearing_recordings (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES hearing_sessions(session_id)
                    ON DELETE CASCADE,
                path TEXT NOT NULL,
                sha256 TEXT,
                retained INTEGER NOT NULL DEFAULT 1 CHECK (retained IN (0,1)),
                provenance_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hearing_model_runs (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES hearing_sessions(session_id)
                    ON DELETE CASCADE,
                model_name TEXT NOT NULL,
                model_revision TEXT NOT NULL,
                runtime_revision TEXT NOT NULL,
                artifact_hashes_json TEXT NOT NULL,
                source_audio_sha256 TEXT NOT NULL,
                audio_duration_seconds REAL NOT NULL,
                inference_duration_seconds REAL NOT NULL,
                real_time_factor REAL,
                peak_rss_bytes INTEGER,
                inference_settings_json TEXT NOT NULL,
                speaker_uncertainty_json TEXT NOT NULL,
                acceptance_record_json TEXT NOT NULL,
                run_key TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS hearing_model_runs_session
                ON hearing_model_runs(session_id, created_at);
            CREATE TABLE IF NOT EXISTS hearing_schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS hearing_fts USING fts5(
                segment_id UNINDEXED, text, session UNINDEXED,
                speaker UNINDEXED, transcript_kind UNINDEXED,
                language UNINDEXED, start UNINDEXED, end UNINDEXED
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS heard USING fts5(
                text, speaker UNINDEXED, session UNINDEXED,
                start UNINDEXED, end UNINDEXED
            );
        """)
        self._migrate_legacy_rows()
        self.db.commit()

    def _migrate_legacy_rows(self) -> None:
        done = self.db.execute(
            "SELECT value FROM hearing_schema_meta WHERE key='legacy_heard_migrated'"
        ).fetchone()
        if done:
            return
        rows = self.db.execute(
            "SELECT rowid, text, speaker, session, start, end FROM heard"
        ).fetchall()
        for row in rows:
            segment = {
                "start": row["start"], "end": row["end"], "text": row["text"],
                "speaker": row["speaker"], "transcript_kind": "recognized",
                "provenance": {"migration": "legacy-heard"},
            }
            self.add(segment, str(row["session"]))
            # add() mirrors into the legacy table; remove the pre-migration row
            # so the compatibility table does not accumulate duplicates.
            self.db.execute("DELETE FROM heard WHERE rowid=?", (row["rowid"],))
        self.db.execute(
            "INSERT OR REPLACE INTO hearing_schema_meta(key,value) "
            "VALUES('legacy_heard_migrated','1')"
        )

    def _ensure_session(self, session: str, *, source: str | None = None,
                        metadata: dict | None = None) -> None:
        if not isinstance(session, str) or not session.strip():
            raise ValueError("session must be a non-empty string")
        self.db.execute(
            "INSERT OR IGNORE INTO hearing_sessions(session_id,created_at,source,metadata_json) "
            "VALUES(?,?,?,?)",
            (session, _now(), source, _json(metadata or {})),
        )

    def add(self, segment: dict, session: str) -> bool:
        """Add one transcript record; exact duplicate records return False."""
        if not isinstance(segment, dict):
            raise TypeError("segment must be a dictionary")
        text = str(segment.get("text", "")).strip()
        start, end = float(segment["start"]), float(segment["end"])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("bad timestamps")
        if not text:
            return False
        kind = segment.get("transcript_kind", segment.get("source_kind", "recognized"))
        if kind not in TRANSCRIPT_KINDS:
            raise ValueError("invalid transcript_kind")
        speaker = segment.get("speaker")
        language = segment.get("language")
        source = segment.get("source")
        provenance = segment.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be a dictionary")
        confidence = segment.get("raw_confidence")
        if confidence is not None:
            confidence = float(confidence)
            if not math.isfinite(confidence):
                raise ValueError("raw_confidence must be finite")
        duplicate_material = _json([
            session, round(start, 6), round(end, 6), text, kind,
            speaker, language, source, provenance,
        ])
        duplicate_key = hashlib.sha256(duplicate_material.encode("utf-8")).hexdigest()
        with self.db:
            self._ensure_session(session, source=source)
            cursor = self.db.execute(
                """INSERT OR IGNORE INTO hearing_segments
                (session_id,start_seconds,end_seconds,text,transcript_kind,speaker,
                 language,raw_confidence,source,provenance_json,duplicate_key,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (session, start, end, text, kind, speaker, language, confidence,
                 source, _json(provenance), duplicate_key, _now()),
            )
            if cursor.rowcount == 0:
                return False
            segment_id = cursor.lastrowid
            self.db.execute(
                "INSERT INTO hearing_fts(rowid,segment_id,text,session,speaker,"
                "transcript_kind,language,start,end) VALUES(?,?,?,?,?,?,?,?,?)",
                (segment_id, str(segment_id), text, session, speaker or "",
                 kind, language or "", start, end),
            )
            self.db.execute(
                "INSERT INTO heard(text,speaker,session,start,end) VALUES(?,?,?,?,?)",
                (text, speaker, session, start, end),
            )
        return True

    def recall(self, query: str, limit: int = 5, *, session: str | None = None,
               speaker: str | None = None, transcript_kind: str | None = None,
               language: str | None = None, start: float | None = None,
               end: float | None = None) -> list[dict]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be from 1 to 1000")
        words = ['"%s"' % w.replace('"', '""') for w in query.split()]
        if not words:
            return []
        clauses = ["hearing_fts MATCH ?"]
        args: list[Any] = [" ".join(words)]
        for column, value in (
            ("session", session), ("speaker", speaker),
            ("transcript_kind", transcript_kind), ("language", language),
        ):
            if value is not None:
                clauses.append(f"f.{column}=?")
                args.append(value)
        if start is not None:
            if not math.isfinite(float(start)):
                raise ValueError("start filter must be finite")
            clauses.append("CAST(f.end AS REAL)>=?")
            args.append(float(start))
        if end is not None:
            if not math.isfinite(float(end)):
                raise ValueError("end filter must be finite")
            clauses.append("CAST(f.start AS REAL)<=?")
            args.append(float(end))
        args.append(limit)
        rows = self.db.execute(
            """SELECT s.session_id AS session, s.start_seconds AS start,
                      s.end_seconds AS end, s.speaker, s.text, s.transcript_kind,
                      s.language, s.raw_confidence, s.source, s.provenance_json
               FROM hearing_fts f JOIN hearing_segments s ON s.id=f.rowid
               WHERE """ + " AND ".join(clauses) + " ORDER BY f.rank LIMIT ?", args
        ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["provenance"] = json.loads(item.pop("provenance_json"))
            results.append(item)
        return results

    def sessions(self) -> list[dict]:
        rows = self.db.execute(
            """SELECT s.session_id, s.created_at, s.source, s.metadata_json,
                      COUNT(g.id) AS segment_count
               FROM hearing_sessions s LEFT JOIN hearing_segments g
               ON g.session_id=s.session_id GROUP BY s.session_id
               ORDER BY s.created_at DESC"""
        ).fetchall()
        return [{
            "session": r["session_id"], "created_at": r["created_at"],
            "source": r["source"], "metadata": json.loads(r["metadata_json"]),
            "segment_count": r["segment_count"],
        } for r in rows]

    def add_recording_reference(self, session: str, path: str, *,
                                sha256: str | None = None, retained: bool = True,
                                provenance: dict | None = None) -> int:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("recording path must be non-empty")
        if sha256 is not None:
            if len(sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha256):
                raise ValueError("sha256 must contain 64 hexadecimal characters")
            sha256 = sha256.lower()
        if provenance is not None and not isinstance(provenance, dict):
            raise ValueError("provenance must be a dictionary")
        with self.db:
            self._ensure_session(session)
            existing = self.db.execute(
                "SELECT id FROM hearing_recordings "
                "WHERE session_id=? AND path=? AND sha256 IS ?",
                (session, path, sha256),
            ).fetchone()
            if existing:
                return int(existing["id"])
            cur = self.db.execute(
                """INSERT INTO hearing_recordings
                (session_id,path,sha256,retained,provenance_json,created_at)
                VALUES(?,?,?,?,?,?)""",
                (session, path, sha256, int(bool(retained)), _json(provenance or {}), _now()),
            )
            return int(cur.lastrowid)

    def recording_references(self, session: str | None = None) -> list[dict]:
        if session is None:
            rows = self.db.execute("SELECT * FROM hearing_recordings ORDER BY id").fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM hearing_recordings WHERE session_id=? ORDER BY id", (session,)
            ).fetchall()
        return [{
            "id": r["id"], "session": r["session_id"], "path": r["path"],
            "sha256": r["sha256"], "retained": bool(r["retained"]),
            "provenance": json.loads(r["provenance_json"]),
            "created_at": r["created_at"],
        } for r in rows]


    def add_model_run(
        self,
        session: str,
        *,
        model_name: str,
        model_revision: str,
        runtime_revision: str,
        artifact_hashes: dict,
        source_audio_sha256: str,
        audio_duration_seconds: float,
        inference_duration_seconds: float,
        real_time_factor: float | None,
        peak_rss_bytes: int | None,
        inference_settings: dict,
        speaker_uncertainty: dict,
        acceptance_record: dict,
    ) -> int:
        """Persist provenance for a real, successful local model inference.

        Failed, blocked, cancelled or mocked acceptance records are rejected.
        The row is linked to its session and is deleted by delete_session().
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be non-empty")
        for label, revision in (("model_revision", model_revision),
                                ("runtime_revision", runtime_revision)):
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"{label} must be a full immutable commit")
        if not isinstance(artifact_hashes, dict) or not artifact_hashes:
            raise ValueError("artifact_hashes must be a non-empty mapping")
        for name, digest in artifact_hashes.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("artifact hash names must be non-empty")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"invalid SHA-256 for artifact {name}")
        if not isinstance(source_audio_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", source_audio_sha256
        ):
            raise ValueError("source_audio_sha256 must be a full SHA-256")
        audio_duration_seconds = float(audio_duration_seconds)
        inference_duration_seconds = float(inference_duration_seconds)
        if not math.isfinite(audio_duration_seconds) or audio_duration_seconds <= 0:
            raise ValueError("audio duration must be finite and positive")
        if not math.isfinite(inference_duration_seconds) or inference_duration_seconds < 0:
            raise ValueError("inference duration must be finite and non-negative")
        if real_time_factor is not None:
            real_time_factor = float(real_time_factor)
            if not math.isfinite(real_time_factor) or real_time_factor < 0:
                raise ValueError("real_time_factor must be finite and non-negative")
        if peak_rss_bytes is not None and (
            not isinstance(peak_rss_bytes, int) or peak_rss_bytes < 0
        ):
            raise ValueError("peak_rss_bytes must be a non-negative integer or None")
        for label, value in (
            ("inference_settings", inference_settings),
            ("speaker_uncertainty", speaker_uncertainty),
            ("acceptance_record", acceptance_record),
        ):
            if not isinstance(value, dict):
                raise ValueError(f"{label} must be a dictionary")
        if acceptance_record.get("status") not in ("PASSED", "PASSED_WITH_LIMITATIONS"):
            raise ValueError("only a real successful acceptance record may be stored")

        material = _json([
            session, model_name, model_revision, runtime_revision, artifact_hashes,
            source_audio_sha256, audio_duration_seconds, inference_settings,
            speaker_uncertainty, acceptance_record,
        ])
        run_key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        with self.db:
            self._ensure_session(session, source="minicpm-o", metadata={"model_name": model_name})
            existing = self.db.execute(
                "SELECT id FROM hearing_model_runs WHERE run_key=?", (run_key,)
            ).fetchone()
            if existing:
                return int(existing["id"])
            cursor = self.db.execute(
                """INSERT INTO hearing_model_runs
                (session_id,model_name,model_revision,runtime_revision,
                 artifact_hashes_json,source_audio_sha256,audio_duration_seconds,
                 inference_duration_seconds,real_time_factor,peak_rss_bytes,
                 inference_settings_json,speaker_uncertainty_json,
                 acceptance_record_json,run_key,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    session, model_name, model_revision, runtime_revision,
                    _json(artifact_hashes), source_audio_sha256, audio_duration_seconds,
                    inference_duration_seconds, real_time_factor, peak_rss_bytes,
                    _json(inference_settings), _json(speaker_uncertainty),
                    _json(acceptance_record), run_key, _now(),
                ),
            )
            return int(cursor.lastrowid)

    def add_model_output(
        self,
        session: str,
        text: str,
        *,
        audio_duration_seconds: float,
        source_audio_sha256: str,
        model_run_id: int,
        model_run_key: str,
        provenance: dict,
    ) -> bool:
        """Store generated audio descriptions as inferred, never verified transcripts."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("model output text must be non-empty")
        if not isinstance(provenance, dict):
            raise ValueError("model output provenance must be a dictionary")
        if not isinstance(model_run_id, int) or model_run_id <= 0:
            raise ValueError("model_run_id must be a positive integer")
        if not isinstance(model_run_key, str) or not re.fullmatch(r"[0-9a-f]{64}", model_run_key):
            raise ValueError("model_run_key must be a full SHA-256")
        return self.add({
            "start": 0.0,
            "end": float(audio_duration_seconds),
            "text": text.strip(),
            "transcript_kind": "inferred",
            "speaker": None,
            "language": None,
            "source": "minicpm-o",
            "provenance": {
                **provenance,
                "model_run_id": model_run_id,
                "model_run_key": model_run_key,
                "source_audio_sha256": source_audio_sha256,
                "verified_transcript": False,
            },
        }, session)

    def model_runs(self, session: str | None = None) -> list[dict]:
        if session is None:
            rows = self.db.execute(
                "SELECT * FROM hearing_model_runs ORDER BY id"
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM hearing_model_runs WHERE session_id=? ORDER BY id",
                (session,),
            ).fetchall()
        return [{
            "id": r["id"],
            "run_key": r["run_key"],
            "session": r["session_id"],
            "model_name": r["model_name"],
            "model_revision": r["model_revision"],
            "runtime_revision": r["runtime_revision"],
            "artifact_hashes": json.loads(r["artifact_hashes_json"]),
            "source_audio_sha256": r["source_audio_sha256"],
            "audio_duration_seconds": r["audio_duration_seconds"],
            "inference_duration_seconds": r["inference_duration_seconds"],
            "real_time_factor": r["real_time_factor"],
            "peak_rss_bytes": r["peak_rss_bytes"],
            "inference_settings": json.loads(r["inference_settings_json"]),
            "speaker_uncertainty": json.loads(r["speaker_uncertainty_json"]),
            "acceptance_record": json.loads(r["acceptance_record_json"]),
            "created_at": r["created_at"],
        } for r in rows]

    def delete_session(self, session: str) -> int:
        with self.db:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM hearing_segments WHERE session_id=?", (session,)
            ).fetchall()]
            for segment_id in ids:
                self.db.execute("DELETE FROM hearing_fts WHERE rowid=?", (segment_id,))
            self.db.execute("DELETE FROM heard WHERE session=?", (session,))
            cur = self.db.execute("DELETE FROM hearing_sessions WHERE session_id=?", (session,))
            return len(ids) if cur.rowcount else 0

    def forget(self, session: str) -> int:
        """Backward-compatible alias for deleting a complete session."""
        return self.delete_session(session)

    def purge_before(self, cutoff: str) -> int:
        """Delete sessions created before an ISO-8601 UTC cutoff."""
        if not isinstance(cutoff, str) or not cutoff:
            raise ValueError("cutoff must be a non-empty ISO-8601 string")
        datetime.fromisoformat(cutoff.replace("Z", "+00:00"))
        old = [r[0] for r in self.db.execute(
            "SELECT session_id FROM hearing_sessions WHERE created_at < ?", (cutoff,)
        ).fetchall()]
        removed = 0
        for session in old:
            removed += self.delete_session(session)
        return removed

    def export_jsonl(self, path: str | Path, *, session: str | None = None) -> int:
        """Export transcript and recording-reference records as UTF-8 JSONL."""
        if session is None:
            rows = self.db.execute("SELECT * FROM hearing_segments ORDER BY id").fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM hearing_segments WHERE session_id=? ORDER BY id", (session,)
            ).fetchall()
        count = 0
        with open(path, "w", encoding="utf-8") as output:
            for r in rows:
                output.write(_json({
                    "record_type": "segment", "session": r["session_id"],
                    "start": r["start_seconds"], "end": r["end_seconds"],
                    "text": r["text"], "transcript_kind": r["transcript_kind"],
                    "speaker": r["speaker"], "language": r["language"],
                    "raw_confidence": r["raw_confidence"], "source": r["source"],
                    "provenance": json.loads(r["provenance_json"]),
                }) + "\n")
                count += 1
            refs = self.recording_references(session)
            for ref in refs:
                output.write(_json({"record_type": "recording", **ref}) + "\n")
                count += 1
            for run in self.model_runs(session):
                output.write(_json({"record_type": "model_run", **run}) + "\n")
                count += 1
        return count

    def import_jsonl(self, path: str | Path) -> dict:
        added = skipped = 0
        with open(path, encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    kind = item.get("record_type", "segment")
                    if kind == "segment":
                        segment = {k: item[k] for k in (
                            "start", "end", "text", "transcript_kind", "speaker",
                            "language", "raw_confidence", "source", "provenance"
                        ) if k in item}
                        if self.add(segment, item["session"]):
                            added += 1
                        else:
                            skipped += 1
                    elif kind == "recording":
                        self.add_recording_reference(
                            item["session"], item["path"], sha256=item.get("sha256"),
                            retained=item.get("retained", True),
                            provenance=item.get("provenance", {}),
                        )
                        added += 1
                    elif kind == "model_run":
                        self.add_model_run(
                            item["session"],
                            model_name=item["model_name"],
                            model_revision=item["model_revision"],
                            runtime_revision=item["runtime_revision"],
                            artifact_hashes=item["artifact_hashes"],
                            source_audio_sha256=item["source_audio_sha256"],
                            audio_duration_seconds=item["audio_duration_seconds"],
                            inference_duration_seconds=item["inference_duration_seconds"],
                            real_time_factor=item.get("real_time_factor"),
                            peak_rss_bytes=item.get("peak_rss_bytes"),
                            inference_settings=item["inference_settings"],
                            speaker_uncertainty=item["speaker_uncertainty"],
                            acceptance_record=item["acceptance_record"],
                        )
                        added += 1
                    else:
                        raise ValueError("unknown record_type")
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid import record at line {line_number}: {exc}") from exc
        return {"added": added, "skipped_duplicates": skipped}

    def integrity_check(self) -> str:
        return str(self.db.execute("PRAGMA integrity_check").fetchone()[0])

    def backup(self, destination: str | Path) -> None:
        target = sqlite3.connect(str(destination))
        try:
            self.db.backup(target)
        finally:
            target.close()

    @staticmethod
    def restore(backup_path: str | Path, destination: str | Path) -> None:
        source = sqlite3.connect(str(backup_path))
        try:
            result = source.execute("PRAGMA integrity_check").fetchone()[0]
            if result != "ok":
                raise sqlite3.DatabaseError(f"backup integrity check failed: {result}")
            target = sqlite3.connect(str(destination))
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()

    def close(self) -> None:
        self.db.close()
