# Auditory memory

The SQLite/FTS5 memory layer is available through the existing HearingMemory
interface and preserves the CLI verbs listen, recall and forget.

## Transcript provenance

Each transcript segment stores session, start/end time, speaker label, language,
source, raw recognizer diagnostic, transcript kind and provenance metadata.
Transcript kinds are kept separate:

- recognized — model output, not user-verified;
- corrected — explicitly edited transcript;
- inferred — machine-derived text/keywords, not verified;
- user_confirmed — explicitly confirmed by a user.

Raw confidence fields are stored as diagnostics. They are not treated as calibrated
probabilities. An inferred record is never promoted to user_confirmed automatically.

## Search and sessions

    from senses_hearing import HearingMemory

    memory = HearingMemory("memory.db")
    memory.add({
        "start": 1.2,
        "end": 2.4,
        "text": "turn left at the next street",
        "transcript_kind": "recognized",
        "language": "en",
        "speaker": "speaker-a",
        "source": "local-microphone",
        "provenance": {"backend": "faster-whisper"},
    }, "session-001")

    hits = memory.recall(
        "next street",
        session="session-001",
        speaker="speaker-a",
        transcript_kind="recognized",
        language="en",
    )

Legacy heard FTS rows are migrated once to the normalized schema. The old table
is retained and mirrored for compatibility with older readers.

## Recording references

Audio is not automatically copied into the database. Store a reference and optional
SHA-256 digest separately:

    memory.add_recording_reference(
        "session-001",
        "audio/session-001.wav",
        sha256="<64-character-sha256>",
        provenance={"capture": "local"},
    )

A reference does not mean the file is retained; its retained flag is metadata.
Session deletion removes database references but does not delete external audio
files. Audio deletion needs an explicit file-management operation.

## Export, import and recovery

    memory.export_jsonl("session-export.jsonl", session="session-001")
    memory.import_jsonl("session-export.jsonl")
    memory.integrity_check()
    memory.backup("memory-backup.db")
    HearingMemory.restore("memory-backup.db", "recovered.db")

JSONL imports skip duplicate transcript records and duplicate recording references.
Backups use SQLite's online backup API. Always verify restored data and keep backup
files under the same access controls as the original database.

## Retention and deletion

    memory.purge_before("2030-01-01T00:00:00+00:00")
    memory.delete_session("session-001")

Retention operates on session creation time. Deleting a session removes its
transcripts, full-text index entries and database recording references. It does
not delete referenced audio files from disk.

## Limitations

This milestone stores provenance and separates machine, corrected, inferred and
user-confirmed text. It does not yet encrypt the database, implement a configurable
background retention scheduler, or guarantee secure erasure from storage media.
