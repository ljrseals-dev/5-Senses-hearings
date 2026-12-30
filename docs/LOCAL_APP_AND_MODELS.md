# Local application and model registry

## Browser application

Launch the local browser application:

    senses-hearing-local

The service binds to 127.0.0.1. It checks Host and Origin, requires an explicit
recording-consent request header, limits WAV uploads to 30 seconds, and stores
transcripts in the local SQLite memory database. The browser interface includes
microphone start/stop, consent withdrawal cancellation, backend selection,
language selection, session browsing, full-text search, JSONL export and session
deletion.

The browser checkbox is an acknowledgement only; it does not prove that every
participant consented. The app stops and discards a capture when the checkbox is
unchecked. Transcription runs after recording stops; this is not live streaming.
The current app does not retain audio for playback and does not show diarization
labels because speaker processing is not wired into this UI yet.

## Configure a local recognition backend

For faster-whisper, set the local model directory before launch:

    export SENSES_HEARING_WHISPER_MODEL=/opt/models/whisper-ct2
    senses-hearing-local

For the constrained vocabulary recognizer:

    export SENSES_HEARING_WORDS_MODEL=/path/to/words.json
    senses-hearing-local

No model identifier is resolved and no model is downloaded by the app.

## Model registry

The optional ModelRegistry registers already-staged local model directories.
Registration requires:
- a stable name and pinned revision;
- a license identifier and provenance string;
- an exact SHA-256 value for every supported file;
- a storage quota check.

The registry rejects symlinks, unknown extensions and pickle/PyTorch checkpoint
extensions such as .pkl, .pickle, .pt and .pth. It verifies hashes and sizes again
before resolving a model. It does not download models. Download or stage artifacts
explicitly using a separately reviewed process, then register the staged directory.

    from senses_hearing.model_registry import ModelRegistry, sha256_file

    registry = ModelRegistry("models", max_bytes=8 * 1024**3)
    hashes = {"model.onnx": sha256_file("/staging/model.onnx")}
    registry.register_local(
        "speaker-v1",
        "/staging/speaker-v1",
        revision="PINNED-COMMIT-OR-REVISION",
        license_id="REVIEWED-LICENSE",
        provenance="REVIEWED-SOURCE-URL-OR-RECORD",
        expected_hashes=hashes,
    )
    verified_path = registry.resolve("speaker-v1")

The example hash mapping must contain every supported file in the source directory.
The registry is a local integrity/provenance control, not a proof that the model is
benign or accurate. Model licenses and source provenance still require review.

## Current limitations

The local UI does not yet integrate speaker enrollment, diarization, acoustic event
classification, retained-audio playback or model-registry selection. These APIs
remain separately callable. The app uses environment-selected model paths.
