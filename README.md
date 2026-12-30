# senses_hearing (independent auditory subsystem)

Stores transcripts locally and recalls them by keyword. The repository is
independent of the related 5-Senses, 5-Senses-Training and OCR projects.

    python -m senses_hearing memory.db listen < segments.jsonl
    python -m senses_hearing memory.db recall north gate
    python -m senses_hearing memory.db forget SESSION

## Lightweight trained-vocabulary recognition

The existing MFCC/DTW recognizer requires NumPy and is limited to words explicitly
taught from WAV samples. It is not general-purpose speech-to-text.

    python -m senses_hearing.asr train words.json gate gate1.wav gate2.wav gate3.wav
    python -m senses_hearing.asr hear words.json memory.db recording.wav

## General-purpose offline recognition

An optional faster-whisper backend is available. It requires an explicitly installed
local CTranslate2 model directory; it does not download models or call cloud APIs.
See docs/OFFLINE_RECOGNITION.md for installation, local model requirements,
language identification and the Python API.

The core MFCC/DTW functionality does not require faster-whisper or large model
weights. WAV input to the new backend is mono 16 kHz PCM16.

## Consent and local microphone bridge

Tell people before recording them and obtain each participant's consent. A browser
checkbox is an acknowledgement, not proof of participant consent. The bridge binds
to 127.0.0.1. Server-side consent enforcement, browser acknowledgement, and cancellation with discard on consent withdrawal are implemented in the local bridge and browser UI.

    python -m senses_hearing.bridge

Open http://127.0.0.1:8080. Words, memory and optional audio are saved in the
working directory. The bridge records up to 29 seconds per capture; it is not
continuous streaming. The database is not encrypted.

## Verification

    python -m unittest discover -s tests -v

Whisper adapter unit tests use a mocked runtime and do not establish model accuracy.
Real-speech benchmark measurements have not yet been collected.

## Auditory memory

The SQLite/FTS5 memory now stores timestamped transcript segments, session and
speaker metadata, language, source provenance, transcript kind and optional raw
recognizer diagnostics. Recognized, corrected, inferred and user-confirmed text
remain distinct. See docs/AUDITORY_MEMORY.md for search filters, JSONL import/export,
recording references, database backup/recovery, retention and deletion behavior.

## Speaker and acoustic intelligence

Optional local ONNX speaker embeddings support anonymous diarization and explicitly
consented, user-labeled enrollment. Optional local Transformers audio classification
produces timestamped acoustic event labels separately from speech transcripts.
See docs/SPEAKER_AND_ACOUSTIC.md. These adapters are model-dependent and have not
yet been benchmarked against real-world speaker or acoustic datasets.

## Installation and CLI

The project now has Python package metadata and optional dependency extras for
Whisper, ONNX speaker embeddings and acoustic classification. Install with
python -m pip install . and use the senses-hearing, senses-hearing-bridge and
senses-hearing-recognize entry points. See docs/INSTALLATION.md for offline
wheelhouse instructions and platform verification boundaries.

## Local browser app and model registry

Launch the localhost-only browser interface with senses-hearing-local. It includes
consent-gated recording, backend/language selection, session browsing, search,
JSONL export and deletion. The local model registry requires pinned revisions,
licenses, provenance and caller-supplied SHA-256 checksums; it rejects pickle
artifacts and never downloads models. See docs/LOCAL_APP_AND_MODELS.md.

## Real model acceptance

See [real model acceptance](docs/REAL_MODEL_ACCEPTANCE.md) for the offline inference command and report format. See [Prompt-Playbook-Pro integration](docs/PROMPT_PLAYBOOK_INTEGRATION.md) for the reusable engineering prompts. Model artifacts are not bundled; no capability is accepted without local model provenance, hashes and actual inference evidence.

## Optional MiniCPM-o 5.5 backend

MiniCPM-o 5.5 is an optional audio-understanding backend; it does not replace
Faster-Whisper, anonymous speaker diarization or the independent acoustic
classifier. The Linux reference build uses the pinned OpenBMB
`llama.cpp-omni` source and a small C++ API wrapper. The build fetches runtime
source only; it does not download model weights.

    bash scripts/build_minicpm_o_runtime.sh

The runtime build is recorded beside the binary with its source commit and
binary SHA-256. One-shot audio understanding is implemented as the initial
capability. Streaming/full-duplex is not exposed or claimed.

    python -m senses_hearing.acceptance \
      --model-type minicpm-o \
      --model-name minicpm-o-5.5 \
      --runtime "$HOME/.cache/senses-hearing/minicpm-o-5.5/build/bin/senses-hearing-omni-cli" \
      --audio corpus/sample.wav \
      --offline

The initial adapter accepts uncompressed mono 16 kHz PCM16 WAV. Strict offline
acceptance requires Linux `unshare -n` network isolation. All ten model
artifacts must be present and hash-verified, and license review must be
explicitly approved before model loading. The committed manifest currently
remains `REVIEW_REQUIRED`; model weights are not bundled and real inference
has not been accepted. See docs/MINICPM-O-5.5-INTEGRATION.md for the current
execution evidence and blockers.
