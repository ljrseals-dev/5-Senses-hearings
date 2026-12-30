# Speaker and acoustic intelligence

These capabilities are optional and local. They are deliberately separate from
speech-to-text and from each other.

## Anonymous speaker diarization

Speaker diarization consumes embeddings from a local ONNX model and produces
session-local labels such as speaker_1. It does not infer names or real-world
identity. The ONNX embedder accepts an explicit local .onnx path and uses
onnxruntime; it does not deserialize pickle files or download weights.

    from senses_hearing.speaker import OnnxSpeakerEmbedder, SpeakerDiarizer

    embedder = OnnxSpeakerEmbedder("/opt/models/speaker-embedding.onnx")
    diarizer = SpeakerDiarizer(embedder)
    anonymous_segments = diarizer.diarize_wav("recording-16khz-mono-pcm16.wav")

The current diarizer uses sliding windows and cosine-similarity clustering. Window
size, hop and threshold are configurable. Cosine similarities are raw diagnostics,
not calibrated probabilities. Overlapping speech, short turns, noise and domain
mismatch can reduce diarization quality. No diarization accuracy is claimed.

## Explicit speaker enrollment

SpeakerRegistry stores user-chosen labels and normalized embeddings in SQLite.
Enrollment requires explicit consent. Identification returns unknown when no
enrollment meets the configured threshold or the top-two margin is too small.

    import sqlite3
    from senses_hearing.speaker import SpeakerRegistry

    registry = SpeakerRegistry(sqlite3.connect("memory.db"))
    registry.enroll(
        "speaker-label-a",
        embedding_vector,
        explicit_consent=True,
    )
    result = registry.identify(embedding_vector, threshold=0.78, min_margin=0.05)

Labels are supplied by the user and are not assertions of a person's legal name
or identity. Enrollment vectors are biometric-like data: protect the database,
obtain consent, and remove profiles when no longer needed. No automatic identity
discovery is performed.

Install the optional ONNX runtime:

    python -m pip install -r requirements-speaker.txt

## Acoustic event classification

The acoustic classifier is separate from ASR. It uses a local Transformers audio
classification model and maps model labels into broad categories: speech, music,
alarms, mechanical sounds, animal sounds, background noise, environmental sounds
and unknown.

The model directory must contain config.json and model.safetensors. The processor
and model are loaded with local_files_only enabled, trust_remote_code disabled and
safetensors required. No model is downloaded automatically.

    from senses_hearing.acoustic import LocalAudioEventClassifier

    classifier = LocalAudioEventClassifier("/opt/models/audio-event-classifier")
    events = classifier.classify_wav(
        "recording-16khz-mono-pcm16.wav",
        window_seconds=2.0,
        hop_seconds=1.0,
    )

Each event contains start/end timestamps, category, model label, raw score and
alternative labels. The score is not a calibrated probability. Category mapping
is only as useful as the chosen model's label set. Do not infer an event that the
model did not classify, and do not claim accuracy without a licensed benchmark.

Install optional dependencies:

    python -m pip install -r requirements-acoustic.txt

Install and verify model files separately. Model provenance, license, revision and
SHA-256 verification are required operational controls but are not yet automated
by this milestone.
