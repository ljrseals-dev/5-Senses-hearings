# Offline speech recognition

## Backends

The project exposes two deliberately separate backends:

- **faster-whisper** is the general-purpose ASR backend. It supports multilingual
  transcription, automatic language identification, VAD filtering and optional
  word timestamps when a compatible model is installed locally.
- **mfcc-dtw** is the existing speaker-dependent, trained-vocabulary recognizer.
  It is a lightweight fallback for a small set of taught words, not general-purpose
  speech-to-text.

The recognition module does not call a cloud API.

## Install the optional runtime

Install the optional dependency in an environment with internet access or from a
prebuilt offline wheelhouse:

    python -m pip install -r requirements-whisper.txt

The runtime dependency is optional. The core project does not download or install
large model weights.

## Install a model explicitly

Obtain a CTranslate2/faster-whisper model from a source you have reviewed. Before
using it, record its source, revision, license and SHA-256 hashes in your deployment
inventory. Convert or obtain it in faster-whisper's expected directory format.
At minimum the directory must contain model.bin and config.json.

Do not pass a remote model name such as small. The backend accepts only an
existing local directory and refuses to resolve model identifiers, so model loading
does not trigger an implicit download.

## Python API

    from senses_hearing.recognition import create_backend

    recognizer = create_backend(
        "faster-whisper",
        model_path="/opt/models/whisper-small-ct2",
        device="cpu",
        compute_type="int8",
    )

    result = recognizer.transcribe(
        "recording-16khz-mono-pcm16.wav",
        language=None,       # automatic language identification
        vad_filter=True,
        word_timestamps=True,
    )
    print(result["language"], result["language_probability"])
    for segment in result["segments"]:
        print(segment["start"], segment["end"], segment["text"])

For an installed NVIDIA/CUDA runtime, callers may explicitly choose a compatible
device and compute type. CPU/int8 is the conservative default. Actual throughput,
memory use and language accuracy depend on the model, CPU/GPU, runtime build and
audio; no performance figures are claimed here.

The current WAV input contract is mono, 16 kHz, signed 16-bit PCM. Resampling and
channel mixing must be explicit upstream operations; the backend does not silently
alter source audio.

## Confidence and limitations

Segment avg_logprob, no_speech_prob, word probabilities and language probability
are raw runtime diagnostics. They are not calibrated confidence scores and must
not be presented as verified truth. Human corrections and confirmations must
remain separate from machine transcripts in the memory layer.

## Verification status

The automated tests use a fake faster-whisper runtime to verify local-only model
loading, input validation, output normalization and optional-dependency behavior.
They do not prove speech accuracy. No real-speech corpus benchmark or model-specific
accuracy, latency or memory measurement has been performed in this milestone.
