# Real model acceptance

This harness runs actual local inference. A mocked provider, fake runtime, missing model, unverified runtime binary or failed network-isolation gate must never produce a passing acceptance report.

## Existing backends

Run actual inference against one local mono 16 kHz PCM16 WAV file after staging and registering the model with ModelRegistry.

Whisper:

```sh
python -m senses_hearing.acceptance --model-type whisper --model-name whisper-small-ct2 --registry models --audio corpus/sample.wav --reference corpus/sample.txt
```

Speaker:

```sh
python -m senses_hearing.acceptance --model-type speaker --model-name speaker-onnx-v1 --artifact embedding.onnx --registry models --audio corpus/consented-speaker.wav
```

Acoustic:

```sh
python -m senses_hearing.acceptance --model-type acoustic --model-name audio-events-v1 --registry models --audio corpus/events.wav
```

The command verifies the registered manifest and all file hashes before inference. It writes timestamped JSON and Markdown reports. The exit code is nonzero on manifest, dependency or inference failure. A completed inference is `PASSED_WITH_LIMITATIONS`, not a general accuracy or release claim.

## MiniCPM-o 5.5

Build the pinned Linux CPU runtime wrapper first:

```sh
bash scripts/build_minicpm_o_runtime.sh
```

This fetches and builds the immutable `OpenBMB/llama.cpp-omni` source revision from the existing manifest. It does not download model weights. The build creates the upstream `llama-omni-cli` and the Hearings C++ API wrapper `senses-hearing-omni-cli`, with a local build record containing source revision and binary SHA-256.

Run one-shot local audio understanding:

```sh
python -m senses_hearing.acceptance \
  --model-type minicpm-o \
  --model-name minicpm-o-5.5 \
  --runtime "$HOME/.cache/senses-hearing/minicpm-o-5.5/build/bin/senses-hearing-omni-cli" \
  --audio corpus/sample.wav \
  --offline
```

Optional arguments:
- `--manifest PATH`: upstream manifest; defaults to `models/minicpm-o-5.5/upstream-manifest.json`.
- `--runtime-build-manifest PATH`: build sidecar; defaults to the sidecar beside the runtime binary.
- `--timeout SECONDS`: runtime timeout (default 3600).
- `--context-size N`: context size (default 4096).
- `--gpu-layers N`: offloaded GPU layers (default 0; CPU fallback).

The initial adapter accepts uncompressed mono 16 kHz PCM16 WAV only. It verifies the ten declared artifacts, exact sizes, GGUF magic and SHA-256 values; verifies the pinned runtime source checkout and binary hash; and requires `--offline` with a successful Linux `unshare -n` probe showing loopback-only networking and no default IPv4/IPv6 route. It does not download, import or execute code from the model directory and has no remote fallback.

The current manifest declares ten artifacts totaling 24,663,487,616 bytes (22.97 GiB), but records that local files are absent and hashes are not locally verified. Its upstream license declaration is Apache-2.0; Hearings' per-file/transitive review remains `REVIEW_REQUIRED`. The adapter will not load the model until the license state is explicitly approved. Consequently, the current command is expected to return `BLOCKED`, not pass.

The initial MiniCPM-o adapter is one-shot audio-only. It does not implement or claim streaming/full duplex, speaker identity, transcript verification, corpus-level WER/CER, or release readiness. Generated descriptions are labeled as audio-understanding responses and are not stored as verified transcripts.

## Evidence and limitations

Reports record model and runtime revisions, artifact hashes, hardware inventory, audio hash/duration, inference duration, real-time factor, measured process peak RSS where available, raw model output, offline verification, errors and reproducibility metadata. A single sample does not establish general accuracy.

Only public-domain, appropriately licensed or explicitly consented audio is permitted. Do not commit private recordings or biometric embeddings. Speaker enrollment is not performed by this command.

Whisper reports transcript, language, segments and optional whitespace-token WER/CER. Speaker reports embedding dimension, norm and anonymous diarization; similarity is not identity. Acoustic reports event labels and scores; labels do not establish exact physical sources.

Software CI and dedicated real-model acceptance are separate. Ordinary CI may build the pinned runtime source but must not silently download model weights. No model is bundled or accepted by this change. Do not mark the subsystem operational until real local inference, offline network denial, privacy/deletion, application integration, security falsification, packaging and mandatory CI all have reproducible evidence.
