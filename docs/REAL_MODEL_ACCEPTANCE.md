# Real model acceptance

Run actual inference against one local mono 16 kHz PCM16 WAV file after staging and registering the model with ModelRegistry.

Whisper:
    python -m senses_hearing.acceptance --model-type whisper --model-name whisper-small-ct2 --registry models --audio corpus/sample.wav --reference corpus/sample.txt

Speaker:
    python -m senses_hearing.acceptance --model-type speaker --model-name speaker-onnx-v1 --artifact embedding.onnx --registry models --audio corpus/consented-speaker.wav

Acoustic:
    python -m senses_hearing.acceptance --model-type acoustic --model-name audio-events-v1 --registry models --audio corpus/events.wav

The command verifies the registered manifest and all file hashes before inference. It writes timestamped JSON and Markdown reports. The exit code is nonzero on manifest, dependency or inference failure. A completed inference is PASSED_WITH_LIMITATIONS, not a general accuracy or release claim.

Only public-domain, appropriately licensed or explicitly consented audio is permitted. Do not commit private recordings or biometric embeddings. Speaker enrollment is not performed by this command.

Whisper reports transcript, language, segments and optional whitespace-token WER/CER. Speaker reports embedding dimension, norm and anonymous diarization; similarity is not identity. Acoustic reports event labels and scores; labels do not establish exact physical sources.

The harness records wall-clock duration and runtime environment but does not measure peak memory, define validated quality thresholds, supply a benchmark corpus or independently prove network isolation. Framework offline flags and local paths are used; strict offline evidence requires an OS/container network-denied run.

No model is bundled or accepted by this change. Model-specific status remains NOT_RUN until approved artifacts, immutable revision, license, hashes and eligible audio are available.
