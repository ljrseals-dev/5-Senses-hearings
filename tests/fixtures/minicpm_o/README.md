# MiniCPM-o 5.5 real-audio acceptance corpus

This is a reproducible, attribution-preserving corpus definition for 5-Senses Hearings. It reuses 26 real speech fixtures from the pinned public dataset `podscripter-project/test-fixtures` and the accompanying reference metadata from `algernon725/podscripter`. Audio is not committed to Git; it is acquired explicitly into a local data directory.

## Pinned sources

- Audio dataset: `podscripter-project/test-fixtures`, revision `6e1c1eced6e68bb35b1f1d89c56478229201a2f7`.
- Reference metadata: `algernon725/podscripter`, commit `45036fcc6ee2b31e8240b712be92c987b781db0a`.
- Aggregate license: CC-BY-4.0. Per-fixture source, attribution, modifications and license are retained in each `.expected.json`.
- 26 fixtures across English, Spanish and French; includes AMI spontaneous conversation, FLEURS short utterances, LibriSpeech and MLS long-form speech, and two-speaker recordings.

## Acquire audio explicitly

```bash
python scripts/prepare_minicpm_o_corpus.py --download --output-dir data/minicpm-o-corpus --augment-synthetic
python scripts/prepare_minicpm_o_corpus.py --offline --output-dir data/minicpm-o-corpus
```

The downloader contacts only the pinned Hugging Face dataset revision. It does not download model weights, execute dataset code, or run automatically in ordinary CI. It writes `acquisition.json` with the actual byte size and SHA-256 for every acquired audio file. Subsequent `--offline` verification fails if a file is missing or its hash changes.

## Run acceptance

Whisper transcript comparison (WER/CER are applicable here):

```bash
python scripts/run_minicpm_o_corpus.py --model-type whisper --model-name <registered-whisper-model> --corpus-dir data/minicpm-o-corpus --output-dir acceptance-reports/corpus-whisper --registry models
```

MiniCPM-o audio understanding:

```bash
python scripts/run_minicpm_o_corpus.py --model-type minicpm-o --model-name minicpm-o-5.5 --corpus-dir data/minicpm-o-corpus --output-dir acceptance-reports/corpus-minicpm --registry models --manifest models/minicpm-o-5.5/upstream-manifest.json --runtime /path/to/senses-hearing-omni-cli --runtime-build-manifest /path/to/runtime-build.json
```

The Whisper model name must already exist in the local model registry; do not use an unregistered display name. The MiniCPM-o command requires the compiled wrapper and build sidecar extracted from the pinned runtime CI artifact. The runner records each raw acceptance report and output. MiniCPM-o descriptions are labeled `audio_understanding_description`; they are not transcripts and WER/CER is never computed for them. Whisper outputs are labeled `transcript` and compared only against the verbatim reference text. Speaker DER is reported as an explicitly approximate interval metric, not a production diarization score.

## Synthetic stress fixtures

`--augment-synthetic` creates deterministic digital silence, white noise, original synthetic music, rain-like noise, speech/noise mixes at 10 dB and 0 dB SNR, a speech/music mix and an overlapping-speech mix. These are labeled synthetic and are not misrepresented as natural environmental recordings.

Natural environmental/music/noise samples from MUSAN (CC-BY-4.0) are listed as a supplemental source but are not acquired in this work order; its approximately 10.3 GiB archive is too large to co-locate with the 22.97 GiB MiniCPM-o artifact set on the currently available 30 GiB free-disk environment. Add natural recordings only after storage provisioning and per-file provenance review.

## Evidence limits

No corpus audio was downloaded in the current execution environment: DNS resolution for `huggingface.co` failed (`curl: (6) Could not resolve host: huggingface.co`). The pinned metadata and downloader are written; actual audio acquisition, SHA-256 capture and model inference remain `NOT RUN`. This is not a passing real-model acceptance report.


## Strict offline process isolation

The corpus runner launches each acceptance process through `scripts/run_network_denied.sh`. On Linux this uses `unshare --net` (or an unprivileged user/network namespace) and fails closed if namespace creation is unavailable. The acceptance process verifies its *own current namespace* has only loopback, no default IPv4/IPv6 route, and failed external TCP/DNS probes. Setting Hugging Face offline environment variables alone is not treated as network denial.

To run the local application with MiniCPM-o enabled, launch the whole application inside the same wrapper:

```bash
scripts/run_network_denied.sh -- python -m senses_hearing.local_app
```

Running the app outside the isolated namespace leaves Whisper available, but MiniCPM-o reports `BLOCKED` and does not infer. Linux is the reference proof provider; other operating systems remain unsupported for strict network-denial acceptance until a platform-specific provider is implemented and tested.
