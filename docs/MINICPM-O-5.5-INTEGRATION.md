# MiniCPM-o 5.5 — execution and acceptance record

**Work order:** `5SH-MINICPM-O55-EXECUTION-003`  
**Primary repository:** `ljrseals-dev/5-Senses-hearings`  
**Prompt engineering:** `ljrseals-dev/Prompt-Playbook-Pro`  
**Reference platform:** Linux  
**Architecture:** OS-agnostic adapter contract; platform-specific build and isolation modules  
**Current implementation classification:** `COMPILED — NOT FUNCTIONALLY VERIFIED`  
**Real-model acceptance:** `BLOCKED — EVIDENCE PROVIDED`

This document supersedes the earlier integration-contract snapshot where repository state, PR status, model revision and runtime selection were still unresolved. It records the actual execution findings without claiming a completed model run.

## 1. Current GitHub state

At initial reconciliation, Hearings `main` was `5797a0262f8e41dbb6ce27572a9f5b2d0469c2da`. PR #12 was subsequently merged by the repository owner. Current main is `46e2812450e48573e3ac6270189b694cc0c72a40`; its Git tree is identical to `806618ef8b51da8adacbc2f418c182af9aa6a389`. Two accidental direct-to-main updates were reverted without force-pushing: `0ca0d5604490171dce31973f6754da5814448c6d` was reverted by `806618ef8b51da8adacbc2f418c182af9aa6a389`; `6327c15772fe6376ac43da55d0edc020da68b4fa`, `31c53ee50ce48deaba5804c52d60039798ed22f1` and `88869014a036bca1314b6587824b49a02d2e2a75` were reverted by `46e2812450e48573e3ac6270189b694cc0c72a40`. The current main tree contains none of those feature-only changes.

PR #13 was merged into the stacked development branch after PR #12 had already merged. Its merge commit `e4ea9a4e5febe90538a4bc2aa0e1bef5780fba0c` is not an ancestor of current main. The runtime adapter and follow-up build fixes therefore still require a new PR against current main.

PR #7, #9 and #10 are now merged into `main`; PR #8's integration contract was incorporated into PR #7's development history. PR #12 also merged into `main` and consolidated the existing acceptance/manifest/registry work. PR #13's merge commit remains only in the stacked development history, not in current main. The PR #1 consent work had landed on `main`, but was absent from the earlier stacked integration branch. Server-side consent enforcement, Origin/Host checks, bounded request validation, no-store/nosniff headers, browser acknowledgement and discard/cancellation on consent withdrawal were restored in the current runtime/application PR stack.

- [PR #11](https://github.com/ljrseals-dev/5-Senses-hearings/pull/11) was closed as superseded; its branch is retained.
- [PR #12](https://github.com/ljrseals-dev/5-Senses-hearings/pull/12) merged to main after successful Python 3.11/3.12 CI run `52695883386`.
- PR #12 head at creation: `39f0d178c6e5b70f4bbe265e9e13672e34e1599f`.
- PR #12 GitHub Actions run `52695883386`: completed successfully for Python 3.11 and 3.12. Both jobs built the wheel/source archive, installed the wheel, checked installed package resources and ran the full test suite.
- The current runtime/adapter PR is [PR #23](https://github.com/ljrseals-dev/5-Senses-hearings/pull/23), branch `5sh/minicpm-o55-runtime-mainline-023`.
- GitHub branch-protection details were not readable by the integration (HTTP 403). Do not infer that mandatory checks are absent or satisfied from that failure.

Prompt-Playbook-Pro PR #2 is merged in its development history; its current execution update is [PR #3](https://github.com/ljrseals-dev/Prompt-Playbook-Pro/pull/3), still draft. No runtime dependency on Prompt-Playbook-Pro is introduced.

## 2. Immutable model and runtime records

The existing `models/minicpm-o-5.5/upstream-manifest.json` is preserved and used as the source of truth.

| Field | Pinned value |
|---|---|
| Model | MiniCPM-o 5.5 |
| Architecture | 35B-A3B mixture of experts |
| Model repository | `openbmb/MiniCPM-o-5_5-gguf` |
| Model revision | `409762fc4236f3ed9b1e32bbcd68522a6ca4817f` |
| Format | GGUF |
| Quantization | Q4_K_M language model; F16 modality components |
| Runtime | OpenBMB/llama.cpp-omni |
| Runtime revision | `151327f1755f0f63c5dd5e3b7ad1245d160ae09f` |
| Declared artifacts | 10 |
| Declared total | 24,663,487,616 bytes (22.97 GiB) |
| Upstream license declaration | Apache-2.0 |
| Hearings license review | `REVIEW_REQUIRED` |

The manifest lists exact file paths, sizes and SHA-256 values for all ten artifacts. Those are *expected* hashes, not local verification results. The manifest records `local_files_present=false`, `local_hashes_verified=false`, and `real_inference=NOT_RUN`. No model weights were downloaded in this execution.

The upstream model repository declares Apache-2.0. Hearings retains `REVIEW_REQUIRED` because per-file and transitive artifact review is incomplete. The adapter deliberately refuses to load the model until the manifest's license review status is explicitly approved. Hash integrity is not a trust or license judgment.

## 3. Pinned runtime source findings

Static inspection was performed against the exact runtime commit recorded in the manifest, not the upstream default branch.

The pinned source contains the O5 pipeline and `omni::OmniVersion::O5`. Its `omni-cli` parser includes an O5 mode and explicit audio-model path override. The runtime's path resolver otherwise contains MiniCPM-o 4.5 default filenames, so the 5.5 adapter must supply the explicit 5.5 audio model path.

The pinned `tools/omni/CMakeLists.txt` defines `llama-omni-cli` and `llama-omni-single-test-audio`. It does **not** define a `llama-omni-server` target at this revision. The README at the pinned revision still describes MiniCPM-o 4.5; that documentation is stale relative to the O5 implementation present in the source tree.

The upstream CLI sends generated text into the runtime context's text queue. With TTS disabled, the CLI does not provide a reliable standalone text result interface. To avoid enabling unrelated TTS dependencies just to recover text, Hearings adds a small C++ wrapper that:
1. links the pinned upstream `omni` library and `llama-common`;
2. initializes `OmniVersion::O5` in audio-only mode with TTS and vision disabled;
3. follows the upstream single-audio prefill convention (empty system-prompt prefill at index 0, user audio at index 1);
4. calls the real `stream_decode` API;
5. drains the generated text queue and writes the actual response to a result file.

This wrapper does not modify or vendor the upstream runtime source. It is a separate Hearings integration target.

## 4. Runtime build implementation

The Linux CPU reference build is implemented in:

- `runtime/CMakeLists.txt`
- `runtime/omni_text_cli.cpp`
- `scripts/build_minicpm_o_runtime.sh`
- `.github/workflows/offline-recognition.yml` (MiniCPM-specific runtime build job)

Build command:

```sh
bash scripts/build_minicpm_o_runtime.sh
```

The script clones the runtime source if absent, checks out the exact immutable commit, initializes pinned submodules, refuses to reset an existing wrong or dirty checkout, and builds the upstream `llama-omni-cli` plus the Hearings API wrapper with generic Linux CPU settings. It does not download model weights. It records the runtime source commit, binary SHA-256, build profile, compiler, CMake version and an unsigned local build record beside the wrapper binary.

The GitHub Actions workflow compiles both targets and runs CLI help checks without downloading model weights. The current build passed in run `52700543439` (PR #23); the earlier build issues and their fixes are recorded below:

1. The first configure/build attempt had no `llama-omni-cli` target because the upstream project is added as a subdirectory and `LLAMA_BUILD_COMMON` defaults to OFF when `LLAMA_STANDALONE=OFF`. The integration now explicitly enables both `LLAMA_BUILD_COMMON` and `LLAMA_BUILD_TOOLS`.
2. With those options enabled, run `52697730525` compiled GGML and began compiling llama, then failed at `src/llama-model-loader.cpp:517` with GCC's `duplicate explicit instantiation` error for `std::array<unsigned int, 512>`. The compiler explicitly suggested `-fpermissive`.

Two earlier CMake scoping attempts failed to apply the compiler option. Setting the source property in the parent before `add_subdirectory` did not affect the child target; a later root-directory scope also did not affect the `src` directory that adds the loader to the `llama` target. The final fix uses CMake's explicit `DIRECTORY "${LLAMA_OMNI_SOURCE_DIR}/src"` argument after `add_subdirectory`. The build script identifies GNU C++ from `CMakeCXXCompiler.cmake` and requires exactly one `src/llama-model-loader.cpp` entry in `compile_commands.json` with `-fpermissive`; the preflight printed `upstream_gcc_compatibility_flag=VERIFIED` in run `52700543439`. The flag is not applied to other upstream translation units or the Hearings wrapper. Upstream source remains unchanged. The duplicate-instantiation diagnostic was demoted only for that one translation unit; the pinned upstream source was not patched.

**Successful build evidence (run `52700543439`):**
- Ubuntu 24.04 Linux x86_64; GCC 13.3.0; CMake 3.31.6.
- Both `llama-omni-cli` and `senses-hearing-omni-cli` compiled.
- Both CLI `--help` commands executed successfully.
- The sidecar confirms runtime revision `151327f1755f0f63c5dd5e3b7ad1245d160ae09f` and `model_weights_downloaded=false`.
- GitHub Actions artifact `minicpm-o-5.5-linux-cpu-runtime`: ID `18220675766`, size 6,776,917 bytes, SHA-256 `e0a0d7e0189fed621ae27073443177d05b6e9933b9de6dff24ee12b969ce1b52`. Expires 2027-01-06.
- Classification: `COMPILED — NOT FUNCTIONALLY VERIFIED`; no model weights were present and no inference was run.

The build emitted upstream warnings, including an infinite-recursion warning in the unused `token2wav-impl.cpp` path and unused-variable warnings. The Hearings wrapper explicitly disables TTS and vision; the TTS path was not exercised. The upstream CLI help exposes `--o5`, but its examples and README still reference 4.5 model filenames. This version/documentation mismatch remains a review item.

The build record is intentionally marked `LOCAL_UNSIGNED_BUILD_RECORD`; it is not a signed provenance attestation. The adapter checks the binary hash and confirms that the referenced source checkout is clean and at the pinned commit.

## 5. Adapter and acceptance CLI implementation

The new package is `senses_hearing/models/minicpm_o/`:

- `manifest.py`: verifies exactly ten declared artifacts, file sizes, GGUF magic, SHA-256, approved source repositories, relative paths and symlink boundaries. It never downloads or executes model-directory code.
- `runtime.py`: verifies the pinned runtime revision, clean source checkout, local build sidecar and runtime binary SHA-256.
- `adapter.py`: local-only one-shot audio inference, timeout/cancellation, process resource sampling, hardware inventory, output normalization and evidence report assembly.
- `runtime/omni_text_cli.cpp`: direct C++ API wrapper for actual O5 audio inference and generated text retrieval.

The acceptance parser now recognizes `minicpm-o`. Intended invocation:

```sh
python -m senses_hearing.acceptance \
  --model-type minicpm-o \
  --model-name minicpm-o-5.5 \
  --audio corpus/sample.wav \
  --offline
```

After building the wrapper, pass `--runtime /path/to/senses-hearing-omni-cli` or set `SENSES_HEARING_MINICPM_O_RUNTIME`. The initial adapter accepts uncompressed mono 16 kHz PCM16 WAV only. Unsupported formats fail closed; resampling is not silently performed.

The adapter will not launch inference unless:
- all ten artifacts are present and match the pinned size and SHA-256;
- the model license state is explicitly `APPROVED`;
- the runtime binary matches its build record and pinned source checkout;
- strict offline mode is requested and OS-level network isolation is verified.

Mock/test mode returns `BLOCKED`; a mock runtime without the pinned source checkout cannot produce a passing acceptance report. Missing files, incomplete license review, missing runtime, bad hashes, unsupported audio and missing network-denial evidence do not produce a green result.

## 6. Strict offline behavior

The initial reference implementation uses Linux `unshare -n`. Before inference it starts a probe inside a new network namespace and requires:
- loopback to be the only network interface;
- no default IPv4 route;
- no default IPv6 route.

The inference process is launched inside a separate `unshare -n` network namespace. If `unshare` is unavailable or namespace creation is denied, acceptance is `BLOCKED`; environment variables alone are not treated as proof of network denial.

This Linux mechanism is platform-specific and isolated behind the adapter. Other operating systems require their own verified network-isolation implementation before they can claim strict offline acceptance.

## 7. Hardware assessment and current blockers

The available execution container was inspected:

| Resource | Observed |
|---|---|
| OS | Debian 13, Linux |
| CPU | AMD EPYC 9V74 |
| Available CPUs | 3 |
| RAM | 5.8 GiB |
| Swap | None |
| Disk | 30 GiB available |
| Python | 3.13.5 |
| GCC / Clang | 14.2 / 17 |
| CMake | 3.31.6 |
| NVIDIA GPU / CUDA | Not detected / unavailable |

The declared model artifact set alone is 22.97 GiB. This environment cannot credibly perform full-model inference or establish hardware compatibility. The remaining disk after storing the model would also leave little room for runtime build products and corpus data. No suitable larger environment was provisioned or authorized during this execution.

Current evidence state:

- Software consolidation PR #12: merged to main after Python 3.11/3.12 CI run `52695883386` succeeded. Independent review and branch-protection details were not verified.
- MiniCPM-o manifest and adapter code: `COMPILED — NOT FUNCTIONALLY VERIFIED`; software unit tests pass and the pinned runtime/wrapper compile.
- Pinned Linux runtime build: `TESTED — WITH RECORDED RESULTS` in run `52700543439`; both binaries and CLI help checks passed. Artifact ID `18220675766` records the output.
- Local model artifacts: absent; expected hashes are not actual hashes.
- Model license: `REVIEW_REQUIRED`.
- Real audio inference: `NOT RUN`.
- WER/CER and corpus comparison: `NOT RUN`.
- Peak model memory and latency: `NOT MEASURED`.
- OS-level network denial: implemented as a gate, but `NOT RUN` in this environment.
- Streaming/full duplex: `NOT IMPLEMENTED`; no streaming capability is claimed.
- SQLite MiniCPM output provenance, retention/deletion propagation and consent-withdrawal UI/tests: implemented in PR #24; Python 3.11/3.12 tests and dependent runtime build passed in run `52700298175`. Real MiniCPM app inference remains blocked by absent model artifacts/license approval.
- Application backend selector, installation/acceptance status, cancellation and privacy UI: implemented in PR #24; not yet functionally exercised with real model inference.
- Optional anonymous speaker clustering and acoustic event classification: implemented in PR #25; full Python 3.11/3.12 tests and dependent runtime build passed in run `52700981117`; artifact ID `18221060150`, SHA-256 `f887669cfa0626a9aaae806d1de64f1a710ac519f060468ce0e24286457f25ac`. No actual CAM++ or acoustic model files were supplied.
- Security falsification against a loaded real model: not run.
- Independent reviewer: not yet recorded.
- Apple Cider: availability was not established; no autonomous-agent execution is claimed.

The existing Whisper backend remains separate and its software CI passed in the consolidation workflow. MiniCPM-o is optional and must not prevent the application from running with Whisper alone.

## 8. Next release gates

The remaining work is implementation, not another design exercise:

1. Complete independent review and merge PR #23, #24 and #25 only after all required checks are green; do not merge merely because software CI and the runtime build pass.
2. Obtain an approved Linux host with adequate RAM, disk and optional accelerator capacity; the current 5.8 GiB RAM / 30 GiB free-disk environment cannot establish 35B-A3B model compatibility.
3. Complete per-file license review and explicitly approve or reject the model manifest.
4. Acquire the ten approved artifacts from the pinned upstream revision; record actual sizes and hashes.
5. Run genuine local audio inference under OS-level network denial; preserve output, runtime/build identity, hardware, memory, latency and RTF.
6. Build the multilingual/noisy/multi-speaker/environmental corpus and compare with Faster-Whisper, reference transcripts and the independent acoustic classifier. Compute WER/CER only for transcript outputs with valid references.
7. Run real CAM++-compatible speaker embeddings and acoustic classification with approved local model files; preserve anonymous labels and explicit enrollment consent. Evaluate GTCRN separately and measure preprocessing effects instead of assuming improvement.
8. Evaluate streaming/full-duplex only against a runtime API that is genuinely exercised with buffering, interruption, cancellation, backpressure, latency and concurrency tests.
9. Run the full security falsification, privacy/deletion, packaging and application acceptance suites; request independent review and confirm branch-protection requirements.

Do not mark the model accepted, the subsystem operational, or the release gate complete until real local inference and every required privacy, security, application and CI gate has reproducible evidence.

### Latest CI test finding

The full Python 3.11/3.12 suites in runs 52699148816 and 52699354948 failed only because the CMake ordering test matched the words "before add_subdirectory" in a comment. The assertion was corrected to target the actual command. Later, run `52700027761` passed both Python suites but caught the root-directory compiler option not reaching the upstream `src` directory. The current explicit `DIRECTORY "${LLAMA_OMNI_SOURCE_DIR}/src"` fix passed compile-command preflight and runtime build in run `52700543439`.

### Current mainline PRs and latest CI

- Runtime/adapter: PR #23 — https://github.com/ljrseals-dev/5-Senses-hearings/pull/23
- SQLite/privacy/application: PR #24 — https://github.com/ljrseals-dev/5-Senses-hearings/pull/24
- Speaker/acoustic integration: PR #25 — https://github.com/ljrseals-dev/5-Senses-hearings/pull/25
- PR #23 full Python 3.11/3.12 suites and Linux runtime build passed in run `52700543439`; artifact ID `18220675766`, SHA-256 `e0a0d7e0189fed621ae27073443177d05b6e9933b9de6dff24ee12b969ce1b52`.
- PR #24 full Python 3.11/3.12 suites and dependent runtime build passed in run `52700298175`.
- PR #25 full Python 3.11/3.12 suites and dependent runtime build passed in run `52700981117`; artifact ID `18221060150`, SHA-256 `f887669cfa0626a9aaae806d1de64f1a710ac519f060468ce0e24286457f25ac`.
- Prompt-Playbook-Pro execution update: PR #3 — https://github.com/ljrseals-dev/Prompt-Playbook-Pro/pull/3.
- Apple Cider was not available in the execution surface; GitHub repository/CI operations were used directly. No autonomous agents are claimed.

## Optional speaker and acoustic analysis

The repository already contains a local ONNX speaker embedder, anonymous sliding-window diarizer and explicit-consent speaker registry. The local app now exposes optional anonymous diarization when `SENSES_HEARING_SPEAKER_MODEL` points to a local regular `.onnx` file and `onnxruntime` is installed. A CAM++ ONNX export may be configured there, but the configured model architecture and embeddings must be validated by a real local run; no CAM++ weights are included or claimed.

The app aligns session-local `speaker_1`, `speaker_2`, etc. clusters to recognized segments by temporal overlap. Unmatched segments remain `unknown`. These labels are not identities. Automatic clustering does not enroll speakers. The separate `SpeakerRegistry` still requires explicit user-chosen labels and explicit enrollment consent.

Optional acoustic classification is enabled only when `SENSES_HEARING_ACOUSTIC_MODEL` points to a local directory containing `config.json` and `model.safetensors`, with local PyTorch/Transformers installed. It uses local-only loading, safetensors and `trust_remote_code=False`. Acoustic events are persisted as separate `inferred` memory records, never as verified transcripts.

No GTCRN or other noise reduction is applied by this integration. Acoustic classification is independent of ASR; preprocessing effects remain unmeasured until a separately controlled comparison is run. Neither speaker nor acoustic inference is claimed as tested with production model weights because no local model artifacts were supplied.


## Pinned multilingual audio corpus

[PR #26](https://github.com/ljrseals-dev/5-Senses-hearings/pull/26) adds the real-audio corpus metadata and local acquisition/benchmark runner.

- 26 reference fixtures are pinned to `podscripter-project/test-fixtures` revision `6e1c1eced6e68bb35b1f1d89c56478229201a2f7`; per-file metadata is copied from `algernon725/podscripter` commit `45036fcc6ee2b31e8240b712be92c987b781db0a`.
- The corpus covers English, Spanish and French; AMI conversational speech; FLEURS short utterances; long LibriSpeech/MLS recordings; and multi-speaker examples.
- Audio is not committed to Git. `scripts/prepare_minicpm_o_corpus.py --download` explicitly downloads the pinned audio files and records actual size/SHA-256; `--offline` verifies the acquired files. Ordinary CI does not download audio or model weights.
- Deterministic synthetic stress fixtures cover digital silence, white noise, original synthetic music, rain-like noise, speech/noise SNR mixes, speech/music and overlapping speech. They are explicitly labeled synthetic.
- Natural environmental/music/noise samples from MUSAN are supplemental and `NOT_ACQUIRED`; the approximately 10.3 GiB archive is deferred pending storage provisioning and per-file provenance review.
- `scripts/run_minicpm_o_corpus.py` preserves raw acceptance outputs. WER/CER applies only to Faster-Whisper transcript outputs with a valid reference. MiniCPM-o descriptions are not transcripts and never receive WER/CER. Speaker DER is labeled approximate.
- The current execution environment could not acquire the audio: DNS resolution for `huggingface.co` failed (`curl: (6) Could not resolve host: huggingface.co`). No audio SHA-256 acquisition records or real model inference are claimed.

Corpus metadata/downloader/runner code: `TESTED — WITH RECORDED RESULTS` in run `52703248231` (full Python 3.11/3.12 suites; 86 tests). The dependent Linux runtime build was still in progress at the latest check. Audio acquisition and real inference remain `BLOCKED` until a network-enabled host with suitable storage is available.
