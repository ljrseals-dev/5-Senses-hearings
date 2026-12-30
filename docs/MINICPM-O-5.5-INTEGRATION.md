# MiniCPM-o 5.5 — execution and acceptance record

**Work order:** `5SH-MINICPM-O55-EXECUTION-003`  
**Primary repository:** `ljrseals-dev/5-Senses-hearings`  
**Prompt engineering:** `ljrseals-dev/Prompt-Playbook-Pro`  
**Reference platform:** Linux  
**Architecture:** OS-agnostic adapter contract; platform-specific build and isolation modules  
**Current implementation classification:** `WRITTEN — NOT COMPILED/RUN`  
**Real-model acceptance:** `BLOCKED — EVIDENCE PROVIDED`

This document supersedes the earlier integration-contract snapshot where repository state, PR status, model revision and runtime selection were still unresolved. It records the actual execution findings without claiming a completed model run.

## 1. Current GitHub state

At initial reconciliation, Hearings `main` was `5797a0262f8e41dbb6ce27572a9f5b2d0469c2da`. PR #12 was subsequently merged by the repository owner. Current main is `806618ef8b51da8adacbc2f418c182af9aa6a389` (including a revert commit that restores the pre-execution test file after an accidental direct-to-main update; the intended test changes remain only on the feature branch).

PR #13 was merged into the stacked development branch after PR #12 had already merged. Its merge commit `e4ea9a4e5febe90538a4bc2aa0e1bef5780fba0c` is not an ancestor of current main. The runtime adapter and follow-up build fixes therefore still require a new PR against current main.

The existing PR #7, #8, #9 and #10 work was merged into stacked development branches, not directly into `main`. The PR #1 consent work had landed on `main`, but was absent from the stacked integration branch. That security regression was restored on the integration branch: server-side consent enforcement, Origin/Host checks, bounded request validation, no-store/nosniff headers, browser acknowledgement, and discard/cancellation on consent withdrawal.

- [PR #11](https://github.com/ljrseals-dev/5-Senses-hearings/pull/11) was closed as superseded; its branch is retained.
- [PR #12](https://github.com/ljrseals-dev/5-Senses-hearings/pull/12) is the clean mainline consolidation, based directly on the reconciled `main` SHA. It remains draft pending independent review and required-check confirmation.
- PR #12 head at creation: `39f0d178c6e5b70f4bbe265e9e13672e34e1599f`.
- PR #12 GitHub Actions run `52695883386`: completed successfully for Python 3.11 and 3.12. Both jobs built the wheel/source archive, installed the wheel, checked installed package resources and ran the full test suite.
- The current runtime/adapter implementation branch is `5sh/minicpm-o55-runtime-adapter-006`; its code is written and a first build attempt was executed, but compilation has not succeeded.
- GitHub branch-protection details were not readable by the integration (HTTP 403). Do not infer that mandatory checks are absent or satisfied from that failure.

Prompt-Playbook-Pro PR #2 is merged in its development history. Prompt-Playbook-Pro PR #1 remains open/draft. No runtime dependency on Prompt-Playbook-Pro is introduced.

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
- `.github/workflows/minicpm-o-runtime-build.yml`

Build command:

```sh
bash scripts/build_minicpm_o_runtime.sh
```

The script clones the runtime source if absent, checks out the exact immutable commit, initializes pinned submodules, refuses to reset an existing wrong or dirty checkout, and builds the upstream `llama-omni-cli` plus the Hearings API wrapper with generic Linux CPU settings. It does not download model weights. It records the runtime source commit, binary SHA-256, build profile, compiler, CMake version and an unsigned local build record beside the wrapper binary.

The GitHub Actions workflow compiles both targets and runs CLI help checks without downloading model weights. Two build issues have been found so far:

1. The first configure/build attempt had no `llama-omni-cli` target because the upstream project is added as a subdirectory and `LLAMA_BUILD_COMMON` defaults to OFF when `LLAMA_STANDALONE=OFF`. The integration now explicitly enables both `LLAMA_BUILD_COMMON` and `LLAMA_BUILD_TOOLS`.
2. With those options enabled, run `52697730525` compiled GGML and began compiling llama, then failed at `src/llama-model-loader.cpp:517` with GCC's `duplicate explicit instantiation` error for `std::array<unsigned int, 512>`. The compiler explicitly suggested `-fpermissive`.

Two CMake scoping attempts failed to apply the compiler option. Setting the source property in the parent before `add_subdirectory` did not affect the child target; CI run `52699354955` still failed at the duplicate instantiation. The first compile-command preflight also silently skipped because the compiler ID was not present in the CMake cache key the script expected. The current fix uses CMake's explicit `DIRECTORY "${LLAMA_OMNI_SOURCE_DIR}"` argument after `add_subdirectory` to set the property in the upstream source directory itself. The build script now reads `CMakeCXXCompiler.cmake` to identify GNU C++, then requires exactly one `src/llama-model-loader.cpp` entry in `compile_commands.json` with `-fpermissive`; otherwise it exits before compilation. The flag is not applied to other upstream translation units or the Hearings wrapper. Upstream source remains unchanged. The corrected build has not yet completed, so runtime status remains `WRITTEN — NOT COMPILED/RUN`.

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
- MiniCPM-o manifest and adapter code: `WRITTEN — NOT COMPILED/RUN`.
- Pinned Linux runtime build: run `52697730525` failed because the source-file workaround was not yet in place; run `52698368744` confirmed the post-add_subdirectory property did not apply. The current inherited-scope fix and compile-command preflight are written; corrected build pending.
- Local model artifacts: absent; expected hashes are not actual hashes.
- Model license: `REVIEW_REQUIRED`.
- Real audio inference: `NOT RUN`.
- WER/CER and corpus comparison: `NOT RUN`.
- Peak model memory and latency: `NOT MEASURED`.
- OS-level network denial: implemented as a gate, but `NOT RUN` in this environment.
- Streaming/full duplex: `NOT IMPLEMENTED`; no streaming capability is claimed.
- SQLite MiniCPM output provenance, retention/deletion propagation and consent-withdrawal tests: not yet implemented.
- Application backend selector/progress/cancellation UI: not yet implemented.
- Security falsification against a loaded real model: not run.
- Independent reviewer: not yet recorded.
- Apple Cider: availability was not established; no autonomous-agent execution is claimed.

The existing Whisper backend remains separate and its software CI passed in the consolidation workflow. MiniCPM-o is optional and must not prevent the application from running with Whisper alone.

## 8. Next release gates

The remaining work is implementation, not another design exercise:

1. Complete and review the runtime build workflow; fix any actual compiler/linker failures.
2. Obtain an approved Linux host with adequate RAM, disk and optional accelerator capacity.
3. Complete per-file license review and explicitly approve or reject the model manifest.
4. Acquire the ten approved artifacts from the pinned upstream revision; record actual sizes and hashes.
5. Run the wrapper against real audio under verified network denial; preserve raw output, runtime/build identity, hardware, memory, latency and RTF.
6. Build the multilingual/noisy/multi-speaker/environmental corpus and compare with Faster-Whisper, reference transcripts and the independent acoustic classifier. Compute WER/CER only for transcript outputs with valid references.
7. Complete speaker uncertainty, anonymous clustering, consent, SQLite provenance, retention/deletion and application integration.
8. Evaluate streaming/full-duplex only against a runtime API that is genuinely exercised with buffering, interruption, cancellation, backpressure, latency and concurrency tests.
9. Run security falsification and packaging tests, request independent review, confirm mandatory CI policy and complete dependent PRs.

Do not mark the model accepted, the subsystem operational, or the release gate complete until real local inference and every required privacy, security, application and CI gate has reproducible evidence.

### Latest CI test finding

The full Python 3.11/3.12 suites in runs 52699148816 and 52699354948 executed 68 tests each and failed only in the new CMake ordering assertion. The CMake file did contain the source-property block before the actual command; the test's first substring search matched the words "before add_subdirectory" in a comment. The test now searches for the literal newline-prefixed command and asserts the explicit upstream DIRECTORY scope. This is a test assertion correction, not an additional application failure. The corrected full suite and runtime build still require a new run.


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


## Strict offline execution and security falsification

The earlier offline preflight only proved that a child `unshare -n` namespace could be created; it did not prove that the inference process itself ran inside that namespace. PR #27 corrects this: `_verify_network_isolation()` inspects the current process, requires loopback-only interfaces, rejects default IPv4/IPv6 routes, and requires external TCP and DNS probes to fail. `scripts/run_network_denied.sh` launches the entire acceptance or local-app process inside the network namespace and fails closed if `unshare` is unavailable or namespace creation is denied.

- `acceptance.py --offline` now returns `BLOCKED` for Whisper/speaker/acoustic if the current process is not isolated; MiniCPM-o performs the same check before runtime launch.
- The corpus runner uses the network-denial wrapper for each acceptance process.
- The local application serializes MiniCPM-o inference to one active request; a second concurrent request receives HTTP 429 before model inference or memory writes.
- Additional falsification tests verify namespace-state decisions, concurrent request rejection, database-corruption fail-closed behavior, and transactional rollback when session deletion fails.
- Existing tests continue to cover manifest hash corruption, malformed GGUF, missing artifacts, path traversal, symlink escape, unsafe pickle rejection, resource preflight, runtime failure, cancellation, consent withdrawal, enrollment authorization and inferred-output provenance.

These are code and test changes, not proof that real model inference succeeds. The current container has `/usr/bin/unshare`, but `unshare --net --fork -- true` failed with `unshare failed: Operation not permitted`; the wrapper therefore cannot establish network denial here. OS-level network-denial evidence during real inference and full adversarial model-loaded testing remain `BLOCKED` until a Linux host permits network namespaces and model artifacts are available.
