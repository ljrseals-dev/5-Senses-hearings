# MiniCPM-o 5.5 integration contract and implementation gates

**Work order:** `5SH-MINICPM-O55-INTEGRATION-001`  
**Status:** `WRITTEN — NOT COMPILED/RUN`  
**Implementation status:** `BLOCKED — EVIDENCE PROVIDED` for real model execution pending hardware, immutable artifact revision, runtime selection and local artifacts.

## 1. Repository reconciliation and dependency position

This work is stacked on the existing Hearings acceptance work, not on `main` directly:

- Hearings main observed: `2a7fe6fbd6c0a7293333c54781b7ea33da81ad71`.
- Existing Hearings PR #6 head: `9740792e03d1eb01e62855761e551e28c24f351b`.
- Existing Hearings PR #7 head: `8ba96ba6e6a9d71d498f0ee7231ddbcca70ae32c`; PR #7 is open/draft and based on PR #6's branch.
- Existing Hearings PRs #1–#7 are all open; do not assume their changes are on main.
- Companion Prompt-Playbook-Pro PR #1 is open/draft, with head `80b60ab220fd66c8a42bb0f95a51436b2e30b933`.

PR #7's current acceptance CLI supports Whisper, speaker and acoustic inference. Its model type parser does not yet include MiniCPM-o. Its registry supports explicit local staging, per-file hashes, quotas and path/symlink checks, but its safe suffix allowlist currently does not include `.gguf`; the registry must be extended deliberately with tests before GGUF registration is possible. The acceptance harness also does not currently measure peak memory or prove network isolation by itself.

## 2. Upstream facts observed

The official OpenBMB MiniCPM-o 5.5 model card and repository documentation currently describe:

- A 35B-A3B mixture-of-experts architecture.
- Official BF16, GGUF, AWQ and GPTQ model repositories.
- Transformers, llama.cpp-omni, vLLM-Omni and SGLang-Omni inference/deployment paths.
- Audio understanding and speech generation, with documented half-duplex and full-duplex interaction modes.
- Model weights and code are described as Apache-2.0.

The official Transformers example sets `trust_remote_code=True`. That is incompatible with a blanket "never execute downloaded model code" rule unless the exact source revision is statically reviewed, pinned, licensed and separately approved. Do not silently enable it. The GGUF path with llama.cpp-omni is a candidate for investigation, not yet an approved or locally verified runtime choice.

Official references:
- https://github.com/OpenBMB/MiniCPM-o
- https://huggingface.co/openbmb/MiniCPM-o-5_5
- https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf
- https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ
- https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ
- https://github.com/OpenBMB/CPM-o-Desktop

The Apache-2.0 statement is an upstream-reported license, not a completed per-file license audit for a pinned snapshot. No immutable model revision, downloaded artifact list, file size or SHA-256 has been accepted in this work order.

## 3. Architectural boundary

MiniCPM-o is an optional *audio understanding / conversational* backend. It must not replace:

- Faster-Whisper as the independent ASR backend.
- CAM++/ONNX speaker embeddings and anonymous diarization.
- The independent acoustic event classifier.
- SQLite's original recording and transcript evidence.
- Consent, retention, deletion and local model registry controls.

The internal adapter contract should eventually normalize:

- `describe_audio(local_audio, context, cancel_token) -> AudioUnderstandingResult`
- `answer_about_audio(recording_ref, question, segment_refs, cancel_token) -> GroundedAnswer`
- `stream_audio(chunks, cancel_token) -> AsyncIterator[AudioInteractionEvent]` only when the selected runtime demonstrably supports streaming.
- `close() -> None`

Normalized outputs must include model identity/revision, artifact manifest reference, runtime identity, source recording hash, audio time range, output kind (description/answer/transcript/audio), uncertainty, and source segment references. An audio description is never silently stored as an ASR transcript. Speaker labels remain anonymous unless the existing explicit enrollment flow independently authorizes a pseudonymous label.

This is a contract proposal, not an implemented or tested adapter.

## 4. Model manifest extension proposal

A MiniCPM-o manifest should extend the existing registry schema without weakening current fields:

- `schema_version`, `name`, immutable `revision`, `license`, `provenance`.
- `architecture`, `weight_format`, `quantization`, selected `runtime` and exact runtime revision.
- A complete `files` map: relative path, byte size and SHA-256 for every file.
- Hardware requirements, acquisition timestamp and acceptance-report reference.
- Explicit state: `REVIEW_REQUIRED`, `STAGED_UNVERIFIED`, `VERIFIED_INTEGRITY`, `ACCEPTED`, or `REJECTED`.

Integrity verification alone may only produce `VERIFIED_INTEGRITY`; only a real-model report can support `ACCEPTED`. License uncertainty remains `REVIEW_REQUIRED`. Do not store credentials or audio in the manifest.

GGUF must be added to the registry's safe format policy only after archive/parser and engine compatibility tests. Do not add `.pt`, `.pth`, pickle or arbitrary executable suffixes.

## 5. Acceptance CLI requirements

Extend the existing `python -m senses_hearing.acceptance` only after runtime adapter design and tests are complete. Target invocation:

```sh
python -m senses_hearing.acceptance \
  --model-type minicpm-o \
  --model-name minicpm-o-5.5 \
  --audio corpus/sample.wav \
  --offline
```

The command must verify the complete manifest and local paths, load the actual pinned model with the approved local engine, run real audio inference, and write raw output plus a JSON/Markdown report. The report must capture immutable model revision, every artifact hash, runtime revision, hardware, quantization, audio duration, load/inference duration, real-time factor where meaningful, peak memory where measurable, output type, output, errors, network-denial evidence and reproducibility details.

A mocked provider may be used in unit tests, but any mock path must be explicitly labeled and must never emit a real acceptance state. Failure, missing model, missing hardware, unsupported format or absent network-denial proof must not produce `PASSED`.

## 6. Required implementation sequence

1. Finish/verify the existing Hearings PR #6 → #7 dependency chain; do not merge automatically.
2. Use Linux as the reference implementation platform; keep platform-specific runtime/build concerns behind adapters and define an OS compatibility matrix. Resolve exact hardware and runtime feature requirements before selecting quantization.
3. Pin exact upstream source and model artifact revisions; complete license/provenance and file inventory.
4. Select one runtime based on demonstrated audio support and security review.
5. Extend registry schema and safe-format policy with adversarial tests.
6. Implement isolated adapter and deterministic output normalization.
7. Extend real-model acceptance with actual local inference.
8. Add speaker/acoustic cross-checks without replacing their specialist backends.
9. Add derived-record memory provenance and deletion/retention coverage.
10. Add UI selection and status only after acceptance and backend API are stable.
11. Evaluate duplex and GTCRN separately; do not imply either is included by a successful one-shot audio inference.
12. Run software CI and real-model acceptance independently.

## 7. Current blockers and explicit non-claims

- Platform target decision: Linux is the primary reference platform, while the adapter, runtime abstraction, packaging and acceptance interfaces must remain OS-agnostic. No specific Linux distribution, CPU/GPU, accelerator or memory configuration has been confirmed. Platform support must be recorded separately and only marked verified after platform-specific build and real-inference evidence.
- No model artifact has been downloaded or hashed in this work order.
- No immutable Hugging Face commit revision has been recorded.
- No local inference engine has been built or installed.
- No actual MiniCPM-o inference has been run.
- No audio output, WER/CER, semantic score, latency, memory or hardware compatibility result exists.
- No OS-level network-denial test has been executed.
- CPM-o Desktop's code-level audio pipeline, dependency licenses and GTCRN implementation still require static inspection at pinned commits.
- Apple Cider availability has not been independently confirmed; no orchestration claim is made.

## 8. Platform strategy

Linux is the reference development and acceptance platform. The implementation must avoid Linux-only assumptions in public adapter contracts, manifest schema, CLI semantics, model lifecycle, cancellation and result normalization. Keep OS-specific process isolation, network-denial, device discovery, filesystem permissions and packaging in platform modules. Use capability detection rather than OS-name checks wherever possible. Add platform-specific acceptance jobs only when suitable hardware and runners exist. macOS/Apple Silicon and Windows are compatibility targets, not supported claims until built and tested. Never infer cross-platform support from an upstream desktop application or model card.

## 9. Security and privacy invariants

- No remote model resolution, remote fallback, telemetry or audio upload.
- Model and audio paths must be local, regular files within approved roots; reject symlinks and traversal.
- Verify all file hashes before loading and after staging.
- Do not execute remote model code without source pinning, review, license review and explicit approval.
- No automatic speaker enrollment or identity inference from similarity.
- Preserve original audio and transcript evidence; derived summaries are separate records.
- Consent withdrawal and deletion must cover derived model outputs.
- Denied operations must have no side effects.
- A hash match is integrity evidence, not a trust judgment.

## 10. Completion evidence

This document and the companion Prompt-Playbook-Pro collection are documentation changes only. They are `WRITTEN — NOT COMPILED/RUN`. Real-model acceptance is `BLOCKED — EVIDENCE PROVIDED` until the listed hardware, immutable artifact, runtime, license and local inference prerequisites are supplied and verified.


## 11. CPM-o Desktop architecture and privacy findings (static documentation review)

The upstream Desktop documentation describes a supervised local Node process with HTTP/WebSocket clients, a foreground interaction bridge that streams audio (and optional video), a separate transcription path, and a background task model coordinated through an asynchronous message bus. Its MiniCPM-o wire dialect is identified as `semantic-v5`. This is useful protocol/architecture reference material; it is not a reason to import the desktop app or its task/agent subsystems into Hearings.

**Privacy warning:** CPM-o Desktop requires a configured voice-model WebSocket endpoint and a separate task-model endpoint. Its README explicitly states that audio goes to the configured voice endpoint and leaves the machine when that endpoint is remote. The task endpoint may be an OpenAI-compatible API. Therefore, CPM-o Desktop is not evidence of strict local-only behavior by default. Hearings must use a loopback/local endpoint or a separately proven in-process local runtime, reject remote endpoints in strict offline mode, and test network egress at the OS/container layer.

The Desktop docs' Apple Silicon quick-start says its Q4_K_M model download is approximately 23 GiB and recommends allowing about 50 GiB for conversion. This is an upstream deployment note, not a Hearings hardware acceptance result. Platform docs list Apple Silicon macOS as primary, Linux x86-64 with WebKitGTK/glibc requirements, and Windows x64 as experimental. Do not inherit desktop platform support as model-engine compatibility.

The upstream third-party inventory identifies GTCRN speech enhancement as an optional ONNX asset used with sherpa-onnx and provides an MIT license notice (copyright Rong Xiaobin, 2024). This is promising for a separately reviewed optional adapter, but the exact asset revision/hash, inference I/O contract, and paired ASR improvement remain unverified. Keep original audio immutable and evaluate before/after WER/CER and latency.

CPM-o Desktop itself is Apache-2.0, but its third-party inventory explicitly distinguishes project code from third-party assets/dependencies with separate licenses. Do not copy assets or dependencies based only on the repository's top-level Apache-2.0 license.

Additional upstream references:
- https://github.com/OpenBMB/CPM-o-Desktop/blob/main/docs/architecture.md
- https://github.com/OpenBMB/CPM-o-Desktop/blob/main/docs/multiplatform.md
- https://github.com/OpenBMB/CPM-o-Desktop/blob/main/THIRD-PARTY.md

These findings are static documentation review only; upstream source code has not been executed or imported.
