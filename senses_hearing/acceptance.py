"""Real local model inference acceptance. Mocked tests cannot produce a pass."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def transcript_metrics(reference, hypothesis):
    import re

    norm = lambda value: " ".join(re.findall(r"\w+", value.lower()))
    reference_text, hypothesis_text = norm(reference), norm(hypothesis)
    reference_words, hypothesis_words = reference_text.split(), hypothesis_text.split()
    word_edits = _distance(reference_words, hypothesis_words)
    return {
        "wer": word_edits / max(1, len(reference_words)),
        "cer": _distance(list(reference_text), list(hypothesis_text)) / max(1, len(reference_text)),
        "reference_words": len(reference_words),
        "word_edits": word_edits,
    }


def _environment():
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            name: _version(name)
            for name in (
                "numpy", "faster-whisper", "ctranslate2",
                "onnxruntime", "torch", "transformers",
            )
        },
    }


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    started = time.perf_counter()

    network_isolation = None
    if args.offline and args.model_type != "minicpm-o":
        from .models.minicpm_o.adapter import _verify_network_isolation

        network_isolation = _verify_network_isolation()
        if network_isolation.get("status") != "VERIFIED":
            return {
                "schema_version": 1,
                "status": "BLOCKED",
                "model_type": args.model_type,
                "model_name": args.model_name,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "network_isolation": network_isolation,
                "error": "strict offline acceptance requires this process to run inside scripts/run_network_denied.sh",
                "limitations": ["No inference was run because OS-level network denial was not verified."],
            }

    if args.model_type == "minicpm-o":
        from .models.minicpm_o import MiniCPMOAdapter

        if args.model_name != "minicpm-o-5.5":
            raise ValueError("MiniCPM-o backend requires --model-name minicpm-o-5.5")
        manifest_path = args.manifest or (
            Path(args.registry) / args.model_name / "upstream-manifest.json"
        )
        adapter = MiniCPMOAdapter(
            manifest_path=manifest_path,
            runtime_path=args.runtime,
            runtime_build_manifest=args.runtime_build_manifest,
            timeout_seconds=args.timeout,
        )
        report = adapter.infer(
            args.audio,
            offline=args.offline,
            context_size=args.context_size,
            gpu_layers=args.gpu_layers,
        )
        report["configuration"] = vars(args)
        report["network_isolation"] = report.get("offline_verification")
        report["environment"] = _environment()
        report["duration_seconds"] = time.perf_counter() - started
        report["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        report["manifest"] = report.get("manifest_verification")
        report["output"] = report.get("actual_output")
        report["metrics"] = (
            {"real_time_factor": report["inference"].get("real_time_factor")}
            if report.get("inference") else None
        )
        return report

    from .model_registry import ModelRegistry

    registry = ModelRegistry(args.registry, max_bytes=args.max_registry_bytes)
    manifest = registry.verify(args.model_name)
    model_dir = registry.resolve(args.model_name)
    audio = Path(args.audio).expanduser().resolve(strict=True)
    if not audio.is_file():
        raise ValueError("audio must be a regular local file")

    metrics, limitations = None, [
        "One successful inference does not establish general accuracy.",
        "No quality threshold is asserted without a validated corpus.",
        "Peak memory is not measured by this harness.",
        "Offline status is not granted unless the current process is inside a verified network-denied namespace.",
    ]
    if args.model_type == "whisper":
        from .recognition import FasterWhisperBackend

        backend = FasterWhisperBackend(
            model_dir, device=args.device, compute_type=args.compute_type
        )
        result = backend.transcribe(
            audio, language=args.language, beam_size=args.beam_size,
            word_timestamps=True,
        )
        hypothesis = " ".join(segment["text"] for segment in result["segments"])
        result["hypothesis"] = hypothesis
        if args.reference:
            metrics = transcript_metrics(
                Path(args.reference).read_text(encoding="utf-8"), hypothesis
            )
    elif args.model_type == "speaker":
        from .speaker import OnnxSpeakerEmbedder, SpeakerDiarizer
        import numpy as np

        if not args.artifact:
            raise ValueError("--artifact must name the registered ONNX file")
        artifact = (model_dir / args.artifact).resolve(strict=True)
        if not artifact.is_relative_to(model_dir) or artifact.suffix.lower() != ".onnx":
            raise ValueError("speaker artifact must be ONNX inside the registered model directory")
        embedder = OnnxSpeakerEmbedder(artifact)
        vector = embedder.embed_wav(audio)
        result = {
            "embedding_dimension": int(vector.size),
            "embedding_l2_norm": float(np.linalg.norm(vector)),
            "diarization": SpeakerDiarizer(embedder).diarize_wav(audio),
            "identity_claim": False,
        }
        limitations.append("Speaker similarity and anonymous diarization are not verified identity.")
    else:
        from .acoustic import LocalAudioEventClassifier

        classifier = LocalAudioEventClassifier(model_dir, device=args.device)
        result = {"events": classifier.classify_wav(audio), "physical_source_claim": False}
        limitations.append("Acoustic labels do not prove the exact physical source.")

    return {
        "schema_version": 1,
        "status": "PASSED_WITH_LIMITATIONS",
        "model_type": args.model_type,
        "model_name": args.model_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": manifest,
        "audio": {"path": str(audio), "bytes": audio.stat().st_size},
        "configuration": vars(args),
        "environment": _environment(),
        "duration_seconds": time.perf_counter() - started,
        "metrics": metrics,
        "output": result,
        "network_isolation": network_isolation,
        "limitations": limitations,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run actual local model inference and write evidence reports."
    )
    parser.add_argument(
        "--model-type",
        choices=("whisper", "speaker", "acoustic", "minicpm-o"),
        required=True,
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--registry", default="models")
    parser.add_argument("--manifest")
    parser.add_argument("--runtime")
    parser.add_argument("--runtime-build-manifest")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-registry-bytes", type=int, default=20 * 1024**3)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--reference")
    parser.add_argument("--artifact")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--language")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--report-dir", default="acceptance-reports")
    args = parser.parse_args(argv)

    try:
        report = run(args)
    except Exception as exc:
        report = {
            "schema_version": 1,
            "status": "FAILED",
            "model_type": args.model_type,
            "model_name": args.model_name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "environment": {"python": sys.version, "platform": platform.platform()},
            "limitations": ["Inference did not complete; no model acceptance is granted."],
        }

    output_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    json_path = output_dir / f"acceptance-{stamp}.json"
    markdown_path = output_dir / f"acceptance-{stamp}.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Real model acceptance",
        "",
        f"Status: {report['status']}",
        f"Model: {report['model_name']}",
        f"Capability: {report['model_type']}",
        "",
        "## Evidence",
        "",
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True),
    ]
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("status=" + report["status"])
    print("json_report=" + str(json_path))
    print("markdown_report=" + str(markdown_path))
    return 0 if report["status"] in ("PASSED", "PASSED_WITH_LIMITATIONS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
