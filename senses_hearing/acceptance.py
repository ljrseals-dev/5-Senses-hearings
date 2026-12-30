"""Real local model inference acceptance. Mocked tests cannot produce a pass."""
from __future__ import annotations
import argparse, json, os, platform, sys, time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

def _version(name):
    try: return metadata.version(name)
    except metadata.PackageNotFoundError: return None

def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]

def transcript_metrics(reference, hypothesis):
    import re
    norm = lambda s: " ".join(re.findall(r"\\w+", s.lower()))
    r, h = norm(reference), norm(hypothesis)
    rw, hw = r.split(), h.split()
    return {"wer": _distance(rw, hw) / max(1, len(rw)),
            "cer": _distance(list(r), list(h)) / max(1, len(r)),
            "reference_words": len(rw), "word_edits": _distance(rw, hw)}

def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from .model_registry import ModelRegistry
    registry = ModelRegistry(args.registry, max_bytes=args.max_registry_bytes)
    manifest = registry.verify(args.model_name)
    model_dir = registry.resolve(args.model_name)
    audio = Path(args.audio).expanduser().resolve(strict=True)
    if not audio.is_file(): raise ValueError("audio must be a regular local file")
    started = time.perf_counter()
    metrics, limitations = None, [
        "One successful inference does not establish general accuracy.",
        "No quality threshold is asserted without a validated corpus.",
        "Peak memory is not measured by this harness.",
        "For strict offline proof, run under OS/container network denial.",
    ]
    if args.model_type == "whisper":
        from .recognition import FasterWhisperBackend
        backend = FasterWhisperBackend(model_dir, device=args.device, compute_type=args.compute_type)
        result = backend.transcribe(audio, language=args.language, beam_size=args.beam_size, word_timestamps=True)
        hypothesis = " ".join(s["text"] for s in result["segments"])
        result["hypothesis"] = hypothesis
        if args.reference:
            metrics = transcript_metrics(Path(args.reference).read_text(encoding="utf-8"), hypothesis)
    elif args.model_type == "speaker":
        from .speaker import OnnxSpeakerEmbedder, SpeakerDiarizer
        import numpy as np
        if not args.artifact: raise ValueError("--artifact must name the registered ONNX file")
        artifact = (model_dir / args.artifact).resolve(strict=True)
        if not artifact.is_relative_to(model_dir) or artifact.suffix.lower() != ".onnx":
            raise ValueError("speaker artifact must be ONNX inside the registered model directory")
        embedder = OnnxSpeakerEmbedder(artifact)
        vector = embedder.embed_wav(audio)
        result = {"embedding_dimension": int(vector.size),
                  "embedding_l2_norm": float(np.linalg.norm(vector)),
                  "diarization": SpeakerDiarizer(embedder).diarize_wav(audio),
                  "identity_claim": False}
        limitations.append("Speaker similarity and anonymous diarization are not verified identity.")
    else:
        from .acoustic import LocalAudioEventClassifier
        classifier = LocalAudioEventClassifier(model_dir, device=args.device)
        result = {"events": classifier.classify_wav(audio), "physical_source_claim": False}
        limitations.append("Acoustic labels do not prove the exact physical source.")
    return {"schema_version": 1, "status": "PASSED_WITH_LIMITATIONS",
            "model_type": args.model_type, "model_name": args.model_name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "manifest": manifest, "audio": {"path": str(audio), "bytes": audio.stat().st_size},
            "configuration": vars(args),
            "environment": {"python": sys.version, "platform": platform.platform(),
                "machine": platform.machine(), "packages": {n: _version(n) for n in
                ("numpy", "faster-whisper", "ctranslate2", "onnxruntime", "torch", "transformers")}},
            "duration_seconds": time.perf_counter() - started,
            "metrics": metrics, "output": result, "limitations": limitations}

def main(argv=None):
    p = argparse.ArgumentParser(description="Run actual local model inference and write evidence reports.")
    p.add_argument("--model-type", choices=("whisper", "speaker", "acoustic"), required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--registry", default="models")
    p.add_argument("--max-registry-bytes", type=int, default=20 * 1024**3)
    p.add_argument("--audio", required=True)
    p.add_argument("--reference")
    p.add_argument("--artifact")
    p.add_argument("--device", default="cpu")
    p.add_argument("--compute-type", default="int8")
    p.add_argument("--language")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--report-dir", default="acceptance-reports")
    args = p.parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:
        report = {"schema_version": 1, "status": "FAILED",
                  "model_type": args.model_type, "model_name": args.model_name,
                  "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "error_type": type(exc).__name__, "error": str(exc),
                  "environment": {"python": sys.version, "platform": platform.platform()},
                  "limitations": ["Inference did not complete; no model acceptance is granted."]}
    out = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jp, mp = out / ("acceptance-" + stamp + ".json"), out / ("acceptance-" + stamp + ".md")
    jp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    lines = ["# Real model acceptance", "", "Status: " + report["status"],
             "Model: " + report["model_name"], "Capability: " + report["model_type"],
             "", "## Evidence", "", "    " + json.dumps(report, ensure_ascii=False)]
    mp.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print("status=" + report["status"])
    print("json_report=" + str(jp))
    print("markdown_report=" + str(mp))
    return 0 if report["status"] in ("PASSED", "PASSED_WITH_LIMITATIONS") else 1

if __name__ == "__main__":
    raise SystemExit(main())
