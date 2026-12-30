from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.prepare_minicpm_o_corpus import safe_relative_path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "tests" / "fixtures" / "minicpm_o"


def load_fixtures() -> list[dict]:
    items = []
    for path in sorted(FIXTURES_DIR.rglob("*.expected.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        item["fixture_id"] = path.name.removesuffix(".expected.json")
        items.append(item)
    return items


def output_kind_for_model(model_type: str) -> str:
    return {
        "whisper": "transcript",
        "minicpm-o": "audio_understanding_description",
        "speaker": "anonymous_speaker_clusters",
        "acoustic": "acoustic_events",
    }[model_type]


def compute_der_approx(reference_turns: list[dict], predicted_turns: list[dict], step_seconds: float = 0.02) -> float | None:
    if not reference_turns or not predicted_turns:
        return None
    ref_speakers = sorted({turn["speaker"] for turn in reference_turns})
    pred_speakers = sorted({turn["speaker"] for turn in predicted_turns})
    overlap = {pred: {ref: 0.0 for ref in ref_speakers} for pred in pred_speakers}
    end = max(max(float(t["end"]) for t in reference_turns), max(float(t["end"]) for t in predicted_turns))
    steps = int(end / step_seconds) + 1
    for index in range(steps):
        time_s = index * step_seconds
        refs = [t["speaker"] for t in reference_turns if float(t["start"]) <= time_s < float(t["end"])]
        preds = [t["speaker"] for t in predicted_turns if float(t["start"]) <= time_s < float(t["end"])]
        for pred in set(preds):
            for ref in set(refs):
                overlap[pred][ref] += step_seconds
    pairs = sorted(
        ((seconds, pred, ref) for pred, row in overlap.items() for ref, seconds in row.items()),
        reverse=True,
    )
    mapping = {}
    used_refs = set()
    for seconds, pred, ref in pairs:
        if seconds <= 0 or pred in mapping or ref in used_refs:
            continue
        mapping[pred] = ref
        used_refs.add(ref)

    total_error = 0
    total_reference_speaker_seconds = 0
    for index in range(steps):
        time_s = index * step_seconds
        refs = {t["speaker"] for t in reference_turns if float(t["start"]) <= time_s < float(t["end"])}
        preds = {mapping[p] for t in predicted_turns if float(t["start"]) <= time_s < float(t["end"]) for p in [t["speaker"]] if p in mapping}
        if not refs and not preds:
            continue
        total_reference_speaker_seconds += len(refs)
        correct = len(refs & preds)
        miss = max(0, len(refs) - len(preds))
        false_alarm = max(0, len(preds) - len(refs))
        confusion = max(0, min(len(refs), len(preds)) - correct)
        total_error += miss + false_alarm + confusion
    if total_reference_speaker_seconds == 0:
        return None
    return total_error / total_reference_speaker_seconds


def run_one(args, fixture: dict, audio_path: Path, output_dir: Path) -> dict:
    report_dir = output_dir / "raw-reports" / fixture["fixture_id"]
    report_dir.mkdir(parents=True, exist_ok=True)
    wrapper = ROOT / "scripts" / "run_network_denied.sh"
    command = [
        str(wrapper), "--", sys.executable, "-m", "senses_hearing.acceptance",
        "--model-type", args.model_type,
        "--model-name", args.model_name,
        "--registry", args.registry,
        "--audio", str(audio_path),
        "--offline",
        "--language", fixture.get("language", "en"),
        "--report-dir", str(report_dir),
    ]
    has_reference = bool(fixture.get("expected_text"))
    if args.model_type == "whisper" and has_reference:
        reference = output_dir / "references" / f"{fixture['fixture_id']}.txt"
        reference.parent.mkdir(parents=True, exist_ok=True)
        reference.write_text(fixture["expected_text"], encoding="utf-8")
        command.extend(["--reference", str(reference)])
    if args.model_type == "speaker":
        if not args.artifact:
            raise ValueError("--artifact is required for speaker acceptance")
        command.extend(["--artifact", args.artifact])
    if args.model_type == "minicpm-o":
        if args.manifest:
            command.extend(["--manifest", args.manifest])
        if args.runtime:
            command.extend(["--runtime", args.runtime])
        if args.runtime_build_manifest:
            command.extend(["--runtime-build-manifest", args.runtime_build_manifest])
        command.extend(["--timeout", str(args.timeout), "--context-size", str(args.context_size), "--gpu-layers", str(args.gpu_layers)])
    completed = subprocess.run(command, capture_output=True, text=True, check=False, cwd=ROOT)
    reports = sorted(report_dir.glob("acceptance-*.json"))
    report = json.loads(reports[-1].read_text(encoding="utf-8")) if reports else {
        "status": "FAILED", "error": "acceptance CLI did not write a JSON report",
        "stdout": completed.stdout[-4000:], "stderr": completed.stderr[-4000:],
    }
    result = {
        "fixture_id": fixture["fixture_id"],
        "audio_file": fixture.get("audio_file"),
        "language": fixture.get("language"),
        "model_type": args.model_type,
        "model_name": args.model_name,
        "output_kind": output_kind_for_model(args.model_type),
        "status": report.get("status", "FAILED"),
        "exit_code": completed.returncode,
        "metrics_applicable": args.model_type == "whisper" and has_reference,
        "metrics": report.get("metrics") if args.model_type == "whisper" and has_reference else None,
        "output": report.get("output"),
        "report_path": str(reports[-1]) if reports else None,
        "stderr": completed.stderr[-4000:] if completed.returncode else "",
    }
    if args.model_type == "speaker" and isinstance(report.get("output"), dict):
        result["der_approx"] = compute_der_approx(fixture.get("speaker_turns", []), report["output"].get("diarization", []))
    if args.model_type == "minicpm-o":
        result["wer_cer"] = None
        result["note"] = "Audio-understanding description is not a verified transcript; WER/CER is not applicable."
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real local acceptance across the pinned hearing corpus.")
    parser.add_argument("--model-type", choices=("whisper", "minicpm-o", "speaker", "acoustic"), required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--corpus-dir", default="data/minicpm-o-corpus")
    parser.add_argument("--output-dir", default="acceptance-reports/minicpm-o-corpus")
    parser.add_argument("--registry", default="models")
    parser.add_argument("--manifest")
    parser.add_argument("--runtime")
    parser.add_argument("--runtime-build-manifest")
    parser.add_argument("--artifact")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--include-synthetic", action="store_true")
    args = parser.parse_args(argv)

    corpus_dir = Path(args.corpus_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for fixture in load_fixtures():
        relative = safe_relative_path(fixture["audio_file"])
        audio_path = corpus_dir / relative
        if audio_path.is_symlink() or not audio_path.resolve().is_relative_to(corpus_dir):
            results.append({"fixture_id": fixture["fixture_id"], "status": "FAILED", "reason": "audio path symlink/escape rejected"})
            continue
        if not audio_path.is_file():
            results.append({
                "fixture_id": fixture["fixture_id"],
                "audio_file": fixture["audio_file"],
                "model_type": args.model_type,
                "model_name": args.model_name,
                "output_kind": output_kind_for_model(args.model_type),
                "status": "BLOCKED",
                "reason": "audio fixture is not acquired; run prepare_minicpm_o_corpus.py --download",
                "metrics": None,
            })
            continue
        results.append(run_one(args, fixture, audio_path, output_dir))

    if args.include_synthetic:
        acquisition = corpus_dir / "acquisition.json"
        if acquisition.is_file():
            metadata = json.loads(acquisition.read_text(encoding="utf-8"))
            for fixture in metadata.get("synthetic", []):
                relative = safe_relative_path(fixture["path"])
                audio_path = corpus_dir / relative
                if audio_path.is_symlink() or not audio_path.resolve().is_relative_to(corpus_dir):
                    results.append({"fixture_id": fixture["id"], "status": "FAILED", "reason": "synthetic audio path symlink/escape rejected"})
                    continue
                if not audio_path.is_file():
                    results.append({"fixture_id": fixture["id"], "status": "BLOCKED", "reason": "synthetic fixture missing"})
                    continue
                synthetic_fixture = {
                    "fixture_id": fixture["id"],
                    "audio_file": fixture["path"],
                    "language": "en",
                    "expected_text": "",
                    "speaker_turns": [],
                }
                results.append(run_one(args, synthetic_fixture, audio_path, output_dir))
        else:
            results.append({"fixture_id": "synthetic", "status": "BLOCKED", "reason": "acquisition.json missing; run corpus preparation with --augment-synthetic"})

    summary = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": args.model_type,
        "model_name": args.model_name,
        "results": results,
        "limitations": [
            "MiniCPM-o descriptions are not transcripts and never receive WER/CER.",
            "Speaker DER is an approximate interval metric; it is not a standards-certified diarization score.",
            "Missing audio or model artifacts produce BLOCKED/FAILED results, never a passing report.",
        ],
    }
    output_path = output_dir / "corpus-results.json"
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    passed = sum(item.get("status", "").startswith("PASSED") for item in results)
    blocked = sum(item.get("status") == "BLOCKED" for item in results)
    print(f"corpus_results={output_path}")
    print(f"fixtures={len(results)} passed={passed} blocked={blocked}")
    return 0 if results and blocked == 0 and passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
