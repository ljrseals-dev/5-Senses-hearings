"""Command-line entry point for explicit local recognition and memory recall."""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid

from . import HearingMemory
from .recognition import create_backend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="senses-hearing-recognize")
    commands = parser.add_subparsers(dest="command", required=True)
    recognize = commands.add_parser("recognize", help="transcribe a local WAV file")
    recognize.add_argument("wav")
    recognize.add_argument("--backend", choices=("faster-whisper", "mfcc-dtw"),
                           default="faster-whisper")
    recognize.add_argument("--model", required=True,
                           help="local Whisper model directory or MFCC template JSON")
    recognize.add_argument("--database", default="memory.db")
    recognize.add_argument("--session", default=None)
    recognize.add_argument("--language", default=None,
                           help="two/three-letter language code; default auto-detect")
    recognize.add_argument("--device", default="cpu")
    recognize.add_argument("--compute-type", default="int8")
    recognize.add_argument("--reject", type=float, default=6.0)
    recall = commands.add_parser("recall", help="search local auditory memory")
    recall.add_argument("query", nargs="*")
    recall.add_argument("--database", default="memory.db")
    recall.add_argument("--session", default=None)
    recall.add_argument("--speaker", default=None)
    recall.add_argument("--limit", type=int, default=10)
    forget = commands.add_parser("forget", help="delete a complete memory session")
    forget.add_argument("session")
    forget.add_argument("--database", default="memory.db")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "recognize":
        options = {"model_path": args.model}
        if args.backend == "faster-whisper":
            options.update(device=args.device, compute_type=args.compute_type)
        else:
            options = {"model_path": args.model, "reject": args.reject}
        backend = create_backend(args.backend, **options)
        result = backend.transcribe(args.wav, **(
            {"language": args.language} if args.backend == "faster-whisper" else {}
        ))
        session = args.session or (
            time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        )
        memory = HearingMemory(args.database)
        try:
            for segment in result["segments"]:
                record = {
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"],
                    "transcript_kind": "recognized",
                    "language": result.get("language"),
                    "source": args.wav,
                    "provenance": {"backend": result["backend"]},
                }
                if "avg_logprob" in segment:
                    record["raw_confidence"] = segment["avg_logprob"]
                memory.add(record, session)
            print(json.dumps({"session": session, **result}, ensure_ascii=False))
        finally:
            memory.close()
        return 0
    memory = HearingMemory(args.database)
    try:
        if args.command == "recall":
            for hit in memory.recall(
                " ".join(args.query), args.limit, session=args.session,
                speaker=args.speaker,
            ):
                print(json.dumps(hit, ensure_ascii=False))
        else:
            print(memory.delete_session(args.session))
        return 0
    finally:
        memory.close()


if __name__ == "__main__":
    sys.exit(main())
