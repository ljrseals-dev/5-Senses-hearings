"""Auditory memory package and backward-compatible listen/recall/forget CLI."""
import json
import sys
import time

from .memory import HearingMemory


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[1] not in ("listen", "recall", "forget"):
        print(
            "usage: python -m senses_hearing DB listen|recall WORDS|forget SESSION",
            file=sys.stderr,
        )
        return 64
    mem, cmd = HearingMemory(argv[0]), argv[1]
    try:
        if cmd == "listen":
            session = time.strftime("%Y%m%d-%H%M%S")
            for line in sys.stdin:
                try:
                    mem.add(json.loads(line), session)
                except (ValueError, KeyError, TypeError) as error:
                    print(f"skipped line: {error}", file=sys.stderr)
            print(session)
        elif cmd == "recall":
            for hit in mem.recall(" ".join(argv[2:])):
                print(json.dumps(hit))
        else:
            if len(argv) != 3:
                return 64
            print(mem.forget(argv[2]))
        return 0
    finally:
        mem.close()


if __name__ == "__main__":
    sys.exit(main())
