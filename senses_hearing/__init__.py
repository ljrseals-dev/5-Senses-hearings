"""Hearing memory for 5-Senses: stores transcript segments and recalls them.

Input is JSON lines: {"start": 0.0, "end": 1.2, "text": "...", "speaker": null}
No audio is stored and nothing is sent over a network.
"""
import json, math, sqlite3, sys, time


class HearingMemory:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS heard USING fts5("
                        "text, speaker UNINDEXED, session UNINDEXED, "
                        "start UNINDEXED, end UNINDEXED)")

    def add(self, segment, session):
        text = str(segment["text"]).strip()
        start, end = float(segment["start"]), float(segment["end"])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("bad timestamps")
        if not text:
            return False
        with self.db:
            self.db.execute("INSERT INTO heard VALUES (?,?,?,?,?)",
                            (text, segment.get("speaker"), session, start, end))
        return True

    def recall(self, query, limit=5):
        words = ['"%s"' % w.replace('"', '""') for w in query.split()]
        if not words:
            return []
        rows = self.db.execute(
            "SELECT session, start, end, speaker, text FROM heard "
            "WHERE heard MATCH ? ORDER BY rank LIMIT ?", (" ".join(words), limit))
        return [dict(zip(("session", "start", "end", "speaker", "text"), r)) for r in rows]

    def forget(self, session):
        with self.db:
            return self.db.execute("DELETE FROM heard WHERE session=?", (session,)).rowcount


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[1] not in ("listen", "recall", "forget"):
        print("usage: python -m senses_hearing DB listen|recall WORDS|forget SESSION", file=sys.stderr)
        return 64
    mem, cmd = HearingMemory(argv[0]), argv[1]
    if cmd == "listen":
        session = time.strftime("%Y%m%d-%H%M%S")
        for line in sys.stdin:
            try:
                mem.add(json.loads(line), session)
            except (ValueError, KeyError, TypeError) as e:
                print(f"skipped line: {e}", file=sys.stderr)
        print(session)
    elif cmd == "recall":
        for hit in mem.recall(" ".join(argv[2:])):
            print(json.dumps(hit))
    else:
        if len(argv) != 3:
            return 64
        print(mem.forget(argv[2]))
    return 0
