# senses_hearing (add-on for 5-Senses)

Stores transcripts locally and recalls them by keyword. Adds files only.

    python -m senses_hearing memory.db listen < segments.jsonl
    python -m senses_hearing memory.db recall north gate
    python -m senses_hearing memory.db forget SESSION

## Status
The microphone-to-text bridge to [tinyasr](https://github.com/dkaraush/tinyasr) is NOT built.
It needs to print one JSON line per segment: {"start":0.0,"end":1.2,"text":"..."}

## License and consent
tinyasr and its models are GPL-3.0-or-later. Check how that affects 5-Senses before
linking it or distributing them together. Tell people before recording them.
The database is not encrypted.
