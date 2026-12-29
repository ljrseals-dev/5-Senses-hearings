# senses_hearing (add-on for 5-Senses)

Stores transcripts locally and recalls them by keyword. Adds files only.

    python -m senses_hearing memory.db listen < segments.jsonl
    python -m senses_hearing memory.db recall north gate
    python -m senses_hearing memory.db forget SESSION

## Own recognizer (needs numpy)

    python -m senses_hearing.asr train words.json gate gate1.wav gate2.wav gate3.wav
    python -m senses_hearing.asr hear words.json memory.db recording.wav

Trained words only, your voice, short pauses between words. WAV input, no live microphone yet.
Tested on synthetic tones, not real speech. The 6.0 rejection limit is an untuned guess.

## Consent
Tell people before recording them. The database is not encrypted.
