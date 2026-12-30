# senses_hearing (add-on for 5-Senses)

Stores transcripts locally and recalls them by keyword. Adds files only.

    python -m senses_hearing memory.db listen < segments.jsonl
    python -m senses_hearing memory.db recall north gate
    python -m senses_hearing memory.db forget SESSION

## Own recognizer (needs numpy)

    python -m senses_hearing.asr train words.json gate gate1.wav gate2.wav gate3.wav
    python -m senses_hearing.asr hear words.json memory.db recording.wav

Trained words only, your voice, short pauses between words. 
Tested on synthetic tones, not real speech. The 6.0 rejection limit is an untuned guess.

## Consent
Tell people before recording them. The database is not encrypted.

## Live microphone (needs numpy; keeping audio also needs scipy)

    python -m senses_hearing.bridge

Open http://127.0.0.1:8080. Words, memory and audio are saved in the folder you run it from.
It records up to 29 seconds, then recognizes. It is not continuous streaming.
The codec in vendor/ is MIT licensed, copyright Lewis James Seals Jr.
