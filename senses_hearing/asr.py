"""From-scratch small-vocabulary recognizer: MFCC features + dynamic time warping.

Speaker-dependent: teach it each word from your own 16 kHz mono 16-bit WAV files.
This is a constrained vocabulary recognizer, not general-purpose speech-to-text.
"""
import json
import math
import sys
import wave

import numpy as np
from . import HearingMemory

SR, FRAME, HOP, NFFT = 16000, 400, 160, 512
FEATURE_COUNT = 13


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError("need 16 kHz mono 16-bit WAV")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768


def utterances(x, threshold=0.01, gap=30, shortest=15):
    """Yield speech sample ranges, split at 300 ms of quiet."""
    if not np.isfinite(x).all():
        raise ValueError("audio contains non-finite samples")
    if threshold < 0 or gap < 1 or shortest < 1:
        raise ValueError("invalid voice activity detection settings")
    loud = [
        np.sqrt(np.mean(x[i:i + HOP] ** 2)) > threshold
        for i in range(0, len(x), HOP)
    ]
    start = last = None
    for i, on in enumerate(loud + [False] * gap):
        if on:
            start = i if start is None else start
            last = i
        elif start is not None and i - last >= gap:
            if last - start + 1 >= shortest:
                yield start * HOP, min(len(x), (last + 1) * HOP)
            start = None


def _filters(n=26):
    mel = np.linspace(0, 2595 * np.log10(1 + SR / 2 / 700), n + 2)
    b = np.floor((NFFT + 1) * 700 * (10 ** (mel / 2595) - 1) / SR).astype(int)
    k = np.arange(NFFT // 2 + 1)
    return np.array([
        np.maximum(
            0,
            np.minimum(
                (k - a) / max(c - a, 1),
                (e - k) / max(e - c, 1),
            ),
        )
        for a, c, e in zip(b, b[1:], b[2:])
    ])


BANK = _filters()
DCT = np.cos(np.pi * np.outer(np.arange(FEATURE_COUNT), np.arange(26) + 0.5) / 26)


def mfcc(x):
    if len(x) < FRAME:
        raise ValueError("audio too short")
    if not np.isfinite(x).all():
        raise ValueError("audio contains non-finite samples")
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP] * np.hamming(FRAME)
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2 / NFFT
    c = np.log(np.maximum(power @ BANK.T, 1e-10)) @ DCT.T
    return c - c.mean(axis=0)


def dtw(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("incompatible feature matrices")
    if not len(a) or not len(b):
        raise ValueError("feature matrices must not be empty")
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    prev = np.full(len(b) + 1, np.inf)
    prev[0] = 0
    for row in cost:
        cur = np.full(len(b) + 1, np.inf)
        for j, d in enumerate(row, 1):
            cur[j] = d + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[-1] / (len(a) + len(b))


def features(x):
    parts = list(utterances(x))
    if not parts:
        raise ValueError("no speech found")
    return mfcc(x[parts[0][0]:parts[-1][1]])


def recognize(x, templates, reject):
    """Return the nearest trained word, or None when it exceeds reject."""
    if not templates:
        raise ValueError("no vocabulary templates are available")
    if not math.isfinite(float(reject)) or reject < 0:
        raise ValueError("reject threshold must be a finite non-negative number")
    feats = mfcc(x)
    distance, word = min((dtw(feats, t), w) for w, t in templates)
    return word if distance <= reject else None


def load(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError("model must contain a list of word templates")
    templates = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("invalid word template entry")
        word, values = item
        if not isinstance(word, str) or not word.strip():
            raise ValueError("template word must be a non-empty string")
        feats = np.asarray(values, dtype=float)
        if feats.ndim != 2 or feats.shape[1] != FEATURE_COUNT or not len(feats):
            raise ValueError("template has an invalid feature shape")
        if not np.isfinite(feats).all():
            raise ValueError("template contains non-finite feature values")
        templates.append((word, feats))
    return templates


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 4 and argv[0] == "train":
        _, model, word, *files = argv
        if not word.strip():
            raise ValueError("word must not be empty")
        try:
            templates = load(model)
        except FileNotFoundError:
            templates = []
        templates += [(word, features(read_wav(f))) for f in files]
        tmp = str(model) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump([(w, t.tolist()) for w, t in templates], f)
        import os
        os.replace(tmp, model)
        return 0
    if len(argv) in (4, 5) and argv[0] == "hear":
        _, model, database, audio = argv[:4]
        reject = float(argv[4]) if len(argv) == 5 else 6.0
        templates, x, memory = load(model), read_wav(audio), HearingMemory(database)
        try:
            for a, b in utterances(x):
                word = recognize(x[a:b], templates, reject)
                if word:
                    seg = {"start": a / SR, "end": b / SR, "text": word}
                    memory.add(seg, audio)
                    print(json.dumps(seg))
        finally:
            memory.db.close()
        return 0
    print("usage: asr train MODEL WORD WAV... | asr hear MODEL DB WAV [REJECT]", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main())
