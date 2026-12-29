"""From-scratch small-vocabulary recognizer: MFCC features + dynamic time warping.

Speaker-dependent: teach it each word from your own 16 kHz mono 16-bit WAV files.
"""
import json, sys, wave
import numpy as np
from . import HearingMemory

SR, FRAME, HOP, NFFT = 16000, 400, 160, 512


def read_wav(path):
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError("need 16 kHz mono 16-bit WAV")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768


def utterances(x, threshold=0.01, gap=30, shortest=15):
    """Yield (first, last) sample positions of speech, split at 300 ms of quiet."""
    loud = [np.sqrt(np.mean(x[i:i + HOP] ** 2)) > threshold for i in range(0, len(x), HOP)]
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
    return np.array([np.maximum(0, np.minimum((k - a) / max(c - a, 1), (e - k) / max(e - c, 1)))
                     for a, c, e in zip(b, b[1:], b[2:])])


BANK = _filters()
DCT = np.cos(np.pi * np.outer(np.arange(13), np.arange(26) + 0.5) / 26)


def mfcc(x):
    if len(x) < FRAME:
        raise ValueError("audio too short")
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP] * np.hamming(FRAME)
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2 / NFFT
    c = np.log(np.maximum(power @ BANK.T, 1e-10)) @ DCT.T
    return c - c.mean(axis=0)


def dtw(a, b):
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
    """templates: list of (word, features). Returns None when nothing is close."""
    feats = mfcc(x)
    distance, word = min((dtw(feats, t), w) for w, t in templates)
    return word if distance <= reject else None


def load(path):
    with open(path) as f:
        return [(w, np.array(t)) for w, t in json.load(f)]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 4 and argv[0] == "train":
        _, model, word, *files = argv
        try:
            templates = load(model)
        except FileNotFoundError:
            templates = []
        templates += [(word, features(read_wav(f))) for f in files]
        with open(model, "w") as f:
            json.dump([(w, t.tolist()) for w, t in templates], f)
        return 0
    if len(argv) in (4, 5) and argv[0] == "hear":
        _, model, database, audio = argv[:4]
        reject = float(argv[4]) if len(argv) == 5 else 6.0
        templates, x, memory = load(model), read_wav(audio), HearingMemory(database)
        for a, b in utterances(x):
            word = recognize(x[a:b], templates, reject)
            if word:
                seg = {"start": a / SR, "end": b / SR, "text": word}
                memory.add(seg, audio)
                print(json.dumps(seg))
        return 0
    print("usage: asr train MODEL WORD WAV... | asr hear MODEL DB WAV [REJECT]", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main())
