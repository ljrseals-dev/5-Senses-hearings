"""Optional local-only acoustic event classification, separate from speech ASR."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .recognition import read_pcm16_wav


def acoustic_category(label: str) -> str:
    """Map a model label to a broad, conservative acoustic category."""
    value = str(label).strip().lower()
    if not value:
        return "unknown"
    groups = {
        "speech": ("speech", "conversation", "talking", "voice", "narration"),
        "music": ("music", "song", "singing", "piano", "guitar", "instrument"),
        "alarms": ("alarm", "siren", "buzzer", "beep", "alert"),
        "mechanical_sounds": (
            "engine", "machine", "mechanical", "motor", "drill", "machinery",
            "power tool", "compressor",
        ),
        "animal_sounds": (
            "animal", "dog", "cat", "bird", "bark", "meow", "chirp", "insect",
            "horse", "frog",
        ),
        "background_noise": ("background noise", "static", "hiss", "silence", "white noise"),
    }
    for category, terms in groups.items():
        if any(term in value for term in terms):
            return category
    return "environmental_sounds"


class LocalAudioEventClassifier:
    """Load a local Transformers audio-classification model using safetensors only.

    Both processor and model are loaded with local_files_only=True and
    trust_remote_code=False. No network lookup or remote code execution is allowed.
    """

    name = "local-transformers-audio-classification"

    def __init__(self, model_path: str | Path, *, device: str = "cpu"):
        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise ValueError("audio classifier must be an existing local model directory")
        if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
            raise ValueError("local classifier requires config.json and model.safetensors")
        try:
            import torch
            from transformers import AutoModelForAudioClassification, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "install optional PyTorch and Transformers dependencies for acoustic classification"
            ) from exc
        self.model_path = path.resolve()
        self.device = device
        try:
            self.processor = AutoProcessor.from_pretrained(
                str(self.model_path), local_files_only=True, trust_remote_code=False
            )
            self.model = AutoModelForAudioClassification.from_pretrained(
                str(self.model_path), local_files_only=True,
                trust_remote_code=False, use_safetensors=True,
            )
            self.model.to(device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError("could not load the local acoustic classifier") from exc
        self.torch = torch

    def classify(self, samples: np.ndarray, *, sample_rate: int = 16000,
                 top_k: int = 3) -> list[dict[str, Any]]:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if sample_rate != 16000 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("classifier requires non-empty finite 16 kHz mono audio")
        if not isinstance(top_k, int) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be from 1 to 20")
        try:
            inputs = self.processor(audio, sampling_rate=sample_rate, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
                probabilities = self.torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        except Exception as exc:
            raise RuntimeError("local acoustic classification failed") from exc
        labels = self.model.config.id2label
        order = np.argsort(probabilities)[::-1][:top_k]
        results = []
        for index in order:
            label = labels.get(int(index), labels.get(str(int(index)), str(index)))
            score = float(probabilities[index])
            results.append({
                "label": str(label),
                "category": acoustic_category(str(label)),
                "score": score,
            })
        return results

    def classify_wav(self, path: str | Path, *, window_seconds: float = 2.0,
                     hop_seconds: float = 1.0, min_score: float = 0.35) -> list[dict]:
        if not math.isfinite(window_seconds) or window_seconds < 0.5:
            raise ValueError("window_seconds must be at least 0.5")
        if not math.isfinite(hop_seconds) or hop_seconds <= 0:
            raise ValueError("hop_seconds must be positive")
        if not math.isfinite(min_score) or not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        audio = read_pcm16_wav(path)
        window = int(window_seconds * 16000)
        hop = int(hop_seconds * 16000)
        starts = [0] if len(audio) <= window else list(range(0, len(audio) - window + 1, hop))
        if len(audio) > window and starts[-1] != len(audio) - window:
            starts.append(len(audio) - window)
        events = []
        for first in starts:
            last = min(len(audio), first + window)
            if last - first < 8000:
                continue
            top = self.classify(audio[first:last], top_k=3)
            if not top:
                continue
            best = top[0]
            category = best["category"] if best["score"] >= min_score else "unknown"
            events.append({
                "start": first / 16000,
                "end": last / 16000,
                "category": category,
                "label": best["label"],
                "score": best["score"],
                "alternatives": top[1:],
                "source": self.name,
            })
        return events
