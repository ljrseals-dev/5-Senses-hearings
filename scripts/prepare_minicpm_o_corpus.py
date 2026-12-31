from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import random
import sys
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "tests" / "fixtures" / "minicpm_o"
DATASET_REPO = "podscripter-project/test-fixtures"
DATASET_REVISION = "6e1c1eced6e68bb35b1f1d89c56478229201a2f7"
ALLOWED_LICENSES = {"CC-BY-4.0", "CC0-1.0", "public-domain"}
SAMPLE_RATE = 16000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"unsafe corpus audio path: {value!r}")
    return Path(*path.parts)


def load_fixtures() -> list[dict]:
    fixtures = []
    for metadata_path in sorted(FIXTURES_DIR.rglob("*.expected.json")):
        item = json.loads(metadata_path.read_text(encoding="utf-8"))
        required = ("language", "audio_file", "source", "source_url", "license",
                    "license_url", "attribution", "modifications", "duration_sec",
                    "expected_text", "speaker_turns", "expected_speaker_count", "thresholds")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"{metadata_path}: missing metadata fields {missing}")
        if item["license"] not in ALLOWED_LICENSES:
            raise ValueError(f"{metadata_path}: unapproved license {item['license']!r}")
        safe_relative_path(item["audio_file"])
        if not isinstance(item["expected_text"], str) or not item["expected_text"].strip():
            raise ValueError(f"{metadata_path}: expected_text must be non-empty")
        item["fixture_id"] = metadata_path.name.removesuffix(".expected.json")
        item["metadata_path"] = str(metadata_path.relative_to(ROOT))
        fixtures.append(item)
    if not fixtures:
        raise ValueError("no .expected.json corpus metadata files found")
    paths = [item["audio_file"] for item in fixtures]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate audio_file paths in corpus metadata")
    return fixtures


def safe_target_path(output_dir: Path, audio_file: str) -> Path:
    root = output_dir.resolve()
    relative = safe_relative_path(audio_file)
    current = root
    for part in relative.parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink directory rejected in corpus path: {current}")
        current.mkdir(exist_ok=True)
        if not current.resolve().is_relative_to(root):
            raise ValueError(f"corpus path escapes output directory: {audio_file}")
    target = current / relative.name
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError(f"symlink/path escape rejected in corpus target: {target}")
    return target


def download_fixture(audio_file: str, output_dir: Path) -> dict:
    relative = safe_relative_path(audio_file)
    target = safe_target_path(output_dir, audio_file)
    url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/{relative.as_posix()}"
    request = urllib.request.Request(url, headers={"User-Agent": "5-Senses-Hearings-Corpus/1.0"})
    temporary = target.with_suffix(target.suffix + ".part")
    if temporary.is_symlink():
        raise ValueError(f"symlink temporary file rejected: {temporary}")
    temporary.unlink(missing_ok=True)
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("xb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {"path": relative.as_posix(), "bytes": size, "sha256": digest.hexdigest(), "source_url": url}


def read_pcm16_wav(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path} must be 16 kHz mono PCM16 WAV")
        raw = wav.readframes(wav.getnframes())
    values = array.array("h")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return [value / 32768.0 for value in values]


def write_pcm16_wav(path: Path, samples: list[float], sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = array.array("h", (int(max(-1.0, min(1.0, x)) * 32767) for x in samples))
    if sys.byteorder != "little":
        values.byteswap()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(values.tobytes())


def rms(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def fit_length(samples: list[float], length: int) -> list[float]:
    if not samples:
        return [0.0] * length
    if len(samples) >= length:
        return samples[:length]
    repeats = (length + len(samples) - 1) // len(samples)
    return (samples * repeats)[:length]


def mix_at_snr(signal: list[float], noise: list[float], snr_db: float) -> list[float]:
    noise = fit_length(noise, len(signal))
    signal_rms = max(rms(signal), 1e-8)
    noise_rms = max(rms(noise), 1e-8)
    scale = signal_rms / (10 ** (snr_db / 20.0) * noise_rms)
    mixed = [s + n * scale for s, n in zip(signal, noise)]
    peak = max((abs(x) for x in mixed), default=1.0)
    if peak > 0.98:
        mixed = [x * (0.98 / peak) for x in mixed]
    return mixed


def synthetic_noise(length: int, seed: int, amplitude: float = 0.18) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.0, amplitude) for _ in range(length)]


def synthetic_music(length: int, seed: int = 42) -> list[float]:
    del seed
    notes = (220.0, 261.63, 329.63, 392.0, 329.63, 261.63)
    output = []
    for index in range(length):
        t = index / SAMPLE_RATE
        slot = t % 0.75
        frequency = notes[int(t / 0.75) % len(notes)]
        envelope = min(1.0, slot / 0.04, (0.75 - slot) / 0.08)
        value = 0.14 * envelope * (
            math.sin(2 * math.pi * frequency * t)
            + 0.25 * math.sin(4 * math.pi * frequency * t)
            + 0.10 * math.sin(6 * math.pi * frequency * t)
        )
        output.append(value)
    return output


def synthetic_rain(length: int, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    floor = synthetic_noise(length, seed, 0.045)
    for _ in range(max(1, length // 12000)):
        start = rng.randrange(length)
        amplitude = rng.uniform(0.15, 0.5)
        decay = rng.uniform(0.015, 0.08)
        for offset in range(min(int(0.18 * SAMPLE_RATE), length - start)):
            floor[start + offset] += amplitude * math.exp(-offset / (decay * SAMPLE_RATE)) * rng.uniform(-1, 1)
    peak = max((abs(x) for x in floor), default=1.0)
    return [x * min(1.0, 0.95 / max(peak, 1e-8)) for x in floor]


def generate_synthetic_assets(output_dir: Path, base_wav: Path, second_wav: Path | None = None, seed: int = 42) -> list[dict]:
    base = read_pcm16_wav(base_wav)
    length = len(base)
    music = synthetic_music(max(length, SAMPLE_RATE * 15), seed)
    noise = synthetic_noise(length, seed)
    rain = synthetic_rain(SAMPLE_RATE * 15, seed)
    assets = []

    def save(name: str, samples: list[float], kind: str, expected_category: str | None = None, **extra) -> None:
        path = output_dir / "synthetic" / name
        write_pcm16_wav(path, samples)
        entry = {
            "id": Path(name).stem,
            "path": str(path.relative_to(output_dir)),
            "kind": kind,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "expected_category": expected_category,
            "synthetic": True,
            **extra,
        }
        assets.append(entry)

    save("silence_10s.wav", [0.0] * (SAMPLE_RATE * 10), "digital_silence", "silence")
    save("white_noise_10s.wav", synthetic_noise(SAMPLE_RATE * 10, seed), "white_noise", "noise", seed=seed)
    save("synthetic_music_15s.wav", music[:SAMPLE_RATE * 15], "original_synthetic_music", "music", seed=seed)
    save("synthetic_rain_15s.wav", rain, "synthetic_environmental_rain", "environmental", seed=seed)
    save("speech_noise_snr10db.wav", mix_at_snr(base, noise, 10), "speech_noise_mix", None, source_audio=base_wav.name, snr_db=10, seed=seed)
    save("speech_noise_snr0db.wav", mix_at_snr(base, noise, 0), "speech_noise_mix", None, source_audio=base_wav.name, snr_db=0, seed=seed)
    music_mix = fit_length(music, length)
    save("speech_music_ambiguous.wav", mix_at_snr(base, music_mix, -3), "speech_music_mix", None, source_audio=base_wav.name, music_gain_db=-3, seed=seed)
    if second_wav and second_wav.is_file():
        second = fit_length(read_pcm16_wav(second_wav), length)
        save("overlapping_speech_ambiguous.wav", mix_at_snr(base, second, 0), "overlapping_speech_mix", None, source_audio=base_wav.name, second_source_audio=second_wav.name, seed=seed)
    return assets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acquire and verify the pinned real-audio corpus; never downloads model weights.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="download the pinned audio fixtures")
    mode.add_argument("--offline", action="store_true", help="verify local fixtures against acquisition.json without network")
    parser.add_argument("--output-dir", default="data/minicpm-o-corpus")
    parser.add_argument("--augment-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fixtures = load_fixtures()
    acquisition_path = output_dir / "acquisition.json"
    acquisition = {
        "schema_version": 1,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "license": "CC-BY-4.0",
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
        "synthetic": [],
    }

    if args.offline:
        if not acquisition_path.is_file():
            raise SystemExit(f"BLOCKED: {acquisition_path} is missing; run with --download on a network-enabled host")
        if acquisition_path.is_symlink():
            raise SystemExit("FAILED: acquisition.json must not be a symlink")
        prior = json.loads(acquisition_path.read_text(encoding="utf-8"))
        if prior.get("dataset_revision") != DATASET_REVISION:
            raise SystemExit("BLOCKED: acquisition record revision does not match the pinned dataset revision")
        for fixture in fixtures:
            rel = safe_relative_path(fixture["audio_file"])
            path = safe_target_path(output_dir, rel.as_posix())
            recorded = prior.get("files", {}).get(rel.as_posix())
            if not path.is_file() or path.is_symlink() or not recorded:
                raise SystemExit(f"BLOCKED: missing audio or acquisition record for {rel}")
            actual = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            if actual != {"bytes": recorded["bytes"], "sha256": recorded["sha256"]}:
                raise SystemExit(f"FAILED: audio hash/size mismatch for {rel}")
        if args.augment_synthetic:
            base = output_dir / "en" / "ami_en2001b_1993_2020.wav"
            second = output_dir / "en" / "fleurs_en_test_18066939864018796519.wav"
            prior["synthetic"] = generate_synthetic_assets(output_dir, base, second, args.seed)
            prior["synthetic_generated_utc"] = datetime.now(timezone.utc).isoformat()
            acquisition_path.write_text(json.dumps(prior, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
        print(f"VERIFIED_OFFLINE: {len(fixtures)} real-audio fixtures; revision={DATASET_REVISION}")
        print(f"synthetic_fixture_count={len(prior.get('synthetic', []))}")
        return 0

    for fixture in fixtures:
        result = download_fixture(fixture["audio_file"], output_dir)
        acquisition["files"][result["path"]] = result
        print(f"downloaded {result['path']} bytes={result['bytes']} sha256={result['sha256']}")

    if args.augment_synthetic:
        base = output_dir / "en" / "ami_en2001b_1993_2020.wav"
        second = output_dir / "en" / "fleurs_en_test_18066939864018796519.wav"
        acquisition["synthetic"] = generate_synthetic_assets(output_dir, base, second, args.seed)

    acquisition_path.write_text(json.dumps(acquisition, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ACQUISITION_MANIFEST={acquisition_path}")
    print(f"real_audio_fixture_count={len(fixtures)}")
    print(f"synthetic_fixture_count={len(acquisition['synthetic'])}")
    print("model_weights_downloaded=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
