"""Real local MiniCPM-o 5.5 inference through the pinned llama.cpp-omni C++ API.

No remote model resolution, weight download, remote fallback, or mocked provider
is implemented here. A verified local build and all ten approved artifacts are
required before the runtime process can be launched.
"""
from __future__ import annotations

import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

from .manifest import ManifestError, verify_manifest
from .runtime import RuntimeVerificationError, verify_runtime_build


def _has_symlink_component(path: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _hardware_inventory(storage_path: str | Path | None = None) -> dict:
    ram_bytes = None
    try:
        ram_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        pass
    memory = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="ascii").splitlines():
                key, _, value = line.partition(":")
                fields = value.strip().split()
                if key in {"MemAvailable", "SwapTotal", "SwapFree"} and fields:
                    memory[key.lower() + "_bytes"] = int(fields[0]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    location = Path(storage_path).expanduser() if storage_path else Path.cwd()
    while not location.exists() and location != location.parent:
        location = location.parent
    disk = {}
    try:
        usage = shutil.disk_usage(location)
        disk = {"disk_total_bytes": usage.total, "disk_used_bytes": usage.used, "disk_free_bytes": usage.free}
    except OSError:
        pass
    gpu = "not detected"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                gpu = result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            gpu = "nvidia-smi present; query failed"
    return {
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "ram_available_bytes": memory.get("memavailable_bytes"),
        "swap_total_bytes": memory.get("swaptotal_bytes"),
        "swap_free_bytes": memory.get("swapfree_bytes"),
        **disk,
        "gpu": gpu,
    }


def _audio_info(audio_path: str | Path) -> dict:
    source = Path(audio_path).expanduser()
    if _has_symlink_component(source):
        raise ValueError("audio path contains a symlink")
    if not source.is_file():
        raise ValueError("audio input is not a regular local file")
    source = source.resolve(strict=True)
    if source.suffix.lower() != ".wav":
        raise ValueError("initial MiniCPM-o adapter accepts WAV audio only")
    try:
        with wave.open(str(source), "rb") as audio:
            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frames = audio.getnframes()
            duration = frames / sample_rate if sample_rate else 0.0
            compression = audio.getcomptype()
    except (wave.Error, OSError) as exc:
        raise ValueError(f"invalid WAV input: {exc}") from exc
    if channels != 1 or sample_width != 2 or sample_rate != 16000 or compression != "NONE":
        raise ValueError("audio must be uncompressed mono 16 kHz PCM16 WAV for this initial adapter")
    if duration <= 0:
        raise ValueError("audio duration must be positive")
    return {
        "path": str(source),
        "sha256": _file_sha256(source),
        "duration_seconds": duration,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate_hz": sample_rate,
        "frames": frames,
        "format": "PCM16 WAV",
    }


def _file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_network_isolation() -> dict:
    if not sys.platform.startswith("linux"):
        return {"status": "BLOCKED", "reason": "strict offline acceptance currently requires Linux network namespaces"}
    unshare = shutil.which("unshare")
    if not unshare:
        return {"status": "BLOCKED", "reason": "unshare is unavailable; no OS-level network denial was established"}

    probe = r'''
import pathlib, socket, sys
names = {name for _, name in socket.if_nameindex()}
if names != {"lo"}:
    print("unexpected_interfaces=" + ",".join(sorted(names)), file=sys.stderr)
    raise SystemExit(2)
route = pathlib.Path("/proc/net/route")
if not route.is_file():
    print("IPv4 route table unavailable", file=sys.stderr)
    raise SystemExit(3)
rows = route.read_text(encoding="ascii").splitlines()[1:]
if any(len(row.split()) > 1 and row.split()[1] == "00000000" for row in rows):
    print("default IPv4 route exists", file=sys.stderr)
    raise SystemExit(4)
ipv6 = pathlib.Path("/proc/net/ipv6_route")
if ipv6.is_file():
    for row in ipv6.read_text(encoding="ascii").splitlines():
        fields = row.split()
        if len(fields) >= 10 and fields[0] == "0" * 32 and fields[1] == "00":
            print("default IPv6 route exists", file=sys.stderr)
            raise SystemExit(5)
print("isolated: loopback-only network namespace; no default IPv4/IPv6 route")
'''
    try:
        result = subprocess.run(
            [unshare, "-n", "--", sys.executable, "-c", probe],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "BLOCKED", "reason": f"network namespace probe failed: {exc}"}
    if result.returncode != 0 or "isolated:" not in result.stdout:
        return {
            "status": "BLOCKED",
            "method": "Linux unshare -n",
            "reason": (result.stderr or result.stdout or "network namespace verification failed").strip()[-2000:],
        }
    return {
        "status": "VERIFIED",
        "method": "Linux unshare -n",
        "evidence": result.stdout.strip(),
        "network_namespace_required_for_inference": True,
    }


def _peak_rss_bytes(pid: int) -> int | None:
    status = Path(f"/proc/{pid}/status")
    try:
        for line in status.read_text(encoding="ascii").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _terminate_process(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except (ProcessLookupError, OSError):
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except (ProcessLookupError, OSError):
            pass
        process.wait(timeout=5)


def _run_process(command: list[str], *, cwd: Path, timeout: float, cancel_event: Event | None) -> dict:
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=(os.name == "posix"),
    )
    peak_rss = None
    timed_out = False
    cancelled = False
    while True:
        current = _peak_rss_bytes(process.pid)
        if current is not None:
            peak_rss = max(peak_rss or 0, current)
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            _terminate_process(process)
            break
        if time.perf_counter() - started >= timeout:
            timed_out = True
            _terminate_process(process)
            break
        try:
            stdout, stderr = process.communicate(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            continue
    if process.poll() is None:
        _terminate_process(process)
    if cancelled or timed_out:
        try:
            stdout, stderr = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", "process did not exit after termination"
    else:
        stdout = stdout or ""
        stderr = stderr or ""
    return {
        "returncode": process.returncode,
        "stdout": stdout[-65536:],
        "stderr": stderr[-65536:],
        "duration_seconds": time.perf_counter() - started,
        "peak_rss_bytes": peak_rss,
        "timed_out": timed_out,
        "cancelled": cancelled,
    }


class MiniCPMOAdapter:
    """One-shot local audio understanding through the pinned O5 runtime."""

    def __init__(
        self,
        *,
        manifest_path: str | Path,
        runtime_path: str | Path | None = None,
        runtime_build_manifest: str | Path | None = None,
        timeout_seconds: float = 3600,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser()
        self.runtime_path = Path(runtime_path).expanduser() if runtime_path else None
        self.runtime_build_manifest = (
            Path(runtime_build_manifest).expanduser() if runtime_build_manifest else None
        )
        self.timeout_seconds = float(timeout_seconds)

    def infer(
        self,
        audio_path: str | Path,
        *,
        offline: bool,
        context_size: int = 4096,
        gpu_layers: int = 0,
        cancel_event: Event | None = None,
    ) -> dict:
        started_utc = datetime.now(timezone.utc).isoformat()
        report = {
            "schema_version": 1,
            "status": "BLOCKED",
            "model_type": "minicpm-o",
            "model_name": "minicpm-o-5.5",
            "started_at_utc": started_utc,
            "manifest_verification": None,
            "runtime_verification": None,
            "hardware": _hardware_inventory(self.manifest_path.parent),
            "audio": None,
            "offline_verification": {"status": "NOT_RUN"},
            "inference": None,
            "actual_output": None,
            "limitations": [
                "One-shot audio-only O5 inference; streaming and full-duplex are not implemented.",
                "This result is not a WER/CER benchmark or release-readiness determination.",
            ],
        }

        if os.environ.get("SENSES_HEARING_MINICPM_O_TEST_MODE") == "1":
            report["status"] = "BLOCKED"
            report["reason"] = "test mode cannot produce a real-model acceptance result"
            return report
        if not offline:
            report["status"] = "BLOCKED"
            report["reason"] = "MiniCPM-o acceptance requires --offline and verified OS-level network denial"
            return report

        try:
            audio = _audio_info(audio_path)
            report["audio"] = audio
        except ValueError as exc:
            report["status"] = "FAILED"
            report["reason"] = str(exc)
            return report

        try:
            manifest = verify_manifest(self.manifest_path)
            report["manifest_verification"] = manifest
        except ManifestError as exc:
            report["status"] = "FAILED"
            report["reason"] = str(exc)
            return report

        if manifest["status"] != "VERIFIED":
            report["status"] = "FAILED" if manifest["status"] == "FAILED" else "BLOCKED"
            report["reason"] = (
                "model artifact integrity verification failed"
                if manifest["status"] == "FAILED"
                else "all ten model artifacts and explicit license approval are required before loading"
            )
            return report

        if not self.runtime_path:
            report["status"] = "BLOCKED"
            report["reason"] = "set --runtime or SENSES_HEARING_MINICPM_O_RUNTIME to the locally built wrapper"
            return report

        try:
            runtime = verify_runtime_build(
                self.runtime_path,
                expected_revision=manifest["runtime_revision"],
                build_manifest_path=self.runtime_build_manifest,
            )
            report["runtime_verification"] = runtime
        except RuntimeVerificationError as exc:
            report["status"] = "BLOCKED"
            report["reason"] = str(exc)
            return report

        network = _verify_network_isolation()
        report["offline_verification"] = network
        if network["status"] != "VERIFIED":
            report["status"] = "BLOCKED"
            report["reason"] = network.get("reason", "network denial could not be proven")
            return report

        if cancel_event is not None and cancel_event.is_set():
            report["status"] = "CANCELLED"
            report["reason"] = "inference cancelled before runtime launch"
            return report

        model_root = Path(manifest["model_root"])
        llm_model = model_root / "MiniCPM-o-5_5-Q4_K_M.gguf"
        audio_model = model_root / "audio" / "MiniCPM-o-5_5-audio-F16.gguf"
        source_root = Path(runtime["source_root"])
        reference_audio = source_root / "tools" / "omni" / "assets" / "default_ref_audio" / "default_ref_audio.wav"

        try:
            with tempfile.TemporaryDirectory(prefix="senses-hearing-minicpm-o-") as temp:
                work = Path(temp)
                (work / "tools" / "omni").mkdir(parents=True)
                assets = source_root / "tools" / "omni" / "assets"
                if not assets.is_dir() or assets.is_symlink():
                    report["status"] = "BLOCKED"
                    report["reason"] = "pinned runtime assets directory is missing or unsafe"
                    return report
                (work / "tools" / "omni" / "assets").symlink_to(assets, target_is_directory=True)
                output_dir = work / "tools" / "omni" / "output"
                output_dir.mkdir(parents=True)
                output_file = work / "model-output.txt"

                command = [
                    runtime["binary_path"],
                    "--model", str(llm_model),
                    "--audio-model", str(audio_model),
                    "--audio", audio["path"],
                    "--output", str(output_file),
                    "--output-dir", str(output_dir),
                    "--ctx-size", str(int(context_size)),
                    "--gpu-layers", str(int(gpu_layers)),
                ]
                if reference_audio.is_file() and not reference_audio.is_symlink():
                    command.extend(["--ref-audio", str(reference_audio)])
                full_command = [shutil.which("unshare"), "-n", "--", *command]

                inference = _run_process(
                    full_command,
                    cwd=work,
                    timeout=self.timeout_seconds,
                    cancel_event=cancel_event,
                )
                report["inference"] = {
                    **inference,
                    "command": command,
                    "network_namespace_command": "unshare -n",
                }
                if inference["cancelled"]:
                    report["status"] = "CANCELLED"
                    report["reason"] = "runtime process cancelled"
                    return report
                if inference["timed_out"]:
                    report["status"] = "FAILED"
                    report["reason"] = "runtime inference timed out"
                    return report
                if inference["returncode"] != 0:
                    report["status"] = "FAILED"
                    report["reason"] = "pinned runtime returned a non-zero exit code"
                    return report
                if not output_file.is_file() or output_file.is_symlink():
                    report["status"] = "FAILED"
                    report["reason"] = "runtime did not create a regular output file"
                    return report
                output = output_file.read_text(encoding="utf-8", errors="replace").strip()
                if not output:
                    report["status"] = "FAILED"
                    report["reason"] = "runtime returned an empty model response"
                    return report

                duration = inference["duration_seconds"]
                audio_duration = audio["duration_seconds"]
                report["actual_output"] = {
                    "kind": "audio_understanding_response",
                    "text": output,
                    "source_audio_sha256": audio["sha256"],
                    "transcript_verified": False,
                }
                report["inference"]["real_time_factor"] = duration / audio_duration
                report["inference"]["audio_duration_seconds"] = audio_duration
                report["inference"]["peak_rss_bytes"] = inference["peak_rss_bytes"]
                report["status"] = "PASSED_WITH_LIMITATIONS"
                report["reason"] = "real local O5 inference completed; corpus-level quality and release gates remain separate"
                report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
                report["reproducibility"] = {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "model_revision": manifest["model_revision"],
                    "runtime_revision": runtime["runtime_revision"],
                    "artifact_hashes": manifest["artifact_hashes"],
                    "runtime_binary_sha256": runtime["binary_sha256"],
                    "audio_sha256": audio["sha256"],
                    "context_size": int(context_size),
                    "gpu_layers": int(gpu_layers),
                    "offline": True,
                }
                return report
        except (OSError, subprocess.SubprocessError) as exc:
            report["status"] = "FAILED"
            report["reason"] = f"runtime execution failed: {exc}"
            return report
