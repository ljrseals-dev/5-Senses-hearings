#!/usr/bin/env bash
set -euo pipefail

readonly RUNTIME_REPOSITORY="https://github.com/OpenBMB/llama.cpp-omni.git"
readonly RUNTIME_REVISION="151327f1755f0f63c5dd5e3b7ad1245d160ae09f"
readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly BUILD_ROOT="${SENSES_HEARING_MINICPM_O_BUILD_ROOT:-$HOME/.cache/senses-hearing/minicpm-o-5.5}"
readonly SOURCE_DIR="$BUILD_ROOT/src"
readonly BUILD_DIR="$BUILD_ROOT/build"
readonly JOBS="${SENSES_HEARING_BUILD_JOBS:-2}"

mkdir -p "$BUILD_ROOT"

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
    git clone --no-checkout "$RUNTIME_REPOSITORY" "$SOURCE_DIR"
    git -C "$SOURCE_DIR" checkout --detach "$RUNTIME_REVISION"
else
    actual_revision="$(git -C "$SOURCE_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$actual_revision" != "$RUNTIME_REVISION" ]]; then
        echo "Runtime source checkout is not the required immutable revision." >&2
        echo "Expected: $RUNTIME_REVISION" >&2
        echo "Actual:   ${actual_revision:-MISSING}" >&2
        echo "Use a fresh SENSES_HEARING_MINICPM_O_BUILD_ROOT; this script will not reset or overwrite an existing checkout." >&2
        exit 2
    fi
fi

actual_revision="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
if [[ "$actual_revision" != "$RUNTIME_REVISION" ]]; then
    echo "Pinned runtime checkout verification failed after checkout." >&2
    exit 2
fi

git -C "$SOURCE_DIR" submodule update --init --recursive
if git -C "$SOURCE_DIR" submodule status --recursive | grep -Eq '^[-+U]'; then
    echo "Runtime submodule state does not match pinned commits." >&2
    exit 2
fi

if [[ -n "$(git -C "$SOURCE_DIR" status --porcelain --untracked-files=all)" ]]; then
    echo "Runtime source checkout is dirty; refusing to build." >&2
    exit 2
fi

cmake -S "$REPO_ROOT/runtime" -B "$BUILD_DIR" \
    -DLLAMA_OMNI_SOURCE_DIR="$SOURCE_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$BUILD_DIR/bin" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_VULKAN=OFF \
    -DENABLE_COREML=OFF \
    -DENABLE_TRT_VOCODER=OFF \
    -DENABLE_TRT_VISION=OFF \
    -DBUILD_SHARED_LIBS=OFF

compiler_id_file="$(find "$BUILD_DIR/CMakeFiles" -name CMakeCXXCompiler.cmake -print -quit)"
if [[ -z "$compiler_id_file" ]]; then
    echo "CMake did not record a C++ compiler identity." >&2
    exit 2
fi
if grep -q 'set(CMAKE_CXX_COMPILER_ID "GNU")' "$compiler_id_file"; then
    python3 - "$BUILD_DIR/compile_commands.json" <<'PY'
import json
import sys
from pathlib import Path

entries = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
matches = [item for item in entries if item.get("file", "").endswith("/src/llama-model-loader.cpp")]
if len(matches) != 1:
    raise SystemExit("expected exactly one llama-model-loader.cpp compile command")
command = matches[0].get("command") or " ".join(matches[0].get("arguments", []))
if "-fpermissive" not in command:
    raise SystemExit("scoped GNU compiler workaround was not applied to llama-model-loader.cpp")
print("upstream_gcc_compatibility_flag=VERIFIED")
PY
fi

cmake --build "$BUILD_DIR" --target llama-omni-cli senses-hearing-omni-cli --parallel "$JOBS"

readonly UPSTREAM_CLI="$BUILD_DIR/bin/llama-omni-cli"
readonly BINARY="$BUILD_DIR/bin/senses-hearing-omni-cli"
readonly BUILD_MANIFEST="$BINARY.build.json"
test -x "$UPSTREAM_CLI"
test -x "$BINARY"
"$UPSTREAM_CLI" --help
"$BINARY" --help

python3 - "$SOURCE_DIR" "$BINARY" "$BUILD_MANIFEST" "$RUNTIME_REVISION" <<'PY'
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

source = Path(sys.argv[1]).resolve(strict=True)
binary = Path(sys.argv[2]).resolve(strict=True)
manifest_path = Path(sys.argv[3])
revision = sys.argv[4]

def version(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return (result.stdout or result.stderr).splitlines()[0]
    except Exception as exc:
        return f"unavailable: {type(exc).__name__}"

digest = hashlib.sha256()
with binary.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)

upstream_cli = binary.with_name("llama-omni-cli")
upstream_cli_digest = hashlib.sha256(upstream_cli.read_bytes()).hexdigest() if upstream_cli.is_file() else None

data = {
    "schema_version": 1,
    "runtime_repository": "OpenBMB/llama.cpp-omni",
    "runtime_revision": revision,
    "runtime_pipeline": "MiniCPM-o-5_5",
    "binary_name": binary.name,
    "binary_sha256": digest.hexdigest(),
    "upstream_cli_name": upstream_cli.name,
    "upstream_cli_sha256": upstream_cli_digest,
    "source_root_relative": os.path.relpath(source, binary.parent),
    "build_profile": "linux-cpu-generic",
    "build_type": "Release",
    "gpu_backend": "disabled",
    "coreml_backend": "disabled",
    "tensorrt_backend": "disabled",
    "compiler": version(["c++", "--version"]),
    "cmake": version(["cmake", "--version"]),
    "platform": platform.platform(),
    "built_at_utc": datetime.now(timezone.utc).isoformat(),
    "attestation_level": "LOCAL_UNSIGNED_BUILD_RECORD",
    "model_weights_downloaded": False,
    "compatibility_workarounds": [
        "GNU C++ only: -fpermissive set through CMake DIRECTORY scope for upstream src/llama-model-loader.cpp; compile_commands.json preflight verifies the flag"
    ],
}
manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"runtime_binary={binary}")
print(f"runtime_build_manifest={manifest_path}")
print(f"runtime_revision={revision}")
print(f"runtime_binary_sha256={digest.hexdigest()}")
PY
