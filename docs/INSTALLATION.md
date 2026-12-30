# Installation and offline operation

## Core installation

Python 3.11 or 3.12 is supported by the current CI matrix. The core installation
requires NumPy and does not install a large speech model:

    python -m pip install .

Install only the optional runtimes you need:

    python -m pip install ".[whisper]"
    python -m pip install ".[speaker]"
    python -m pip install ".[acoustic]"
    python -m pip install ".[audio]"

The Whisper, speaker and acoustic model weights are not bundled in the package.

## Offline installation

On a connected staging machine, download and review the wheels for the target
platform and Python version:

    python -m pip download . -d wheelhouse
    python -m pip download ".[whisper]" -d wheelhouse

Transfer the wheelhouse through an approved channel and install without index
access:

    python -m pip install --no-index --find-links wheelhouse senses-hearing

For optional features, install the corresponding extra using the same wheelhouse.
Large model files must be staged separately after checking source, revision,
license and SHA-256. This package never downloads models automatically.

## Command-line tools

    senses-hearing memory.db listen < segments.jsonl
    senses-hearing memory.db recall north gate
    senses-hearing memory.db forget SESSION

    senses-hearing-recognize recognize recording.wav \
      --backend faster-whisper \
      --model /opt/models/whisper-ct2 \
      --database memory.db \
      --language en

    senses-hearing-recognize recall north gate --database memory.db
    senses-hearing-recognize forget SESSION --database memory.db

The local microphone bridge is launched with:

    senses-hearing-bridge

It binds to 127.0.0.1 by default.

## Distribution verification

Build a wheel and source archive with:

    python -m pip install build
    python -m build

Install the wheel in a clean environment and run the test suite. The vendored
optional perception codec and its license are included in the Python package so
the retained-audio feature can resolve its module after installation.

## Current platform scope

CI currently exercises CPython 3.11 and 3.12 on Ubuntu Linux. Windows, macOS,
ARM64, GPU/CUDA, microphone/browser combinations and offline wheelhouse
reproducibility remain NOT VERIFIED. Optional runtime availability depends on
the upstream runtime's platform wheels.
