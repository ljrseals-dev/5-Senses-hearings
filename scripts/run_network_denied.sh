#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 || "$1" != "--" ]]; then
  echo "usage: scripts/run_network_denied.sh -- <command> [args...]" >&2
  exit 64
fi
shift

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "BLOCKED: strict offline execution currently requires Linux network namespaces" >&2
  exit 3
fi
if ! command -v unshare >/dev/null 2>&1; then
  echo "BLOCKED: util-linux unshare is unavailable; no OS-level network denial was established" >&2
  exit 3
fi

if [[ "$(id -u)" -eq 0 ]]; then
  isolation=(unshare --net --fork)
else
  isolation=(unshare --user --map-root-user --net --fork)
fi

if ! "${isolation[@]}" -- true >/dev/null 2>&1; then
  echo "BLOCKED: this host does not permit creation of an isolated network namespace" >&2
  exit 3
fi

echo "network_isolation_wrapper=unshare --net"
exec "${isolation[@]}" -- env \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 \
  HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= \
  http_proxy= https_proxy= all_proxy= \
  SENSES_HEARING_OFFLINE_WRAPPER=unshare-net \
  "$@"
