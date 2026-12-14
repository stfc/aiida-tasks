#!/bin/sh
# Host entry point: ./build.sh plot|structure-trajectory|spectral-phonon|result-viewer [lean]
# Only podman runs on the host; Node, npm and Vite stay inside a throwaway container.
set -eu
# optional 2nd argument "lean": build without bundled fixtures, output <viewer>.lean.html
lean=0
[ "${2:-}" = lean ] && lean=1
cd "$(dirname "$0")"
TRANSPORTS="$(cd ../src/aiida_tasks/transports && pwd)"
case "$1" in
  plot) out=plot ;;
  structure-trajectory) out=structure-trajectory ;;
  spectral-phonon) out=spectral-phonon ;;
  result-viewer) out=result-viewer ;;
  *) echo "unknown viewer $1" >&2; exit 2 ;;
esac
[ "$lean" = 1 ] && out="$out.lean"
podman volume inspect viewers-npm >/dev/null 2>&1 || podman volume create viewers-npm >/dev/null
podman volume inspect viewers-build >/dev/null 2>&1 || podman volume create viewers-build >/dev/null
podman run --rm \
  -e NODE_OPTIONS="${NODE_OPTIONS:-}" \
  -e VIEWER_LEAN="$lean" \
  -e VIEWER_ANALYZE="${VIEWER_ANALYZE:-}" \
  -v "$PWD":/work \
  -v "$TRANSPORTS":/transports:ro \
  -v viewers-npm:/root/.npm \
  -v viewers-build:/build \
  docker.io/library/node:24-bookworm-slim sh /work/container-build.sh "$1" "$out"
