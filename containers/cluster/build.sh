#!/usr/bin/env bash
# Build the Palette cluster image on ws1 with rootless podman, then convert to .sif.
#   build.sh lock                      resolve requirements.in -> requirements.lock (network; installs nothing on the host)
#   build.sh env                       build localhost/palette-env:<lock sha12>
#   build.sh code <palette checkout> <commit>   build localhost/palette:<commit12> and palette-<commit12>.sif
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$here"
PY_BASE="${PY_BASE:-docker.io/library/python:3.11.14-slim-bookworm}"

case "${1:-}" in
  lock)
    # Resolve inside the same base image the env is built on, so wheels match its platform.
    podman run --rm -v "$here":/w:Z -w /w "$PY_BASE" sh -c '
      pip install --quiet --no-cache-dir uv &&
      uv pip compile requirements.in --generate-hashes --index-strategy unsafe-best-match \
        --python-version 3.11 --no-emit-package opencv-python --emit-index-url -o requirements.lock'
    sha256sum requirements.lock ;;
  env)
    lock_sha="$(sha256sum requirements.lock | cut -d" " -f1)"
    podman build -f Containerfile.env --build-arg PY_BASE="$PY_BASE" -t "localhost/palette-env:${lock_sha:0:12}" .
    podman image inspect --format '{{.Digest}}' "localhost/palette-env:${lock_sha:0:12}" ;;
  code)
    repo="$2"; commit="$(git -C "$repo" rev-parse --verify "$3^{commit}")"
    lock_sha="$(sha256sum requirements.lock | cut -d" " -f1)"
    env_image="localhost/palette-env:${lock_sha:0:12}"
    env_digest="$(podman image inspect --format '{{.Digest}}' "$env_image")"
    # One commit, no history, only the paths jobs need: a real .git, so git answers in the image.
    stage="$(mktemp -d "$here/.palette-src.XXXXXX")"; trap 'rm -rf "$stage"' EXIT
    git init -q "$stage"
    git -C "$stage" sparse-checkout set --no-cone /src/ /scripts/ /workflows/ /configs/ /pyproject.toml
    git -C "$stage" fetch -q --depth 1 "$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)" "$commit"
    git -C "$stage" checkout -q --detach FETCH_HEAD
    git -C "$stage" gc -q --prune=now
    test "$(cat "$stage/.git/HEAD")" = "$commit"
    tar -C "$stage" --owner=0 --group=0 -cf "$here/palette-src.tar" .
    rm -rf "$stage"; trap - EXIT
    podman build -f Containerfile -t "localhost/palette:${commit:0:12}" \
      --build-arg ENV_IMAGE="$env_image" --build-arg PALETTE_COMMIT="$commit" \
      --build-arg ENV_LOCK_SHA256="$lock_sha" --build-arg ENV_IMAGE_DIGEST="$env_digest" \
      --build-arg BUILD_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)" .
    rm -f palette-src.tar
    podman save --format oci-archive -o "palette-${commit:0:12}.oci.tar" "localhost/palette:${commit:0:12}"
    apptainer build -F "palette-${commit:0:12}.sif" "oci-archive://palette-${commit:0:12}.oci.tar"
    sha256sum "palette-${commit:0:12}.sif" ;;
  *) sed -n 2,5p "$0"; exit 2 ;;
esac
