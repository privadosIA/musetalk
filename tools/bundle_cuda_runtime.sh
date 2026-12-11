#!/usr/bin/env bash
# Puts the NVIDIA runtime a CUDA build of musetalk needs (cuDNN 9, and CUDA 13's cudart, cuBLAS, cuBLASLt and cuRAND) next to the application, so that the
# machine needs only the NVIDIA driver, as the TorchSharp ports of the family do. The files come from NVIDIA's own redistribution archives, pinned with
# their SHA-256 in tools/cuda-runtime.tsv; only the runtime .so files (the ones NVIDIA's licence lets an application redistribute) and the licence texts are kept.
# The repository itself never holds them. See THIRD_PARTY.md.
#
#   tools/bundle_cuda_runtime.sh <destination folder>        (Linux x86_64; the Windows rows of the table are pinned for a PowerShell twin)
#
# Archives are cached in $MUSETALK_CUDA_CACHE (default ~/.cache/musetalk-cuda): about 1.8 GB the first time.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
table="$here/cuda-runtime.tsv"
dest="${1:?usage: bundle_cuda_runtime.sh <destination folder>}"
platform="linux-x86_64"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "bundle_cuda_runtime.sh: only Linux x86_64 for now (this is $(uname -s)-$(uname -m))" >&2; exit 1; }
cache="${MUSETALK_CUDA_CACHE:-$HOME/.cache/musetalk-cuda}"
mkdir -p "$cache" "$dest"
dest="$(cd "$dest" && pwd)"

stamp="$(sha256sum "$table" | cut -d' ' -f1)"
if [ -f "$dest/.bundled" ] && [ "$(cat "$dest/.bundled")" = "$stamp" ]; then
  echo "bundle_cuda_runtime.sh: $dest is already up to date"
  exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$dest/licenses"

grep -v '^#' "$table" | while IFS=$'\t' read -r row_platform component url sha size; do
  [ "$row_platform" = "$platform" ] || continue
  name="$(basename "$url")"
  file="$cache/$name"
  if [ ! -f "$file" ] || [ "$(stat -c %s "$file")" != "$size" ]; then
    echo "downloading $component ($((size / 1000000)) MB)"
    curl -fL --retry 3 -o "$file.part" "$url"
    mv "$file.part" "$file"
  fi
  echo "$sha  $file" | sha256sum -c --quiet - || { echo "bundle_cuda_runtime.sh: $name does not match the SHA-256 in $table; deleting it" >&2; rm -f "$file"; exit 1; }

  echo "extracting $component"
  case "$component" in
    cudnn*)       patterns=('*/lib/libcudnn*.so*') ;;
    cuda_cudart*) patterns=('*/lib/libcudart.so*') ;;
    libcublas*)   patterns=('*/lib/libcublas.so*' '*/lib/libcublasLt.so*') ;;
    libcurand*)   patterns=('*/lib/libcurand.so*') ;;
    *) echo "bundle_cuda_runtime.sh: unknown component $component" >&2; exit 1 ;;
  esac
  part="$work/${component%% *}"
  mkdir -p "$part"
  tar -xJf "$file" -C "$part" --wildcards "${patterns[@]}" '*/LICENSE'
  find "$part" -path '*/lib/*' \( -type f -o -type l \) -exec cp -a {} "$dest/" \;
  find "$part" -maxdepth 2 -name LICENSE -exec cp {} "$dest/licenses/${component%% *}-LICENSE.txt" \;
done

echo "$stamp" > "$dest/.bundled"
echo "bundle_cuda_runtime.sh: $(ls "$dest" | grep -c '\.so') files, $(du -sh "$dest" | cut -f1), in $dest"
