#!/usr/bin/env bash
set -euo pipefail

directory="${1:-data/mnist}"
mkdir -p "$directory"
base="https://storage.googleapis.com/cvdf-datasets/mnist"
for name in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    if [[ -f "$directory/$name" || -f "$directory/$name.gz" ]]; then
        continue
    fi
    tmp="$(mktemp "$directory/$name.XXXXXX")"
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --retry 3 "$base/$name.gz" --output "$tmp"
    gzip -t "$tmp"
    mv "$tmp" "$directory/$name.gz"
    trap - EXIT
done
