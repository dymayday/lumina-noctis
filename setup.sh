#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

mode=${1-live}
if [[ $# -gt 1 || ! $mode =~ ^(live|replay|refit)$ ]]; then
    echo 'Usage: ./setup.sh [live|replay|refit]' >&2
    exit 2
fi
if [[ $mode != refit && $(uname -sm) != 'Darwin arm64' ]]; then
    echo 'Live runs and replay require Apple Silicon.' >&2
    exit 1
fi

fetch() {
    local hash=$1 path=$2 url=$3
    if [[ ! -f "$path" ]]; then
        mkdir -p "$(dirname "$path")"
        curl -fSL --retry 3 --continue-at - "$url" -o "$path.part"
        if ! echo "$hash  $path.part" | shasum -a 256 -c -; then
            rm -f "$path.part"
            exit 1
        fi
        mv "$path.part" "$path"
    elif ! echo "$hash  $path" | shasum -a 256 -c -; then
        echo "Checksum mismatch: check $path and move it aside before rerunning setup." >&2
        exit 1
    fi
}

if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
uv pip sync --python .venv/bin/python requirements.lock

while read -r hash path; do
    case "$path" in
        reference/Principia/*) url="https://raw.githubusercontent.com/lamm-mit/Principia/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/${path#reference/Principia/}";;
        reference/ByTheirOwnMaking/*) url="https://raw.githubusercontent.com/lamm-mit/ByTheirOwnMaking/3e4a019605c20de6060e20513fbe2cbe9c099dc0/${path#reference/ByTheirOwnMaking/}";;
        reference/paper-v4.pdf) url='https://pdfs.assets.alphaxiv.org/2611.shared-representations-scientific-discoveryv4.pdf';;
        *) echo "Unknown manifest path: $path" >&2; exit 1;;
    esac
    fetch "$hash" "$path" "$url"
done < reference.sha256

if [[ $mode == refit ]]; then exit 0; fi
if [[ ! -x .local/lean/bin/lean ]]; then
    fetch 49acada8749ad1343eff1224a3d2510ac61ed53363d37b5e738e8c587e7deabd .local/lean.tar.zst https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-darwin_aarch64.tar.zst
    mkdir -p .local/lean
    zstd -dc .local/lean.tar.zst | tar xf - -C .local/lean --strip-components=1
fi
export PATH="$PWD/.local/lean/bin:$PATH"
(cd reference/Principia/lean && lake build)
if [[ $mode == replay ]]; then exit 0; fi
while read -r hash path; do
    fetch "$hash" "$path" "https://huggingface.co/google/gemma-4-E4B-it/resolve/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/${path##*/}?download=true"
done < gemma.sha256
