#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

mode=${1-gemma}
if [[ $# -gt 1 || ! $mode =~ ^(live|gemma|qwen3\.5-4b|qwen3\.5-4b-bf16|qwen3\.5-9b|replay|refit)$ ]]; then
    echo 'Usage: ./setup.sh [gemma|qwen3.5-4b|qwen3.5-4b-bf16|qwen3.5-9b|replay|refit]' >&2
    exit 2
fi
if [[ $(uname -sm) != 'Darwin arm64' ]]; then
    echo 'Setup requires an Apple Silicon Mac running a native arm64 shell.' >&2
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
case "$mode" in
    live|gemma) mode=gemma; repo=google/gemma-4-E4B-it; revision=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c;;
    qwen3.5-4b) repo=mlx-community/Qwen3.5-4B-MLX-4bit; revision=32f3e8ecf65426fc3306969496342d504bfa13f3;;
    qwen3.5-4b-bf16) repo=mlx-community/Qwen3.5-4B-MLX-bf16; revision=475632ded9a95863da4e4b235ab9ccbc5d3cc6bf;;
    qwen3.5-9b) repo=mlx-community/Qwen3.5-9B-MLX-4bit; revision=938d8919941c6e7efd3c7150eff7fe9d12afa631;;
esac
while read -r hash path; do
    fetch "$hash" "$path" "https://huggingface.co/$repo/resolve/$revision/${path##*/}?download=true"
done < "$mode.sha256"
