#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MLFLOW_DISABLE_TELEMETRY=true HF_HUB_DISABLE_TELEMETRY=1 NO_ALBUMENTATIONS_UPDATE=1
runner=("${PYTHON:-python}" -u -m utils.vs_training)

if [[ "${1:-}" != --all ]]; then
    exec "${runner[@]}" "$@"
fi

shift
for arg in "$@"; do
    case "$arg" in
        --model|--model=*|--density|--density=*|--target-channel|--target-channel=*)
            echo "Use --all or select a single model, density and channel." >&2
            exit 2 ;;
        --help|-h) exec "${runner[@]}" --help ;;
    esac
done

for model in unet unext wgan; do
    for density in 1000 2000 4000 8000 12000; do
        for target in IllumDNA IllumRNA IllumMito IllumAGP IllumER; do
            "${runner[@]}" "$@" --model "$model" --density "$density" --target-channel "$target"
        done
    done
done
