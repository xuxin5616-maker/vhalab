#!/usr/bin/env bash
# Usage: bash run_9b.sh OWNER_WORKSPACE GPU [--download] [--replicate] [--diagnostics]
# Only use an explicitly selected GPU. Never install packages or alter shell profiles.
set -e
if [[ $# -lt 2 || "$1" != /* || "$1" == "/" || ! "$2" =~ ^[0-9]+$ ]]; then
    echo 'Expected an absolute owner workspace and one physical GPU number.' >&2
    exit 2
fi
owner="$(cd -- "$1" && pwd -P)"
gpu="$2"
shift 2
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
if [[ "$owner" == "/" || "$here/" != "$owner/"* ]]; then
    echo 'Run from a clone under your own workspace.' >&2
    exit 2
fi
dry=0
for option in "$@"; do
    case "$option" in
        --dry-run) dry=1 ;;
        --download|--replicate|--diagnostics|--ablations|--until=*) ;;
        *) echo "Unexpected flag $option. Use server_run.py for custom paths." >&2; exit 2 ;;
    esac
done
if [[ "$dry" == 0 && "$CONDA_DEFAULT_ENV" != qwen38-gpu ]]; then
    source "$("${CONDA_EXE:-conda}" info --base)/etc/profile.d/conda.sh"
    conda activate qwen38-gpu
fi
if [[ -n "$CONDA_PREFIX" && -f "$CONDA_PREFIX/cuda-compat/libcuda.so.1" ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/cuda-compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
model="$owner/data/checkpoints/qwen/Qwen3.5-9B"
data="$owner/data/vision_alignment"
output="$owner/outputs/vision_alignment/q35_9b_$(date +%Y%m%d_%H%M%S)"
echo "Output folder $output"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1
exec python -B -u "$here/server_run.py" --workspace "$owner" --model "$model" \
    --data "$data" --output "$output" --gpu "$gpu" "$@"
