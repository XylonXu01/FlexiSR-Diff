#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-python}

mode=full
case "${1:-}" in
    --smoke|--refine-only) mode=$1; shift ;;
    -h|--help) echo "Usage: bash train.sh [--smoke|--refine-only] [output_dir] [dataset_dir]"; exit 0 ;;
esac
run=${1:-runs/experiment}
data=${2:-Dataset}
for part in HR 2-Modal 3-Modal; do
    if [[ ! -d "$data/$part" ]]; then
        echo "Missing dataset directory: $data/$part" >&2
        exit 1
    fi
done

train() {
    local run=$1 data=$2 prior_epochs=$3 base_epochs=$4 refine_epochs=$5 replay=$6
    local base="$run/stages/base"
    mkdir -p "$base"
    local common=(--data "$data" --all-data --target-mode sharp --crop 256)
    local lcr=(--variant attention_wavelet --lcr-width 48 --deep-wavelet --objective sharp
               --grid-weight 0.08 --aug-mode none --batch 16 --bicubic-ratio 0.18)
    local launcher=("$py" -u) rate=0.00015
    if [[ ${SHARP_DDP:-0} == 1 && "$mode" != --smoke ]]; then
        : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to two GPUs for DDP}"
        launcher=("$py" -m torch.distributed.run --standalone --nproc_per_node=2)
        rate=0.00021
    fi
    if [[ "$prior_epochs" != 0 ]]; then
        "$py" -u -m flexisr.train prior --run "$base" "${common[@]}" --prior-width 96 --prior-depth 4 \
            --v-pred --aug-mode hflip --batch 24 --epochs "$prior_epochs" --lr 0.0006 | tee "$base/prior.log"
        "$py" -u -m flexisr.train lcr --run "$base" "${common[@]}" "${lcr[@]}" --fft-weight 0.12 \
            --feature-weight 0 --source-weight 0.10 --detail-bias 0.40 --extra-x8 0.5 \
            --low-t-prob 0.40 --epochs "$base_epochs" --lr 0.0004 | tee "$base/lcr.log"
    fi
    "${launcher[@]}" -m flexisr.train lcr --run "$run" "${common[@]}" "${lcr[@]}" --refine-from "$base" \
        --fft-weight 0.18 --feature-weight 0.08 --source-weight 0.12 --detail-bias 0.50 \
        --extra-x8 0.6 --low-t-prob 0.45 --adaptive-replay --replay-groups "$replay" --ema 0.995 --eta 0.25 \
        --chroma adaptive --epochs "$refine_epochs" --schedule-epochs "$refine_epochs" \
        --lr "$rate" | tee "$run/lcr.log"
}

if [[ "$mode" == --smoke ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" - "$data" "$tmp" <<'PYDATA'
from pathlib import Path
import sys
root, tmp = map(Path, sys.argv[1:])
for n in (2, 3):
    for img in sorted((root / 'HR' / f'{n}-Modal/mod1').glob('*.png'))[:3]:
        for src in root.rglob(img.name):
            dst = tmp / 'Dataset' / src.relative_to(root)
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.symlink_to(src.resolve())
PYDATA
    train "$tmp/run" "$tmp/Dataset" 1 1 1 2
    inputs=("$tmp/Dataset/2-Modal/x2/mod1/"*.png)
    "$py" -m flexisr.infer "${inputs[0]}" "$tmp/Dataset/2-Modal/x2/mod2/${inputs[0]##*/}" \
        --scale 2 --provided --run "$tmp/run" --out "$tmp/output.png"
elif [[ "$mode" == --refine-only ]]; then
    [[ -s "$run/stages/base/lcr_final.pt" && ! -e "$run/lcr.log" ]] || {
        echo "Expected completed base training and a fresh refinement in $run" >&2
        exit 1
    }
    train "$run" "$data" 0 0 90 192
else
    [[ ! -e "$run" ]] || { echo "Output directory already exists: $run" >&2; exit 1; }
    train "$run" "$data" 240 110 90 192
fi
