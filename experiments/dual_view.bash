#!/usr/bin/env bash
set -euo pipefail

dataset=${1:?Usage: bash experiments/dual_view.bash DATASET [main.py options]}
shift
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec "${PYTHON:-python}" main.py --model_name llmesr_dual_view \
    --dataset "$dataset" --max_len 50 "$@"
