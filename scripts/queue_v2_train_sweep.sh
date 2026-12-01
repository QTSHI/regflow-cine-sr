#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
gpu=${1:?GPU index required}
shift
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
"$py" -c 'import json; assert json.load(open("runs_v6_media/v2_online_flops.json"))["gflops_per_cine"] < 95'
for weight in "$@"; do
    for rho in 0.75 0.85; do
        name="v2_w${weight/./}_rho${rho/./}_seed20261119"
        out="runs_v6_media/$name"
        if [[ -f "$out/training_summary.json" && -f "$out/model.pt" ]]; then continue; fi
        if [[ -e "$out" ]]; then echo "Incomplete or active run exists: $out; refusing duplicate" >&2; exit 1; fi
        while :; do
            nvidia-smi
            if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, -v gpu="$gpu" '($1+0==gpu) && $2+0>10000 {found=1} END {exit !found}'; then break; fi
            sleep 30
        done
        echo "Starting $name on GPU $gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -u scripts/train_regflow_v2.py --out "$out" --motion-weight "$weight" --rho "$rho" --seed 20261119 --device cuda > "runs_v6_media/$name.log" 2>&1
    done
done
echo "Training sweep for GPU $gpu completed; selection and evaluations remain."
