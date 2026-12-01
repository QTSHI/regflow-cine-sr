#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
gpu=${1:?gpu}; weight=${2:?weight}
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
prefix="v2_w${weight}_rho075_seed20261119"
second="runs_v6_media/v2_w${weight}_rho085_seed20261119/training_summary.json"
model="runs_v6_media/$prefix/model.pt"
tag="${prefix}_eta05"
out="runs_v6_media/v2_vali_${tag}"
reval="runs_v6_media/v2_vali_reval2_${tag}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
while [[ ! -f "$second" ]]; do sleep 30; done
# Give the training worker time to leave CUDA and check the card immediately before each job.
for mode in primary reval; do
    if [[ $mode == primary ]]; then dest=$out; completed="$out/summary.json"; else dest=$reval; completed="$reval/receipt.json"; fi
    [[ -f $completed ]] && continue
    [[ ! -e $dest ]] || { echo "Existing incomplete output: $dest" >&2; exit 1; }
    while :; do
        nvidia-smi
        if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, -v gpu="$gpu" '($1+0==gpu)&&($2+0>10000){found=1} END{exit !found}'; then break; fi
        sleep 30
    done
    if [[ $mode == primary ]]; then
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -u scripts/eval_cine_suite.py --kind v2 --checkpoint "$model" --eta 0.5 --data-root /mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr --list data/splits/VALI.txt --out "$out" --label "$tag" --reg-eval runs/indep_eval_reg_v3/reg_eval.pt --device cuda
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -u scripts/eval_v6_reval2_ols.py --kind v2 --checkpoint "$model" --eta 0.5 --domain vali --out "$reval" --device cuda
    fi
done
