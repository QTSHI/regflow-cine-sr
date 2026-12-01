#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
# Keep the card reserved for the currently running HR registrator until it exits.
while kill -0 1412593 2>/dev/null; do sleep 15; done
for label in reg_eval1_mc reg_eval2_mc; do
    if [[ $label == reg_eval1_mc ]]; then script=scripts/train_indep_eval_reg.py; checkpoint=reg_eval.pt; else script=scripts/train_v6_reval2_mc.py; checkpoint=reg_eval2.pt; fi
    dest="runs_v6_media/$label"
    if [[ -f "$dest/$checkpoint" && -f "$dest/VALI_METRICS.json" ]]; then continue; fi
    [[ ! -e "$dest" ]] || { echo "Incomplete output exists: $dest" >&2; exit 1; }
    while :; do
        nvidia-smi
        if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1+0==1)&&($2+0>10000){found=1} END{exit !found}'; then break; fi
        sleep 30
    done
    CUDA_VISIBLE_DEVICES=1 "$py" -u "$script" --data-root data/cmrx_multicoil_ky4 --train-list data/splits/TRAIN.txt --vali-list data/splits/VALI.txt --out "$dest" --device cuda > "runs_v6_media/$label.log" 2>&1
done
