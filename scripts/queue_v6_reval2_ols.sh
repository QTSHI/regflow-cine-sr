#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 REGFLOW_TVL1_WORKERS=8
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
for model in isoreg_diffeo_w010 isoreg_diffeo_w050 swinir_diffeo_w010 swinir_diffeo_w050 i2sb_diffeo_w010 i2sb_diffeo_w050; do
    kind=baseline; nfe=1; suffix=320kf
    if [[ $model == isoreg* ]]; then kind=flow; suffix=160k; fi
    if [[ $model == i2sb* ]]; then nfe=4; fi
    checkpoint="runs_v6_media/${model}_${suffix}/model.pt"
    for domain in vali test acdc20s test242; do
        out="runs_v6_media/reval2_ols_${domain}_${model}"
        if [[ -f "$out/receipt.json" ]] && "$py" -c 'import json,sys; assert json.load(open(sys.argv[1]))["complete"]' "$out/receipt.json"; then
            continue
        fi
        if [[ -e "$out" ]]; then echo "Incomplete output exists: $out" >&2; exit 1; fi
        while :; do
            nvidia-smi
            if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1+0==3) && $2+0>10000 {found=1} END {exit !found}'; then break; fi
            sleep 30
        done
        echo "Starting $model $domain"
        CUDA_VISIBLE_DEVICES=3 "$py" -u scripts/eval_v6_reval2_ols.py --checkpoint "$checkpoint" --kind "$kind" --nfe "$nfe" --domain "$domain" --out "$out" --device cuda
    done
done
echo 'Phase B R_eval2/OLS queue complete.'
