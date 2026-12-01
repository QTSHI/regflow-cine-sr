#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 REGFLOW_TVL1_WORKERS=8
python_bin=/home/shiquantao/miniconda3/envs/stadnet/bin/python
model=runs_v6_media/i2sb_diffeo_w010_320kf/model.pt
reg_eval=runs/indep_eval_reg_v3/reg_eval.pt
cmrx=/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr
test242=/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test
test242_list=/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt
run_idle() {
    local gpu
    while true; do
        nvidia-smi
        gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '($1+0==0 || $1+0==3) && $2+0<2048 && $3+0<10 {print $1+0; exit}')
        if [ -n "$gpu" ]; then break; fi
        sleep 30
    done
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$@"
}
run_idle baselines/eval_acdc_baseline.py --checkpoint "$model" --label i2sb_diffeo_w010 --out runs_v6_media/eval_acdc20s_i2sb_diffeo_w010 --reg-eval "$reg_eval" --tvl1 --nfe 4 --device cuda
for split in VALI TEST; do
    run_idle baselines/eval_baseline.py --data-root "$cmrx" --list "data/splits/$split.txt" --checkpoint "$model" --label i2sb_diffeo_w010 --out "runs_v6_media/eval_${split,,}_i2sb_diffeo_w010" --reg-eval "$reg_eval" --tvl1 --nfe 4 --device cuda
done
run_idle baselines/eval_baseline.py --data-root "$test242" --list "$test242_list" --checkpoint "$model" --label i2sb_diffeo_w010 --out runs_v6_media/eval_test242_i2sb_diffeo_w010 --reg-eval "$reg_eval" --segmenter '' --tvl1 --nfe 4 --device cuda
