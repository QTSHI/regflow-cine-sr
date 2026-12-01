#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REGFLOW_TVL1_WORKERS=4
python_bin=/home/shiquantao/miniconda3/envs/stadnet/bin/python
model="${1:?expected checkpoint}"
label="${2:?expected output label}"
reg_eval=runs/indep_eval_reg_v3/reg_eval.pt
cmrx=/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr
test242=/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test
test242_list=/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt

"$python_bin" -u scripts/eval_acdc_suite.py --checkpoint "$model" --label "$label" --out "runs/eval_acdc20s_${label}_indep_nfe1" --reg-eval "$reg_eval" --tvl1 --steps 1 --device cuda
for split in VALI TEST; do
    name="${split,,}"
    "$python_bin" -u scripts/eval_cine_suite.py --data-root "$cmrx" --list "data/splits/$split.txt" --checkpoint "$model" --label "$label" --out "runs/eval_${name}_${label}_indep_nfe1" --reg-eval "$reg_eval" --tvl1 --steps 1 --device cuda
done
"$python_bin" -u scripts/eval_cine_suite.py --data-root "$test242" --list "$test242_list" --checkpoint "$model" --label "$label" --out "runs/eval_test242_${label}_indep_nfe1" --reg-eval "$reg_eval" --tvl1 --segmenter '' --steps 1 --device cuda
