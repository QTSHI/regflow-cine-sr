#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/shiquantao/miniconda3/envs/stadnet/bin/python
list=data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt

run_flow() {
    local label="$1" checkpoint="$2" out="runs/eval_acdc20s_$1_nfe1"
    if [[ -f "$out/summary.json" ]]; then return; fi
    "$python_bin" -u scripts/eval_acdc_suite.py --list "$list" --out "$out" --label "$label" --checkpoint "$checkpoint" --steps 1 --device cuda
}

run_baseline() {
    local label="$1" checkpoint="$2" nfe="$3" samples="$4" out="runs/eval_acdc20s_baseline_$1"
    if [[ -f "$out/summary.json" ]]; then return; fi
    "$python_bin" -u baselines/eval_acdc_baseline.py --list "$list" --out "$out" --label "$label" --checkpoint "$checkpoint" --nfe "$nfe" --k-samples "$samples" --device cuda
}

if [[ ! -f runs/eval_acdc20s_bicubic/summary.json ]]; then
    "$python_bin" -u scripts/eval_acdc_suite.py --list "$list" --out runs/eval_acdc20s_bicubic --label Bicubic --bicubic-only --device cuda
fi
run_flow g0_flow_160k /mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt
run_flow isoreg_160k /mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/isoreg_160k_seed20261119_20261118T191831Z/isoreg/regression.pt
run_flow tdcons_160k runs/tdcons_160k/model.pt
run_flow regflow_warp_only_160k runs/regflow_warp_only_160k/model.pt
run_flow regflow_loss_only_160k runs/regflow_loss_only_160k/model.pt
run_flow regflow_full_w025_160k runs/regflow_full_w025_160k/model.pt
run_flow regflow_full_160k runs/regflow_full_160k/model.pt
run_baseline basicvsr runs/baselines/basicvsr_320kf/model.pt 1 1
run_baseline basicvsr_pp runs/baselines/basicvsr_pp_320kf/model.pt 1 1
run_baseline swinir runs/baselines/swinir_320kf/model.pt 1 1
run_baseline mambair runs/baselines/mambair_320kf/model.pt 1 1
run_baseline stadnet runs/baselines/stadnet_320kf/model.pt 1 1
run_baseline i2sb_nfe1 runs/baselines/i2sb_320kf/model.pt 1 1
run_baseline i2sb_nfe4 runs/baselines/i2sb_320kf/model.pt 4 1
run_baseline i2sb_nfe4_k4 runs/baselines/i2sb_320kf/model.pt 4 4
