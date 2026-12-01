#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 REGFLOW_TVL1_WORKERS=8
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
ckpt=runs_v6_media/v2_w050_rho085_seed20261119/model.pt
"$py" -c 'import json; d=json.load(open("runs_v6_media/v2_vali_selection.json"))["selected"]; assert d["weight"] == .5 and d["rho"] == .85 and d["eta"] == .45'
for phase in primary reval; do
  if [[ $phase == primary ]]; then dest=runs_v6_media/v2_full_test_selected_seed20261119; donefile="$dest/summary.json"; else dest=runs_v6_media/v2_full_reval2_test_selected_seed20261119; donefile="$dest/receipt.json"; fi
  [[ -f $donefile ]] && continue
  [[ ! -e $dest ]] || { echo "Incomplete output: $dest" >&2; exit 1; }
  while :; do
    nvidia-smi
    if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1+0==1)&&($2+0>10000){found=1} END{exit !found}'; then break; fi
    sleep 30
  done
  if [[ $phase == primary ]]; then
    "$py" -u scripts/eval_cine_suite.py --data-root /mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr --list data/splits/TEST.txt --kind v2 --checkpoint "$ckpt" --eta 0.45 --out "$dest" --label selected_seed20261119 --reg-eval runs/indep_eval_reg_v3/reg_eval.pt --tvl1 --device cuda
  else
    "$py" -u scripts/eval_v6_reval2_ols.py --kind v2 --checkpoint "$ckpt" --eta 0.45 --domain test --out "$dest" --device cuda
  fi
done
