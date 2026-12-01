#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 REGFLOW_TVL1_WORKERS=8
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
while kill -0 1421920 2>/dev/null; do sleep 15; done
[[ -f runs_v6_media/v2_flow_gate/training_summary.json && -f runs_v6_media/v2_flow_gate/model.pt ]] || { echo 'Flow-Only training did not finish' >&2; exit 1; }
while :; do
    nvidia-smi
    if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1+0==3)&&($2+0>10000){found=1} END{exit !found}'; then break; fi
    sleep 30
done
CUDA_VISIBLE_DEVICES=3 "$py" -u scripts/eval_cine_suite.py --kind v2 --checkpoint runs_v6_media/v2_flow_gate/model.pt --eta 1.0 --data-root /mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr --list data/splits/VALI.txt --out runs_v6_media/v2_flow_gate_vali --label v2_flow_gate --reg-eval runs/indep_eval_reg_v3/reg_eval.pt --device cuda
"$py" - <<'PY'
import json
from pathlib import Path
result = json.loads(Path('runs_v6_media/v2_flow_gate_vali/summary.json').read_text())
if (result['n_patients'], result['n_cines']) != (12, 121):
    raise ValueError('Incorrect VALI cohort')
ratio = result['patient_mean']['E_ratio']
receipt = {'E_ratio': ratio, 'threshold': 0.65, 'passed': ratio > 0.65}
Path('runs_v6_media/v2_flow_gate_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
if not receipt['passed']:
    raise SystemExit('Flow-Only VALI E_ratio gate failed; sweep must not start')
PY
