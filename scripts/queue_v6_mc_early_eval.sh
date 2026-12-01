#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk1/shiquantao/regflow_cine_sr
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 REGFLOW_TVL1_WORKERS=8
py=/home/shiquantao/miniconda3/envs/stadnet/bin/python
for name in zf bicubic swinir basicvsr_pp i2sb; do
  case "$name" in
    zf) kind=zf; ckpt=(); primary=(--zf-only);;
    bicubic) kind=bicubic; ckpt=(); primary=(--bicubic-only);;
    swinir) kind=baseline; ckpt=(--checkpoint runs_v6_media/swinir_mc/model.pt); primary=(--kind baseline);;
    basicvsr_pp) kind=baseline; ckpt=(--checkpoint runs_v6_media/basicvsr_pp_mc/model.pt); primary=(--kind baseline);;
    i2sb) kind=baseline; ckpt=(--checkpoint runs_v6_media/i2sb_mc/model.pt --nfe 4); primary=(--kind baseline);;
  esac
  for domain in vali test; do
    for phase in primary reval; do
      if [[ $phase == primary ]]; then dest="runs_v6_media/mc_eval_${domain}_${name}"; donefile="$dest/summary.json"; else dest="runs_v6_media/mc_reval2_${domain}_${name}"; donefile="$dest/receipt.json"; fi
      [[ -f $donefile ]] && continue
      [[ ! -e $dest ]] || { echo "Incomplete output: $dest" >&2; exit 1; }
      while :; do
        nvidia-smi
        if nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1+0==2)&&($2+0>10000){found=1} END{exit !found}'; then break; fi
        sleep 30
      done
      if [[ $phase == primary ]]; then
        "$py" -u scripts/eval_cine_suite.py --mc-ky4 --data-root data/cmrx_multicoil_ky4 --list "data/splits/${domain^^}.txt" --out "$dest" --label "$name" --reg-hr runs_v6_media/reg_hr_mc/reg_hr_frozen.pt --reg-eval runs_v6_media/reg_eval1_mc/reg_eval.pt --tvl1 --device cuda "${primary[@]}" "${ckpt[@]}"
      else
        "$py" -u scripts/eval_v6_reval2_ols.py --mc-ky4 --kind "$kind" --reg-eval2 runs_v6_media/reg_eval2_mc/reg_eval2.pt --domain "$domain" --out "$dest" --device cuda "${ckpt[@]}"
      fi
    done
  done
done
printf 'complete\n' > runs_v6_media/mc_early_eval_complete.txt
