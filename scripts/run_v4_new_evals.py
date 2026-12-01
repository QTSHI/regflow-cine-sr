#!/usr/bin/env python3
"""Run the four-domain evaluations for the three v4 all-pairs checkpoints."""
import concurrent.futures, os, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
PY='/home/shiquantao/miniconda3/envs/stadnet/bin/python'
CMRX='/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr'
TEST242='/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test'
TEST242_LIST='/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt'
REG='runs/indep_eval_reg_v3/reg_eval.pt'
ARMS=[('005','0.05'),('010','0.10'),('050','0.50')]
def task(gpu,tag,w,domain):
  ck=f'runs/baselines/basicvsr_pp_diffeo_allpairs_w{tag}_320kf/model.pt'; label=f'basicvsr_pp_diffeo_allpairs_w{tag}'
  out=ROOT/f'runs/eval_{domain}_{label}_indep_nfe1';
  if (out/'summary.json').is_file(): return
  if domain=='acdc20s': script='baselines/eval_acdc_baseline.py'; args=['--checkpoint',ck,'--label',label,'--out',str(out),'--reg-eval',REG,'--tvl1','--device','cuda']
  else:
    script='baselines/eval_baseline.py'; root=TEST242 if domain=='test242' else CMRX; li=TEST242_LIST if domain=='test242' else f'data/splits/{domain.upper()}.txt'; args=['--data-root',root,'--list',li,'--checkpoint',ck,'--label',label,'--out',str(out),'--reg-eval',REG,'--tvl1','--device','cuda'];
    if domain=='test242': args += ['--segmenter','']
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  log=ROOT/f'logs_v4/eval_{domain}_{label}.log'; log.parent.mkdir(exist_ok=True)
  with log.open('w') as f: r=subprocess.run([PY,'-u',script,*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
  if r.returncode: raise RuntimeError(f'{domain}/{label} exit {r.returncode}')
def main():
  jobs=[(1+i%3,tag,w,d) for i,(tag,w) in enumerate(ARMS) for d in ('test','vali','acdc20s','test242')]
  with concurrent.futures.ThreadPoolExecutor(3) as ex: list(ex.map(lambda x:task(*x),jobs))
if __name__=='__main__': main()
