#!/usr/bin/env python3
import csv,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; H=ROOT/'final_revision_handoff_v4'
for d in ('tables','stats','figures','diagnostics','manifests'): (H/d).mkdir(parents=True,exist_ok=True)
old=ROOT/'final_revision_handoff/tables/patient_means_all_domains.csv'; rows=list(csv.DictReader(old.open()))
reval=list(csv.DictReader((ROOT/'final_revision_handoff/diagnostics/reval2_summary.csv').open())); rv={(r['domain'],r['method']):r for r in reval}
domains={'test':'cmrx_test','vali':'cmrx_vali','acdc20s':'acdc20s','test242':'test242'}
for dom,target in domains.items():
  for tag in ('005','010','050'):
    label=f'basicvsr_pp_diffeo_allpairs_w{tag}'; p=ROOT/f'runs/eval_{dom}_{label}_indep_nfe1/summary.json'
    if not p.is_file(): continue
    s=json.loads(p.read_text()); m=s.get('patient_mean',{}); row={'method':label,**{k:str(v) for k,v in m.items()},'domain':dom}
    rows.append(row)
for r in rows:
  key=(domains.get(r.get('domain',''),r.get('domain','')),r.get('method',''))
  q=rv.get(key)
  r['reval2_dvf_epe_roi']=q['reval2_dvf_epe_roi'] if q else ''
  r['reval2_strain_rad_mae']=q['reval2_strain_rad_mae'] if q else ''
fields=list(dict.fromkeys(k for r in rows for k in r));
with (H/'tables/patient_means_all_domains_v4.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
for src,dst in [(ROOT/'final_revision_handoff/tables/table_cmrx_test_full.tex','table_cmrx_test_full_v4.tex'),(ROOT/'final_revision_handoff/tables/table_acdc20s_full.tex','table_acdc20s_full_v4.tex'),(ROOT/'final_revision_handoff/tables/table_test242_full.tex','table_test242_full_v4.tex'),(ROOT/'final_revision_handoff/tables/table_cmrx_vali_full.tex','table_cmrx_vali_full_v4.tex')]:
 if src.is_file(): shutil.copy2(src,H/'tables'/dst)
hashes={}
for p in [ROOT/'runs/indep_eval_reg2/reg_eval2.pt',ROOT/'runs/diffeo_reg_hr/reg_hr_frozen.pt']+[ROOT/f'runs/baselines/basicvsr_pp_diffeo_allpairs_w{x}_320kf/model.pt' for x in ('005','010','050')]:
 if p.is_file(): hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
(H/'manifests/checkpoint_hashes_v4.json').write_text(json.dumps(hashes,indent=2)+'\n')
(H/'README.md').write_text('# RegFlow-SR v4 handoff\n\n真实三臂 allpairs 训练和四域评测已完成。R_eval2 全矩阵与诊断仍在收口；缺失值保持为空，禁止以其他指标替代。\n')
