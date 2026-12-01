#!/usr/bin/env python3
"""Machine gate for the v4 handoff; never synthesizes missing results."""
import csv, hashlib, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; H=ROOT/'final_revision_handoff_v4'; M=H/'manifests'; M.mkdir(parents=True,exist_ok=True)
checks={}; failures=[]
def check(name, ok, detail=''):
    checks[name]=bool(ok)
    if not ok: failures.append({'check':name,'detail':detail})
for tag in ('005','010','050'):
    d=ROOT/f'runs/baselines/basicvsr_pp_diffeo_allpairs_w{tag}_320kf'; lp=d/'loss.csv'; sm=d/'training_summary.json'; ck=d/'model.pt'
    check(f'{tag}_files',lp.is_file() and sm.is_file() and ck.is_file())
    if lp.is_file():
        rows=list(csv.DictReader(lp.open())); vals=[]
        for r in rows:
            try: vals += [float(r[k]) for k in ('loss','lr','grad_norm','scale')]
            except: pass
        check(f'{tag}_loss_13334',len(rows)==13334,str(len(rows))); check(f'{tag}_finite',all(math.isfinite(x) for x in vals))
    if sm.is_file():
        x=json.loads(sm.read_text()); check(f'{tag}_summary',x.get('steps')==13334 and x.get('seconds',0)>1200,str(x))
hashes={}
for tag in ('005','010','050'):
    p=ROOT/f'runs/baselines/basicvsr_pp_diffeo_allpairs_w{tag}_320kf/model.pt'
    if p.is_file(): hashes[f'allpairs_w{tag}']=hashlib.sha256(p.read_bytes()).hexdigest()
check('new_hashes_distinct',len(hashes)==3 and len(set(hashes.values()))==3)
old='20a7c2dad4dc98335b62d4ff3884d4e1e9a1d05a2fcc6702d71f9a50d1cbb5e2'; check('not_old_hash',all(v!=old for v in hashes.values()))
table=H/'tables/patient_means_all_domains_v4.csv'
if table.is_file():
    rows=list(csv.DictReader(table.open())); req=['reval2_dvf_epe_roi','reval2_strain_rad_mae']; check('patient_reval2_complete',all(all(r.get(k) not in ('',None) and math.isfinite(float(r[k])) for k in req) for r in rows))
else: check('patient_reval2_complete',False,'missing table')
out={'checks':checks,'failures':failures,'hashes':hashes}
(M/'v4_integrity_check.json').write_text(json.dumps(out,indent=2)+'\n'); (M/'failures_v4.json').write_text(json.dumps({'failures':failures},indent=2)+'\n')
if failures: raise SystemExit(1)
