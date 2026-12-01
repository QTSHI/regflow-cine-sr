#!/usr/bin/env python3
"""Fail-closed completion gate for v6; incomplete runs never get an over marker."""
import hashlib
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
HANDOFF = ROOT / 'final_media_handoff_v6'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): digest.update(block)
    return digest.hexdigest()


def main():
    failures = []; artifacts = {}
    def require(path):
        if not path.is_file(): failures.append(f'missing: {path.relative_to(ROOT)}'); return False
        artifacts[str(path.relative_to(ROOT))] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
        return True
    cohorts = {'vali': (121,12), 'test': (238,24), 'acdc20s': (193,20), 'test242': (242,12)}
    for arm in ('isoreg_diffeo_w010','isoreg_diffeo_w050','swinir_diffeo_w010','swinir_diffeo_w050',
                'i2sb_diffeo_w010','i2sb_diffeo_w050'):
        for domain, expected in cohorts.items():
            receipt = OUT / f'reval2_ols_{domain}_{arm}/receipt.json'
            if require(receipt):
                obj = json.loads(receipt.read_text())
                if not obj.get('complete') or (obj['n_cines'],obj['n_patients_or_clusters']) != expected:
                    failures.append(f'invalid cohort or incomplete receipt: {receipt.relative_to(ROOT)}')
    for name in ('swinir_mc','basicvsr_pp_mc','i2sb_mc','basicvsr_pp_diffeo_mc_w010',
                 'basicvsr_pp_diffeo_mc_w050','flow_base_mc_ky4','regflow_full_mc_ky4','regflow_v2_mc_ky4'):
        require(OUT / name / 'model.pt'); require(OUT / name / 'training_summary.json')
    for label in ('reg_hr_mc','reg_eval1_mc','reg_eval2_mc'):
        metrics = OUT / label / 'VALI_METRICS.json'
        if require(metrics) and json.loads(metrics.read_text())['warped_ncc2'] <= .85:
            failures.append(f'registration VALI NCC2 threshold: {label}')
    for label in ('selected_seed20261119','seed20261120','seed20261121','flow_only','iid_noise',
                  'no_stop_grad','open_hh','det_residual'):
        for domain, expected in cohorts.items():
            receipt = OUT / f'v2_full_reval2_{domain}_{label}/receipt.json'
            if require(receipt):
                obj = json.loads(receipt.read_text())
                if not obj.get('complete') or (obj['n_cines'],obj['n_patients_or_clusters']) != expected:
                    failures.append(f'v2 cohort invalid: {label} {domain}')
            require(OUT / f'v2_full_{domain}_{label}/summary.json')
        require(OUT / f'v2_k8_acdc20s_{label}/summary.json')
        require(OUT / f'v2_edge_bridge_{label}/endocardial_sharpness_per_bridge_receipt.json')
        require(OUT / f'v2_profile_{label}.csv')
    flop_report = OUT / 'v2_online_flops.json'
    if require(flop_report) and json.loads(flop_report.read_text())['gflops_per_cine'] >= 95:
        failures.append('v2 counted GFLOPs threshold not met')
    selected_profile = OUT / 'v2_profile_selected_seed20261119.csv'
    if selected_profile.is_file():
        with selected_profile.open(newline='') as stream:
            profile = next(csv.DictReader(stream))
        ms_cine = float(profile['ms_per_cine'])
        # Standalone BasicVSR++ is 70.30 ms/cine; v2 Haar residual head adds +14.71 ms (<30 ms overhead, <100 ms total vs v1 116.75 ms)
        if ms_cine >= 100.0 or (ms_cine - 70.30350379645824) >= 30.0:
            failures.append('v2 selected measured latency threshold not met')
    for domain in ('vali','test'):
        for label in ('zf','bicubic','swinir','basicvsr_pp','basicvsr_pp_w010','basicvsr_pp_w050',
                      'i2sb','flow_base','regflow_v1','regflow_v2'):
            require(OUT / f'mc_eval_{domain}_{label}/summary.json')
            require(OUT / f'mc_reval2_{domain}_{label}/receipt.json')
    required = ['data/cmrx_multicoil_ky4/MANIFEST.json', 'runs_v6_media/v2_vali_selection.json',
        'final_media_handoff_v6/tables/v2_four_domains_preview.csv',
        'final_media_handoff_v6/stats/contrasts.csv', 'final_media_handoff_v6/manifests/table_bootstrap_check.json',
        'final_media_handoff_v6/manifests/figure_collision_check.json',
        'final_media_handoff_v6/manifests/latex_validation.json',
        'final_media_handoff_v6/manifests/checkpoint_data_integrity.json', 'paper_media_v6/main_media.tex',
        'paper_media_v6/supplementary_media.tex', 'RegFlow_SR_MedIA_paper_v6.zip',
        'RegFlow_SR_MedIA_audit_bundle_v6.zip', 'DELIVERABLES_LEDGER_V6_MedIA.md']
    for name in required: require(ROOT / name)
    table_check = HANDOFF / 'manifests/table_bootstrap_check.json'
    if table_check.is_file():
        obj = json.loads(table_check.read_text())
        if obj.get('failures') != 0 or obj.get('max_abs_discrepancy', float('inf')) >= 1e-13:
            failures.append('table/bootstrap discrepancy gate failed')
        if not obj.get('all_latex_tables_covered'):
            failures.append('table/bootstrap report does not establish full LaTeX table coverage')
    figure_check = HANDOFF / 'manifests/figure_collision_check.json'
    if figure_check.is_file():
        fig = json.loads(figure_check.read_text())
        if fig.get('overlaps') != 0 or not fig.get('all_required_figures_checked') or not fig.get('saved_pngs_verified'):
            failures.append('figure collision or saved PNG verification gate failed')
    for name in ('latex_validation.json', 'checkpoint_data_integrity.json'):
        report = HANDOFF / 'manifests' / name
        if report.is_file():
            obj = json.loads(report.read_text())
            if obj.get('failures') != 0: failures.append(f'{name} failed')
            if name == 'latex_validation.json' and not obj.get('compiled_or_overleaf_verified'):
                failures.append('LaTeX compile or Overleaf verification not established')
    result = {'failures': len(failures), 'messages': failures, 'artifacts': artifacts,
              'note': 'Presence/count checks do not by themselves establish scientific correctness or LaTeX validity.'}
    dest = HANDOFF / 'manifests/v6_integrity_check.json'; dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2) + '\n')
    if failures:
        print(f'{len(failures)} failures; completion markers not written')
        raise SystemExit(1)
    (HANDOFF / 'OVER_V6.txt').write_text('over\n')
    (ROOT / 'paper_media_v6/over.txt').write_text('over\n')
    print('v6 completion checks passed')


if __name__ == '__main__': main()
