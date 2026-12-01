#!/usr/bin/env python3
"""Wait for measured evaluations, then run available final checks without inventing results."""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
HANDOFF = ROOT / 'final_media_handoff_v6'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
LABELS = ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only',
          'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
DOMAINS = ('vali', 'test', 'acdc20s', 'test242')
MC = ('zf', 'bicubic', 'swinir', 'basicvsr_pp', 'basicvsr_pp_w010', 'basicvsr_pp_w050',
      'i2sb', 'flow_base', 'regflow_v1', 'regflow_v2')


def missing_evaluations():
    required = [OUT / f'v2_full_{d}_{label}/summary.json' for label in LABELS for d in DOMAINS]
    required += [OUT / f'v2_full_reval2_{d}_{label}/receipt.json' for label in LABELS for d in DOMAINS]
    required += [OUT / f'v2_k8_acdc20s_{label}/summary.json' for label in LABELS]
    required += [OUT / f'v2_edge_bridge_{label}/endocardial_sharpness_per_bridge_receipt.json' for label in LABELS]
    required += [OUT / f'v2_profile_{label}.csv' for label in LABELS]
    required += [OUT / f'mc_eval_{d}_{label}/summary.json' for d in ('vali', 'test') for label in MC]
    required += [OUT / f'mc_reval2_{d}_{label}/receipt.json' for d in ('vali', 'test') for label in MC]
    return [str(p.relative_to(ROOT)) for p in required if not p.is_file()]


def main():
    status = HANDOFF / 'manifests/finalization_status.json'
    status.parent.mkdir(parents=True, exist_ok=True)
    while True:
        missing = missing_evaluations()
        status.write_text(json.dumps({'stage': 'waiting_for_evaluations', 'missing_count': len(missing),
                                      'missing': missing}, indent=2) + '\n')
        if not missing:
            break
        time.sleep(300)
    contrasts = HANDOFF / 'stats/contrast_spec.json'
    if not contrasts.is_file():
        status.write_text(json.dumps({'stage': 'blocked', 'reason': 'Measured contrast specification is missing; statistics, figures, manuscript assembly and packaging require further work.'}, indent=2) + '\n')
        raise SystemExit(1)
    stats_out = HANDOFF / 'stats/bootstrap_b100k'
    if not stats_out.exists():
        subprocess.run([PY, str(ROOT / 'scripts/stats_v6_gatekeeping.py'), '--contrasts', str(contrasts),
                        '--out', str(stats_out), '--B', '100000', '--seed', '20261116'], cwd=ROOT, check=True)
    status.write_text(json.dumps({'stage': 'blocked', 'reason': 'Bootstrap completed; publication figures, complete manuscript, compilation, packaging and full integrity verification still require work.'}, indent=2) + '\n')
    raise SystemExit(1)


if __name__ == '__main__':
    main()
