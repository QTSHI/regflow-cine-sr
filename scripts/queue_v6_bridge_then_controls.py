#!/usr/bin/env python3
"""Wait for IsoReg, run the completed phase-A bridge, then resume control queue."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_v6_controls import running_isoreg

PYTHON = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
OUT = ROOT / 'runs_v6_media'
STATUS = OUT / 'bridge_queue_status.json'
DIAG = ROOT / 'final_media_handoff_v6/diagnostics'


def update(state, **details):
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state': state, 'updated_unix': time.time(), **details}, indent=2) + '\n')
    tmp.replace(STATUS)


def old_queue_running():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            continue
        if 'scripts/queue_v6_controls.py' in args:
            return True
    return False


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('Queue must run with CUDA_VISIBLE_DEVICES empty')
    update('waiting_for_isoreg')
    while running_isoreg():
        time.sleep(30)
    for name in ('isoreg_diffeo_w050_160k', 'isoreg_diffeo_w010_160k'):
        run = OUT / name
        if not (run / 'model.pt').is_file() or not (run / 'training_summary.json').is_file():
            update('blocked', reason=f'Incomplete IsoReg: {name}')
            return 1
    receipt = DIAG / 'endocardial_sharpness_per_bridge_receipt.json'
    result = DIAG / 'endocardial_sharpness_per_bridge.csv'
    if not receipt.exists():
        if result.exists():
            update('blocked', reason='Bridge summary exists without a completion receipt; manual inspection required')
            return 1
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        update('running_bridge')
        with (OUT / 'bridge_queue.log').open('x') as log:
            subprocess.run(['nvidia-smi'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            result_run = subprocess.run([PYTHON, '-u', 'scripts/run_v6_edge_sharpness_per_bridge.py', '--device', 'cuda'],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result_run.returncode != 0:
            update('failed', reason='Bridge diagnostic failed; see bridge_queue.log', exit_code=result_run.returncode)
            return 1
    data = json.loads(receipt.read_text())
    if not data.get('complete') or data.get('arms') != 23 or data.get('n_patient_rows') != 23 * 44 or not result.is_file():
        update('blocked', reason='Bridge receipt failed the cohort/arm checks')
        return 1
    while old_queue_running():
        update('waiting_for_prior_queue_to_exit')
        time.sleep(30)
    update('running_controls')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = ''
    result_run = subprocess.run([PYTHON, '-u', 'scripts/queue_v6_controls.py'], cwd=ROOT, env=env)
    if result_run.returncode:
        update('failed', reason='Control queue failed; inspect control_queue_status.json', exit_code=result_run.returncode)
        return result_run.returncode
    update('controls_complete', reason='v2 and multi-coil experiments and final handoff remain unimplemented')
    return 0


if __name__ == '__main__':
    sys.exit(main())
