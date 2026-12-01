#!/usr/bin/env python3
"""Record experiment status; stop monitoring after the validated completion marker."""
import datetime
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = ROOT / 'paper_media_v6' / 'over.txt'
LOG = ROOT / 'runs_v6_media' / 'experiment_monitor.jsonl'


def command(*args, timeout=20):
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=timeout, check=False)
        return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': str(exc)}


def main():
    if MARKER.is_file() and MARKER.read_text().strip() == 'over':
        return
    logs = {}
    for path in sorted((ROOT / 'runs_v6_media').glob('*/queue.log')):
        lines = path.read_text(errors='replace').splitlines()
        logs[str(path.relative_to(ROOT))] = lines[-1] if lines else ''
    queue_logs = set((ROOT / 'runs_v6_media').glob('v2_*.log'))
    queue_logs.update((ROOT / 'runs_v6_media').glob('*_queue.log'))
    for path in sorted(queue_logs):
        lines = path.read_text(errors='replace').splitlines()
        logs[str(path.relative_to(ROOT))] = lines[-1] if lines else ''
    processes = command('ps', '-eo', 'pid,etime,args')
    if 'stdout' in processes:
        processes['stdout'] = '\n'.join(line for line in processes['stdout'].splitlines()
            if any(term in line for term in ('train_baseline.py', 'train_regflow', 'train_v6_', 'eval_v6_', 'eval_baseline.py', 'eval_acdc_baseline.py', 'queue_v6_', 'queue_v2_', 'build_v2_preview', 'preprocess_v6_')))
    record = {'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'gpu': command('nvidia-smi', '--query-gpu=index,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'),
              'processes': processes, 'latest_training_lines': logs,
              'completed_training_summaries': len(list((ROOT / 'runs_v6_media').glob('*/training_summary.json')))}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    # Record actionable states without claiming to restart failed experiments.
    # Completed logs may contain old errors, so assess only currently active
    # training/evaluation processes for stale progress.
    active = processes.get('stdout', '')
    health = {'timestamp_utc': record['timestamp_utc'], 'alerts': [], 'gpu': record['gpu']}
    stages = [
        ('multicoil_v2_training', 'regflow_v2_mc_ky4', ROOT / 'runs_v6_media/regflow_v2_mc_ky4.log',
         ROOT / 'runs_v6_media/regflow_v2_mc_ky4/training_summary.json'),
        ('v2_dispersion_queue', 'queue_v2_k8.py', ROOT / 'runs_v6_media/v6_dynamic_k8_queue.log', None),
        ('v2_edge_queue', 'queue_v2_edge_bridge.py', ROOT / 'runs_v6_media/v6_dynamic_edge_queue.log', None),
        ('multicoil_evaluation_queue', 'queue_v6_mc_evaluations.py', ROOT / 'runs_v6_media/v6_dynamic_mc_eval_queue.log', None),
    ]
    health['stages'] = {}
    for name, marker, logfile, completed in stages:
        running = marker in active
        done = bool(completed and completed.is_file())
        age = round(time.time() - logfile.stat().st_mtime) if logfile.is_file() else None
        health['stages'][name] = {'process_seen': running, 'completion_file_seen': done, 'log_age_seconds': age}
        if name == 'multicoil_v2_training' and not done:
            if not running:
                health['alerts'].append(f'{name}: neither active process nor completion file found')
            elif age is not None and age > 1800:
                health['alerts'].append(f'{name}: no log update for {age} seconds')
    (ROOT / 'runs_v6_media/experiment_health.json').write_text(json.dumps(health, ensure_ascii=False, indent=2) + '\n')
    # Only invoke the completion gate after the final submission artifacts and
    # validation reports exist; the gate itself controls the over markers.
    prerequisites = [ROOT / 'RegFlow_SR_MedIA_paper_v6.zip', ROOT / 'RegFlow_SR_MedIA_audit_bundle_v6.zip',
                     ROOT / 'DELIVERABLES_LEDGER_V6_MedIA.md',
                     ROOT / 'final_media_handoff_v6/manifests/latex_validation.json',
                     ROOT / 'final_media_handoff_v6/manifests/checkpoint_data_integrity.json',
                     ROOT / 'final_media_handoff_v6/manifests/table_bootstrap_check.json',
                     ROOT / 'final_media_handoff_v6/manifests/figure_collision_check.json']
    if all(path.is_file() for path in prerequisites):
        completion = command('/home/shiquantao/miniconda3/envs/stadnet/bin/python',
                             str(ROOT / 'scripts/verify_v6_media_handoff.py'), timeout=600)
        with LOG.open('a') as stream:
            stream.write(json.dumps({'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                     'completion_check': completion}, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
