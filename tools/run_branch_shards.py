#!/usr/bin/env python3
"""Collect independently audited rollout chunks, then merge without resampling."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from audit_branch_rollouts import audit


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('existing artifact differs: '+str(path))
    else:
        with path.open('x') as f:
            json.dump(value, f, indent=2); f.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock)
    for path, expected in lock['file_sha256'].items():
        if digest(path) != expected:
            raise ValueError('locked input changed: '+path)
    if args.out.exists():
        audit(args.out, args.lock)
        print('Merged dataset already complete and audited.')
        return
    roots = read(lock['positions'])
    width = lock['roots_per_shard']
    if not 1 <= width <= 128:
        raise ValueError('invalid chunk size')
    directory = Path(str(args.out)+'.shards')
    directory.mkdir(exist_ok=True)
    reports = []
    for start in range(0, len(roots), width):
        prefix = directory / f'roots_{start:04d}'
        positions = Path(str(prefix)+'.positions.json')
        report = Path(str(prefix)+'.json')
        child_lock_path = Path(str(prefix)+'.lock.json')
        write_once(positions, roots[start:start+width])
        child_lock = copy.deepcopy(lock)
        child_lock.update({'positions': str(positions), 'seed_start': lock['seed_start']+start*lock['rollouts_per_action']})
        child_lock['file_sha256'][str(positions)] = digest(positions)
        write_once(child_lock_path, child_lock)
        if not report.exists():
            # Preserve incomplete attempts, then repeat only this small chunk.
            prior = list(directory.glob(prefix.name+'.json.*'))
            if prior:
                attempt = 1
                while Path(str(prefix)+f'.failed_{attempt}').exists():
                    attempt += 1
                saved = Path(str(prefix)+f'.failed_{attempt}'); saved.mkdir()
                for path in prior: path.rename(saved/path.name)
            command = ['build/src/tools/branch_rollout_1v1', '--positions', str(positions),
                       '--parent', lock['parent'], '--rollouts', str(lock['rollouts_per_action']),
                       '--seed', str(child_lock['seed_start']), '--workers', str(lock['workers']),
                       '--device', lock['device'], '--cohort', str(lock['cohort']),
                       '--max-batch', str(lock['max_batch']), '--out', str(report)]
            write_once(Path(str(prefix)+'.command.json'), command)
            with Path(str(prefix)+'.log').open('a') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        verified = audit(report, child_lock_path)
        write_once(Path(str(prefix)+'.analysis.json'), verified)
        reports.append((start, report, read(report)))
        print(f'Audited roots {start}..{start+len(roots[start:start+width])-1}', flush=True)
    merged = copy.deepcopy(reports[0][2])
    merged.update({'positions': lock['positions'], 'seed_start': lock['seed_start'],
                   'results': [], 'reference_fp64_checks': [], 'shards': []})
    sums = ['source_games_verified', 'continuations', 'reference_continuations_verified',
            'reference_margin_mismatches', 'reference_value_turns_checked', 'afterstate_rows', 'elapsed_seconds']
    maxima = ['max_reference_value_error', 'max_saved_feature_nn_error']
    for key in sums+maxima: merged[key] = 0
    variable = set(sums+maxima+['positions', 'seed_start', 'results', 'reference_fp64_checks'])
    csv_tmp = Path(str(args.out)+'.samples.csv.partial')
    features_tmp = Path(str(args.out)+'.afterstates.f32.partial')
    with csv_tmp.open('w') as csv_out, features_tmp.open('wb') as features_out:
        writer = None
        for start, report, data in reports:
            for key, value in reports[0][2].items():
                if key not in variable and data[key] != value:
                    raise ValueError('incompatible chunk metadata: '+key)
            for key in sums: merged[key] += data[key]
            for key in maxima: merged[key] = max(merged[key], data[key])
            for entry in data['results']:
                merged['results'].append({**entry, 'root': entry['root']+start})
            for entry in data['reference_fp64_checks']:
                merged['reference_fp64_checks'].append({**entry, 'root': entry['root']+start})
            merged['shards'].append({'first_root': start, 'report': str(report), 'report_sha256': digest(report)})
            with Path(str(report)+'.samples.csv').open() as f:
                reader = csv.DictReader(f)
                if writer is None:
                    writer = csv.DictWriter(csv_out, fieldnames=reader.fieldnames); writer.writeheader()
                for row in reader:
                    row['root'] = str(int(row['root'])+start)
                    writer.writerow(row)
            with Path(str(report)+'.afterstates.f32').open('rb') as f:
                shutil.copyfileobj(f, features_out)
    csv_tmp.replace(str(args.out)+'.samples.csv')
    features_tmp.replace(str(args.out)+'.afterstates.f32')
    write_once(args.out, merged)
    verified = audit(args.out, args.lock)
    write_once(Path(str(args.out)+'.merge_audit.json'), verified)
    print('Merged and independently audited all chunks.', flush=True)


if __name__ == '__main__':
    main()
