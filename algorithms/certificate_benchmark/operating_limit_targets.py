"""Freeze first-limit loads before comparing certificates at fixed targets."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from operating_limits import (
    Grid, METHODS, OperatingLimits, build_method, minima, reference, verify_fixed_targets,
)


PLAN = json.loads((Path(__file__).resolve().parents[2] / 'config/operating_target_plan.json').read_text())
FRACTIONS = PLAN['target_fractions']
TARGET_COLUMNS = [f'target_{round(100*fraction)}_lambda' for fraction in FRACTIONS]
REFERENCE_FIELDS = (
    'case buses seed status reason direction direction_label reference_coarse reference reference_event '
    'reference_mw mw_per_lambda base_v_slack_pu base_q_slack_pu base_mva_slack_pu input_sha256'
).split() + TARGET_COLUMNS
RESULT_FIELDS = (
    'case buses seed direction direction_label method reference_event reference_mw '
    'target_fraction target_lambda target_mw state width_iterations setup_s batch_s '
    'budget_s input_sha256 frozen_targets_sha256'
).split()


def input_signature(data):
    """Hash the arrays used by the comparison, independent of the MAT file header."""
    digest = sha256()
    for name in ('bus', 'branch', 'gen', 'baseMVA', 'dp', 'dq'):
        array = np.asarray(data[name], dtype='<f8', order='C')
        digest.update(f'{name}:{array.shape}:'.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_rows(path, fields, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def classify_path(grid, limits, data, direction, info):
    mw_per_lambda = float(data['dp'][:, direction].sum())
    row = dict(info, direction=direction, direction_label=PLAN['directions'][direction],
               mw_per_lambda=mw_per_lambda)
    if mw_per_lambda <= 0 or not np.any(grid.change[:, direction]):
        return dict(row, status='excluded', reason='zero loading direction')
    try:
        coarse, coarse_event = reference(grid, limits, direction, PLAN['continuation_steps'][0])
        fine, event = reference(grid, limits, direction, PLAN['continuation_steps'][1])
    except RuntimeError as error:
        return dict(row, status='excluded', reason=str(error))
    row.update(reference_coarse=coarse, reference=fine, reference_event=event,
               reference_mw=fine*mw_per_lambda)
    if event != coarse_event or not np.isclose(coarse, fine, rtol=2e-6, atol=3e-9):
        return dict(row, status='excluded', reason=f'continuation steps disagree ({coarse_event}, {event})')
    if event == 'fold' or fine <= 0:
        return dict(row, status='excluded', reason='no positive operating-limit event before the fold')
    targets = {key: fraction*fine for key, fraction in zip(TARGET_COLUMNS, FRACTIONS, strict=True)}
    return dict(row, status='eligible', **targets)


def freeze(args):
    rows = []
    for source in PLAN['pglib_sources']:
        name = Path(source).name
        path = args.inputs / f'{name}.mat'
        if not path.exists():
            marker = path.with_suffix('.excluded')
            reason = marker.read_text().strip() if marker.exists() else 'no interior export'
            rows.append(dict(case=name, status='excluded', reason=reason))
            print(name, reason, flush=True)
            continue
        data = loadmat(path)
        grid = Grid(data)
        limits = OperatingLimits(data, grid)
        base = minima(limits.point_slacks(np.zeros(len(grid.ns)+len(grid.pq)), 0., 0))
        info = dict(case=name, buses=grid.buses, seed=data['seed'].item(),
                    base_v_slack_pu=base['voltage'], base_q_slack_pu=base['reactive'],
                    base_mva_slack_pu=base['thermal'], input_sha256=input_signature(data))
        if min(base.values()) <= 0:
            rows.append(dict(info, status='excluded', reason='nonpositive base slack'))
            print(name, 'nonpositive base slack', base, flush=True)
            continue
        for direction in range(len(PLAN['directions'])):
            row = classify_path(grid, limits, data, direction, info)
            rows.append(row)
            print(name, direction, row['status'], row.get('reference_event', ''),
                  row.get('reference_mw', row.get('reason', '')), flush=True)
    write_rows(args.output, REFERENCE_FIELDS, rows)


def run(args):
    with args.frozen.open() as stream:
        rows = [row for row in csv.DictReader(stream)
                if row['status'] == 'eligible' and row['case'] == args.input.stem]
    rows.sort(key=lambda row: int(row['direction']))
    if not rows:
        raise ValueError(f'no frozen targets for {args.input.stem}')
    data = loadmat(args.input)
    signature = input_signature(data)
    if any(row['input_sha256'] != signature for row in rows):
        raise ValueError(f'input does not match the frozen targets for {args.input.stem}')
    grid = Grid(data)
    limits = OperatingLimits(data, grid)
    indices = np.array([int(row['direction']) for row in rows])
    loadings = np.array([[float(row[col]) for row in rows] for col in TARGET_COLUMNS])
    start = perf_counter()
    method = build_method(grid, args.method)
    setup = perf_counter()-start
    seconds = args.seconds or PLAN['seconds_per_case_and_method']

    def check(lo, up, ends, trials, directions):
        states = []
        for a, b, end, trial, j in zip(lo.T, up.T, ends.T, trials, directions, strict=True):
            slack = minima(limits.candidate(method, args.method, a, b, end, trial, j))
            states.append('+'.join(kind for kind, value in slack.items() if value < 0) or 'verified')
        return np.array(states, dtype=object)

    outcomes, steps, elapsed = verify_fixed_targets(
        method, grid, indices, loadings, PLAN['max_width_iterations'], seconds, check,
    )
    frozen_hash = sha256(args.frozen.read_bytes()).hexdigest()
    results = []
    for j, row in enumerate(rows):
        for k, fraction in enumerate(FRACTIONS):
            loading = loadings[k,j]
            results.append(dict(
                **{key: row[key] for key in ('case','buses','seed','direction','direction_label',
                                             'reference_event','reference_mw')},
                method=args.method, target_fraction=fraction, target_lambda=loading,
                target_mw=loading*float(row['mw_per_lambda']), state=outcomes[j,k],
                width_iterations=steps[j,k], setup_s=setup, batch_s=elapsed, budget_s=seconds,
                input_sha256=signature, frozen_targets_sha256=frozen_hash,
            ))
    write_rows(args.output, RESULT_FIELDS, results)
    print(args.input.stem, args.method, outcomes.tolist(), f'{elapsed:.3f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser('freeze', help='evaluate the numerical references independently of all certificates')
    prepare.add_argument('inputs', type=Path)
    prepare.add_argument('output', type=Path)
    prepare.set_defaults(action=freeze)
    verify = commands.add_parser('run', help='check one archived case and one method')
    verify.add_argument('input', type=Path)
    verify.add_argument('frozen', type=Path)
    verify.add_argument('method', choices=METHODS)
    verify.add_argument('output', type=Path)
    verify.add_argument('--seconds', type=float)
    verify.set_defaults(action=run)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        args.action(args)
