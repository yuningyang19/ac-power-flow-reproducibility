"""Run comparable whole-path certificates on a nominal three-ray input."""

import argparse
import csv
import fcntl
from hashlib import file_digest
from math import isfinite
from pathlib import Path
import resource
import sys
from time import perf_counter, sleep

from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from mixed import Grid, Restriction, methods
from lee_local import ExactPolarBox
from published_tracking import trace
from rectangular_baselines import DegreeLP, Rectangular, Zhu, search


MOVING = 'predictor_center'
TRACKING = 'guillemot_lairez2024'
POLAR = ('nguyen', 'lee', 'lee_local', 'lee_exact_polar', 'absorb_slope', MOVING)
RECTANGULAR = ('zhu2026', 'degree2024')
CONTINUATION = ('duff_lee_fixed2024', 'duff_lee_tilted2024', TRACKING, 'kisun2025')
LEGACY = ('fixed_box', 'moving_box')
FIELDS = (
    'case', 'source_buses', 'buses', 'level', 'direction', 'method', 'cpf_coarse', 'cpf',
    'cpf_state', 'margin', 'state', 'setup_s', 'online_s', 'budget_s', 'budget_unit',
    'steps', 'attempts', 'accepted', 'detail', 'peak_rss_gib', 'input_sha256',
)


def references(path, case, wait=False):
    while True:
        if path.is_file():
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) == 3 and all(row.get('state') for row in rows):
                break
        if not wait:
            raise ValueError(f'expected three CPF records for {case}')
        sleep(2)
    rows.sort(key=lambda row: int(row['direction']))
    if [int(row['direction']) for row in rows] != [0, 1, 2]:
        raise ValueError(f'expected three CPF records for {case}')
    if any(row['case'] != case or row['state'] not in ('nose', 'cpf_unresolved', 'cpf_disagrees')
           for row in rows):
        raise ValueError(f'unexpected numerical reference for {case}')
    return rows


def save_row(writer, ref, method, digest, setup, result, budget, unit):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    margin = result['margin']
    cpf = float(ref['cpf'])
    if (ref['state'] == 'nose' and isfinite(margin) and margin > cpf * (1 + 1e-6)):
        raise ValueError(f"{ref['case']} direction {ref['direction']}: margin exceeds numerical fold")
    row = dict(ref, level=0, method=method, cpf_state=ref['state'], setup_s=setup,
               budget_s=budget, budget_unit=unit, input_sha256=digest,
               peak_rss_gib=rss / (2**30 if sys.platform == 'darwin' else 2**20))
    row.update(result)
    writer.writerow(row)


def certificate_search(data, grid, method, seconds, box_library):
    started = perf_counter()
    if method in POLAR:
        if method == 'lee_exact_polar':
            certificate = ExactPolarBox(grid, 'lee', memory_gib=150, implicit_abs=True,
                                        coefficient_threads=4)
        elif method == 'lee_local':
            certificate = Restriction(grid, 'lee', memory_gib=150, implicit_abs=True,
                                      coefficient_threads=4, lee_local_angles=True)
        else:
            certificate = methods(grid, method, 4)
        setup = perf_counter() - started
        results = [
            dict(margin=margin, online_s=online, state=state, steps=steps, detail=detail)
            for margin, online, state, steps, detail in certificate.search_batch(
                grid.change[:, :3], 150, seconds, 11
            )
        ]
        return setup, results

    results = []
    if method in LEGACY:
        from continuation_boxes import Box, Model, kernels, trace as trace_box
        storage_gib = 80 * (grid.buses - 1)**2 / 2**30
        if storage_gib > 150:
            raise MemoryError(f'legacy box projection requires {storage_gib:.2f} GiB')
        model = Model(data)
        box = Box(model, 'exact', kernels(box_library), method == 'moving_box')
        setup = perf_counter() - started
        for j in range(3):
            events, _, online, _, state = trace_box(box, model.rhs[:, j], float('inf'),
                                                    seconds, 512, .125)
            bounded = [(attempt, margin) for attempt, time, margin in events if time <= seconds]
            attempts, margin = bounded[-1] if bounded else (0, 0.)
            results.append(dict(margin=margin, online_s=online, state=state,
                                attempts=attempts, accepted=len(bounded)))
        return setup, results

    model = Rectangular(grid)
    model.check_equations()
    states, terms = model.quadratic.shape
    storage_gib = 8 * states * (terms + (3 * states if method == 'zhu2026' else 0)) / 2**30
    if storage_gib > 150:
        raise MemoryError(f'rectangular projection requires {storage_gib:.2f} GiB')
    if method in RECTANGULAR:
        projection = model.absolute_projection(4)
        certificate = (Zhu if method == 'zhu2026' else DegreeLP)(model, projection)
        setup = perf_counter() - started
        print(method, 'setup', round(setup, 2), flush=True)
        for j in range(3):
            margin, online, state, steps, detail = search(certificate, j, seconds, 150)
            results.append(dict(margin=margin, online_s=online, state=state,
                                steps=steps, detail=detail))
            print(j, margin, state, flush=True)
    else:
        setup = perf_counter() - started
        for j in range(3):
            margin, _, online, attempts, accepted, state = trace(
                model, model.directions[:, j], float('inf'), method, seconds, 1
            )
            results.append(dict(margin=margin, online_s=online, state=state,
                                attempts=attempts, accepted=accepted))
            print(j, margin, state, flush=True)
    return setup, results


def run(source, reference, output, method, seconds, wait_reference, box_library):
    case = source.stem.removesuffix('_dir0')
    refs = None if wait_reference else references(reference, case)
    with source.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    data = loadmat(source)
    grid = Grid(data)
    unit = 'three_ray_batch' if method in POLAR else 'direction'
    started = perf_counter()
    try:
        setup, results = certificate_search(data, grid, method, seconds, box_library)
    except MemoryError as error:
        setup = perf_counter() - started
        results = [dict(margin=float('nan'), online_s=0., state='setup_failed',
                        detail=str(error)) for _ in range(3)]

    print(case, method, 'search completed', flush=True)
    refs = refs if refs is not None else references(reference, case, wait=True)
    if any(int(row['buses']) != grid.buses for row in refs):
        raise ValueError(f'CPF dimensions do not match input for {case}')
    pending = output.with_suffix('.tmp')
    with pending.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for ref, result in zip(refs, results, strict=True):
            save_row(writer, ref, method, digest, setup, result, seconds, unit)
    pending.replace(output)
    print(case, method, 'completed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('method', choices=POLAR + RECTANGULAR + CONTINUATION + LEGACY)
    parser.add_argument('--box-library', type=Path)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--wait-reference', action='store_true',
                        help='run the certificate while the paired CPF reference is computed')
    args = parser.parse_args()
    if args.method in LEGACY and args.box_library is None:
        parser.error('--box-library is required for a legacy interval box')
    seconds = args.seconds if args.seconds is not None else (360. if args.method in POLAR else 120.)
    if seconds <= 0:
        parser.error('--seconds must be positive')
    with args.output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.output.exists():
            with threadpool_limits(limits=1):
                run(args.input, args.reference, args.output, args.method, seconds,
                    args.wait_reference, args.box_library)
