"""Pair DNT's base-centered infinity-norm certificate with the moving polytope."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from mixed import Grid
from rectangular_baselines import Rectangular, check_linear_residual


def reference_panel(root, cases):
    references = {}
    for case in cases:
        with (root / f'{case}-predictor_center.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                references[case, int(row['direction'])] = row
    return references


def projected_rows(model, transpose, indices):
    n = len(model.state)
    rhs = np.zeros((n, len(indices)), order='F')
    rhs[indices, np.arange(len(indices))] = 1.
    return transpose @ model.lu.solve(rhs, 'T')


def row_absolute_bounds(model, transpose, workers, seconds):
    """Evaluate ||M^Q||_infty in row blocks without storing the dense projection."""
    n = len(model.state)
    start = perf_counter()

    def block(first):
        if perf_counter() - start >= seconds:
            raise TimeoutError
        indices = np.arange(first, min(first + 32, n))
        return np.abs(projected_rows(model, transpose, indices)).sum(axis=0)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(block, range(0, n, 32))))


def sampled_gain(model, predictors):
    """Evaluate the quadratic map at explicit points of the unit box."""
    rng = np.random.default_rng(8003)
    n = len(model.state)
    scale = np.abs(predictors).max(axis=0)
    normalized = np.divide(predictors, scale, out=np.zeros_like(predictors), where=scale > 0)
    vertices = rng.choice([-1., 1.], size=(n, 24))
    z = np.column_stack((normalized, np.sign(normalized), np.ones(n),
                         np.r_[np.ones(n // 2), -np.ones(n // 2)], vertices))
    rhs = model.quadratic @ model.monomials(z)
    values = model.lu.solve(rhs)
    check_linear_residual(model.jacobian, values, rhs)
    return float(np.abs(values).max())


def shor_gain(model, transpose, row_bounds, lower, seconds):
    """Bound DNT's real Shor relaxation using the existing diagonal-dual solver."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'line_admm'))
    from panel import box_component

    n = len(model.state)
    start = perf_counter()
    upper = 0.
    solved = 0
    status = 'resolved'
    for i in np.argsort(-row_bounds):
        cap = row_bounds[i]
        if cap <= upper:
            break
        if perf_counter() - start >= seconds:
            upper = max(upper, cap)
            status = 'partial'
            break
        coeffs = projected_rows(model, transpose, np.array([i]))[:, 0]
        matrix = np.zeros((n, n))
        matrix[model.left, model.right] = coeffs / 2
        matrix += matrix.T.copy()
        for sign in (-1, 1):
            # box_component reports 2x the real quadratic objective for its
            # complex realification. Here all state variables are already real.
            lo, hi = box_component(sign * matrix)
            lower = max(lower, lo / 2)
            upper = max(upper, min(cap, hi / 2))
            solved += 1
    return upper, lower, solved, status


def margin(gain, slope):
    return 1. / (4. * gain * slope) if gain > 0 and slope > 0 else float('inf')


def run(source, references, workers, setup_seconds, sdp_states, sdp_seconds):
    case = source.stem.removesuffix('_dir0')
    with source.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    grid = Grid(loadmat(source))
    tick = perf_counter()
    model = Rectangular(grid)
    model.check_equations()
    transpose = model.quadratic.T.tocsr()
    base_setup_s = perf_counter() - tick
    predictors, direction_s = [], []
    for direction in model.directions.T:
        tick = perf_counter()
        predictors.append(model.lu.solve(direction))
        direction_s.append(perf_counter() - tick)
    predictors = np.column_stack(predictors)
    tick = perf_counter()
    witness = sampled_gain(model, predictors)
    witness_s = perf_counter() - tick
    tick = perf_counter()
    try:
        rows = row_absolute_bounds(model, transpose, workers, setup_seconds)
        absolute = float(rows.max())
    except TimeoutError:
        rows = None
        absolute = float('nan')
    absolute_s = perf_counter() - tick
    shor, shor_lower, sdp_s, sdps = float('nan'), float('nan'), 0., 0
    sdp_status = 'skipped'
    if rows is not None:
        np.testing.assert_array_less(witness, absolute * (1 + 1e-8))
        if len(model.state) <= sdp_states:
            tick = perf_counter()
            shor, shor_lower, sdps, sdp_status = shor_gain(
                model, transpose, rows, witness, sdp_seconds)
            sdp_s = perf_counter() - tick
            np.testing.assert_array_less(shor_lower, shor * (1 + 1e-8))
            np.testing.assert_array_less(shor, absolute * (1 + 1e-8))

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gib = rss / (2**30 if sys.platform == 'darwin' else 2**20)
    for j in range(3):
        ref = references[case, j]
        if int(ref['buses']) != grid.buses:
            raise ValueError(f'{case} dimension mismatch in archive')
        cpf = float(ref.get('cpf_used') or ref['cpf'])
        moving = float(ref['margin'])
        slope = np.abs(predictors[:, j]).max()
        fast = margin(absolute, slope) if np.isfinite(absolute) else float('nan')
        tight = margin(shor, slope) if np.isfinite(shor) else float('nan')
        ceiling = margin(witness, slope)
        for value in (fast, tight):
            if np.isfinite(value) and value > min(cpf, ceiling) * (1 + 1e-6):
                raise ValueError(f'{case} direction {j} exceeds CPF or exact-DNT ceiling')
        yield dict(case=case, buses=grid.buses, pq=len(grid.pq),
                   pv=len(grid.ns) - len(grid.pq), direction=j, cpf=cpf, moving=moving,
                   dnt_absolute=fast, dnt_shor=tight, dnt_exact_ceiling=ceiling,
                   gain_witness=witness, gain_absolute=absolute, gain_shor=shor,
                   gain_shor_lower=shor_lower, direction_s=direction_s[j],
                   base_setup_s=base_setup_s, absolute_projection_s=absolute_s,
                   witness_s=witness_s, shor_s=sdp_s, signed_sdps=sdps, shor_state=sdp_status,
                   absolute_state='resolved' if rows is not None else 'setup_timeout',
                   peak_rss_gib=rss_gib, regenerated_sha256=digest,
                   archived_sha256=ref.get('input_sha256', ''))


def main(args):
    references = reference_panel(args.margins, args.cases)
    with args.output.open('w', newline='') as stream:
        writer = None
        for case in args.cases:
            source = args.inputs / f'{case}_dir0.mat'
            rows = list(run(source, references, args.workers, args.setup_seconds,
                            args.sdp_max_states, args.sdp_seconds))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(case, rows[0]['absolute_state'], rows[0]['shor_state'],
                  round(rows[0]['absolute_projection_s'], 2),
                  round(float(np.median([100*r['dnt_absolute']/r['cpf'] for r in rows])), 5),
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--margins', type=Path, required=True,
                        help='directory of newly generated predictor_center CSVs')
    parser.add_argument('--cases', nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--setup-seconds', type=float, default=360.)
    parser.add_argument('--sdp-max-states', type=int, default=234)
    parser.add_argument('--sdp-seconds', type=float, default=120.)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
