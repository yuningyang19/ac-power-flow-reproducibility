"""Run one single-segment method on three directions and their fixed targets."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from mixed import Grid, Restriction, methods


class ExactPolarBox(Restriction):
    """Exact scalar feature ranges for Lee's original polar coordinates."""

    def lee_bounds(self, lo, up):
        grid = self.grid
        m = grid.edges
        theta_lo, theta_up = lo[:m], up[:m]
        v_lo, v_up = lo[m:], up[m:]
        voltage = np.zeros((2, grid.buses))
        voltage[:, grid.pq] = (v_lo, v_up)
        a, b = voltage[:, None, grid.f], voltage[None, :, grid.t]
        vf, vt = grid.mag[grid.f], grid.mag[grid.t]
        base = vf * vt
        change = vt*a + vf*b + a*b
        product = (vf+a) * (vt+b)

        near = np.clip(0., theta_lo, theta_up)
        far = np.maximum(np.abs(theta_lo), np.abs(theta_up))
        cos_lo = a*b - 2*product*np.sin(far/2)**2
        cos_up = a*b - 2*product*np.sin(near/2)**2

        # Interior extrema satisfy product*cos(theta) = base. When the
        # product is smaller than base there is no stationary point, and
        # testing the feasible clipped zero in addition to endpoints is harmless.
        positive_change = np.maximum(change, 0.)
        critical = np.arctan2(np.sqrt(positive_change*(2*base+positive_change)), base)
        angles = (theta_lo, theta_up, np.clip(-critical, theta_lo, theta_up),
                  np.clip(critical, theta_lo, theta_up))
        sine_values = []
        for angle in angles:
            sine = np.sin(angle)
            sine_values.append(change*sine + base*(sine-angle))
        sine = np.stack(sine_values)
        return (
            np.r_[cos_lo.min(axis=(0, 1)), sine.min(axis=(0, 1, 2)),
                  np.clip(0., v_lo, v_up)**2],
            np.r_[cos_up.max(axis=(0, 1)), sine.max(axis=(0, 1, 2)),
                  np.maximum(v_lo**2, v_up**2)],
        )


class MovingExactPolarBox(ExactPolarBox):
    """Lee's polar features with a scaled predictor region and a uniform remainder box."""

    def __init__(self, grid, slabs, **kwargs):
        if slabs < 1:
            raise ValueError('at least one interpolation slab is required')
        self.slabs = slabs
        super().__init__(grid, 'lee', **kwargs)

    def domain_batch(self, lo, up, ends):
        return super().domain_batch(np.minimum(0., ends+lo), np.maximum(0., ends+up), ends)

    def scaled_bounds(self, lo, up):
        """Bound g(t*z)/t on one common feature box for every t in [0, 1]."""
        grid = self.grid
        m = grid.edges
        lower = np.zeros(2*m+len(grid.pq))
        upper = np.zeros_like(lower)
        # The t=0 limit is zero. At each positive node, reuse the exact
        # componentwise Lee extrema over the scaled polar feature box.
        for step in range(1, self.slabs+1):
            t = step/self.slabs
            left, right = self.lee_bounds(t*lo, t*up)
            np.minimum(lower, left/t, out=lower)
            np.maximum(upper, right/t, out=upper)

        voltage = np.zeros((2, grid.buses))
        voltage[:, grid.pq] = (lo[m:], up[m:])
        vf, vt = grid.mag[grid.f], grid.mag[grid.t]
        a_lo, a_up = voltage[:, grid.f]
        b_lo, b_up = voltage[:, grid.t]
        ab = np.maximum(-a_lo, a_up)*np.maximum(-b_lo, b_up)
        angle = np.maximum(-lo[:m], up[:m])
        product = (vf+a_up)*(vt+b_up)
        linear = np.maximum(-vt*a_lo-vf*b_lo, vt*a_up+vf*b_up)
        # For f(s) = (vf+s*a)(vt+s*b) times sin(s*angle) or cos(s*angle),
        # bound |f'''| by the product rule. The normalized remainder has
        # second derivative bounded by this number / 3. Linear interpolation
        # between adjacent t nodes costs at most a further factor of 1/(8*slabs^2).
        third_derivative = angle*(6*ab + angle*(3*(linear+2*ab) + product*angle))
        pad = third_derivative/(24*self.slabs**2)
        lower[:m] -= pad
        lower[m:2*m] -= pad
        upper[:m] += pad
        upper[m:2*m] += pad
        return lower, upper

    def image_many(self, lo, up, ends):
        good = self.domain_batch(lo, up, ends)
        lower = np.full_like(lo, -np.inf)
        upper = np.full_like(up, np.inf)
        if np.any(good):
            state_lo = np.minimum(0., ends[:, good]+lo[:, good])
            state_up = np.maximum(0., ends[:, good]+up[:, good])
            bounds = [self.scaled_bounds(a, b) for a, b in zip(state_lo.T, state_up.T)]
            g_lo, g_up = (np.stack(values, axis=1) for values in zip(*bounds))
            lower[:, good], upper[:, good] = self.nonlinear_range(g_lo, g_up)
        return lower, upper


def build_method(grid, name, slabs=8):
    settings = dict(memory_gib=150, implicit_abs=True, coefficient_threads=4)
    if name == 'lee_local':
        return Restriction(grid, 'lee', lee_local_angles=True, **settings)
    if name == 'lee_exact_polar':
        return ExactPolarBox(grid, 'lee', **settings)
    if name == 'lee_exact_polar_moving':
        return MovingExactPolarBox(grid, slabs, **settings)
    return methods(grid, name, 4)


def run(args):
    case = args.input.stem.removesuffix('_dir0')
    with args.input.open('rb') as stream:
        input_hash = file_digest(stream, 'sha256').hexdigest()
    grid = Grid(loadmat(args.input))
    directions = grid.change[:, :3]
    archive = args.anchor
    with archive.open() as stream:
        refs = {int(r['direction']): r for r in csv.DictReader(stream)
                if r['case'] == case and r['level'] == '0'
                and r['method'] == 'predictor_center'}
    targets = np.array([.95 * float(refs[j]['margin']) for j in range(3)])
    start = perf_counter()
    method = build_method(grid, args.method, args.slabs)
    setup = perf_counter() - start
    outcomes = (method.search_batch(directions, 150, args.seconds, 11)
                if not args.targets_only else [(np.nan, 0., 'not_run', 0, '')] * 3)

    start = perf_counter()
    changes = directions * targets
    endpoints = (method.A @ method.lu.solve(changes) if method.method == 'lee'
                 else grid.injection[:, None] + changes)
    states, iterations = method.verify_batch(endpoints, 150, start + args.seconds)
    target_time = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gib = rss / (2**30 if sys.platform == 'darwin' else 2**20)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('case level direction method cpf margin state online_s steps detail '
                        'setup_s peak_rss_gib target target_state target_steps target_batch_s '
                        'search_cap_s input_sha256'.split())
        for j, (margin, online, state, steps, detail) in enumerate(outcomes):
            writer.writerow((case, 0, j, args.method, refs[j]['cpf'], margin, state,
                             online, steps, detail, setup, peak_gib, targets[j], states[j],
                             iterations[j], target_time, args.seconds, input_hash))
    print(case, args.method, [outcome[2] for outcome in outcomes],
          [round(100*outcome[0]/float(refs[j]['cpf']), 3)
           for j, outcome in enumerate(outcomes)], states.tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('method', choices=('lee', 'lee_local', 'lee_exact_polar',
                                           'lee_exact_polar_moving',
                                           'nguyen', 'absorb_slope', 'predictor_center'))
    parser.add_argument('--anchor', type=Path, required=True,
                        help='earlier predictor_center search output for the preset targets')
    parser.add_argument('--seconds', type=float, default=360.)
    parser.add_argument('--targets-only', action='store_true')
    parser.add_argument('--slabs', type=int, default=8, help='parameter slabs for moving Lee')
    with threadpool_limits(limits=1):
        run(parser.parse_args())
