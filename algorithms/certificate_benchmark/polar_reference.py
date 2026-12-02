"""Recheck numerical folds on the exact exported fixed-bus model."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.sparse import bmat, csc_matrix, diags, hstack, vstack
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from mixed import Grid


class PolarPath:
    """Follow the fixed-type solution branch in polar coordinates."""

    def __init__(self, grid, direction):
        self.grid = grid
        self.direction = -grid.change[:, direction]
        self.corrector_tol = 1e-9

    def mismatch(self, state, loading):
        g = self.grid
        phase, rho = np.zeros(g.buses), np.zeros(g.buses)
        phase[g.ns], rho[g.pq] = state[:len(g.ns)], state[len(g.ns):]
        v = g.voltage * np.exp(rho + 1j * phase)
        s = v * (g.Y @ v).conj()
        products = diags(v) @ g.Y.conj() @ diags(v.conj())
        theta = 1j * (diags(s) - products)
        magnitude = diags(s) + products
        part = hstack((theta[:, g.ns], magnitude[:, g.pq]), format='csr')
        J = vstack((part[g.ns].real, part[g.pq].imag), format='csc')
        return g.pack(s) - g.injection + loading * self.direction, J


    def correct(self, predicted, tangent):
        point = predicted.copy()
        for _ in range(13):
            f, J = self.mismatch(point[:-1], point[-1])
            err = np.r_[f, tangent @ (point - predicted)]
            converged = np.linalg.norm(err, np.inf) < self.corrector_tol
            rhs = np.r_[np.zeros(len(f)), 1.] if converged else err
            update = self.bordered_solve(J, tangent, rhs)
            if converged:
                next_tangent = update
                return point, next_tangent / np.linalg.norm(next_tangent)
            point -= update
        raise RuntimeError('continuation corrector did not converge')

    def bordered_solve(self, J, tangent, rhs):
        try:
            response, slope = splu(J).solve(np.column_stack((rhs[:-1], self.direction))).T
            denominator = tangent[-1] - tangent[:-1] @ slope
            load = (rhs[-1] - tangent[:-1] @ response) / denominator
            state = response - load * slope
            scale = max(1., np.linalg.norm(rhs, np.inf))
            if (np.isfinite(load) and
                    np.linalg.norm(J @ state + load * self.direction - rhs[:-1], np.inf) < 1e-9 * scale and
                    abs(tangent[:-1] @ state + tangent[-1] * load - rhs[-1]) < 1e-9 * scale):
                return np.r_[state, load]
        except RuntimeError:
            pass
        augmented = bmat([[J, csc_matrix(self.direction[:, None])],
                          [csc_matrix(tangent[None, :-1]), csc_matrix(tangent[-1:][None, :])]],
                         format='csc')
        return splu(augmented).solve(rhs)

    def fold(self, state, base, step):
        point = np.r_[state, base]
        _, J = self.mismatch(point[:-1], base)
        tangent = np.r_[splu(J).solve(-self.direction), 1.]
        tangent /= np.linalg.norm(tangent)
        for _ in range(2000):
            try:
                new_point, new_tangent = self.correct(point + step * tangent, tangent)
            except RuntimeError:
                step /= 2
                if step < 1e-7:
                    raise
                continue
            if new_tangent[-1] <= 0:
                left, right = point, new_point
                for _ in range(34):
                    if np.linalg.norm(right - left) <= 1e-8:
                        return (left[-1] + right[-1]) / 2 - base
                    chord = right - left
                    middle, direction = self.correct((left + right) / 2, chord / np.linalg.norm(chord))
                    if direction[-1] > 0:
                        left = middle
                    else:
                        right = middle
                raise RuntimeError('numerical fold bracket did not shrink')
            point, tangent = new_point, new_tangent
        raise RuntimeError('no fold within the continuation budget')


def main(args):
    with args.output.open('w', newline='') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow(('case', 'level', 'direction', 'cpf_a', 'cpf_b', 'cpf_s', 'state'))
        for path in args.inputs:
            case, level = path.stem.rsplit('_dir', 1)
            grid = Grid(loadmat(path))
            directions = args.directions if args.directions is not None else range(grid.change.shape[1])
            if not all(0 <= j < grid.change.shape[1] for j in directions):
                raise ValueError(f'invalid direction for {case}')
            for j in directions:
                tick = perf_counter()
                model = PolarPath(grid, j)
                init = np.zeros(len(model.direction))
                folds = []
                for step in args.arc_steps:
                    try:
                        folds.append(model.fold(init, 0, step))
                    except RuntimeError:
                        folds.append(np.nan)
                consistent = np.isclose(*folds, rtol=2e-7, atol=2e-9)
                out.writerow((case, level, j, *folds, perf_counter() - tick,
                              'consistent' if consistent else 'unresolved'))
                stream.flush()
                print(case, level, j, *folds, consistent, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('inputs', nargs='+', type=Path)
    p.add_argument('--directions', nargs='+', type=int)
    p.add_argument('--arc-steps', nargs=2, type=float, default=(.09, .07))
    with threadpool_limits(limits=1):
        args = p.parse_args()
        if not all(np.isfinite(step) and step > 0 for step in args.arc_steps):
            p.error('--arc-steps requires two finite positive numbers')
        main(args)
