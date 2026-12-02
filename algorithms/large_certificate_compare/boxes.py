"""Sparse Newton predictors and componentwise box verification on matched rays."""

from ctypes import CDLL, c_int
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / 'large_normal'))
from benchmark import Model


def kernels(path):
    lib = CDLL(str(path))
    index = ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    values = ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    solve = lib.comparison_solve
    solve.argtypes = [c_int, index, index, values, index, index, values, values]
    solve.restype = None
    inverse = lib.inverse_rows
    inverse.argtypes = [c_int, index, index, values, index, index, values, index, values]
    inverse.restype = None
    return solve, inverse


class FactoredInverse:
    """Upper-bound |J^{-1}| applied to any nonnegative right-hand side."""

    def __init__(self, lu, kernel):
        self.L, self.U = lu.L, lu.U
        self.L.sort_indices()
        self.U.sort_indices()
        self.permute_rhs = np.argsort(lu.perm_r).astype(np.int32)
        self.unpermute_sol = lu.perm_c
        n = len(self.permute_rhs)
        assert np.array_equal(self.L.indices[self.L.indptr[:-1]], np.arange(n))
        assert np.array_equal(self.U.indices[self.U.indptr[1:] - 1], np.arange(n))
        self.kernel = kernel
        self.args = (n, self.L.indptr, self.L.indices, self.L.data,
                     self.U.indptr, self.U.indices, self.U.data)

    def __call__(self, v):
        work = v[self.permute_rhs]
        self.kernel(*self.args, work)
        return work[self.unpermute_sol]


class SignedInverse:
    """Preserve cancellations in the pure-square part using the exact inverse."""

    def __init__(self, lu, pq, diagonal, library):
        m = len(pq)
        factors = FactoredInverse(lu, library[0])
        inverse = np.zeros((2*m, 2*m))
        library[1](*factors.args, factors.permute_rhs, inverse.reshape(-1))
        self.order = factors.unpermute_sol
        self.inverse_order = np.argsort(self.order)
        self.diag_power = inverse[:, :m] * diagonal.real
        self.diag_power += inverse[:, m:] * np.where(pq, -diagonal.imag, 1.)
        self.diagonal_abs = abs(self.diag_power)
        np.abs(inverse, out=inverse)
        self.abs_inverse = inverse
        self.pq = pq

    def width(self, g, param, mag2, off, old, linear_source):
        order = self.order
        g, param = g[self.inverse_order], param[self.inverse_order]
        pq = self.pq
        controlled = (abs(g + 0.5 * (self.diag_power @ mag2)) +
                      0.5 * (self.diagonal_abs @ mag2) + param +
                      self.abs_inverse @ (np.r_[off, np.where(pq, off, 0.)] + linear_source))
        archival = (abs(g) + param +
                    self.abs_inverse @ (np.r_[old, np.where(pq, old, mag2)] + linear_source))
        return np.minimum(controlled, archival)[order]


class Box:
    def __init__(self, model, mode, library, affine=False, left=False):
        self.model = model
        self.mode = mode
        self.library = library
        self.affine = affine
        self.left = left
        self.cached = None
        self.abs_y = abs(model.Y)
        self.diagonal = model.Y.diagonal()
        self.off_y = abs(model.Y - diags(self.diagonal)).tocsr()
        self.m = len(self.diagonal)
        self.anchor = (SignedInverse(model.lu, model.pq, self.diagonal, library)
                       if mode == 'anchored' else None)

    def injections(self, y, d, lam):
        model, m = self.model, self.m
        v = y[:m] + 1j * y[m:]
        q = v * (model.Y @ v).conj()
        return model.J @ y + np.r_[q.real, np.where(model.pq, q.imag, abs(v)**2)] - lam * d

    def prepare_center(self, seed, d, load):
        model, m = self.model, self.m
        center = seed.copy()
        for _ in range(10):
            f = self.injections(center, d, load)
            J = model.jacobian(center[:m] + 1j * center[m:])
            lu = splu(J, options={'Equil': False})
            if np.linalg.norm(f, np.inf) < 1e-9:
                break
            center -= lu.solve(f)
            if not np.all(np.isfinite(center)) or np.linalg.norm(center, np.inf) > 10:
                return None
        else:
            return None
        preconditioner = model.lu if self.anchor is not None else lu
        g = preconditioner.solve(f)
        linear = abs(J-model.J).tocsr() if self.anchor is not None else None
        if self.affine:
            response = lu.solve(d)
            cross = model.cross(response)
            parameter_response = abs(preconditioner.solve(cross @ response))
            moving_center = 2 * abs(cross)
        else:
            parameter_response = abs(preconditioner.solve(d))
            moving_center = None
        if self.mode in ('exact', 'anchored'):
            inverse = self.anchor if self.anchor is not None else SignedInverse(lu, model.pq, self.diagonal, self.library)
        else:
            inverse = FactoredInverse(lu, self.library[0])
        return center, g, linear, parameter_response, moving_center, inverse

    def verify(self, seed, d, lo, step):
        model, m = self.model, self.m
        load = lo if self.left else lo + step / 2
        if self.cached is not None and self.cached[0] == load:
            data = self.cached[1]
        else:
            self.cached = None
            data = self.prepare_center(seed, d, load)
            if data is None:
                return None
            if self.left:
                self.cached = load, data
        center, g, linear, parameter_response, moving_center, inverse = data
        half = step if self.left else step / 2
        if moving_center is not None:
            param = half**2 * parameter_response
            linear = half * moving_center if linear is None else linear + half * moving_center
        else:
            param = half * parameter_response
        defect = abs(g) + param
        if self.mode in ('exact', 'anchored'):
            def verify_radius(r):
                mag2 = r[:m]**2 + r[m:]**2
                mag = np.sqrt(mag2)
                off = mag * (self.off_y @ mag)
                old = mag * (self.abs_y @ mag)
                return inverse.width(g, param, mag2, off, old, linear @ r if linear is not None else 0.)
        else:
            def verify_radius(r):
                mag2 = r[:m]**2 + r[m:]**2
                mag = np.sqrt(mag2)
                quad = mag * (self.abs_y @ mag)
                linear_source = linear @ r if linear is not None else 0.
                return defect + inverse(np.r_[quad, np.where(model.pq, quad, mag2)] + linear_source)

        r = 1.1 * defect + 1e-13
        for _ in range(18):
            rhs = verify_radius(r)
            if np.all(rhs < (1-1e-10) * r):
                return center
            r = np.maximum(r, 1.1 * rhs + 1e-13)
            if not np.all(np.isfinite(r)) or r.max() > 2:
                break
        return None


def trace(box, d, target, seconds, attempts, initial_step):
    """Persistent record of the time and increment after each accepted segment."""
    seed = np.zeros_like(d)
    lo, step = 0., initial_step
    start = perf_counter()
    box.cached = None
    events = []
    reached = np.nan
    stop = 'attempts'
    for trial in range(1, attempts + 1):
        if events or trial > 1:
            if perf_counter() - start >= seconds:
                stop = 'time'
                break
        try:
            candidate = box.verify(seed, d, lo, step)
        except RuntimeError:
            candidate = None
        if candidate is None:
            step *= 0.5
            if step < (1e-10 if box.affine else 1e-4 * max(lo, .01)):
                stop = 'minimum step'
                break
        else:
            lo += step
            seed = candidate
            step *= 1.6
            elapsed = perf_counter() - start
            events.append((trial, elapsed, lo))
            if lo >= target and np.isnan(reached):
                reached = elapsed
    return events, lo, perf_counter() - start, reached, stop
