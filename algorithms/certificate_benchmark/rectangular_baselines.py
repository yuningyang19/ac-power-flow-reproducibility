"""Directional Zhu (2026) and Dvijotham et al. (2024) existence certificates."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, hstack, vstack
from scipy.sparse.linalg import splu



def check_linear_residual(matrix, solution, rhs, *, atol=3e-9, rtol=1e-8):
    residual = np.abs(matrix @ solution - rhs)
    if not np.all(residual <= atol + rtol * np.abs(rhs)):
        # Cancellation can dominate absolute residuals on large grids.
        # Check normwise backward error without changing the solver.
        scale = (np.asarray(abs(matrix).sum(axis=1)).max()
                 * np.abs(solution).max(axis=0) + np.abs(rhs).max(axis=0))
        np.testing.assert_array_less(residual.max(axis=0), 32 * np.finfo(float).eps * scale)


class Rectangular:
    """Exact sparse quadratic monomials of the fixed-reference PQ/PV equations."""

    def __init__(self, grid):
        n = grid.buses
        pv = np.setdiff1d(grid.ns, grid.pq)
        base = np.r_[grid.voltage.real, grid.voltage.imag]
        state = np.r_[grid.ns, n + grid.ns]
        inactive = np.setdiff1d(np.arange(2*n), state)
        rows = np.r_[grid.ns, n + grid.pq, n + pv]
        y = grid.Y.tocoo()
        i, j, g, b = y.row, y.col, y.data.real, y.data.imag
        eq = np.r_[i, i, i, i, n+i, n+i, n+i, n+i, n+pv, n+pv]
        left = np.r_[i, n+i, n+i, i, i, n+i, n+i, i, pv, n+pv]
        right = np.r_[j, n+j, j, n+j, j, n+j, j, n+j, pv, n+pv]
        vals = np.r_[g, g, b, -b, -b, -b, g, -g, np.ones(2*len(pv))]
        # PV equations replace the Q equations at the same bus indices.
        active = (eq < n) | np.isin(eq - n, grid.pq)
        active[8*len(i):] = True
        keep = active & (vals != 0.)
        left, right, eq, vals = (v[keep] for v in (left, right, eq, vals))
        keys, cols = np.unique(np.minimum(left, right)*(2*n)+np.maximum(left, right),
                               return_inverse=True)
        left, right = keys//(2*n), keys % (2*n)
        quadratic = coo_matrix((vals, (eq, cols)), shape=(2*n, len(keys))).tocsr()[rows]
        quadratic.eliminate_zeros()
        idx = np.arange(len(keys))
        gradient = coo_matrix((np.r_[base[right], base[left]],
                               (np.r_[idx, idx], np.r_[left, right])),
                              shape=(len(keys), 2*n)).tocsr()
        self.jacobian = (quadratic @ gradient[:, state]).tocsc()
        active = (~np.isin(left, inactive) & ~np.isin(right, inactive)
                  & (quadratic.getnnz(axis=0) > 0))
        self.left, self.right = [np.searchsorted(state, indices[active])
                                 for indices in (left, right)]
        self.quadratic = quadratic[:, active].tocsc()
        self.base = base
        self.state = state
        self.grid = grid
        self.pv = pv
        self.directions = np.vstack((grid.change[:, :3], np.zeros((len(pv), 3))))
        # The archive defines specified injections at the exported voltage.
        self.lu = splu(self.jacobian)

    def monomials(self, x):
        return x[self.left] * x[self.right]

    def quadratic_derivative(self, x):
        left, right = self.left, self.right
        monomial = np.arange(len(left))
        gradient = coo_matrix((np.r_[x[right], x[left]],
                               (np.r_[monomial, monomial], np.r_[left, right])),
                              shape=(len(left), len(x))).tocsr()
        return (self.quadratic @ gradient).tocsc()

    def check_equations(self):
        g = self.grid
        rng = np.random.default_rng(4021)
        for magnitude in (1e-3, .03, .12):
            dx = rng.normal(0, magnitude, len(self.state))
            point = self.base.copy()
            point[self.state] += dx
            voltage = point[:g.buses] + 1j*point[g.buses:]
            direct = np.r_[g.pack(voltage*(g.Y@voltage).conj())-g.injection,
                           np.abs(voltage[self.pv])**2 - np.abs(g.voltage[self.pv])**2]
            expansion = self.jacobian @ dx + self.quadratic @ self.monomials(dx)
            np.testing.assert_allclose(expansion, direct, rtol=2e-8, atol=3e-9)
        check_linear_residual(self.jacobian, self.lu.solve(self.directions), self.directions)

    def absolute_projection(self, threads, lu=None, deadline=None):
        """Abs after applying the signed inverse to each unique monomial."""
        if lu is None:
            lu = self.lu
        n, count = self.quadratic.shape
        projected = np.empty((n, count))
        q_transpose = self.quadratic.T.tocsr()

        def fill(start):
            if deadline is not None and perf_counter() >= deadline:
                raise TimeoutError('projection exceeded its online budget')
            indices = np.arange(start, min(start+32, n))
            rhs = np.zeros((n, len(indices)), order='F')
            rhs[indices, np.arange(len(indices))] = 1.
            inverse_rows = lu.solve(rhs, 'T')
            projected[indices] = np.abs((q_transpose @ inverse_rows).T)

        with ThreadPoolExecutor(max_workers=threads) as executor:
            for _ in executor.map(fill, range(0, n, 32)):
                pass
        return projected


class Zhu:
    """Equation (9) with one perturbation parameter, checked by (10)."""

    def __init__(self, model, projection):
        self.model, self.projection = model, projection
        self.predictor = model.lu.solve(model.directions)

        self.constant = np.abs(model.lu.solve(model.quadratic @ model.monomials(self.predictor)))
        self.linear = []
        for s in self.predictor.T:
            # Blocking the solves limits transient memory. Each column is
            # |2 J^{-1} Q_i s| in the notation of (9).
            cross = model.quadratic_derivative(s)
            matrix = np.empty(cross.shape, order='F')
            for start in range(0, len(s), 32):
                stop = min(start+32, len(s))
                matrix[:, start:stop] = np.abs(model.lu.solve(cross[:, start:stop].toarray(order='F')))
            self.linear.append(matrix)

    def verify(self, direction, loading, deadline, steps):
        constant = loading**2*self.constant[:, direction]
        linear = self.linear[direction]
        radius = np.zeros(len(constant))
        for k in range(steps):
            if perf_counter() >= deadline:
                return 'time', k
            bound = (constant + loading*(linear @ radius)
                     + self.projection @ self.model.monomials(radius))
            if not np.all(np.isfinite(bound)) or np.max(bound) >= 2.:
                return 'iteration', k+1
            if np.all(bound <= radius) and k:
                return 'verified', k+1
            radius = np.maximum(radius, bound*(1.+1e-7) + 2e-12)
        return 'iteration', steps


def farkas_gap(A, row_lower, row_upper, lower, upper, ray, row_weight):
    """Check positive separation of the row inequalities from the column box."""
    for y in (ray.copy(), -ray):
        # Enforce multiplier signs before rechecking the separation. A
        # numerically noisy dual can have small wrong-sign entries.
        y[(y > 0.) & ~np.isfinite(row_lower)] = 0.
        y[(y < 0.) & ~np.isfinite(row_upper)] = 0.
        pos, neg = y > 0., y < 0.
        weights = np.r_[row_lower[pos]*y[pos], row_upper[neg]*y[neg]]
        a = A.T @ y
        support = np.maximum(a*lower, a*upper)
        gap = weights.sum() - support.sum()
        scale = np.sum(np.abs(weights)) + row_weight @ np.abs(y)
        if gap > 2e-11*max(1., scale):
            return True
    return False


class DegreeLP:
    """Directional specialization of the face LP (11), with a degree anchor."""

    def __init__(self, model, projection):
        from highspy import Highs, HighsModelStatus

        self.highs, self.highs_status = Highs, HighsModelStatus
        self.model, self.projection = model, projection
        self.predictor = model.lu.solve(model.directions)

    def initial_loading(self, direction, default):
        """Start inside the inexpensive linear-bound precheck on the faces."""
        slope = np.abs(self.predictor[:, direction])
        box = np.maximum(1.15*slope, .01*np.max(slope))
        remainder = self.projection @ self.model.monomials(box)
        bound = np.divide(box-slope, remainder, out=np.full_like(box, np.inf), where=remainder > 0.)
        return min(default, .5*np.min(bound))

    def exclude_boundary(self, b, bound, direction, loading, deadline):
        model = self.model
        left, right = model.left, model.right
        n, pairs = model.quadratic.shape
        end = loading*self.predictor[:, direction]
        # Eliminate faces already separated by a linear combination of
        # the power-flow equality rows and the lifted variable bounds.
        guard = 1e-10 + 1e-8*b
        lower_possible = np.minimum(0., end) - bound <= -b + guard
        upper_possible = np.maximum(0., end) + bound >= b - guard
        if not np.any(lower_possible | upper_possible):
            return 'verified', 0
        products = b[left]*b[right]
        k = np.arange(pairs)
        # McCormick constraints for the boxes scaled to [-1,1]. This is
        # (11)'s RLT block on the monomials used by the equations.
        rlt = coo_matrix((np.repeat([-1., 1., -1., 1., -1., 1., 1., -1., -1., -1., 1., 1.], pairs),
                               (np.tile(np.arange(4*pairs), 3),
                                np.r_[np.tile(left, 4), np.tile(right, 4),
                                      np.tile(n+k, 4)])),
                         shape=(4*pairs, n+pairs+1)).tocsr()
        equality = hstack((model.jacobian.multiply(b), model.quadratic.multiply(products),
                           -loading*model.directions[:, direction, None]), format='csr')
        A = vstack((equality, rlt), format='csr')
        scaling = np.maximum(np.asarray(abs(equality).max(axis=1).toarray()).ravel(), 1e-12)
        A = A.multiply(np.r_[1./scaling, np.ones(4*pairs)][:, None]).tocsr()
        row_weight = np.asarray(abs(A).sum(axis=1)).ravel()
        lower = np.r_[-np.ones(n+pairs), 0.]
        upper = np.ones(n+pairs+1)
        row_lower, row_upper = np.r_[np.zeros(n), np.full(4*pairs, -np.inf)], np.r_[np.zeros(n), np.ones(4*pairs)]
        solver = self.highs()
        for key, value in (('output_flag', False), ('threads', 1), ('solver', 'simplex'),
                           ('presolve', 'off'), ('primal_feasibility_tolerance', 1e-8),
                           ('dual_feasibility_tolerance', 1e-8)):
            solver.setOptionValue(key, value)
        solver.addVars(len(lower), lower, upper)
        solver.addRows(A.shape[0], row_lower, row_upper, A.nnz, A.indptr[:-1], A.indices, A.data)
        response = end/b
        faces = np.argsort(-np.abs(response))
        checked = 0
        for i in faces:
            signs = (1., -1.) if response[i] >= 0. else (-1., 1.)
            for sign in signs:
                if (sign > 0. and not upper_possible[i]) or (sign < 0. and not lower_possible[i]):
                    continue
                remaining = deadline-perf_counter()
                if remaining <= 0.:
                    return 'time', checked
                # HiGHS measures the time limit against this model's
                # cumulative clock, including previous face solves.
                solver.setOptionValue('time_limit', solver.getRunTime()+remaining)
                solver.changeColBounds(int(i), sign, sign)
                solver.run()
                status = solver.getModelStatus()
                if status == self.highs_status.kTimeLimit or perf_counter() >= deadline:
                    return 'time', checked
                if status != self.highs_status.kInfeasible:
                    return 'relaxation_feasible' if status == self.highs_status.kOptimal else 'solver_unresolved', checked
                _, exists, ray = solver.getDualRay()
                if perf_counter() >= deadline:
                    return 'time', checked
                lower[i], upper[i] = sign, sign
                checked += 1
                if not exists or not farkas_gap(A, row_lower, row_upper, lower, upper, ray, row_weight):
                    return 'dual_unresolved', checked
                lower[i], upper[i] = -1., 1.
            solver.changeColBounds(int(i), -1., 1.)
        return 'verified', checked

    def verify(self, direction, loading, deadline, steps):
        checked = 0
        response = loading*np.abs(self.predictor[:, direction])
        for factor in (1.15, 1.5, 2., 3.):
            floor = np.maximum(factor*response, max(.01*np.max(response), 1e-8))
            b = floor.copy()
            for _ in range(steps):
                if perf_counter() >= deadline:
                    return 'time', checked
                bound = self.projection @ self.model.monomials(b)
                if np.all(bound < b*(1.-1e-8)):
                    # On a face, x+t J^{-1}q(x) cannot vanish for 0<=t<=1.
                    # Thus its degree at the base injection equals degree(I).
                    break
                b = np.maximum(floor, 1.12*bound + 1e-10)
                if not np.all(np.isfinite(b)) or np.max(b) >= 2.:
                    return 'degree_anchor', checked
            else:
                return 'degree_anchor', checked
            status, attempted = self.exclude_boundary(b, bound, direction, loading, deadline)
            checked += attempted
            if status != 'relaxation_feasible':
                return status, checked
        return 'relaxation_feasible', checked


def search(cert, direction, seconds, steps):
    start = perf_counter()
    deadline = start+seconds
    first = .002/max(np.max(np.abs(cert.predictor[:, direction])), 1e-14)
    if isinstance(cert, DegreeLP):
        first = cert.initial_loading(direction, first)
    trial, lower, upper = first, 0., np.inf
    work, failures = 0, set()
    state = 'expansion_limit'
    for _ in range(29):
        status, count = cert.verify(direction, trial, deadline, steps)
        work += count
        if status == 'time':
            state = 'time'
            break
        if status == 'verified':
            lower = trial
        else:
            upper = trial
            failures.add(status)
        if upper-lower <= max(lower, first/32)*2**-11:
            state = 'resolved' if lower else 'below_search_floor'
            break
        trial = (lower+upper)/2 if np.isfinite(upper) else 2*trial
    return lower, perf_counter()-start, state, work, '/'.join(sorted(failures))
