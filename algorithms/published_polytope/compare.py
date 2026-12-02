"""Matched power-flow solvability comparison for published polytope tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]


def incidence(buses, f, t):
    edges = np.arange(len(f))
    return coo_matrix((np.r_[np.ones(len(f)), -np.ones(len(f))],
                       (np.tile(edges, 2), np.r_[f, t])),
                      shape=(len(f), buses)).tocsr()


class Grid:
    def __init__(self, data):
        bus, branch = data["bus"], data["branch"]
        branch = branch[branch[:, 10] > 0]
        self.buses = n = len(bus)
        ids = {int(bus_id): i for i, bus_id in enumerate(bus[:, 0])}
        self.f = f = np.array([ids[i] for i in branch[:, 0]])
        self.t = t = np.array([ids[i] for i in branch[:, 1]])
        self.edges = len(f)
        self.ns = ns = np.flatnonzero(bus[:, 1] != 3)
        self.pq = pq = np.flatnonzero(bus[:, 1] == 1)
        if len(ns) != n-1 or not np.all(np.isin(bus[:, 1], [1, 2, 3])):
            raise ValueError("expected one slack and fixed PQ/PV bus types")
        base = data["baseMVA"].item()
        self.mag = bus[:, 7]
        self.voltage = v = self.mag*np.exp(1j*np.deg2rad(bus[:, 8]))
        y = 1/(branch[:, 2]+1j*branch[:, 3])
        tap = np.where(branch[:, 8], branch[:, 8], 1)*np.exp(1j*np.deg2rad(branch[:, 9]))
        sh = y+0.5j*branch[:, 4]
        self.yft, self.ytf = -y/tap.conj(), -y/tap
        diag = (bus[:, 4]+1j*bus[:, 5])/base
        np.add.at(diag, f, sh/abs(tap)**2)
        np.add.at(diag, t, sh)
        self.diag = diag
        self.Y = coo_matrix((np.r_[diag, self.yft, self.ytf],
                            (np.r_[np.arange(n), f, t], np.r_[np.arange(n), t, f])),
                            shape=(n, n)).tocsr()
        self.e = incidence(n, f, t)
        self.theta = self.e[:, ns]
        self.edge_mag = self.e[:, pq]
        self.injection = self.pack(v*(self.Y@v).conj())
        self.change = -np.concatenate((data["dp"][ns], data["dq"][pq]))/base
        self.input_bus = np.r_[ns, pq]
        self.phase = (v[f]/abs(v[f]))*(v[t]/abs(v[t])).conj()

    def pack(self, power):
        return np.r_[power[self.ns].real, power[self.pq].imag]


def injection_matrix(grid, blocks, include_diagonal=False):
    """Build the real map from branch basis functions to specified injections."""
    n, m = grid.buses, grid.edges
    eyes = np.arange(m)
    rows = [np.r_[grid.f, grid.t] for _ in blocks]
    cols = [np.tile(eyes+i*m, 2) for i in range(len(blocks))]
    vals = [np.r_[f, t] for f, t in blocks]
    offset = len(blocks)*m
    if include_diagonal:
        rows.append(np.arange(n))
        cols.append(offset+np.arange(n))
        vals.append(grid.diag.conj())
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(n, offset+n*include_diagonal)).tocsc()
    return vstack((matrix[grid.ns].real, matrix[grid.pq].imag), format="csc")


class Restriction:
    def __init__(self, grid, method, memory_gib, materialize=True, coefficient_threads=0,
                 implicit_abs=False, lee_local_angles=False):
        self.grid = grid
        self.method = method
        self.implicit_abs = implicit_abs
        self.lee_local_angles = lee_local_angles
        n, m = grid.buses, grid.edges
        vf, vt = grid.mag[grid.f], grid.mag[grid.t]
        pq = grid.pq
        e = np.arange(m)
        # Pad the two sets of physical-state variables to a common column space.
        theta = grid.theta.tocoo()
        a_theta = coo_matrix((theta.data, (theta.row, theta.col)),
                             shape=(m, len(grid.ns)+len(pq))).tocsc()
        a_mag = coo_matrix((np.ones(len(pq)), (np.arange(len(pq)), len(grid.ns)+np.arange(len(pq)))),
                           shape=(len(pq), a_theta.shape[1])).tocsc()
        cf, ct = grid.yft.conj()*grid.phase, grid.ytf.conj()*grid.phase.conj()
        if method == "lee":
            M = injection_matrix(grid, ((cf, ct), (1j*cf, -1j*ct)), True)
            fcols = np.full(n, -1)
            fcols[pq] = np.arange(len(pq))
            fi, ti = fcols[grid.f], fcols[grid.t]
            dm = coo_matrix((np.r_[vt[fi>=0], vf[ti>=0]],
                             (np.r_[e[fi>=0], e[ti>=0]], np.r_[fi[fi>=0], ti[ti>=0]])),
                            shape=(m, len(pq))).tocsc()@a_mag
            sq = coo_matrix((2*grid.mag[pq], (pq, np.arange(len(pq)))),
                            shape=(n, len(pq))).tocsc()@a_mag
            derivative = vstack((dm, diags(vf*vt)@a_theta, sq)).tocsc()
            self.A = vstack((a_theta, a_mag), format="csr")
            self.active = np.r_[np.arange(2*m), 2*m+pq]
            columns = len(self.active)
        else:
            cf, ct = cf*vt/vf, ct*vf/vt
            M = injection_matrix(grid, ((cf, ct), (-cf, ct), (1j*cf, -1j*ct), (-1j*cf, -1j*ct)))
            a_rho = grid.edge_mag@a_mag
            derivative = vstack((a_theta*0, a_rho, a_theta, a_theta*0)).tocsc()
            self.A = vstack((a_theta, a_rho, a_mag), format="csr")
            self.active = np.arange(4*m)
            columns = len(self.active)+derivative.shape[1]
        stored_copies = 1 if implicit_abs else 2
        self.memory_gib = 8*stored_copies*self.A.shape[0]*columns/2**30
        if materialize and self.memory_gib > memory_gib:
            raise MemoryError(f"{self.memory_gib:.2f} GiB for {stored_copies} coefficient copies")
        self.M = M
        self.derivative = derivative
        self.lu = splu((M@derivative).tocsc())
        if not materialize:
            return
        self.feature_map = M[:, self.active]
        if implicit_abs:
            self.C_abs, self.B_abs = self.coefficients_by_row(coefficient_threads or 1,
                                                               absolute=True)
        else:
            if coefficient_threads:
                self.C, self.B = self.coefficients_by_row(coefficient_threads)
            else:
                self.C = self.coefficients(-self.feature_map)
                self.B = None if method == "lee" else self.coefficients(None)
            self.C_abs = np.abs(self.C)
            self.B_abs = np.abs(self.B) if method == "nguyen" else None
        if method == "nguyen":
            self.base_normalized = grid.injection/grid.mag[grid.input_bus]**2

    def coefficients(self, rhs):
        """Form exactly the signed projection, one block of sparse solves at a time."""
        n = self.lu.shape[0]
        cols = n if rhs is None else rhs.shape[1]
        result = np.empty((self.A.shape[0], cols), order="F")
        for start in range(0, cols, 48):
            stop = min(start+48, cols)
            if rhs is None:
                block = np.zeros((n, stop-start), order="F")
                block[np.arange(start, stop), np.arange(stop-start)] = 1
            else:
                block = rhs[:, start:stop].toarray(order="F")
            result[:, start:stop] = self.A@self.lu.solve(block)
        return result

    def coefficients_by_row(self, threads, absolute=False):
        """Reuse each transposed solve for both signed projections."""
        matrix = self.feature_map.T.tocsr()
        count, states = self.A.shape
        nonlinear = np.empty((count, matrix.shape[0]))
        inputs = np.empty((count, states)) if self.method == "nguyen" else None

        def fill(start):
            sl = slice(start, min(start+32, count))
            rhs = self.A[sl].T.toarray(order="F")
            inverse = self.lu.solve(rhs, "T")
            nonlinear_rows = -(matrix@inverse).T
            nonlinear[sl, :] = np.abs(nonlinear_rows) if absolute else nonlinear_rows
            if inputs is not None:
                inputs[sl, :] = np.abs(inverse.T) if absolute else inverse.T

        with ThreadPoolExecutor(max_workers=threads) as executor:
            for _ in executor.map(fill, range(0, count, 32)):
                pass
        return nonlinear, inputs

    def lee_bounds(self, lo, up):
        """Lee et al., Appendix A, with quadratic envelope parameters equal to one."""
        g = self.grid
        m = g.edges
        theta = (lo[:m], up[:m])
        lo_v, up_v = np.zeros(g.buses), np.zeros(g.buses)
        lo_v[g.pq], up_v[g.pq] = lo[m:], up[m:]
        vf, vt = g.mag[g.f], g.mag[g.t]
        da, db = np.asarray([lo_v[g.f], up_v[g.f]]), np.asarray([lo_v[g.t], up_v[g.t]])
        a, b = da[:, None], db[None, :]
        first_order = vt*a+vf*b
        prod_lo = first_order-(a-b)**2/4
        prod_hi = first_order+(a+b)**2/4
        dx = np.stack(theta)
        # The authors' Corollary 3 is valid over [-pi, pi].
        trig_sq = dx**2
        vmax2 = np.max(trig_sq, axis=0)
        cosine_low = -vmax2/2
        cosine_lower = np.inf*np.ones(m)
        sine_lower = np.inf*np.ones(m)
        sine_upper = -sine_lower
        product_base = vf*vt
        if self.lee_local_angles:
            # Corollary 3 uses the positive endpoint for the lower
            # polynomial and the negative endpoint for the upper one.
            def coefficient(angle):
                # Fourth-order Taylor bound on the coefficient's factor for
                # tiny angles, where direct subtraction loses digits.
                out = np.empty_like(angle)
                small = angle < 1e-3
                z = angle[small]
                out[small] = z*(1/6-z**2/120+z**4/5040)
                z = angle[~small]
                out[~small] = (z-np.sin(z))/z**2
                return out

            lower_coeff = coefficient(np.maximum(theta[1], 0.))
            upper_coeff = coefficient(np.maximum(-theta[0], 0.))
            sine_vertices = [(delta, delta-lower_coeff*delta**2,
                              delta+upper_coeff*delta**2) for delta in theta]
        else:
            sine_vertices = [(delta, delta-delta**2/np.pi,
                              delta+delta**2/np.pi) for delta in theta]
        for prod in (prod_lo, prod_hi):
            for cos in (cosine_low, 0.):
                expr = -(prod-cos)**2/4+product_base*cos+prod-first_order
                cosine_lower = np.minimum(cosine_lower, expr.min(axis=(0, 1)))
            for delta, sinlo, sinhi in sine_vertices:
                for sin in (sinlo, sinhi):
                    lval = -(prod-sin)**2/4+product_base*(sin-delta)
                    uval = (prod+sin)**2/4+product_base*(sin-delta)
                    sine_lower = np.minimum(sine_lower, lval.min(axis=(0, 1)))
                    sine_upper = np.maximum(sine_upper, uval.max(axis=(0, 1)))
        cosine_upper = ((a+b)**2/4).max(axis=(0, 1))
        vlo, vup = lo_v[g.pq], up_v[g.pq]
        return (np.r_[cosine_lower, sine_lower, np.zeros(len(g.pq))],
                np.r_[cosine_upper, sine_upper, np.maximum(vlo**2, vup**2)])

    def nguyen_bounds(self, lo, up):
        """Nguyen et al., Appendix B-A, Eqs. (40)–(42)."""
        m = self.grid.edges
        al, au = -lo[:m], up[:m]
        rl, ru = -lo[m:2*m], up[m:2*m]
        sl, su = np.sin(al), np.sin(au)
        hl, hu = np.sinh(rl), np.sinh(ru)
        cd = np.maximum(2*np.sin(al/2)**2, 2*np.sin(au/2)**2)
        hd = np.maximum(2*np.sinh(rl/2)**2, 2*np.sinh(ru/2)**2)
        return (np.r_[-cd*(1+hd), -(hu*cd+hl-rl), -(hd*sl+au-su), -np.maximum(hl*su, hu*sl)],
                np.r_[hd, hl*cd+hu-ru, hd*su+al-sl, np.maximum(hu*su, hl*sl)])

    def nonlinear_range(self, lo, up):
        midpoint, halfwidth = (up+lo)/2, (up-lo)/2
        center = self.A@self.lu.solve(-self.feature_map@midpoint) if self.implicit_abs else self.C@midpoint
        radius = self.C_abs@halfwidth
        return center-radius, center+radius

    def input_range(self, lo, up):
        midpoint, halfwidth = (up+lo)/2, (up-lo)/2
        center = self.A@self.lu.solve(midpoint) if self.implicit_abs else self.B@midpoint
        radius = self.B_abs@halfwidth
        return center-radius, center+radius

    def admittance_range(self, lo, up, end):
        g = self.grid
        rho_low, rho_up = np.zeros(g.buses), np.zeros(g.buses)
        crop = 2*g.edges
        rho_low[g.pq], rho_up[g.pq] = lo[crop:], up[crop:]
        denom_low = (g.mag*np.exp(rho_low))[g.input_bus]**2
        denom_up = (g.mag*np.exp(rho_up))[g.input_bus]**2
        powers = np.stack((g.injection, end))
        # Corollary 2: enclose all physical powers on the ray segment at all
        # permitted magnitudes. Checking all corner ratios handles both signs.
        u1, u2 = powers/denom_low, powers/denom_up
        u_low = np.minimum(u1, u2).min(axis=0)-self.base_normalized
        u_up = np.maximum(u1, u2).max(axis=0)-self.base_normalized
        return u_low, u_up

    def image_many(self, lo, up, ends):
        bounds = self.lee_bounds if self.method == "lee" else self.nguyen_bounds
        intervals = [bounds(a, b) for a, b in zip(lo.T, up.T)]
        g_lo, g_up = (np.stack(items, axis=1) for items in zip(*intervals))
        lower, upper = self.nonlinear_range(g_lo, g_up)
        if self.method == "lee":
            return lower+np.minimum(0., ends), upper+np.maximum(0., ends)
        intervals = [self.admittance_range(a, b, e) for a, b, e in zip(lo.T, up.T, ends.T)]
        u_lo, u_up = (np.stack(items, axis=1) for items in zip(*intervals))
        pl, pu = self.input_range(u_lo, u_up)
        return lower+pl, upper+pu

    def image(self, lo, up, end):
        lower, upper = self.image_many(lo[:, None], up[:, None], end[:, None])
        return lower[:, 0], upper[:, 0]

    def domain_batch(self, lo, up, ends):
        m = self.grid.edges
        # Lee's envelopes use [-pi, pi]; Nguyen's trigonometric bounds use [-pi/2, pi/2].
        cap = np.pi if self.method == "lee" else np.pi/2
        phase = (lo[:m].min(axis=0) >= -cap) & (up[:m].max(axis=0) <= cap)
        if self.method == "lee":
            return phase & np.all(lo[m:] > -self.grid.mag[self.grid.pq, None], axis=0)
        return phase & (lo[m:].min(axis=0) >= -2.) & (up[m:].max(axis=0) <= 2.)

    def verify(self, end, max_steps, deadline):
        lo = np.zeros(self.A.shape[0])
        up = np.zeros_like(lo)
        for k in range(max_steps):
            if perf_counter() > deadline:
                return False, "time", k
            image_lo, image_up = self.image(lo, up, end)
            if not np.isfinite(image_lo).all() or not np.isfinite(image_up).all():
                return False, "domain", k
            # A small directed padding turns an approximate endpoint of nested
            # iteration into a candidate with a verifiable self-map inequality.
            tol = 2e-12
            if k and np.all(image_lo >= lo) and np.all(image_up <= up):
                return True, "verified", k
            lo = np.minimum(lo, image_lo*(1.+1e-7)-tol)
            up = np.maximum(up, image_up*(1.+1e-7)+tol)
            if not self.domain_batch(lo[:, None], up[:, None], end[:, None])[0]:
                return False, "domain", k
        return False, "iteration", max_steps

    def search(self, direction, max_steps, seconds, bisect_steps):
        start = perf_counter()
        deadline = start+seconds
        g = self.grid
        normalized = direction if self.method == "lee" else direction/g.mag[g.input_bus]**2
        projected = self.A@self.lu.solve(normalized)
        if not np.any(direction):
            return np.inf, perf_counter()-start, "zero_direction", 0, ""
        first = .002/max(np.linalg.norm(projected, np.inf), 1e-14)
        lower, upper = 0., np.inf
        trial = first
        n_iter = 0
        state = "expansion_limit"
        failures = set()
        for _ in range(bisect_steps+18):
            end = trial*projected if self.method == "lee" else g.injection+trial*direction
            passed, outcome, steps = self.verify(end, max_steps, deadline)
            n_iter += steps
            if outcome == "time":
                state = "time"
                break
            if passed:
                lower = trial
            else:
                upper = trial
                failures.add(outcome)
            if np.isfinite(upper):
                if upper-lower <= max(lower*2**-bisect_steps, first*2**-bisect_steps/32):
                    state = "resolved" if lower else "below_search_floor"
                    break
                trial = (lower+upper)/2
            else:
                trial *= 2
        return lower, perf_counter()-start, state, n_iter, ";".join(sorted(failures))

    def search_batch(self, directions, max_steps, seconds, bisect_steps, initial_response=.002,
                     constraints=None):
        """Run the same searches together to reuse dense matrix reads."""
        start = perf_counter()
        g = self.grid
        if np.any(~np.any(directions, axis=0)):
            raise ValueError("expected nonzero incremental loading directions")
        scale = 1. if self.method == "lee" else g.mag[g.input_bus, None]**2
        projected = self.A@self.lu.solve(directions/scale)
        first = initial_response/np.maximum(np.max(np.abs(projected), axis=0), 1e-14)
        size = len(first)
        trial = first.copy()
        lower = np.zeros(size)
        upper = np.full(size, np.inf)
        counts = np.zeros(size, dtype=int)
        finished_at = np.zeros(size)
        outcomes = np.full(size, "expansion_limit", dtype=object)
        rejects = [set() for _ in range(size)]
        active = np.arange(size)
        deadline = start+seconds
        for _ in range(bisect_steps+18):
            if not len(active) or perf_counter() > deadline:
                break
            tests = trial[active]
            if self.method == "lee":
                ends = projected[:, active]*tests
            else:
                ends = g.injection[:, None]+directions[:, active]*tests
            if constraints is None:
                result, iterations = self.verify_batch(ends, max_steps, deadline)
            else:
                def check(lo, up, indices):
                    return constraints(lo, up, ends[:, indices], tests[indices], active[indices])

                result, iterations = self.verify_batch(ends, max_steps, deadline, check)
            counts[active] += iterations
            proved = active[result == "verified"]
            lower[proved] = trial[proved]
            for status in np.unique(result[(result != "time") & (result != "verified")]):
                rejected = active[result == status]
                upper[rejected] = trial[rejected]
                for j in rejected:
                    rejects[j].add(status)
            done = active[(upper-lower)[active] <=
                          (np.maximum(lower, first/32)*2**-bisect_steps)[active]]
            outcomes[done] = np.where(lower[done] > 0, "resolved", "below_search_floor")
            finished_at[done] = perf_counter()-start
            active = active[~np.isin(active, done)]
            bounded = active[np.isfinite(upper[active])]
            unbounded = active[~np.isfinite(upper[active])]
            trial[bounded] = (lower[bounded]+upper[bounded])/2
            trial[unbounded] *= 2
        elapsed = perf_counter()-start
        if perf_counter() >= deadline:
            outcomes[active] = "time"
        finished_at[active] = elapsed
        return [(lower[j], finished_at[j], outcomes[j], counts[j],
                 ";".join(sorted(rejects[j]))) for j in range(size)]

    def verify_batch(self, ends, max_steps, deadline, check=None):
        """Test self-mapping and optionally check each accepted candidate's original box."""
        n = ends.shape[1]
        lo = np.zeros((self.A.shape[0], n))
        up = np.zeros_like(lo)
        outcomes = np.full(n, "iteration", dtype=object)
        iterations = np.full(n, max_steps, dtype=int)
        active = np.arange(n)
        padding = 2e-12
        for k in range(max_steps):
            if not len(active):
                break
            if perf_counter() > deadline:
                outcomes[active], iterations[active] = "time", k
                break
            image_lo, image_up = self.image_many(lo[:, active], up[:, active], ends[:, active])
            verified = (k > 0) & np.all(image_lo >= lo[:, active], axis=0) & np.all(image_up <= up[:, active], axis=0)
            accepted = active[verified]
            if check is None or not len(accepted):
                outcomes[accepted] = "verified"
            else:
                outcomes[accepted] = check(lo[:, accepted], up[:, accepted], accepted)
            lo[:, active] = np.minimum(lo[:, active], image_lo*(1.+1e-7)-padding)
            up[:, active] = np.maximum(up[:, active], image_up*(1.+1e-7)+padding)
            outside = ~np.isfinite(image_lo).all(axis=0) | ~np.isfinite(image_up).all(axis=0)
            outside |= ~self.domain_batch(lo[:, active], up[:, active], ends[:, active])
            outcomes[active[outside & ~verified]] = "domain"
            iterations[active[outside | verified]] = k
            active = active[~(outside | verified)]
        return outcomes, iterations


def run(args):
    reference = {(r["case"], int(r["level"]), int(r["direction"])): r
                 for r in csv.DictReader((ROOT/"nuclear_normal/subspace_rays.csv").open())}
    # Keep each completed level in its own file so independent network jobs can resume.
    args.output.mkdir(parents=True, exist_ok=True)
    for name, level, method in itertools.product(args.cases, args.levels, args.methods):
        filename = args.output/f"{name}-{level}-{method}-{args.first}.csv"
        if filename.exists():
            continue
        path = (args.nominal if level == 0 else args.stressed)/f"{name}_dir{level}.mat"
        grid = Grid(loadmat(path))
        begin = perf_counter()
        err = ""
        try:
            baseline = Restriction(grid, method, args.memory_gib,
                                   coefficient_threads=args.coefficient_threads,
                                   implicit_abs=args.implicit_abs)
        except (MemoryError, RuntimeError) as error:
            err = str(error)
            baseline = None
        setup = perf_counter()-begin
        rows = []
        indices = list(range(args.first, min(args.first+args.directions, 22)))
        if args.batch and baseline is not None:
            results = baseline.search_batch(grid.change[:, indices], args.max_steps,
                                            args.seconds, args.bisections, args.initial_response)
        for k, j in enumerate(indices):
            ref = reference[name, level, j]
            cpf = float(ref["cpf"])
            if baseline is None:
                margin, elapsed, state, steps, failures = np.nan, 0., "preflight", 0, err
            elif args.batch:
                margin, elapsed, state, steps, failures = results[k]
            else:
                margin, elapsed, state, steps, failures = baseline.search(
                    grid.change[:, j], args.max_steps, args.seconds, args.bisections)
            rows.append(dict(case=name, buses=grid.buses, level=level, direction=j, method=method,
                             cpf=cpf, normal=ref["margin"], batch_size=len(indices) if args.batch else 1,
                             normal_setup_s=ref["setup_s"],
                             normal_online_s=ref["online_s"], margin=margin, setup_s=setup,
                             online_s=elapsed, state=state, steps=steps, rejected=failures))
        partial = filename.with_suffix(".tmp")
        with partial.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        partial.replace(filename)
        print(name, level, method, f"setup={setup:.3f}s", "status", state,
              "median CPF %", np.median([100*r["margin"]/r["cpf"] for r in rows]), flush=True)
        del baseline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("nominal", "stressed", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", choices=["lee", "nguyen"], default=["lee", "nguyen"])
    p.add_argument("--levels", nargs="+", type=int, default=[0, 1])
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--directions", type=int, default=22)
    p.add_argument("--memory-gib", type=float, default=32.)
    p.add_argument("--seconds", type=float, default=30.)
    p.add_argument("--max-steps", type=int, default=180)
    p.add_argument("--bisections", type=int, default=14)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", action="store_true")
    p.add_argument("--initial-response", type=float, default=.002)
    p.add_argument("--coefficient-threads", type=int, default=0)
    p.add_argument("--implicit-abs", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == "__main__":
    main()
