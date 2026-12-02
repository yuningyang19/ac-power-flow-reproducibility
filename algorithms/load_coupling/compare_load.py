"""Compare load-dependent Jacobian formulations on fixed PQ/PV load rays."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "published_polytope"))
from compare import Grid, Restriction


class LoadRestriction(Restriction):
    """Keep one load parameter for all rows and optionally absorb its base voltage slope."""

    def __init__(self, grid, absorb_slope, threads):
        super().__init__(grid, "nguyen", 0, materialize=False, implicit_abs=True)
        if self.memory_gib > 150.:
            raise MemoryError(f"projected coefficient arrays require {self.memory_gib:.1f} GiB")
        self.feature_map = self.M
        self.pq_inputs = np.r_[np.searchsorted(grid.ns, grid.pq),
                               len(grid.ns)+np.arange(len(grid.pq))]
        self.denominator = grid.mag[grid.input_bus]**2
        self.base_normalized = grid.injection/self.denominator
        self.slope = self.base_normalized[self.pq_inputs] if absorb_slope else np.zeros(len(self.pq_inputs))
        if absorb_slope:
            columns = np.tile(len(grid.ns)+np.arange(len(grid.pq)), 2)
            correction = coo_matrix((2*self.slope, (self.pq_inputs, columns)),
                                    shape=self.lu.shape)
            self.lu = splu((self.M@self.derivative+correction).tocsc())
        self.C_abs, self.B_abs = self.coefficients_by_row(threads, absolute=True)

    def load_bounds(self, lo, up, ends):
        """Exact per-row extrema at each lambda endpoint for the load remainder."""
        end = ends/self.denominator[:, None]
        s = end[self.pq_inputs]
        a = np.tile(lo[2*self.grid.edges:], (2, 1))
        b = np.tile(up[2*self.grid.edges:], (2, 1))
        slope = self.slope[:, None]
        same_sign = np.sign(slope)*np.sign(s) > 0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ratio = np.divide(s, slope, out=np.ones_like(s), where=same_sign)
            critical = np.clip(0.5*np.log(ratio), a, b)

        def residual(x):
            return s*np.expm1(-2*x)+2*slope*x

        fa, fb, fc = residual(a), residual(b), residual(critical)
        delta = end-self.base_normalized[:, None]
        lower, upper = delta.copy(), delta.copy()
        lower[self.pq_inputs] += np.minimum(np.minimum(fa, fb), fc)
        upper[self.pq_inputs] += np.maximum(np.maximum(fa, fb), fc)
        return lower, upper

    def image_many(self, lo, up, ends):
        g_lo, g_up = self.nguyen_bounds(lo, up)
        network_lo, network_up = self.nonlinear_range(g_lo, g_up)
        starts = np.broadcast_to(self.grid.injection[:, None], ends.shape)
        load_lo, load_up = self.load_bounds(np.tile(lo, (1, 2)), np.tile(up, (1, 2)),
                                            np.concatenate((starts, ends), axis=1))
        lower, upper = self.input_range(load_lo, load_up)
        n = lo.shape[1]
        return (network_lo+np.minimum(lower[:, :n], lower[:, n:]),
                network_up+np.maximum(upper[:, :n], upper[:, n:]))


class PredictorRestriction(LoadRestriction):
    """Verify a scaled polytope centered at the linear load predictor."""

    def __init__(self, grid, threads):
        super().__init__(grid, True, threads)

    def image_many(self, lo, up, ends):
        g = self.grid
        load = (ends-g.injection[:,None])/self.denominator[:,None]
        predictor = self.A@self.lu.solve(load)
        state_lo = np.minimum(0.,predictor+lo)
        state_up = np.maximum(0.,predictor+up)
        phase = np.maximum(-state_lo[:g.edges],state_up[:g.edges]).max(axis=0)
        voltage = np.maximum(-state_lo[2*g.edges:],state_up[2*g.edges:]).max(axis=0)
        good = (phase <= np.pi/2) & (voltage <= 2.)
        lower = np.full_like(lo,-np.inf)
        upper = np.full_like(up,np.inf)
        if not np.any(good):
            return lower,upper
        a, b = state_lo[:,good], state_up[:,good]
        g_lo, g_up = self.nguyen_bounds(a, b)
        net_lo,net_up = self.nonlinear_range(g_lo,g_up)
        h_lo = np.zeros_like(load[:,good])
        h_up = np.zeros_like(h_lo)
        l, u = np.tile(a[2*g.edges:],(2,1)), np.tile(b[2*g.edges:],(2,1))
        psi = np.maximum(np.expm1(-2*l)+2*l,np.expm1(-2*u)+2*u)
        base = self.slope[:,None]*psi
        change = load[self.pq_inputs][:,good]
        cross_lo, cross_up = change*np.expm1(-2*u), change*np.expm1(-2*l)
        h_lo[self.pq_inputs] = np.minimum(0.,base)+np.minimum(cross_lo,cross_up)
        h_up[self.pq_inputs] = np.maximum(0.,base)+np.maximum(cross_lo,cross_up)
        load_lo,load_up = self.input_range(h_lo,h_up)
        lower[:,good],upper[:,good] = net_lo+load_lo,net_up+load_up
        return lower,upper


def build(grid, variant, threads):
    if variant == "published":
        return Restriction(grid, "nguyen", 150, coefficient_threads=threads, implicit_abs=True)
    if variant == "predictor_center":
        return PredictorRestriction(grid, threads)
    return LoadRestriction(grid, variant == "absorb_slope", threads)


def run(args):
    reference_path = args.reference
    with reference_path.open() as source:
        reference = {(r["case"], int(r.get("level", "0")), int(r["direction"])): r
                     for r in csv.DictReader(source) if r.get("method", "nguyen") == "nguyen"}
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("case level direction variant cpf archived_nguyen margin setup_s online_s state steps".split())
        for name in args.cases:
            for level in args.levels:
                folder = args.stressed if level else args.nominal
                grid = Grid(loadmat(folder/f"{name}_dir{level}.mat"))
                for variant in args.variants:
                    start = perf_counter()
                    method = build(grid, variant, args.coefficient_threads)
                    setup = perf_counter()-start
                    results = method.search_batch(grid.change[:, args.directions], 150,
                                                  args.seconds, 11, args.initial_response)
                    coverage = []
                    for j, (margin, elapsed, state, steps, _) in zip(args.directions, results):
                        r = reference[name, level, j]
                        writer.writerow([name, level, j, variant, r["cpf"], r.get("margin", ""),
                                         margin, setup, elapsed, state, steps])
                        coverage.append(100*margin/float(r["cpf"]))
                    print(name, level, variant, round(float(np.median(coverage)), 3),
                          setup, max(q[1] for q in results), flush=True)
                    out.flush()
                    del method


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("nominal", "stressed", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--cases", required=True, nargs="+")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[0, 1])
    p.add_argument("--directions", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--variants", nargs="+", choices=["published", "shared_lambda", "absorb_slope", "predictor_center"],
                   default=["absorb_slope"])
    p.add_argument("--coefficient-threads", type=int, default=6)
    p.add_argument("--seconds", type=float, default=90.)
    p.add_argument("--initial-response", type=float, default=.002)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
