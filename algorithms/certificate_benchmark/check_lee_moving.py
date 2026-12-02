"""Check the moving polar feature envelope and the original AC expansion."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from lee_local import Grid, MovingExactPolarBox


CASES = ('case118', 'case300', 'case1354pegase', 'case6468rte', 'case13659pegase')


def direct_features(grid, projected):
    m = grid.edges
    angle, change = projected[:m], projected[m:]
    magnitude = grid.mag.copy()
    magnitude[grid.pq] += change
    base_f, base_t = grid.mag[grid.f], grid.mag[grid.t]
    dv = magnitude-grid.mag
    product = magnitude[grid.f]*magnitude[grid.t]
    base = base_f*base_t
    linear = base_t*dv[grid.f]+base_f*dv[grid.t]
    return np.r_[product*np.cos(angle)-base-linear,
                 product*np.sin(angle)-base*angle, change**2]


def check(path, rng):
    grid = Grid(loadmat(path))
    certificate = MovingExactPolarBox(grid, 8, memory_gib=150, materialize=False)
    starts = np.zeros((certificate.A.shape[0], 1))
    assert certificate.domain_batch(starts, starts, starts)[0]
    outside = starts.copy()
    outside[0] = np.pi+1e-8
    assert not certificate.domain_batch(starts, starts, outside)[0]
    outside = starts.copy()
    outside[grid.edges] = -grid.mag[grid.pq[0]]
    assert not certificate.domain_batch(starts, starts, outside)[0]

    jacobian = certificate.M@certificate.derivative
    features = certificate.M[:, certificate.active]
    reconstruction_error = 0.
    for _ in range(8):
        state = rng.uniform(-.03, .03, size=certificate.A.shape[1])
        angle = np.zeros(grid.buses)
        magnitude = grid.mag.copy()
        angle[grid.ns] = state[:len(grid.ns)]
        magnitude[grid.pq] += state[len(grid.ns):]
        voltage = grid.voltage/grid.mag*magnitude*np.exp(1j*angle)
        direct = grid.pack(voltage*(grid.Y@voltage).conj())-grid.injection
        expanded = jacobian@state + features@direct_features(grid, certificate.A@state)
        reconstruction_error = max(reconstruction_error, np.max(np.abs(direct-expanded)))
    assert reconstruction_error < 2e-8, (path.name, reconstruction_error)

    span = np.r_[np.full(grid.edges, np.pi), grid.mag[grid.pq]]
    component_checks = 0
    excursion = 0.
    # Offset all parameter checks from the eight interpolation nodes.
    for width in (.0001, .01, .2, .99):
        for _ in range(3):
            shape = certificate.A.shape[0]
            lo, up = (-width*rng.random(shape)*span, width*rng.random(shape)*span)
            lower, upper = certificate.scaled_bounds(lo, up)
            for t in (np.arange(24)+.5)/24:
                actual = direct_features(grid, t*rng.uniform(lo, up))/t
                sampled_lo, sampled_up = certificate.lee_bounds(t*lo, t*up)
                excursion = max(excursion, np.max(lower-actual), np.max(actual-upper),
                                np.max(lower-sampled_lo/t), np.max(sampled_up/t-upper))
                component_checks += 3*len(actual)
    assert excursion < 2e-12, (path.name, excursion)
    print(f'{path.stem}: {component_checks} component checks, '
          f'max envelope excursion {excursion:.3e}, '
          f'max AC reconstruction error {reconstruction_error:.3e}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nominal', type=Path)
    args = parser.parse_args()
    random = np.random.default_rng(20261125)
    with threadpool_limits(limits=1):
        for case in CASES:
            check(args.nominal/f'{case}_dir0.mat', random)
