"""Compute the spectral radius in the small-region obstruction."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse.linalg import LinearOperator, eigs
from threadpoolctl import threadpool_limits

from mixed import Grid, Restriction


def width_radius(grid):
    restriction = Restriction(grid, "nguyen", 0, materialize=False, implicit_abs=True)
    dimension = restriction.lu.shape[0]
    size = len(grid.pq)
    indices = np.arange(dimension - size, dimension)
    p_indices = np.searchsorted(grid.ns, grid.pq)
    nominal = np.abs(grid.injection / grid.mag[grid.input_bus]**2)
    p_weights, q_weights = 2 * nominal[p_indices], 2 * nominal[indices]

    # Materialize only the individual width matrix, avoiding unrelated projection matrices.
    compress = np.empty((size, size))
    for start in range(0, size, 48):
        stop = min(start + 48, size)
        count = stop - start
        basis = np.zeros((dimension, count), order="F")
        basis[indices[start:stop], np.arange(count)] = 1.
        rows = np.abs(restriction.lu.solve(basis, "T"))
        compress[start:stop] = (rows[p_indices].T * p_weights + rows[indices].T * q_weights)
    if size < 3:
        return float(np.max(np.abs(np.linalg.eigvals(compress))))
    operator = LinearOperator(compress.shape, dtype=float, matvec=compress.__matmul__)
    value, = eigs(operator, k=1, which="LM", tol=1e-8, v0=np.ones(size), return_eigenvectors=False)
    return float(abs(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(f"{width_radius(Grid(loadmat(args.input))):.9g}")


if __name__ == "__main__":
    main()
