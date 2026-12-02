"""Run matched certificates from the MATPOWER equilibria exported by cpf_panel."""

import csv
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve
from solver import solve, partition

HERE = Path(__file__).resolve().parent


def network(data):
    bus, branch = data["bus"], data["branch"]
    base = data["baseMVA"].item()
    ids = {int(v): i for i, v in enumerate(bus[:, 0])}
    N = len(bus)
    Y = np.diag((bus[:, 4] + 1j * bus[:, 5]) / base)
    adj = np.zeros((N, N), bool)
    for br in branch:
        if br[10] == 0:
            continue
        i, j = ids[int(br[0])], ids[int(br[1])]
        adj[i, j] = adj[j, i] = True
        tap = (br[8] or 1) * np.exp(1j * np.deg2rad(br[9]))
        y = 1 / (br[2] + 1j * br[3])
        Y[i, i] += (y + 0.5j * br[4]) / abs(tap) ** 2
        Y[j, j] += y + 0.5j * br[4]
        Y[i, j] -= y / tap.conjugate()
        Y[j, i] -= y / tap
    free = np.flatnonzero(bus[:, 1] != 3)
    return bus, Y, adj, free


def model(data, return_jacobian=False):
    bus, Y, adj, free = network(data)
    base = data["baseMVA"].item()
    pq = bus[free, 1] == 1
    m = len(free)
    v = bus[:, 7] * np.exp(1j * np.deg2rad(bus[:, 8]))
    curr = (Y @ v)[free]
    local = Y[np.ix_(free, free)]
    de = np.diag(curr.conj()) + v[free, None] * local.conj()
    df = 1j * (np.diag(curr.conj()) - v[free, None] * local.conj())
    jac = np.block(
        [
            [de.real, df.real],
            [
                np.where(pq[:, None], de.imag, np.diag(2 * v[free].real)),
                np.where(pq[:, None], df.imag, np.diag(2 * v[free].imag)),
            ],
        ]
    )
    raw = np.zeros((2 * m, m, m), complex)
    for i in range(m):
        f = np.zeros((m, m), complex)
        f[:, i] = local[i].conj()
        raw[i] = (f + f.conj().T) / 2
        if pq[i]:
            raw[m + i] = (f - f.conj().T) / (2j)
        else:
            raw[m + i, i, i] = 1
    H = np.linalg.solve(jac, raw.reshape(2 * m, -1)).reshape(raw.shape)
    positive = bus[free, 2] > 0
    delta = -np.r_[positive * bus[free, 2], pq * positive * bus[free, 3]] / base
    result = (H, adj[np.ix_(free, free)], np.linalg.solve(jac, delta))
    return (*result, jac) if return_jacobian else result


def box_component(h):
    # Log-barrier Newton on the DNT Shor diagonal dual. The inverse slack
    # supplies a feasible primal after explicit diagonal normalization.
    n = len(h)
    scale = np.linalg.norm(h, 2)
    if scale == 0:
        return 0.0, 0.0
    h = h / scale
    d = np.ones(n) * 2
    I = np.eye(n)
    hi = np.inf
    lo = 0.0
    for mu in (
        1.0,
        0.15,
        0.02,
        0.003,
        0.0004,
        0.00005,
        0.000006,
        0.0000007,
        0.00000008,
    ):
        for _ in range(30):
            f = cho_factor(np.diag(d) - h, lower=True)
            inv = cho_solve(f, I)
            g = 1 - mu * (1 / d + inv.diagonal().real)
            step = np.linalg.solve(mu * (abs(inv) ** 2 + np.diag(1 / d**2)), g)
            dec = g @ step
            if dec < 1e-12:
                break
            objective = d.sum() - mu * (
                np.log(d).sum() + 2 * np.log(f[0].diagonal().real).sum()
            )
            for j in range(40):
                eta = 0.5**j
                trial = d - eta * step
                if min(trial) <= 0:
                    continue
                try:
                    ch = np.linalg.cholesky(np.diag(trial) - h)
                except np.linalg.LinAlgError:
                    continue
                obj = trial.sum() - mu * (
                    np.log(trial).sum() + 2 * np.log(ch.diagonal().real).sum()
                )
                if obj <= objective - 0.01 * eta * dec:
                    d = trial
                    break
            else:
                break
        slack = np.diag(d) - h
        corr = max(0.0, -np.linalg.eigvalsh(slack)[0]) + 1e-12
        hi = min(hi, d.sum() + n * corr)
        X = cho_solve(cho_factor(slack), I)
        lo = max(lo, np.vdot(h, X).real / X.diagonal().real.max())
        if hi - lo < 1e-5 * hi:
            break
    return 2 * scale * lo, 2 * scale * hi


def box(H):
    # Scalar sums of realified slices give the reference absolute bound.
    ab = 2 * (abs(H.real) + abs(H.imag)).sum(axis=(1, 2))
    # Gershgorin dual bounds permit safe component pruning.
    caps = 2 * (abs(H).sum(axis=(1, 2)))
    lo = hi = 0.0
    for i in np.argsort(-caps):
        if caps[i] <= lo:
            break
        for sign in (-1, 1):
            l, u = box_component(sign * H[i])
            lo = max(lo, l)
            hi = max(hi, u)
    return max(ab), hi, 1 - lo / hi


def main():
    folder = Path(sys.argv[1])
    with (HERE / "nominal.csv").open("w") as out:
        writer = None
        for name in (
            "case4gs",
            "case6ww",
            "case9",
            "case14",
            "case24_ieee_rts",
            "case30",
            "case39",
            "case57",
            "case118",
        ):
            data = loadmat(folder / (name + ".mat"))
            assert data["ok1"].item() and data["ok2"].item()
            assert all(
                "Reached steady state loading limit" in str(x)
                for x in data["events"].ravel()
            )
            H, adj, b = model(data)
            dim = len(partition(adj))
            r = solve(H, adj, tol=1e-6)
            baseline = r if dim == 1 else solve(H, adj, tol=1e-6, with_lines=False)
            tic = perf_counter()
            cheap, shor, boxgap = box(H)
            bt = perf_counter() - tic
            cpf = data["cpf"].ravel()
            row = dict(
                case=name,
                groups=dim,
                cpf=cpf[-1],
                cpf_check=abs(cpf[0] - cpf[1]),
                dnt_abs=1 / (4 * cheap * max(abs(b))),
                dnt_sdp=1 / (4 * shor * max(abs(b))),
                dnt_gap=boxgap,
                dnt_seconds=bt,
                r31=1 / (4 * baseline["upper"] * np.linalg.norm(b)),
                line=1 / (4 * r["upper"] * np.linalg.norm(b)),
                **r,
            )
            if writer is None:
                writer = csv.DictWriter(out, row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(name, r["status"], r["gap"], bt, flush=True)


if __name__ == "__main__":
    main()
