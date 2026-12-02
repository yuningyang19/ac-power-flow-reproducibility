"""Two-block consensus ADMM for the AC line-strengthened R31 value."""

from time import perf_counter
import numpy as np
from scipy.sparse.csgraph import connected_components


def herm(x):
    return (x + x.swapaxes(-1, -2).conj()) / 2


def inner(x, y):
    return np.vdot(x, y).real


def project_nuclear(mat, radius):
    # A short-side eigendecomposition implements singular-value shrinkage.
    vals, u = np.linalg.eigh(herm(mat @ mat.conj().T))
    s = np.sqrt(np.maximum(0, vals))[::-1]
    if s.sum() <= radius:
        return mat.copy()
    shifts = (s.cumsum() - radius) / np.arange(1, len(s) + 1)
    threshold = shifts[np.flatnonzero(s > shifts)[-1]]
    weights = np.maximum(0, 1 - threshold / np.maximum(s, 1e-300))
    return ((u * weights[::-1]) @ u.conj().T) @ mat


def flat(x):
    n = len(x)
    return np.concatenate((x.real.reshape(n, -1), x.imag.reshape(n, -1)), axis=1)


def unflat(mat, shape):
    a, b = np.split(mat, 2, axis=1)
    return (a + 1j * b).reshape(shape)


def third(x):
    return x.transpose(2, 0, 1).reshape(x.shape[2], -1)


def unthird(x, shape):
    return x.reshape(shape[2], shape[0], shape[1]).transpose(1, 2, 0)


def partition(adj):
    comp = ~np.asarray(adj, dtype=bool)
    np.fill_diagonal(comp, False)
    count, labels = connected_components(comp, directed=False)
    return [np.flatnonzero(labels == j) for j in range(count)]


class Moments:
    def __init__(self, n, m, groups):
        k = len(groups)
        forms = [np.diag(np.isin(np.arange(m), g)).astype(complex) for g in groups]
        pairs = []
        for i in range(k):
            for j in range(i):
                start = len(forms)
                for a in groups[i]:
                    for b in groups[j]:
                        f = np.zeros((m, m))
                        f[a, b] = 1 / np.sqrt(2)
                        forms.extend((f + f.T, 1j * (f - f.T)))
                pairs.append((i, j, start, len(forms)))
        self.forms = np.array(forms).reshape(len(forms), -1)
        self.norm2 = np.sum(abs(self.forms) ** 2, axis=1)
        self.n = n
        size = n + len(forms)
        # tr(G)=1 is equivalent to the original normalization using group
        # edge identities, since the cross features were multiplied by sqrt(2).
        eq = np.zeros((2 + len(pairs), size, size))
        eq[0, :n, :n] = np.eye(n)
        eq[1, n:, n:] = np.eye(len(forms))
        for h, (i, j, start, stop) in enumerate(pairs, 2):
            eq[h, n + start : n + stop, n + start : n + stop] = np.eye(stop - start)
            eq[h, n + i, n + j] = eq[h, n + j, n + i] = -1
        self.eq = eq
        self.rows = eq.reshape(len(eq), -1)
        self.inverse = np.linalg.inv(self.rows @ self.rows.T)
        self.rhs = np.r_[1.0, 1.0, np.zeros(len(pairs))]
        self.center = eq[0] / n
        # Strictly positive diagonal blocks, with the required d-d cross entries.
        g = self.center[n:, n:]
        g[:k, :k] = np.eye(k) + np.ones((k, k))
        for _, _, a, b in pairs:
            g[a:b, a:b] = np.eye(b - a) * 2 / (b - a)
        g /= np.trace(g)
        self.floor = np.linalg.eigvalsh(self.center)[0]

    def features(self, B):
        return (B.reshape(len(B), -1) @ self.forms.conj().T).real

    def adjoint(self, C, shape):
        return (C @ self.forms).reshape(shape)

    def affine(self, B, target):
        S = target.copy()
        n = self.n
        S[:n, n:] = self.features(B)
        S[n:, :n] = S[:n, n:].T
        S += (
            self.rows.T @ (self.inverse @ (self.rhs - self.rows @ S.ravel()))
        ).reshape(S.shape)
        return S


def solve(
    H,
    adj,
    tol=1e-5,
    maxiter=4000,
    seconds=600,
    check=10,
    initial_certificate=True,
    with_lines=True,
):
    start = perf_counter()
    H = np.asarray(H, dtype=complex)
    n, m, _ = H.shape
    adj = np.asarray(adj, dtype=bool)
    if H.shape != (n, m, m) or adj.shape != (m, m) or not np.array_equal(adj, adj.T):
        raise ValueError("Expected square slices and an undirected input graph")
    if not np.allclose(H, H.conj().transpose(0, 2, 1), rtol=1e-12, atol=1e-14):
        raise ValueError("Expected Hermitian slices")
    if tol <= 0 or maxiter < 1 or check < 1 or seconds <= 0:
        raise ValueError("Tolerance and iteration budgets must be positive")
    groups = partition(adj) if with_lines else [np.arange(m)]
    mom = Moments(n, m, groups) if len(groups) > 1 else None
    scale = np.linalg.norm(third(H), 2)
    if scale == 0:
        return dict(
            lower=0.0,
            upper=0.0,
            gap=0.0,
            iterations=0,
            seconds=perf_counter() - start,
            status="gap",
        )
    H = H / scale
    w = np.linalg.eigh(sum(h @ h for h in H))[1][:, -1]
    for _ in range(10):
        q = np.einsum("a,iab,b->i", w.conj(), H, w).real
        w = np.linalg.eigh(np.einsum("i,iab->ab", q, H))[1][:, -1]
    lower = np.linalg.norm(np.einsum("a,iab,b->i", w.conj(), H, w))
    # Keep reported brackets ordered at machine precision. This guard is
    # not an interval-arithmetic guarantee for the input model.
    guard = 32 * np.finfo(float).eps * max(n, m)
    lower = max(0.0, lower - guard)
    upper = 1.0 + guard
    if initial_certificate:
        q = np.einsum("a,iab,b->i", w.conj(), H, w).real
        tangent = H @ w - q[:, None] * w
        correction = w[None, :, None] * tangent.conj()[:, None, :]
        completion = H + correction - correction.conj().transpose(0, 2, 1)
        upper = min(
            upper,
            np.sqrt(np.linalg.eigvalsh(sum(z.conj().T @ z for z in completion))[-1])
            + guard,
        )
        if upper - lower <= tol * upper:
            return dict(
                lower=scale * lower,
                upper=scale * upper,
                gap=max(0.0, 1 - lower / upper),
                iterations=0,
                seconds=perf_counter() - start,
                status="initial_certificate",
            )

    y1 = np.zeros_like(H)
    y3 = y1.copy()
    u1 = y1.copy()
    u3 = y1.copy()
    if mom:
        ys = mom.center.copy()
        us = ys * 0
    rho = 1.0
    status = "iterations"
    for it in range(1, maxiter + 1):
        B = herm(y1 - u1 + y3 - u3 + H / rho) / 2
        if mom:
            target = ys - us
            B += mom.adjoint(
                (target[:n, n:] - mom.features(B)) / (1 + mom.norm2), B.shape
            )
            S = mom.affine(B, target)
        old1, old3 = y1, y3
        v1 = 1.6 * B - 0.6 * y1
        v3 = 1.6 * B - 0.6 * y3
        y1 = unflat(project_nuclear(flat(v1 + u1), np.sqrt(2)), B.shape)
        y3 = unthird(project_nuclear(third(v3 + u3), 1), B.shape)
        u1 += v1 - y1
        u3 += v3 - y3
        if mom:
            olds = ys
            vs = 1.6 * S - 0.6 * ys
            ev, Q = np.linalg.eigh(herm(vs + us))
            ys = (Q * np.maximum(ev, 0)) @ Q.T
            us += vs - ys
        if it % check == 0 or it == maxiter:
            norm1 = np.linalg.svd(flat(B), compute_uv=False).sum() / np.sqrt(2)
            norm3 = np.linalg.svd(third(B), compute_uv=False).sum()
            factor = max(1.0, norm1, norm3)
            residual = H - rho * herm(u1 + u3)
            extra = 0.0
            if mom:
                factor = max(factor, 1 - np.linalg.eigvalsh(S)[0] / mom.floor)
                residual -= 2 * rho * mom.adjoint(us[:n, n:], B.shape)
                dual = -rho * us
                co = mom.inverse @ (mom.rows @ dual.ravel())
                slack = (mom.rows.T @ co).reshape(S.shape)
                slack[:n, n:] = -rho * us[:n, n:]
                slack[n:, :n] = slack[:n, n:].T
                extra = co @ mom.rhs + 2 * max(0.0, -np.linalg.eigvalsh(slack)[0])
            lower = max(lower, inner(H, B) / factor - guard)
            # Split the remaining stationarity defect into either nuclear constraint.
            a = rho * u1
            b = rho * u3
            ub = min(
                np.sqrt(2) * np.linalg.norm(flat(a + residual), 2)
                + np.linalg.norm(third(b), 2),
                np.sqrt(2) * np.linalg.norm(flat(a), 2)
                + np.linalg.norm(third(b + residual), 2),
            )
            upper = min(upper, ub + extra + guard)
            if lower > upper + 1e-9:
                raise ArithmeticError((lower, upper))
            if upper - lower <= tol * upper:
                status = "gap"
                break
            if perf_counter() - start >= seconds:
                status = "time"
                break
            if it % 50 == 0 and it <= 1000:
                pr = np.linalg.norm(B - y1) ** 2 + np.linalg.norm(B - y3) ** 2
                dr = np.linalg.norm(old1 - y1) ** 2 + np.linalg.norm(old3 - y3) ** 2
                if mom:
                    pr += np.linalg.norm(S - ys) ** 2
                    dr += np.linalg.norm(olds - ys) ** 2
                change = 2 if pr > 25 * dr else 0.5 if dr > 25 * pr else 1
                rho *= change
                u1 /= change
                u3 /= change
                if mom:
                    us /= change
    return dict(
        lower=scale * lower,
        upper=scale * upper,
        gap=max(0.0, 1 - lower / upper),
        iterations=it,
        seconds=perf_counter() - start,
        status=status,
    )
