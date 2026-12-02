"""Real AC specializations of three published certified continuation algorithms."""

from math import comb
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits



def bernstein_bound(coeff):
    """Componentwise interval bound for a power polynomial on [0,1]."""
    degree = coeff.shape[1]-1
    transform = np.array([[comb(k, j)/comb(degree, j) if j <= k else 0.
                           for k in range(degree+1)] for j in range(degree+1)])
    return np.max(np.abs(coeff @ transform), axis=1)


def residual(model, x, loading, d):
    return model.jacobian @ x + model.quadratic @ model.monomials(x) - loading*d


def correct(model, x, loading, d, deadline):
    for _ in range(9):
        if perf_counter() >= deadline or not np.isfinite(x).all() or np.max(abs(x)) > 3.:
            return None
        error = residual(model, x, loading, d)
        jacobian = model.jacobian + model.quadratic_derivative(x)
        lu = splu(jacobian.tocsc())
        update = lu.solve(error)
        if np.max(abs(update)) <= 2e-12 and np.max(abs(error)) <= 2e-9:
            return x, jacobian, lu
        x = x-update
    return None


def defect(model, jacobian, x, lo, h, d, coeff, lu):
    """Project the coefficients of F(x+sum_j c_j*t^j, lo+h*t)."""
    degree = coeff.shape[1]-1
    result = np.zeros((len(x), max(2*degree, 1)+1))
    result[:, 0] = residual(model, x, lo, d)
    result[:, 1:degree+1] = jacobian @ coeff[:, 1:]
    result[:, 1] -= h*d
    left, right = model.left, model.right
    for k in range(2, 2*degree+1):
        products = sum(coeff[left, j]*coeff[right, k-j]
                       for j in range(max(1, k-degree), min(degree, k-1)+1))
        result[:, k] += model.quadratic @ products
    return bernstein_bound(lu.solve(result))


def trace(model, d, target, method, seconds, threads):
    """Track from the known base root, checking joins by an a posteriori bound."""
    start = perf_counter()
    deadline = start+seconds
    lo, h, radius, inherited = 0., None, None, 0.
    x = np.zeros(len(d))
    jacobian, lu = model.jacobian, model.lu
    left, right = model.left, model.right
    previous = None
    attempts = accepted = 0
    target_s = np.nan
    state = 'time'
    while perf_counter() < deadline:
        try:
            projection = model.absolute_projection(threads, lu, deadline)
        except TimeoutError:
            break
        slope = lu.solve(d)
        pace = np.max(abs(slope))
        beta = 2*projection.sum(axis=1)
        lip = max(np.max(beta), 1e-15)
        residual_at_center = np.max(abs(lu.solve(residual(model, x, lo, d))))
        if pace == 0. or not np.isfinite(lip):
            state = 'linear_response'
            break
        if h is None:
            h = .015/pace
        if method == 'kisun2025':
            rho, tau = .125, .875
            radius = .95*rho/lip
            h = .999*(tau-rho)*radius/pace
            if residual_at_center/radius+lip*radius >= rho:
                state = 'anchor_refinement'
                break
        elif method == 'guillemot_lairez2024':
            tau = .875
            radius = .12/lip
            if residual_at_center/radius+lip*radius >= .125:
                state = 'anchor_refinement'
                break
        else:
            tau = .7
            radius = .24/lip if radius is None else min(radius, .5/lip)
            if method == 'duff_lee_fixed2024':
                h = min(h, .45*radius/pace)
        if inherited >= radius:
            state = 'join'
            break
        found = False
        while perf_counter() < deadline:
            attempts += 1
            if h <= 1e-11*max(1., lo):
                state = 'step_floor'
                break
            endpoint = None
            coeff = np.zeros((len(x), 1))
            try:
                if method == 'duff_lee_tilted2024':
                    endpoint = correct(model, x+h*slope, lo+h, d, deadline)
                    if endpoint is not None:
                        coeff = np.c_[np.zeros(len(x)), endpoint[0]-x]
                elif method == 'guillemot_lairez2024':
                    coeff = np.c_[np.zeros(len(x)), h*slope]
                    if previous is not None:
                        xp, vp, step = previous
                        secant = (x-xp)/step
                        coeff = np.c_[coeff, h**2*(2*slope+vp-3*secant)/step,
                                      h**3*(slope+vp-2*secant)/(step**2)]
                center_drift = bernstein_bound(coeff)
                radius_bound = beta*radius + projection @ (center_drift[left]+center_drift[right])
                image = defect(model, jacobian, x, lo, h, d, coeff, lu)/radius+radius_bound
                if np.max(image) < tau*(1-1e-9) and (method != 'duff_lee_tilted2024' or endpoint is not None):
                    center_at_end = x+coeff.sum(axis=1)
                    if endpoint is None:
                        endpoint = correct(model, center_at_end, lo+h, d, deadline)
                    if endpoint is not None and np.max(abs(endpoint[0]-center_at_end)) < radius:
                        error = np.max(abs(lu.solve(residual(model, endpoint[0], lo+h, d))))
                        inherited = error/(1-np.max(radius_bound)) + 2e-13
                        if perf_counter() >= deadline:
                            state = 'time'
                            break
                        previous = x, slope, h
                        x, jacobian, lu = endpoint
                        lo += h
                        accepted += 1
                        if lo >= target and np.isnan(target_s):
                            target_s = perf_counter()-start
                        if method.startswith('duff_lee'):
                            h *= 1.5
                            radius *= 1.5
                        elif method == 'guillemot_lairez2024':
                            h *= 1.25
                        found = True
                        break
            except RuntimeError:
                pass
            if method == 'kisun2025':
                state = 'a_priori_step_unresolved'
                break
            h *= .5
            if method.startswith('duff_lee'):
                radius *= .5
            if inherited > radius:
                state = 'join'
                break
        del projection
        if not found:
            break
    elapsed = perf_counter()-start
    if elapsed >= seconds:
        state = 'time'
    return lo, target_s, elapsed, attempts, accepted, state
