"""Regression tests for the vendored MINPACK port (circ.rhythmicity.mpfit)."""

import numpy as np
import pytest

from circ.rhythmicity.mpfit import mpfit


def _resid(model):
    def f(p, fjac=None, x=None, y=None, err=None):
        return [0, (y - model(x, p)) / err]

    return f


def test_single_parameter_fit_matches_least_squares():
    # #106: lmpar skipped back-substitution when nsing == 1.
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 30)
    y = 3.0 * x + rng.normal(0, 1.0, x.size)
    err = np.ones_like(x)
    m = mpfit(
        _resid(lambda x, p: p[0] * x),
        [1.0],
        functkw={"x": x, "y": y, "err": err},
        quiet=1,
    )
    exact = np.sum(x * y) / np.sum(x * x)
    assert m.status in (1, 2, 3, 4)
    assert m.params[0] == pytest.approx(exact, rel=1e-6)


def test_covariance_with_fixed_parameter():
    # #108: covariance scatter used the free-parameter count as row stride.
    rng = np.random.default_rng(1)
    x = np.linspace(0, 10, 40)
    y = 2.0 * x + 1.0 + rng.normal(0, 0.5, x.size)
    err = np.full_like(x, 0.5)
    model = lambda x, p: p[0] * x + p[1] + p[2]
    parinfo = [{"fixed": 0}, {"fixed": 1}, {"fixed": 0}]
    m = mpfit(
        _resid(model), [1.0, 0.0, 0.5], parinfo=parinfo,
        functkw={"x": x, "y": y, "err": err}, quiet=1,
    )
    # Reference: ordinary weighted LS on the two free parameters (slope, offset).
    A = np.column_stack([x, np.ones_like(x)]) / err[:, None]
    cov = np.linalg.inv(A.T @ A)
    np.testing.assert_allclose(m.perror[[0, 2]], np.sqrt(np.diag(cov)), rtol=1e-4)
    assert m.perror[1] == 0
    assert np.all(np.diag(m.covar) >= 0)


def test_parinfo_none_does_not_crash_and_p0_not_mutated():
    # #108: limited/limits lookups lacked n=npar; p0 was filled in place.
    x = np.linspace(0, 5, 20)
    y = 1.5 * x + 0.2
    p0 = np.array([1.0, 0.0])
    m = mpfit(
        _resid(lambda x, p: p[0] * x + p[1]), p0,
        functkw={"x": x, "y": y, "err": np.ones_like(x)}, quiet=1,
    )
    assert m.status > 0
    np.testing.assert_allclose(m.params, [1.5, 0.2], atol=1e-6)
    np.testing.assert_array_equal(p0, [1.0, 0.0])


def test_calcp_gammafit_runs_with_negative_loc():
    # #107: limits [0.8*p0, 1.2*p0] are inverted for p0 < 0 and mpfit refused.
    from circ.rhythmicity import CalcP

    rng = np.random.default_rng(2)
    taus = rng.normal(0.3, 0.05, 2000)
    keys, intvalues, yerr, p0, limit = CalcP.prepare(taus)
    params, perror, pcerror = CalcP.GammaFit(keys, intvalues, yerr, p0, limit)
    assert np.all(np.isfinite(pcerror))
    assert np.any(np.asarray(perror) > 0)


def test_user_abort_status_is_reported():
    # #108: a negative status from fcn during the Jacobian must be returned.
    calls = {"n": 0}

    def f(p, fjac=None, x=None, y=None, err=None):
        calls["n"] += 1
        status = -7 if calls["n"] > 1 else 0
        return [status, (y - p[0] * x) / err]

    x = np.linspace(0, 1, 10)
    m = mpfit(f, [1.0], functkw={"x": x, "y": 2 * x, "err": np.ones_like(x)}, quiet=1)
    assert m.status == -7


def test_pegged_lower_bound_fit_matches_bounded_least_squares():
    # #108: pegged-parameter step clipping; true optimum lies below the bound.
    from scipy.optimize import lsq_linear

    rng = np.random.default_rng(3)
    x = np.linspace(0, 5, 25)
    y = -0.5 * x + 2.0 + rng.normal(0, 0.1, x.size)
    parinfo = [{"limited": [1, 0], "limits": [0.0, 0.0]}, {}]
    m = mpfit(
        _resid(lambda x, p: p[0] * x + p[1]), [1.0, 0.0], parinfo=parinfo,
        functkw={"x": x, "y": y, "err": np.ones_like(x)}, quiet=1,
    )
    ref = lsq_linear(np.column_stack([x, np.ones_like(x)]), y, bounds=([0, -np.inf], [np.inf, np.inf]))
    assert m.status > 0
    np.testing.assert_allclose(m.params, ref.x, atol=1e-5)
