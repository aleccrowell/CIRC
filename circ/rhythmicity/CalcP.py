#!/usr/bin/env python
"""
Created on March 1, 2016
@author: Alan L. Hutchison, alanlhutchison@uchicago.edu, Aaron R. Dinner Group, University of Chicago

Use ./CalcP.py -h to see usage

Credit for the arbfit code goes to Nablaquabla
"""

from pathlib import Path

import numpy as np
from circ.io import sidecar_path
from .mpfit import mpfit

VERSION = "0.9"

import scipy.stats as ss
import argparse
from . import arbfit
import pickle
import warnings

arbFit = arbfit.arbFit
# import matplotlib.pyplot as plt
# import matplotlib.cm as cm
import pandas as pd
import statsmodels.stats.multitest as ssm


def _check_output_paths(inputs, outputs):
    # Sidecar names must not overwrite either source or each other, including
    # existing symlink/hardlink aliases. Ordinary independent reports can be
    # overwritten on rerun, as before.
    paths = [Path(p) for p in inputs]
    for name in outputs:
        output = Path(name)
        for other in paths:
            if output.resolve() == other.resolve() or (
                output.exists() and other.exists() and output.samefile(other)
            ):
                raise ValueError(f"CalcP output {output} aliases {other}")
        paths.append(output)


def main(args):
    # def calcP(fn_jtk,pkl):

    # fn_ser = sys.argv[1]
    fn_jtk = args.filename
    fn_pkl = args.null
    fit = args.fit
    method = getattr(args, "pvalue_method", None) or DEFAULT_PVALUE_METHOD
    # legacy-min reproduces published BooteJTK/eJTK, which used scipy's
    # 3-parameter MLE; every other method uses the stable moment fit (#142).
    gamma_fit = "mle" if method == "legacy-min" else "mom"

    # ser = pd.read_table(fn_ser,index_col=0)
    # NUM = ser.shape[1]
    jtk = pd.read_table(fn_jtk, index_col="ID")

    fn_out = sidecar_path(fn_jtk, "_GammaP")
    fn_report = sidecar_path(fn_jtk, "_GammaFit")
    _check_output_paths([fn_jtk, fn_pkl], [fn_out, fn_report])
    if Path(fn_pkl).suffix.lower() == ".pkl":
        params, taus = pickle.load(open(fn_pkl, "rb"))
    else:
        null = pd.read_table(fn_pkl)
        taus = null["TauMean" if "TauMean" in null.columns else "Tau"]
        keys, intvalues, yerr, p0, limit = prepare(taus, gamma_fit=gamma_fit)
        if fit:
            for _ in range(2):
                params = GammaFit(keys, intvalues, yerr, p0, limit)
                p0 = params[0]
        params = p0
    gd = ss.gamma(params[0], params[1], params[2])
    fit_report = gamma_tail_check(gd, np.asarray(taus, dtype=float))
    if not fit_report["ok"]:
        warnings.warn(
            f"CalcP gamma fit ({gamma_fit}) disagrees with the null's upper tail "
            f"by up to {fit_report['worst_ratio']:.1f}x; GammaP is unreliable for "
            f"this null (see {fn_report}).",
            UserWarning,
            stacklevel=2,
        )

    keys = jtk["TauMean" if "TauMean" in jtk.columns else "Tau"]
    # print p0
    keys = list(keys)
    # if 'TauMean' in keys:
    # print keys.index('TauMean')
    # print
    keys = np.array(list(keys), dtype=float)

    empPs = empP(keys, taus)
    jtk.loc[:, "empP"] = empPs

    if "BF" in jtk.columns:
        empPs = jtk[["BF", "empP"]].apply(min, axis=1)
    jtk.loc[:, "empP"] = empPs

    gammaPs = gd.sf(keys)
    ps = combine_pvalues(
        keys, np.asarray(taus, dtype=float), np.asarray(empPs), gammaPs, method
    )
    # GammaP keeps its historical meaning, min(empP, gamma), under legacy-min
    # only; otherwise it is the gamma-fit tail p-value itself. P is the
    # p-value used for GammaBH under the chosen method.
    jtk["GammaP"] = ps if method == "legacy-min" else gammaPs
    jtk["P"] = ps
    jtk["PMethod"] = method

    jtk["GammaBH"] = list(ssm.multipletests(ps, method="fdr_bh")[1])

    jtk.to_csv(fn_out, sep="\t", na_rep=np.nan)

    # Record the null fit next to the results.
    pd.Series(
        {
            "pvalue_method": method,
            "gamma_fit": gamma_fit,
            "shape": float(gd.args[0]),
            "loc": float(gd.args[1]),
            "scale": float(gd.args[2]),
            "n_null": int(np.isfinite(np.asarray(taus, dtype=float)).sum()),
            **{k: v for k, v in fit_report.items() if k.startswith("ratio_")},
            "worst_ratio": fit_report["worst_ratio"],
            "fit_ok": fit_report["ok"],
        },
        name="value",
    ).to_csv(fn_report, sep="\t", header=True)


PVALUE_METHODS = ("hybrid", "empirical", "gamma", "legacy-min")
DEFAULT_PVALUE_METHOD = "hybrid"


def combine_pvalues(obs, null, emp_p, gamma_p, method=DEFAULT_PVALUE_METHOD):
    """One p-value per observed tau from the empirical and gamma-fit estimates.

    Both estimate the same tail probability P(null tau >= observed), so they
    are not combined as independent tests (Fisher/Stouffer do not apply):

    - ``hybrid`` (default): the empirical ``(b+1)/(m+1)`` whenever at least
      one null value reaches the observed tau; beyond the largest null value,
      the gamma-fit tail capped at the empirical floor ``1/(m+1)``. It equals
      ``empirical`` wherever the null resolves the tail and only ranks the
      genes that lie beyond the whole null. Monotone in tau.
    - ``empirical``: the empirical p-value only (exact; floored at 1/(m+1)).
    - ``gamma``: the gamma-fit tail p-value everywhere (conservative in
      calibration tests).  The gamma is fitted by the method of moments
      (:func:`fit_gamma_mom`) for every method except ``legacy-min``.
    - ``legacy-min``: ``min(empP, GammaP)`` as in the original BooteJTK/eJTK
      CalcP (Hutchison et al.). Anti-conservative (about 1.2-1.3x the nominal
      false-positive rate with a 10k null); kept for comparability with
      published results.
    """
    obs = np.asarray(obs, dtype=float)
    emp_p = np.asarray(emp_p, dtype=float)
    gamma_p = np.asarray(gamma_p, dtype=float)
    if method == "legacy-min":
        return np.minimum(emp_p, gamma_p)
    if method == "empirical":
        return emp_p
    if method == "gamma":
        return gamma_p
    if method != "hybrid":
        raise ValueError(
            f"pvalue method must be one of {PVALUE_METHODS}, got {method!r}"
        )
    null_sorted = np.sort(np.asarray(null, dtype=float))
    null_sorted = null_sorted[np.isfinite(null_sorted)]
    exceed = len(null_sorted) - np.searchsorted(null_sorted, obs, side="left")
    floor = 1.0 / (len(null_sorted) + 1)
    return np.where(exceed >= 1, emp_p, np.minimum(gamma_p, floor))


def empP(taus, emps):
    """Empirical p-value (b + 1) / (m + 1), b = #null values >= tau.

    Uses a sorted search (O((n + m) log m)) rather than an n x m comparison
    matrix, which is large for genome-scale data with a 10k null. NaN null
    values are ignored.
    """
    taus = np.asarray(taus, dtype=float)
    emps = np.sort(np.asarray(emps, dtype=float))
    emps = emps[np.isfinite(emps)]
    b = len(emps) - np.searchsorted(emps, taus, side="left")
    b = np.where(np.isnan(taus), 0, b)
    return (b + 1) / float(len(emps) + 1)


def fit_gamma_mom(taus) -> tuple[float, float, float]:
    """3-parameter gamma (shape, loc, scale) by the method of moments.

    Closed form from the mean, SD and skewness — no optimiser, so it is
    deterministic and identical on every machine.  Used for the ``hybrid``
    and ``gamma`` p-value methods (#142).
    """
    t = np.asarray(taus, dtype=float)
    t = t[np.isfinite(t)]
    m, sd = t.mean(), t.std(ddof=1)
    g1 = max(float(ss.skew(t, bias=False)), 1e-3)  # gamma needs positive skew
    shape = 4.0 / g1**2
    scale = sd * g1 / 2.0
    return float(shape), float(m - shape * scale), float(scale)


def fit_gamma_mle(taus) -> tuple[float, float, float]:
    """scipy's 3-parameter maximum-likelihood gamma fit (original BooteJTK).

    With a free location the likelihood is unbounded for shape < 1, so the
    optimiser can converge to a degenerate fit (shape ≈ 0.4, loc at the
    minimum) whose tail is ~40–400x too heavy, and which fit it lands on can
    differ between machines.  Kept only for ``pvalue_method="legacy-min"``.
    """
    t = np.asarray(taus, dtype=float)
    a, b, c = ss.gamma.fit(t[np.isfinite(t)])
    return float(a), float(b), float(c)


def gamma_tail_check(gd, taus, max_ratio: float = 3.0) -> dict:
    """Compare a fitted gamma's upper tail with the null it was fitted to.

    For each upper quantile q with at least 10 null values beyond it, the
    ratio sf(x_q) / (1 - q) should be near 1.  Returns the ratios, the worst
    factor (≥ 1, either direction) and ``ok`` (worst ≤ *max_ratio*).
    """
    t = np.asarray(taus, dtype=float)
    t = t[np.isfinite(t)]
    out: dict = {}
    worst = 1.0
    for q in (0.9, 0.99, 0.999):
        if len(t) * (1 - q) < 10:
            continue
        r = float(gd.sf(np.quantile(t, q)) / (1 - q))
        out[f"ratio_q{q}"] = r
        if r > 0:
            worst = max(worst, r, 1 / r)
        else:
            worst = float("inf")
    out["worst_ratio"] = worst
    out["ok"] = bool(worst <= max_ratio)
    return out


def prepare(taus, gamma_fit: str = "mom"):
    i = 0
    # print NUM
    # TOT = NUM*(NUM-1)/2
    d_hugh = {}
    for tau in taus:
        if tau not in d_hugh:
            d_hugh[tau] = 0
        d_hugh[tau] += 1
    keys = sorted(d_hugh.keys())
    values = [d_hugh[key] for key in keys]

    # intkeys = [int(np.round((o+1.)/2.*NUM*(NUM-1)/2,0)) for o in keys]
    intvalues = [v / float(np.sum(values)) for v in values]
    gd = lambda x, p: ss.gamma(p[0], p[1], p[2]).cdf(x)
    yerr = [1e-5 / (1 * i + 1)] * (len(intvalues) - sum(np.cumsum(intvalues) > 0.9)) + [
        1e-6 / (1 * i + 1)
    ] * sum(np.cumsum(intvalues) > 0.9)

    a, b, c = fit_gamma_mle(taus) if gamma_fit == "mle" else fit_gamma_mom(taus)
    p0 = [a, b, c]
    ind = list(np.cumsum(intvalues) > 0.9).index(1)
    limit = keys[ind]

    return keys, intvalues, yerr, p0, limit


def GammaFit(x, ydata, yerr, p0, limit):

    gd = lambda x, p: ss.gamma(p[0], p[1], p[2]).cdf(x)

    # =========================================================================#
    #     --- 'Magic' happens here ---
    # =========================================================================#
    # Create a vectorized function that checks whether a model value
    # is larger than a limit set by you. So if the model is smaller than the limit provided
    # the fit function will return the simple chi^2
    def checkLimit(x, lim, y, model):
        if x > lim and y < model:
            return 1e5
        else:
            return 1.0

    checkLimitVectorized = np.vectorize(checkLimit)

    # Add a limit=None argument to the fitfunc. The model is your function that you
    # want to fit to the data. In the return statement it now checks for each data
    def fitfunc(p, fjac=None, x=None, y=None, err=None, limit=None):
        model = gd(x, p)
        status = 0
        return [status, checkLimitVectorized(x, limit, y, model) * (y - model) / err]

    # =========================================================================#
    #  Initialize fit info dictionary and try to fit function to data
    # =========================================================================#

    # Create an info dictionary for each parameter in p0
    # If you want to add some bounds to the parameters you can use the limited and
    # limits keyword to tell mpfit that a parameter is actually bound and what
    # bounds it uses so parinfo[2]['limited'] = [1,0] would mean that p0[2] has a
    # lower bound. parinfo[2]['limits'] = [-10,0] would mean that this lower bound
    # is -10.
    # print p0
    parbase1 = {"value": 0, "fixed": 0, "limited": [1, 1], "limits": [0.0, 1000.0]}
    parbase2 = {"value": 0, "fixed": 0, "limited": [1, 1], "limits": [0.0, 1000.0]}
    parbase3 = {"value": 0, "fixed": 0, "limited": [1, 1], "limits": [0.0, 1000.0]}

    parinfo = [parbase1, parbase2, parbase3]
    for i in range(len(p0)):
        parinfo[i]["value"] = p0[i]
        # ±20% around the starting value. sorted() keeps lower <= upper for a
        # negative p0 (gamma loc is often < 0), and a small floor keeps the
        # interval non-degenerate at 0; mpfit rejects either and skips the fit.
        half = max(0.2 * abs(p0[i]), 1e-3)
        parinfo[i]["limits"] = [p0[i] - half, p0[i] + half]

    # Define the function arguments that you want to pass to your fit. Here you have
    # to adjust the limit keyword properly.
    # print limit
    fa = {"x": x, "y": ydata, "err": yerr, "limit": limit}

    # Perform the fit using mpfit
    # print 'p0 is',p0
    # print 'fitfunc is',fitfunc
    m = mpfit(fitfunc, p0, parinfo=parinfo, functkw=fa, quiet=1)
    # print 'm is', m
    # Get degrees of freedom. This assumes that you don't use any bounds on your fit
    # Otherwise you have to substract them from your dof. The -1 takes care of the
    # additional overall limit that you impose on your fit
    dof = len(x) - len(m.params) - 1

    # Calculate the fit errors
    # print 'm.perror is', m.perror
    # print 'm.fnorm is', m.fnorm
    # print 'dof is', dof
    if m.perror is None:
        m.perror = 0
    pcerror = m.perror * np.sqrt(m.fnorm / dof)

    # Convert the parameter output to the pars output format from easyfit
    par = [m.params, m.perror, pcerror]
    if m.status <= 0:
        print("status = ", m.status)
    return par


def __create_parser__():
    p = argparse.ArgumentParser(
        description="Python script for calculating the p-values generated by empirical JTK_CYCLE with asymmetry search, which is described in Hutchison, Maienschein-Cline, and Chiang et al. Improved statistical methods enable greater sensitivity in rhythm detection for genome-wide data, PLoS Computational Biology 2015 11(3): e1004094. This script was written by Alan L. Hutchison, alanlhutchison@uchicago.edu, Aaron R. Dinner Group, University of Chicago.",
        epilog="Please contact the correpsonding author if you have any questions.",
    )
    p.add_argument("--version", "-V", action="version", version="%(prog)s " + VERSION)

    analysis = p.add_argument_group(title="CalcP analysis options")

    analysis.add_argument(
        "-f",
        "--filename",
        dest="filename",
        action="store",
        metavar="filename string",
        type=str,
        help="An output file from eJTK.py containing the time series analyzed",
    )

    analysis.add_argument(
        "-n",
        "--null",
        dest="null",
        action="store",
        metavar="null filename string",
        type=str,
        help="An output file from eJTK.py which is generated from Gaussian noise with the same header (time points) as the time series analyzed and input with the -f flag",
    )

    analysis.add_argument(
        "-t",
        "--fit",
        dest="fit",
        action="store_true",
        default=False,
        help="A flag without arguments indicating that the p-value calculation should use the fitting method gauranteed to produce conservative results. THIS FITTING HAS BEEN SHOWN TO BE UNSTABLE IN CERTAIN SITUATIONS AND WILL BE FIXED IN AN UPCOMING VERSION..",
    )
    add_pvalue_method_argument(analysis)
    return p


def add_pvalue_method_argument(group):
    group.add_argument(
        "--pvalue-method",
        dest="pvalue_method",
        choices=PVALUE_METHODS,
        default=DEFAULT_PVALUE_METHOD,
        help="How the empirical and gamma-fit p-values give the reported P: "
        "hybrid (empirical; gamma tail only beyond the largest null value, "
        "capped at 1/(m+1)), empirical, gamma (conservative), or legacy-min "
        "(min of the two with the original MLE gamma fit, as in BooteJTK/eJTK; "
        "anti-conservative and can be unstable). Other methods fit the gamma "
        "by the method of moments.",
    )


def cli():
    parser = __create_parser__()
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    cli()
