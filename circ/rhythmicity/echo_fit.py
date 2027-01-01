"""ECHO amplitude-aware circadian oscillator fitting.

Fit a cosine with a changing amplitude to each gene's mean profile.
The default legacy envelope is A · exp(−γu²) with u in [0, 1].
The exponential envelope in Eq. (2) of De los Santos et al. is
A · exp(−γt/2) with t in hours since the first sample. The two
coefficients have different units and are not interchangeable.

Reported period and phase are always converted back to the original time units
(e.g. hours).

Reference: De los Santos H et al. (2019). ECHO: an application for detection
and analysis of oscillators identifies metabolic regulation on genome-wide
circadian output. Bioinformatics, 36(3), 773–781.
"""

import multiprocessing
import re

_mp_ctx = multiprocessing.get_context("forkserver")

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import kendalltau
from statsmodels.stats.multitest import multipletests

# Strips a leading ZT/CT prefix only (not occurrences elsewhere in the name).
_TPOINT_PREFIX_RE = re.compile(r"^(?:ZT|CT)")

# Dimensionless for legacy fits, per hour for the exponential envelope.
_GAMMA_DAMPED_THRESHOLD = 0.03
_GAMMA_FORCED_THRESHOLD = -0.03
_GAMMA_MAX = 0.15

# Default period search range (hours) — covers the standard circadian window
_PERIOD_MIN = 18.0
_PERIOD_MAX = 36.0

_ECHO_OUTPUT_COLS = [
    "echo_A",
    "echo_gamma",
    "echo_period",
    "echo_phase",
    "echo_baseline",
    "echo_tau",
    "echo_p",
    "echo_p_bh",
    "echo_amplitude_class",
    "echo_converged",
]


def _echo_model(
    t: np.ndarray,
    A: float,
    gamma: float,
    omega: float,
    phi: float,
    baseline: float,
) -> np.ndarray:
    """ECHO oscillator model: A·exp(−γt²)·cos(ωt + φ) + y.

    t is expected to be in normalised [0, 1] coordinates.
    """
    return A * np.exp(-gamma * t**2) * np.cos(omega * t + phi) + baseline


def _exponential_model(
    t: np.ndarray, A: float, k: float, omega: float, phi: float, baseline: float
) -> np.ndarray:
    """Fit on unit time with k = gamma * t_span / 2."""
    return A * np.exp(-k * t) * np.cos(omega * t + phi) + baseline


def _exponential_start(
    t: np.ndarray, y: np.ndarray, omega_lo: float, omega_hi: float
) -> list[float] | None:
    """Initialise from the best constant-amplitude sinusoid on a coarse grid."""
    # A single 24 h projection can be orthogonal to the signal. Space starts
    # about a quarter cycle apart over the window, including the 24 h midpoint.
    half_steps = min(len(t), int(np.ceil((omega_hi - omega_lo) / np.pi)))
    best_error = np.inf
    start = None
    for omega in np.linspace(omega_lo, omega_hi, 2 * half_steps + 1):
        angle = omega * t
        basis = np.column_stack((np.cos(angle), np.sin(angle), np.ones_like(t)))
        coeffs = np.linalg.lstsq(basis, y, rcond=None)[0]
        error = float(np.linalg.norm(y - basis @ coeffs))
        if error < best_error:
            best_error = error
            c, s, offset = coeffs
            start = [np.hypot(c, s), 0.0, omega, np.arctan2(-s, c), offset]
    return start


def _classify_gamma(gamma: float, *, exponential: bool = False) -> str | None:
    if exponential and abs(gamma) > _GAMMA_MAX:
        return None
    if gamma > _GAMMA_DAMPED_THRESHOLD:
        return "damped"
    # echo.find 4.0.1 assigns the negative cutoff to 'forced'.
    if gamma < _GAMMA_FORCED_THRESHOLD or (
        exponential and gamma == _GAMMA_FORCED_THRESHOLD
    ):
        return "forced"
    return "harmonic"


def _parse_timepoints(columns) -> np.ndarray:
    """Extract numeric timepoint values from ZT/CT-prefixed column names."""
    tpoints = []
    for col in columns:
        c = _TPOINT_PREFIX_RE.sub("", str(col))
        tpoints.append(int(c.split("_")[0]))
    return np.array(tpoints, dtype=float)


def _fit_gene(args: tuple) -> tuple:
    """Module-level worker: fit the ECHO model to one gene.

    Parameters
    ----------
    args : (gene_id, t_norm, y_arr, t_span[, t_min, exponential])
        t_norm : np.ndarray — normalised timepoints in [0, 1]
        y_arr  : np.ndarray — mean expression per timepoint (may contain NaN)
        t_span : float — total time span in original units (e.g. hours)
        t_min  : float — first time point (default 0); phase is reported in
                 original time, so the normalisation offset is added back

    Returns
    -------
    tuple
        (gene_id, A, gamma, period_hours, phase_hours, baseline,
         tau, p_val, converged)
        All numeric values are NaN and converged=False on fitting failure.
    """
    gene_id, t_norm, y_arr, t_span = args[:4]
    t_min = float(args[4]) if len(args) > 4 else 0.0
    exponential = len(args) > 5 and args[5]
    _nan = (gene_id, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    mask = ~np.isnan(y_arr)
    # Need at least 5 observations to constrain 5 free parameters
    if mask.sum() < 5:
        return _nan

    t_fit = t_norm[mask].astype(float)
    y_fit = y_arr[mask].astype(float)

    # Omega bounds derived from period bounds and the actual data span
    omega_lo = 2.0 * np.pi * t_span / _PERIOD_MAX if t_span > 0 else 2.0 * np.pi / 36.0
    omega_hi = 2.0 * np.pi * t_span / _PERIOD_MIN if t_span > 0 else 2.0 * np.pi / 18.0
    # Guard against inverted bounds when t_span < _PERIOD_MIN
    if omega_lo > omega_hi:
        omega_lo, omega_hi = omega_hi, omega_lo

    # In the published model 0.15 is a classification cutoff, not a fit bound.
    model = _exponential_model if exponential else _echo_model
    limit = np.inf if exponential else _GAMMA_MAX
    phase_limit = np.inf if exponential else 2.0 * np.pi
    lb = [-np.inf, -limit, omega_lo, -phase_limit, -np.inf]
    ub = [np.inf, limit, omega_hi, phase_limit, np.inf]

    try:
        if exponential:
            if not np.isfinite(y_fit).all() or np.ptp(y_fit) == 0:
                return _nan  # No identifiable rate for a flat profile.
            x0 = _exponential_start(t_fit, y_fit, omega_lo, omega_hi)
            if x0 is None:
                return _nan
        else:
            y_range = float(np.max(y_fit) - np.min(y_fit))
            A0 = y_range / 2.0 if y_range > 1e-10 else 1.0
            baseline0 = float(np.mean(y_fit))
            omega0 = 2.0 * np.pi * t_span / 24.0 if t_span > 0 else 2.0 * np.pi
            # Wrap late peaks into the phase bounds for long time series.
            phi0 = float(-t_fit[int(np.argmax(y_fit))] * omega0)
            phi0 = float(np.pi - (np.pi - phi0) % (2.0 * np.pi))
            x0 = [A0, 0.0, omega0, phi0, baseline0]
        popt, _ = curve_fit(
            model,
            t_fit,
            y_fit,
            p0=x0,
            bounds=(lb, ub),
            method="trf",
            maxfev=5000,
        )
        A_fit, gamma_fit, omega_fit, phi_fit, baseline_fit = popt

        y_fitted = model(t_fit, *popt)
        if exponential:
            if not np.isfinite(y_fitted).all():
                return _nan
            gamma_fit = 2.0 * gamma_fit / t_span
            if A_fit < 0:
                # The equivalent positive amplitude shifts phase by half a cycle.
                A_fit = -A_fit
                phi_fit += np.pi
        tau_stat, p_val = kendalltau(y_fit, y_fitted)

        # Convert normalised-time omega and phi back to original time units
        period_fit = (
            float(2.0 * np.pi / omega_fit * t_span)
            if t_span > 0
            else float(2.0 * np.pi / omega_fit)
        )
        phase_hours = (
            float((t_min - phi_fit / omega_fit * t_span) % period_fit)
            if t_span > 0
            else float((-phi_fit / omega_fit) % period_fit)
        )
    except Exception:
        return _nan

    return (
        gene_id,
        float(A_fit),
        float(gamma_fit),
        period_fit,
        phase_hours,
        float(baseline_fit),
        float(tau_stat),
        float(p_val),
        True,
    )


class EchoFitter:
    """Fit the ECHO amplitude-aware circadian model to expression data.

    Replicates are averaged at each timepoint. Select the amplitude envelope
    in :meth:`fit`. Period and phase are in the original time units.

    Parameters
    ----------
    source : str, Path, or pd.DataFrame
        Expression data with ZT/CT-prefixed sample columns (e.g. ``ZT02_1``).
        Loaded via ``circ.io.read_expression``.
    reps : int
        Nominal replicates per timepoint (informational; replicates are averaged
        automatically based on column names).
    """

    def __init__(self, source: Union[str, Path, pd.DataFrame], reps: int = 1) -> None:
        from circ.io import read_expression

        self.data = read_expression(source)
        if self.data.empty:
            raise ValueError("ECHO requires at least one gene and one timepoint")
        self.reps = reps
        self._t_arr, self._t_span, self._y_means = self._build_mean_profiles()

    def _build_mean_profiles(self) -> tuple:
        """Average replicate columns; return normalised timepoints and mean profiles."""
        tpoints = _parse_timepoints(self.data.columns)
        unique_times = sorted(set(tpoints.tolist()))
        mean_cols: dict = {}
        for t in unique_times:
            mask = tpoints == t
            mean_cols[t] = self.data.iloc[:, mask].mean(axis=1)
        means_df = pd.DataFrame(mean_cols, index=self.data.index)
        # Duplicate gene IDs would make .loc[gene_id] return a 2-D frame and
        # crash _fit_gene; aggregate them by averaging (matching imputable's
        # dedup behavior) so each gene yields a single 1-D profile.
        if means_df.index.has_duplicates:
            means_df = means_df.groupby(level=0).mean()

        t_raw = np.array(unique_times, dtype=float)
        t_min = t_raw[0]
        self._t_min = float(t_min)
        t_span = float(t_raw[-1] - t_min) if len(t_raw) > 1 else 1.0
        t_norm = (t_raw - t_min) / t_span if t_span > 0 else t_raw.copy()
        return t_norm, t_span, means_df

    def fit(self, workers: int = 1, *, envelope: str = "legacy") -> pd.DataFrame:
        """Fit the ECHO model to every gene and return the results.

        Parameters
        ----------
        workers : int
            Parallel processes.  0 = all available CPUs.  Default 1.
        envelope : {"legacy", "exponential"}
            Legacy fits exp(−γu²) on unit time with |γ| bounded by 0.15.
            Exponential fits exp(−γt/2) in elapsed hours. Rates outside
            [−0.15, 0.15] are retained with a missing amplitude class.

        Returns
        -------
        pd.DataFrame
            Indexed by gene ID.  Columns:

            ``echo_A``              fitted amplitude
            ``echo_gamma``          dimensionless (legacy) or per hour (exponential)
            ``echo_period``         fitted period (original time units, e.g. hours)
            ``echo_phase``          fitted phase (original time units)
            ``echo_baseline``       fitted y-intercept
            ``echo_tau``            Kendall's τ goodness-of-fit
            ``echo_p``              p-value for τ
            ``echo_p_bh``           BH-corrected p-value
            ``echo_amplitude_class``  'damped', 'harmonic', 'forced', or missing
            ``echo_converged``      bool — whether optimisation converged
        """
        if envelope not in ("legacy", "exponential"):
            raise ValueError("envelope must be 'legacy' or 'exponential'")
        exponential = envelope == "exponential"
        t_arr = self._t_arr
        t_span = self._t_span
        gene_args = [
            (
                gene_id,
                t_arr,
                self._y_means.loc[gene_id].to_numpy(dtype=float, na_value=np.nan),
                t_span,
                getattr(self, "_t_min", 0.0),
                exponential,
            )
            for gene_id in self._y_means.index
        ]

        if workers == 1:
            raw = [_fit_gene(a) for a in gene_args]
        else:
            pool_size = workers if workers > 0 else None
            actual = pool_size or multiprocessing.cpu_count()
            chunksize = max(1, len(gene_args) // (actual * 4))
            with _mp_ctx.Pool(pool_size) as pool:
                raw = pool.map(_fit_gene, gene_args, chunksize=chunksize)

        records = {
            r[0]: {
                "echo_A": r[1],
                "echo_gamma": r[2],
                "echo_period": r[3],
                "echo_phase": r[4],
                "echo_baseline": r[5],
                "echo_tau": r[6],
                "echo_p": r[7],
                "echo_converged": r[8],
            }
            for r in raw
        }
        result = pd.DataFrame.from_dict(records, orient="index")
        result.index.name = self.data.index.name
        result["echo_converged"] = result["echo_converged"].astype(bool)

        # BH correction over all valid p-values
        valid_mask = result["echo_p"].notna()
        result["echo_p_bh"] = np.nan
        if valid_mask.any():
            _, pvals_bh, _, _ = multipletests(
                result.loc[valid_mask, "echo_p"].values, method="fdr_bh"
            )
            result.loc[valid_mask, "echo_p_bh"] = pvals_bh

        # Amplitude classification — only for converged fits with a valid γ
        result["echo_amplitude_class"] = None
        conv_mask = result["echo_converged"] & result["echo_gamma"].notna()
        if conv_mask.any():
            result.loc[conv_mask, "echo_amplitude_class"] = result.loc[
                conv_mask, "echo_gamma"
            ].apply(_classify_gamma, exponential=exponential)

        return result[_ECHO_OUTPUT_COLS]
