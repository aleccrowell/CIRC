"""Phase set enrichment analysis (PSEA).

Tests whether the rhythmic genes in a gene set peak at a shared phase more
than expected, following Zhang, Podtelezhnikov, Hogenesch & Anafi,
"Discovering biology in periodic data through phase set enrichment analysis
(PSEA)", *J Biol Rhythms* 2016 31(3): 244–257, doi:10.1177/0748730416631895.  Standard enrichment tools
treat phase as a linear variable; PSEA uses the circular **Kuiper**
statistic, which is invariant to where the cycle starts.

For each term, the phases of its rhythmic member genes are compared with a
reference distribution and the Kuiper statistic ``V`` is computed.  p-values
come from simulation: ``V`` for many random sets drawn from the null,
``p = (b + 1) / (B + 1)``.  Sets of up to 50 genes are compared with a null
of exactly their size; larger sets with a null simulated on a 5 % grid of
sizes, on Stephens' size-normalised scale ``(√n + 0.155 + 0.24/√n)·V``.
Benjamini–Hochberg correction follows.

Two nulls are available:

``null="uniform"`` (default; original PSEA)
    Phases uniform on the cycle.  Answers "do these genes peak together?"
``null="rhythmic"``
    The phases of *all* rhythmic genes.  Answers "are these genes more
    phase-coordinated than rhythmic genes in general?"  Prefer this when the
    rhythmic genes as a whole cluster at certain times of day — under the
    uniform null almost every gene set then inherits that clustering and
    appears significant.

Everything runs locally.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from circ.enrichment.gene_sets import GeneSets

PSEA_COLUMNS = [
    "term",
    "category",
    "description",
    "n_genes",
    "mean_phase",
    "vector_strength",
    "kuiper_v",
    "pvalue",
    "padj",
    "genes",
]


def kuiper_v(x: np.ndarray, ref_sorted: np.ndarray | None = None) -> np.ndarray:
    """Kuiper statistic of samples on the unit circle [0, 1).

    Parameters
    ----------
    x : array, shape (n,) or (B, n)
        Phases as cycle fractions.  Rows are independent samples.
    ref_sorted : array, optional
        Sorted reference sample; its empirical CDF is the null.  ``None`` uses
        the uniform CDF.

    Returns
    -------
    V = D⁺ + D⁻, one per row.
    """
    x = np.sort(np.atleast_2d(np.asarray(x, dtype=float)), axis=1)
    n = x.shape[1]
    if ref_sorted is None:
        F = x
    else:
        F = np.searchsorted(ref_sorted, x, side="right") / len(ref_sorted)
    i = np.arange(1, n + 1)
    d_plus = np.max(i / n - F, axis=1)
    d_minus = np.max(F - (i - 1) / n, axis=1)
    return d_plus + d_minus


#: Set sizes up to this get an exactly matched null; larger sets use a null
#: simulated on a 5 % grid of sizes, compared on Stephens' size-normalised
#: scale (where the Kuiper null barely depends on n).
EXACT_NULL_MAX = 50
_GRID_RATIO = 1.05


def _stephens(n: int | float) -> float:
    """Stephens' factor making the Kuiper null approximately size-invariant."""
    rn = np.sqrt(n)
    return float(rn + 0.155 + 0.24 / rn)


def _grid_size(n: int) -> int:
    if n <= EXACT_NULL_MAX:
        return n
    step = round(np.log(n / EXACT_NULL_MAX) / np.log(_GRID_RATIO))
    return int(round(EXACT_NULL_MAX * _GRID_RATIO**step))


def circular_mean(phases: np.ndarray, period: float) -> tuple[float, float]:
    """Circular mean phase (in [0, period)) and vector strength R ∈ [0, 1]."""
    ang = 2 * np.pi * np.asarray(phases, dtype=float) / period
    c, s = np.cos(ang).mean(), np.sin(ang).mean()
    mean = (np.arctan2(s, c) / (2 * np.pi) * period) % period
    return float(mean), float(np.hypot(c, s))


def psea(
    results: pd.DataFrame,
    gene_sets: GeneSets,
    *,
    phase_col: str = "phase_mean",
    period: float = 24.0,
    rhythmic: Iterable | None = None,
    label_col: str = "label",
    rhythmic_labels: Iterable[str] = ("rhythmic", "noisy_rhythmic"),
    null: str = "uniform",
    n_perm: int = 10000,
    min_size: int = 10,
    max_size: int = 500,
    correct_by: str = "category",
    seed: int | None = 0,
) -> pd.DataFrame:
    """Phase set enrichment analysis of CIRC results.

    Parameters
    ----------
    results : pd.DataFrame
        Per-gene table indexed by gene ID with a phase column, e.g.
        ``Classifier.classify()`` output.
    gene_sets : GeneSets
        Annotation keyed by the same gene IDs (e.g. from
        :func:`circ.enrichment.string_gene_sets`).
    phase_col : str
        Phase in hours (``phase_mean`` from BooteJTK, or ``echo_phase``).
    period : float
        Cycle length in hours (default 24).
    rhythmic : iterable, optional
        Gene IDs to treat as rhythmic.  Default: genes whose *label_col* is in
        *rhythmic_labels*.  Only these genes' phases are used.
    null : {"uniform", "rhythmic"}
        Reference phase distribution (see module docstring).
    n_perm : int
        Simulated null sets per set size (PSEA default 10000).
    min_size, max_size : int
        Range of rhythmic member genes for a term to be tested (PSEA uses a
        minimum of 10).
    correct_by : {"category", "all"}
        BH within each annotation category, or across all tested terms.
    seed : int or None
        Seed for the null simulation (reproducible by default).

    Returns
    -------
    pd.DataFrame
        One row per tested term, sorted by p-value, with columns
        ``PSEA_COLUMNS``.  ``mean_phase`` is the circular mean (hours) and
        ``vector_strength`` the mean resultant length (0 = spread evenly,
        1 = identical phases).
    """
    if null not in ("uniform", "rhythmic"):
        raise ValueError("null must be 'uniform' or 'rhythmic'")
    if correct_by not in ("category", "all"):
        raise ValueError("correct_by must be 'category' or 'all'")
    if phase_col not in results.columns:
        raise KeyError(f"{phase_col!r} is not a column of results")

    if rhythmic is None:
        if label_col not in results.columns:
            raise KeyError(
                f"{label_col!r} is not a column of results; pass rhythmic= explicitly"
            )
        mask = results[label_col].isin(list(rhythmic_labels))
        rhythmic_ids = results.index[mask]
    else:
        rhythmic_ids = pd.Index(list(rhythmic))
    phases = results.loc[results.index.intersection(rhythmic_ids), phase_col]
    phases = phases[np.isfinite(phases.astype(float))].astype(float)
    frac = (phases % period) / period
    key_to_id = {str(g): g for g in frac.index}
    frac_by_key = {str(g): v for g, v in frac.items()}

    ref = np.sort(frac.to_numpy()) if null == "rhythmic" else None
    rng = np.random.default_rng(seed)
    null_cache: dict[int, np.ndarray] = {}
    draws: list[np.ndarray] = []  # rhythmic null: one random ordering per simulation

    def simulate(g: int) -> np.ndarray:
        """Sorted null Kuiper statistics, on Stephens' scale, for size g."""
        if g not in null_cache:
            if ref is None:
                sims = rng.random((n_perm, g))
            else:
                # The first g genes of a random ordering are a random set of
                # g rhythmic genes drawn without replacement; the orderings
                # are reused for every set size.
                if not draws or draws[0].shape[1] < g:
                    m = min(len(ref), max(max_size, g))
                    draws[:] = [
                        np.stack(
                            [
                                rng.choice(len(ref), m, replace=False)
                                for _ in range(n_perm)
                            ]
                        )
                    ]
                sims = ref[draws[0][:, :g]]
            null_cache[g] = np.sort(_stephens(g) * kuiper_v(sims, ref))
        return null_cache[g]

    def pvalue(v: float, n: int) -> float:
        g = _grid_size(n)
        if ref is not None:
            g = min(g, len(ref))
        sims = simulate(g)
        b = len(sims) - np.searchsorted(sims, _stephens(n) * v, side="left")
        return (b + 1) / (n_perm + 1)

    rows = []
    keys = frac_by_key.keys()
    for term, members in gene_sets.sets.items():
        hits = sorted(members & keys)
        n = len(hits)
        if n < min_size or n > max_size:
            continue
        x = np.array([frac_by_key[k] for k in hits])
        v = float(kuiper_v(x, ref)[0])
        mean, strength = circular_mean(x * period, period)
        rows.append(
            (
                term,
                gene_sets.info.at[term, "category"],
                gene_sets.info.at[term, "description"],
                n,
                mean,
                strength,
                v,
                pvalue(v, n),
                ",".join(str(key_to_id[k]) for k in hits),
            )
        )
    cols = [c for c in PSEA_COLUMNS if c != "padj"]
    res = pd.DataFrame(rows, columns=cols)
    if res.empty:
        return pd.DataFrame(columns=PSEA_COLUMNS)
    res["padj"] = np.nan
    groups = (
        res.groupby("category").groups
        if correct_by == "category"
        else {"all": res.index}
    )
    for idx in groups.values():
        res.loc[idx, "padj"] = multipletests(
            res.loc[idx, "pvalue"].to_numpy(), method="fdr_bh"
        )[1]
    return (
        res[PSEA_COLUMNS]
        .sort_values(["pvalue", "kuiper_v", "term"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
