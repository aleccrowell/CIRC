"""Over-representation analysis (ORA) of CIRC result groups.

The statistics are computed locally: a one-sided hypergeometric test per term
with Benjamini–Hochberg correction.  The background defaults to *every gene
CIRC classified*, not the whole genome — genes that were never measured
cannot be "missing" from a category, and a genome-wide background inflates
significance.
"""

from __future__ import annotations

import warnings
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

from circ.enrichment.gene_sets import GeneSets

ORA_COLUMNS = [
    "term",
    "category",
    "description",
    "study_count",
    "study_size",
    "term_size",
    "background_size",
    "expected",
    "fold_enrichment",
    "pvalue",
    "padj",
    "genes",
]


def ora(
    study: Iterable,
    background: Iterable,
    gene_sets: GeneSets,
    *,
    min_size: int = 5,
    max_size: int = 500,
    correct_by: str = "category",
    report_all: bool = False,
) -> pd.DataFrame:
    """Test every term for over-representation of *study* genes.

    Parameters
    ----------
    study : iterable of gene IDs
        Genes of interest (e.g. all genes labelled ``rhythmic``).
    background : iterable of gene IDs
        Every gene that could have been in *study* — normally all genes CIRC
        scored.  Study genes outside the background are dropped (with a
        warning).
    gene_sets : GeneSets
        Annotation.  Term sizes are counted **within the background**.
    min_size, max_size : int
        Only terms with this many background members are tested.
    correct_by : {"category", "all"}
        Apply BH separately within each annotation category (default; GO,
        Reactome, … have very different sizes and dependence) or across all
        tested terms.
    report_all : bool
        Include tested terms with no study genes (they still count in the
        multiple-testing correction either way).

    Returns
    -------
    pd.DataFrame
        One row per reported term, sorted by p-value, with columns
        ``ORA_COLUMNS``.  ``genes`` is a comma-separated list of the study
        genes in the term (original IDs).
    """
    if correct_by not in ("category", "all"):
        raise ValueError("correct_by must be 'category' or 'all'")

    bg_ids = {str(g): g for g in background}
    if not bg_ids:
        raise ValueError("background is empty")
    study_keys = {str(g) for g in study}
    outside = study_keys - bg_ids.keys()
    if outside:
        warnings.warn(
            f"{len(outside)} study gene(s) are not in the background and were ignored",
            UserWarning,
            stacklevel=2,
        )
        study_keys &= bg_ids.keys()

    N = len(bg_ids)
    n = len(study_keys)
    bg_keys = bg_ids.keys()

    rows = []
    for term, members in gene_sets.sets.items():
        in_bg = members & bg_keys
        K = len(in_bg)
        if K < min_size or K > max_size:
            continue
        hits = in_bg & study_keys
        k = len(hits)
        rows.append(
            (
                term,
                gene_sets.info.at[term, "category"],
                gene_sets.info.at[term, "description"],
                k,
                n,
                K,
                N,
                ",".join(sorted(str(bg_ids[g]) for g in hits)),
            )
        )

    cols = [
        "term",
        "category",
        "description",
        "study_count",
        "study_size",
        "term_size",
        "background_size",
        "genes",
    ]
    res = pd.DataFrame(rows, columns=cols)
    if res.empty:
        return pd.DataFrame(columns=ORA_COLUMNS)

    res["expected"] = res["term_size"] * n / N
    with np.errstate(divide="ignore", invalid="ignore"):
        res["fold_enrichment"] = res["study_count"] / res["expected"]
    # P(X >= k) for X ~ Hypergeom(N, K, n)
    res["pvalue"] = hypergeom.sf(res["study_count"] - 1, N, res["term_size"], n)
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

    if not report_all:
        res = res[res["study_count"] > 0]
    return (
        res[ORA_COLUMNS]
        .sort_values(["pvalue", "term"], kind="stable")
        .reset_index(drop=True)
    )


def enrich_groups(
    results: pd.DataFrame,
    gene_sets: GeneSets,
    *,
    group_col: str = "label",
    groups: Sequence | None = None,
    background: Iterable | None = None,
    **ora_kwargs,
) -> pd.DataFrame:
    """Run :func:`ora` for each group of a CIRC result table.

    Works on any per-gene table indexed by gene ID, for example
    ``Classifier.classify()`` output (``group_col="label"`` or
    ``"echo_amplitude_class"``) or ``compare_conditions()`` output
    (``group_col="rhythmicity_status"``).

    Parameters
    ----------
    results : pd.DataFrame
        Indexed by gene ID.
    gene_sets : GeneSets
    group_col : str
        Column holding each gene's group.
    groups : sequence, optional
        Groups to test (default: every non-null value in *group_col*).
    background : iterable, optional
        Default: all genes in *results* (every gene CIRC scored).
    **ora_kwargs
        Passed to :func:`ora` (``min_size``, ``max_size``, ``correct_by``,
        ``report_all``).

    Returns
    -------
    pd.DataFrame
        :func:`ora` columns plus a leading ``group`` column.
    """
    if group_col not in results.columns:
        raise KeyError(f"{group_col!r} is not a column of results")
    background = list(results.index) if background is None else list(background)
    if groups is None:
        groups = list(pd.unique(results[group_col].dropna()))
    frames = []
    for grp in groups:
        study = results.index[results[group_col] == grp]
        r = ora(study, background, gene_sets, **ora_kwargs)
        r.insert(0, "group", grp)
        frames.append(r)
    if not frames:
        return pd.DataFrame(columns=["group"] + ORA_COLUMNS)
    return pd.concat(frames, ignore_index=True)
