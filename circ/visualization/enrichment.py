"""Plots for :mod:`circ.enrichment` results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from circ.visualization.classify import _LABEL_ORDER, _ax


def _ordered_groups(groups):
    """Expression labels in the package's standard order, others after."""
    groups = list(pd.unique(pd.Series(groups)))
    known = [g for g in _LABEL_ORDER if g in groups]
    return known + [g for g in groups if g not in known]


def _top_terms(results, n_terms, padj_threshold):
    sig = results[results["padj"] <= padj_threshold]
    if sig.empty:
        return []
    top = sig.sort_values("pvalue").groupby("group", sort=False).head(n_terms)
    best = top.groupby("term")["pvalue"].min().sort_values()
    return best.index.tolist()


def _term_labels(results, terms, max_len=45):
    desc = results.drop_duplicates("term").set_index("term")["description"]
    out = []
    for t in terms:
        d = str(desc.get(t, t))
        out.append(d if len(d) <= max_len else d[: max_len - 1] + "…")
    return out


def enrichment_dotplot(
    results,
    n_terms=10,
    padj_threshold=0.05,
    ax=None,
    title="Enriched terms",
):
    """Dot plot of significant terms (rows) by group (columns).

    Dot size is the number of study genes in the term; colour is
    −log₁₀(padj).  Takes the output of :func:`circ.enrichment.enrich_groups`
    (or :func:`circ.enrichment.ora`, treated as a single group).

    Parameters
    ----------
    results : pd.DataFrame
    n_terms : int
        Top terms (by p-value) per group to show.
    padj_threshold : float
        Only terms at or below this adjusted p-value are shown.
    ax : matplotlib.axes.Axes, optional
    title : str, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _ax(ax)
    res = results if "group" in results else results.assign(group="study")
    terms = _top_terms(res, n_terms, padj_threshold)
    if not terms:
        ax.text(
            0.5,
            0.5,
            "No significant terms",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        ax.set_title(title)
        return ax
    groups = _ordered_groups(res["group"])
    sub = res[res["term"].isin(terms) & (res["padj"] <= padj_threshold)]
    x = sub["group"].map({g: i for i, g in enumerate(groups)})
    y = sub["term"].map({t: i for i, t in enumerate(terms)})
    color = -np.log10(sub["padj"].clip(lower=1e-300))
    size = 20 + 180 * sub["study_count"] / max(sub["study_count"].max(), 1)
    sc = ax.scatter(
        x, y, s=size, c=color, cmap="viridis", edgecolor="#333333", linewidth=0.4
    )
    cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("−log₁₀(padj)")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels(_term_labels(res, terms))
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(len(terms) - 0.5, -0.5)
    ax.set_title(title)
    for n_ex in (sub["study_count"].min(), sub["study_count"].max()):
        ax.scatter(
            [],
            [],
            s=20 + 180 * n_ex / max(sub["study_count"].max(), 1),
            c="#bbbbbb",
            edgecolor="#333333",
            linewidth=0.4,
            label=f"{int(n_ex)} genes",
        )
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.25, 1.0),
        title="Study genes",
        title_fontsize=8,
    )
    sns.despine(ax=ax)
    return ax


def enrichment_heatmap(
    results,
    n_terms=10,
    padj_threshold=0.05,
    ax=None,
    title="Term enrichment by group",
):
    """Heatmap of −log₁₀(padj) for the top terms (rows) across groups.

    Cells above *padj_threshold* are left blank so only significant
    enrichment is coloured.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = _ax(ax)
    res = results if "group" in results else results.assign(group="study")
    terms = _top_terms(res, n_terms, padj_threshold)
    if not terms:
        ax.text(
            0.5,
            0.5,
            "No significant terms",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        ax.set_title(title)
        return ax
    groups = _ordered_groups(res["group"])
    mat = (
        res[res["term"].isin(terms)]
        .pivot_table(index="term", columns="group", values="padj", aggfunc="min")
        .reindex(index=terms, columns=groups)
    )
    val = -np.log10(mat.clip(lower=1e-300))
    val = val.where(mat <= padj_threshold)
    ax.set_facecolor("#f0f0f0")  # non-significant cells show as light grey
    sns.heatmap(
        val,
        ax=ax,
        cmap="viridis",
        cbar_kws={"label": "−log₁₀(padj)"},
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_yticklabels(_term_labels(res, terms), rotation=0)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title)
    return ax
