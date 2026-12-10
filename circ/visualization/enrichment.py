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


def _fr_layout(n, e, rng, iterations=300):
    """Fruchterman–Reingold for one connected component, scaled to unit radius."""
    if n == 1:
        return np.zeros((1, 2))
    pos = rng.uniform(-1, 1, (n, 2))
    k = 2.0 / np.sqrt(n)  # ideal edge length in a 2 x 2 box
    t = 0.2
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1) + 1e-9
        disp = ((k * k / dist**2)[:, :, None] * delta).sum(axis=1)  # repulsion
        d = pos[e[:, 0]] - pos[e[:, 1]]
        dl = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        f = d * dl / k  # attraction
        np.add.at(disp, e[:, 0], -f)
        np.add.at(disp, e[:, 1], f)
        length = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-9
        pos += disp / length * np.minimum(length, t)
        t = max(t * 0.985, 0.005)
    pos -= pos.mean(axis=0)
    return pos / (np.linalg.norm(pos, axis=1).max() + 1e-9)


def _spring_layout(nodes, edges, seed=0):
    """Lay out each connected component separately and pack them.

    The largest component fills a unit circle at the origin; smaller ones
    are stacked to its right, sized by node count.  numpy only; fine up to
    a few hundred nodes.
    """
    rng = np.random.default_rng(seed)
    idx = {g: i for i, g in enumerate(nodes)}
    parent = list(range(len(nodes)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        parent[find(idx[a])] = find(idx[b])
    comps: dict[int, list[int]] = {}
    for i in range(len(nodes)):
        comps.setdefault(find(i), []).append(i)
    order = sorted(comps.values(), key=len, reverse=True)
    pos = np.zeros((len(nodes), 2))
    biggest = len(order[0])
    y = 1.0
    for ci, members in enumerate(order):
        local = {m: j for j, m in enumerate(members)}
        e = np.array(
            [(local[idx[a]], local[idx[b]]) for a, b in edges if idx[a] in local],
            dtype=int,
        ).reshape(-1, 2)
        p = _fr_layout(len(members), e, rng)
        if ci == 0:
            pos[members] = p
            continue
        r = max(0.12, 0.9 * np.sqrt(len(members) / biggest))
        y -= r
        pos[members] = p * r + np.array([1.35 + r, y])
        y -= r + 0.1
    return pos


def enrichment_network(
    edges,
    labels=None,
    ax=None,
    seed=0,
    title="Interaction network",
):
    """Draw an interaction network, e.g. from ``StringData.network()``.

    Parameters
    ----------
    edges : pd.DataFrame
        Columns ``gene1``, ``gene2``, ``score`` (0–1000).  Edge width and
        darkness scale with the score.
    labels : pd.Series, optional
        Gene → CIRC label (e.g. ``result["label"]``); nodes are coloured with
        ``LABEL_COLORS``.  Genes absent from *labels* are grey.
    ax : matplotlib.axes.Axes, optional
    seed : int
        Seed for the layout.
    title : str, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    from circ.visualization.classify import LABEL_COLORS

    ax = _ax(ax)
    nodes = list(pd.unique(pd.concat([edges["gene1"], edges["gene2"]])))
    if not nodes:
        ax.text(
            0.5,
            0.5,
            "No interactions",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        ax.set_title(title)
        return ax
    pairs = list(zip(edges["gene1"], edges["gene2"]))
    pos = _spring_layout(nodes, pairs, seed=seed)
    idx = {g: i for i, g in enumerate(nodes)}
    for (a, b), s in zip(pairs, edges["score"]):
        w = float(s) / 1000.0
        ax.plot(
            *zip(pos[idx[a]], pos[idx[b]]),
            color="#555555",
            lw=0.5 + 2.0 * w,
            alpha=0.25 + 0.6 * w,
            zorder=1,
        )
    colors = [
        LABEL_COLORS.get(labels.get(g), "#BBBBBB") if labels is not None else "#7BA7D4"
        for g in nodes
    ]
    ax.scatter(
        pos[:, 0],
        pos[:, 1],
        s=180,
        c=colors,
        edgecolor="#333333",
        linewidth=0.6,
        zorder=2,
    )
    for g, (x, y) in zip(nodes, pos):
        ax.text(x, y, f" {g}", fontsize=8, va="center", zorder=3)
    if labels is not None:
        present = [l for l in _LABEL_ORDER if l in {labels.get(g) for g in nodes}]
        for l in present:
            ax.scatter([], [], c=LABEL_COLORS[l], s=60, edgecolor="#333333", label=l)
        if present:
            ax.legend(
                frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0)
            )
    pad = 0.25
    ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + 0.6)
    ax.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    return ax


def _clock_axes(ax, period):
    """ZT00 at the top, clockwise, with ZT tick labels (matches phase_wheel)."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ticks = np.linspace(0, period, 8, endpoint=False)
    ax.set_xticks(2 * np.pi * ticks / period)
    ax.set_xticklabels([f"ZT{int(round(t)):02d}" for t in ticks], fontsize=8)


def psea_wheel(
    psea_results,
    padj_threshold=0.05,
    n_terms=15,
    period=24.0,
    ax=None,
    title="Phase-coordinated gene sets (PSEA)",
):
    """Clock face of significant PSEA terms.

    Each term sits at its circular mean phase; its distance from the centre
    is the vector strength (0 = phases spread evenly, 1 = identical) and its
    size the number of rhythmic member genes.

    Parameters
    ----------
    psea_results : pd.DataFrame
        Output of :func:`circ.enrichment.psea`.
    padj_threshold : float
    n_terms : int
        Most significant terms to show and label.
    period : float
    ax : matplotlib polar axes, optional
        Created if not given.
    title : str, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
    _clock_axes(ax, period)
    sig = psea_results[psea_results["padj"] <= padj_threshold].head(n_terms)
    ax.set_ylim(0, 1)
    ax.set_title(title, pad=18)
    if sig.empty:
        ax.text(
            0.5,
            0.5,
            "No significant terms",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return ax
    theta = 2 * np.pi * sig["mean_phase"].to_numpy() / period
    r = sig["vector_strength"].to_numpy()
    color = -np.log10(sig["padj"].clip(lower=1e-300))
    size = 30 + 250 * sig["n_genes"] / sig["n_genes"].max()
    sc = ax.scatter(
        theta,
        r,
        s=size,
        c=color,
        cmap="viridis",
        edgecolor="#333333",
        linewidth=0.5,
        zorder=3,
    )
    for t, rr, d in zip(theta, r, sig["description"]):
        d = str(d)
        ax.text(
            t,
            rr,
            " " + (d if len(d) <= 30 else d[:29] + "…"),
            fontsize=7,
            va="center",
            zorder=4,
        )
    cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.1)
    cb.set_label("−log₁₀(padj)")
    return ax


def psea_term_phases(
    results,
    psea_results,
    phase_col="phase_mean",
    n_terms=6,
    period=24.0,
    bins=12,
    padj_threshold=0.05,
):
    """Polar histograms of member-gene phases for the top PSEA terms.

    Parameters
    ----------
    results : pd.DataFrame
        The CIRC result table PSEA was run on (for the phases).
    psea_results : pd.DataFrame
        Output of :func:`circ.enrichment.psea`.
    phase_col, period : as in :func:`circ.enrichment.psea`
    n_terms : int
    bins : int
    padj_threshold : float
        Only terms at or below this adjusted p-value are drawn.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sig = psea_results[psea_results["padj"] <= padj_threshold].head(n_terms)
    n = max(len(sig), 1)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        subplot_kw={"projection": "polar"},
        figsize=(3.6 * ncols, 3.6 * nrows),
        squeeze=False,
    )
    axes = axes.ravel()
    if sig.empty:
        axes[0].text(
            0.5,
            0.5,
            "No significant terms",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
        _clock_axes(axes[0], period)
        return fig
    edges = np.linspace(0, 2 * np.pi, bins + 1)
    width = edges[1] - edges[0]
    lookup = {str(g): g for g in results.index}
    for ax, (_, row) in zip(axes, sig.iterrows()):
        genes = [lookup[g] for g in str(row["genes"]).split(",") if g in lookup]
        ph = results.loc[genes, phase_col].astype(float).to_numpy() % period
        counts, _ = np.histogram(2 * np.pi * ph / period, bins=edges)
        _clock_axes(ax, period)
        ax.bar(
            edges[:-1] + width / 2,
            counts,
            width=width * 0.95,
            color="#009E73",
            edgecolor="white",
            alpha=0.85,
        )
        th = 2 * np.pi * row["mean_phase"] / period
        ax.annotate(
            "",
            xy=(th, counts.max() * row["vector_strength"]),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=1.5),
        )
        d = str(row["description"])
        ax.set_title(
            f"{d if len(d) <= 32 else d[:31] + '…'}\n"
            f"n={row['n_genes']}, padj={row['padj']:.2g}",
            fontsize=8,
            pad=12,
        )
        ax.set_yticklabels([])
    for ax in axes[len(sig) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig
