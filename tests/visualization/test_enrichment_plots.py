"""Tests for circ.visualization.enrichment."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from circ.enrichment import GeneSets, enrich_groups
from circ.visualization import enrichment_dotplot, enrichment_heatmap


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def enrichment_results():
    ids = [f"g{i}" for i in range(120)]
    labels = ["rhythmic"] * 30 + ["constitutive"] * 60 + ["linear"] * 30
    res = pd.DataFrame({"label": labels}, index=ids)
    gs = GeneSets.from_dict(
        {
            "clock": ids[:20],
            "house": ids[40:80],
            "ramp": ids[95:115],
            "noise": ids[::7],
        },
        descriptions={"clock": "Circadian rhythm", "house": "Housekeeping"},
    )
    return enrich_groups(res, gs, min_size=5)


@pytest.mark.parametrize("fn", [enrichment_dotplot, enrichment_heatmap])
def test_plot_shows_significant_terms(fn, enrichment_results):
    ax = fn(enrichment_results)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert "Circadian rhythm" in labels and "Housekeeping" in labels
    assert "noise" not in labels


@pytest.mark.parametrize("fn", [enrichment_dotplot, enrichment_heatmap])
def test_plot_handles_no_significant_terms(fn, enrichment_results):
    ax = fn(enrichment_results.assign(padj=1.0))
    assert any("No significant" in t.get_text() for t in ax.texts)


def test_dotplot_accepts_single_ora_table(enrichment_results):
    single = enrichment_results[enrichment_results["group"] == "rhythmic"].drop(
        columns="group"
    )
    ax = enrichment_dotplot(single)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["study"]


def test_network_plot_colours_by_label_and_handles_components():
    from circ.visualization import enrichment_network

    edges = pd.DataFrame(
        {"gene1": ["A", "A", "B", "X"], "gene2": ["B", "C", "C", "Y"],
         "score": [900, 700, 500, 400]}
    )
    labels = pd.Series({"A": "rhythmic", "B": "rhythmic", "X": "constitutive"})
    ax = enrichment_network(edges, labels=labels)
    texts = sorted(t.get_text().strip() for t in ax.texts)
    assert texts == ["A", "B", "C", "X", "Y"]
    assert {t.get_text() for t in ax.get_legend().get_texts()} == {
        "rhythmic", "constitutive"
    }


def test_network_plot_empty():
    from circ.visualization import enrichment_network

    ax = enrichment_network(pd.DataFrame(columns=["gene1", "gene2", "score"]))
    assert any("No interactions" in t.get_text() for t in ax.texts)
