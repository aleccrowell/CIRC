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
