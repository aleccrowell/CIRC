"""Tests for circ.enrichment (gene sets + over-representation analysis)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact

from circ.enrichment import ORA_COLUMNS, GeneSets, enrich_groups, ora


# ---------------------------------------------------------------------------
# GeneSets
# ---------------------------------------------------------------------------


class TestGeneSets:
    def test_from_gmt(self, tmp_path):
        p = tmp_path / "pathways.gmt"
        p.write_text("T1\tClock genes\tA\tB\tC\nT2\t\tB\tD\n")
        gs = GeneSets.from_gmt(p)
        assert gs.sets["T1"] == frozenset({"A", "B", "C"})
        assert gs.info.at["T1", "description"] == "Clock genes"
        assert gs.info.at["T2", "description"] == "T2"  # empty → term ID
        assert gs.categories == ["pathways"]

    def test_from_dict_stringifies_ids(self):
        gs = GeneSets.from_dict({"T": [1, 2, 3]}, category="c")
        assert gs.sets["T"] == frozenset({"1", "2", "3"})

    def test_from_long_like_string_enrichment_terms(self):
        df = pd.DataFrame(
            {
                "#string_protein_id": ["p1", "p2", "p1", "p3"],
                "category": ["GO BP", "GO BP", "Reactome", "Reactome"],
                "term": ["GO:1", "GO:1", "R-1", "R-1"],
                "description": ["clock", "clock", "rhythm", "rhythm"],
            }
        )
        gs = GeneSets.from_long(
            df,
            gene_col="#string_protein_id",
            term_col="term",
            category_col="category",
            description_col="description",
        )
        assert gs.sets["GO:1"] == frozenset({"p1", "p2"})
        assert gs.info.at["R-1", "category"] == "Reactome"
        assert gs.filter(["Reactome"]).sets.keys() == {"R-1"}

    def test_map_genes_and_add(self):
        gs = GeneSets.from_dict({"T": ["p1", "p2", "p3"]})
        mapped = gs.map_genes({"p1": "Per1", "p2": "Per1", "p3": "Cry1"})
        assert mapped.sets["T"] == frozenset({"Per1", "Cry1"})
        both = gs + GeneSets.from_dict({"U": ["x"]}, category="other")
        assert set(both.sets) == {"T", "U"}
        assert both.info.at["U", "category"] == "other"


# ---------------------------------------------------------------------------
# ora
# ---------------------------------------------------------------------------


def _bg(n=100):
    return [f"g{i}" for i in range(n)]


class TestOra:
    def test_pvalue_matches_one_sided_fisher(self):
        bg = _bg(100)
        term = bg[:20]
        study = bg[:8] + bg[50:62]  # 8 of 20 study genes in the term
        gs = GeneSets.from_dict({"T": term})
        r = ora(study, bg, gs, min_size=1)
        row = r.iloc[0]
        table = [[8, 12], [20 - 8, 100 - 20 - 12]]
        _, p = fisher_exact(table, alternative="greater")
        assert row["pvalue"] == pytest.approx(p)
        assert row["study_count"] == 8 and row["term_size"] == 20
        assert row["expected"] == pytest.approx(20 * 20 / 100)
        assert row["fold_enrichment"] == pytest.approx(8 / 4)
        assert list(r.columns) == ORA_COLUMNS

    def test_term_size_counted_within_background(self):
        bg = _bg(50)
        gs = GeneSets.from_dict({"T": bg[:10] + [f"absent{i}" for i in range(90)]})
        r = ora(bg[:5], bg, gs, min_size=1)
        assert r.iloc[0]["term_size"] == 10  # not 100
        assert r.iloc[0]["background_size"] == 50

    def test_study_outside_background_warns_and_is_dropped(self):
        bg = _bg(30)
        gs = GeneSets.from_dict({"T": bg[:10]})
        with pytest.warns(UserWarning, match="not in the background"):
            r = ora(bg[:3] + ["stranger"], bg, gs, min_size=1)
        assert r.iloc[0]["study_size"] == 3

    def test_size_filters(self):
        bg = _bg(100)
        gs = GeneSets.from_dict({"small": bg[:3], "big": bg[:90], "ok": bg[:10]})
        r = ora(bg[:10], bg, gs, min_size=5, max_size=50)
        assert set(r["term"]) == {"ok"}

    def test_bh_within_category_vs_all(self):
        bg = _bg(200)
        study = bg[:20]
        a = GeneSets.from_dict({"A1": bg[:15], "A2": bg[100:115]}, category="A")
        b = GeneSets.from_dict(
            {f"B{i}": bg[100 + i : 115 + i] for i in range(30)}, category="B"
        )
        gs = a + b
        per_cat = ora(study, bg, gs, report_all=True).set_index("term")
        overall = ora(study, bg, gs, report_all=True, correct_by="all").set_index(
            "term"
        )
        # Correcting over 32 terms is stricter than over A's 2 terms.
        assert per_cat.at["A1", "padj"] < overall.at["A1", "padj"]

    def test_report_all_includes_zero_hit_terms(self):
        bg = _bg(60)
        gs = GeneSets.from_dict({"hit": bg[:10], "miss": bg[40:50]})
        assert set(ora(bg[:5], bg, gs)["term"]) == {"hit"}
        assert set(ora(bg[:5], bg, gs, report_all=True)["term"]) == {"hit", "miss"}

    def test_numeric_ids_round_trip(self):
        bg = list(range(40))
        gs = GeneSets.from_dict({"T": [str(i) for i in range(10)]})
        r = ora([0, 1, 2, 3], bg, gs, min_size=1)
        assert r.iloc[0]["genes"] == "0,1,2,3"

    def test_random_studies_are_not_anti_conservative(self):
        # Under the null (random study sets) P(p <= 0.05) must not exceed 0.05.
        rng = np.random.default_rng(0)
        bg = _bg(400)
        gs = GeneSets.from_dict(
            {f"T{i}": list(rng.choice(bg, 30, replace=False)) for i in range(50)}
        )
        ps = []
        for _ in range(200):
            study = rng.choice(bg, 40, replace=False)
            ps.extend(ora(study, bg, gs, report_all=True)["pvalue"])
        assert np.mean(np.asarray(ps) <= 0.05) <= 0.05 + 0.01

    def test_empty_background_raises(self):
        with pytest.raises(ValueError):
            ora(["a"], [], GeneSets.from_dict({"T": ["a"]}))


# ---------------------------------------------------------------------------
# enrich_groups
# ---------------------------------------------------------------------------


def test_enrich_groups_uses_all_classified_genes_as_background():
    ids = [f"g{i}" for i in range(100)]
    labels = ["rhythmic"] * 20 + ["constitutive"] * 50 + ["variable"] * 30
    res = pd.DataFrame({"label": labels}, index=ids)
    gs = GeneSets.from_dict({"clock": ids[:15], "house": ids[30:60]})
    out = enrich_groups(res, gs, min_size=5)
    assert set(out["group"]) == {"rhythmic", "constitutive"}
    assert (out["background_size"] == 100).all()
    top = out[out["group"] == "rhythmic"].iloc[0]
    assert top["term"] == "clock" and top["padj"] < 1e-6


def test_enrich_groups_other_group_columns_and_missing_column():
    ids = [f"g{i}" for i in range(40)]
    res = pd.DataFrame(
        {"rhythmicity_status": ["gained"] * 10 + ["lost"] * 10 + [None] * 20},
        index=ids,
    )
    gs = GeneSets.from_dict({"T": ids[:10]})
    out = enrich_groups(res, gs, group_col="rhythmicity_status", min_size=1)
    assert set(out["group"]) == {"gained"}
    with pytest.raises(KeyError):
        enrich_groups(res, gs, group_col="label")
