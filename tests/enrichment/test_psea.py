"""Tests for circ.enrichment.psea (phase set enrichment analysis)."""

import numpy as np
import pandas as pd
import pytest

from circ.enrichment import PSEA_COLUMNS, GeneSets, psea
from circ.enrichment.psea import _grid_size, _stephens, circular_mean, kuiper_v


def _brute_kuiper(x):
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n + 1)
    return np.max(i / n - x) + np.max(x - (i - 1) / n)


class TestKuiper:
    def test_matches_definition(self):
        rng = np.random.default_rng(0)
        x = rng.random(25)
        assert kuiper_v(x)[0] == pytest.approx(_brute_kuiper(x))

    def test_rotation_invariant(self):
        # Kuiper's V does not depend on where the cycle starts.
        rng = np.random.default_rng(1)
        x = rng.random(30)
        assert kuiper_v((x + 0.37) % 1)[0] == pytest.approx(kuiper_v(x)[0])

    def test_rows_and_reference(self):
        rng = np.random.default_rng(2)
        x = rng.random((4, 10))
        assert kuiper_v(x).shape == (4,)
        # A sample compared with itself as reference has V = 1/n.
        s = np.sort(rng.random(20))
        assert kuiper_v(s, s)[0] == pytest.approx(1 / 20)


def test_circular_mean_wraps_midnight():
    mean, r = circular_mean(np.array([23.0, 23.5, 0.5, 1.0]), 24.0)
    assert min(mean, 24 - mean) == pytest.approx(0.0, abs=1e-9)
    assert 0.9 < r <= 1.0


def test_grid_sizes():
    assert _grid_size(10) == 10 and _grid_size(50) == 50
    for n in (51, 73, 150, 333, 500):
        g = _grid_size(n)
        assert abs(g - n) / n <= 0.03  # half a 5 % step plus rounding
    assert _stephens(100) == pytest.approx(10 + 0.155 + 0.024)


def _results(n=600, seed=0, clustered=False):
    rng = np.random.default_rng(seed)
    ids = [f"g{i}" for i in range(n)]
    if clustered:
        ph = np.where(rng.random(n) < 0.6, rng.normal(6, 1.5, n), rng.normal(18, 2, n))
    else:
        ph = rng.uniform(0, 24, n)
    labels = np.where(np.arange(n) < int(n * 0.8), "rhythmic", "constitutive")
    return pd.DataFrame({"label": labels, "phase_mean": ph % 24}, index=ids), rng


class TestPsea:
    def test_detects_coordinated_set_with_correct_phase_across_midnight(self):
        res, rng = _results()
        rhyth = res.index[res["label"] == "rhythmic"]
        coord = list(rhyth[:25])
        res.loc[coord, "phase_mean"] = rng.normal(0.0, 1.0, 25) % 24  # peak ~ZT0
        gs = GeneSets.from_dict(
            {"coordinated": coord, "random": list(rng.choice(rhyth[25:], 25, False))}
        )
        out = psea(res, gs, n_perm=2000).set_index("term")
        assert list(PSEA_COLUMNS[1:]) == list(out.columns)
        assert out.at["coordinated", "padj"] < 0.01
        assert out.at["random", "pvalue"] > 0.01
        m = out.at["coordinated", "mean_phase"]
        assert min(m, 24 - m) < 1.0
        assert out.at["coordinated", "vector_strength"] > 0.8

    @pytest.mark.parametrize("null", ["uniform", "rhythmic"])
    def test_random_sets_not_anti_conservative(self, null):
        res, rng = _results(n=1500, seed=4)
        rhyth = res.index[res["label"] == "rhythmic"]
        gs = GeneSets.from_dict(
            {f"T{i}": list(rng.choice(rhyth, rng.integers(10, 80), False)) for i in range(400)}
        )
        p = psea(res, gs, null=null, n_perm=2000, seed=5)["pvalue"]
        assert np.mean(p <= 0.05) <= 0.05 + 0.025

    def test_rhythmic_null_absorbs_global_phase_clustering(self):
        # Rhythmic genes peak at two times of day; random subsets look
        # "coordinated" against uniform phases but not against the rhythmic
        # background.
        res, rng = _results(n=1500, seed=6, clustered=True)
        rhyth = res.index[res["label"] == "rhythmic"]
        gs = GeneSets.from_dict(
            {f"T{i}": list(rng.choice(rhyth, 40, False)) for i in range(150)}
        )
        p_unif = psea(res, gs, null="uniform", n_perm=2000)["pvalue"]
        p_rhyt = psea(res, gs, null="rhythmic", n_perm=2000)["pvalue"]
        assert np.mean(p_unif <= 0.05) > 0.5
        assert np.mean(p_rhyt <= 0.05) <= 0.1

    def test_only_rhythmic_genes_are_used(self):
        res, rng = _results()
        non = list(res.index[res["label"] == "constitutive"][:30])
        rh = list(res.index[res["label"] == "rhythmic"][:12])
        gs = GeneSets.from_dict({"mixed": non + rh})
        out = psea(res, gs, n_perm=500)
        assert out.iloc[0]["n_genes"] == 12
        assert set(out.iloc[0]["genes"].split(",")) == set(rh)
        # explicit rhythmic= overrides labels
        out2 = psea(res, gs, rhythmic=non, n_perm=500)
        assert out2.iloc[0]["n_genes"] == 30

    def test_min_size_and_nan_phases(self):
        res, _ = _results()
        rh = list(res.index[res["label"] == "rhythmic"][:15])
        res.loc[rh[:8], "phase_mean"] = np.nan
        gs = GeneSets.from_dict({"T": rh})
        assert psea(res, gs, n_perm=200).empty  # 7 usable < min_size 10
        assert psea(res, gs, n_perm=200, min_size=5).iloc[0]["n_genes"] == 7

    def test_reproducible_with_seed(self):
        res, rng = _results()
        rhyth = res.index[res["label"] == "rhythmic"]
        gs = GeneSets.from_dict({f"T{i}": list(rng.choice(rhyth, 20, False)) for i in range(20)})
        a = psea(res, gs, n_perm=500, seed=11)
        b = psea(res, gs, n_perm=500, seed=11)
        pd.testing.assert_frame_equal(a, b)

    def test_errors(self):
        res, _ = _results()
        gs = GeneSets.from_dict({"T": list(res.index[:20])})
        with pytest.raises(ValueError):
            psea(res, gs, null="gaussian")
        with pytest.raises(KeyError):
            psea(res, gs, phase_col="echo_phase")
        with pytest.raises(KeyError):
            psea(res.drop(columns="label"), gs)
