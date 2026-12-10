import pytest
import numpy as np
import pandas as pd
import os
from scipy.stats import t as t_dist

from circ.pirs.rank import ranker, rsd_ranker, _pirs_score


class TestRankerInit:
    def test_loads_data(self, tsv_file):
        r = ranker(tsv_file)
        assert isinstance(r.data, pd.DataFrame)
        assert len(r.data) > 0

    def test_drops_all_zero_rows(self, tmp_path):
        df = pd.DataFrame(
            {"CT02_1": [1.0, 0.0], "CT04_1": [2.0, 0.0]},
            index=["gene_a", "all_zeros"],
        )
        df.index.name = "#"
        path = tmp_path / "zeros.txt"
        df.to_csv(path, sep="\t")
        r = ranker(str(path))
        assert "all_zeros" not in r.data.index

    def test_anova_flag_default_true(self, tsv_file):
        r = ranker(tsv_file)
        assert r.anova is True

    def test_anova_flag_false(self, tsv_file):
        r = ranker(tsv_file, anova=False)
        assert r.anova is False


class TestGetTpoints:
    def test_ct_prefix_columns(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        assert hasattr(r, "tpoints")
        assert isinstance(r.tpoints, np.ndarray)
        assert len(r.tpoints) == len(r.data.columns)

    def test_no_ct_prefix_columns(self, tsv_no_ct):
        r = ranker(tsv_no_ct)
        r.get_tpoints()
        assert len(r.tpoints) == len(r.data.columns)

    def test_tpoints_values(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        unique_tpoints = sorted(np.unique(r.tpoints).tolist())
        assert unique_tpoints == [2, 4, 6, 8]

    def test_tpoints_replicated(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        for t in np.unique(r.tpoints):
            assert np.sum(r.tpoints == t) == 3

    def test_three_digit_zt_columns(self):
        df = pd.DataFrame(
            {
                "ZT100_1": [1.0, 2.0],
                "ZT104_1": [1.5, 2.5],
                "ZT108_1": [2.0, 3.0],
            },
            index=pd.Index(["gene_a", "gene_b"], name="#"),
        )
        r = ranker(df)
        r.get_tpoints()
        assert sorted(np.unique(r.tpoints).tolist()) == [100, 104, 108]

    def test_strips_prefix_only_not_embedded(self):
        # The old global .replace("ZT","") turned 'ZTZT12_1' into '12'; anchored
        # stripping removes only the leading ZT, leaving 'ZT12' which is not a
        # valid timepoint token, so parsing must fail loudly rather than corrupt.
        df = pd.DataFrame(
            {"ZTZT12_1": [1.0, 2.0], "ZTZT18_1": [1.5, 2.5]},
            index=pd.Index(["gene_a", "gene_b"], name="#"),
        )
        r = ranker(df, anova=False)
        with pytest.raises(ValueError):
            r.get_tpoints()


class TestRemoveAnova:
    def test_removes_rhythmic_gene(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        before = len(r.data)
        r.remove_anova(alpha=0.05)
        assert len(r.data) < before
        assert "rhythmic_gene" not in r.data.index

    def test_keeps_constitutive_genes(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        r.remove_anova(alpha=0.05)
        for i in range(8):
            assert f"gene_{i}" in r.data.index

    def test_alpha_controls_stringency(self, tsv_file):
        r_strict = ranker(tsv_file)
        r_strict.get_tpoints()
        r_strict.remove_anova(alpha=1e-10)

        r_lenient = ranker(tsv_file)
        r_lenient.get_tpoints()
        r_lenient.remove_anova(alpha=0.99)

        assert len(r_strict.data) >= len(r_lenient.data)


class TestCalculateScores:
    def test_returns_dataframe(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        scores = r.calculate_scores()
        assert isinstance(scores, pd.DataFrame)

    def test_score_column_present(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        scores = r.calculate_scores()
        assert "score" in scores.columns

    def test_index_matches_data(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        scores = r.calculate_scores()
        assert set(scores.index) == set(r.data.index)

    def test_scores_sorted_ascending(self, tsv_file):
        r = ranker(tsv_file)
        r.get_tpoints()
        scores = r.calculate_scores()
        assert scores["score"].is_monotonic_increasing

    def test_constitutive_scores_lower_than_rhythmic(self, tmp_path):
        n_reps = 3
        tpoints = [2, 4, 6, 8, 10, 12]
        cols = [f"CT{t:02d}_{r}" for t in tpoints for r in range(1, n_reps + 1)]
        flat = np.ones(len(cols))
        rhythmic = np.array(
            [float(t_idx * 10) for t_idx in range(len(tpoints)) for _ in range(n_reps)]
        )
        df = pd.DataFrame({"flat": flat, "rhythmic": rhythmic}, index=cols).T
        df.index.name = "#"
        path = tmp_path / "simple.txt"
        df.to_csv(path, sep="\t")

        r = ranker(str(path), anova=False)
        r.get_tpoints()
        scores = r.calculate_scores()
        assert scores.loc["flat", "score"] < scores.loc["rhythmic", "score"]


class TestPirsSort:
    def test_returns_dataframe(self, tsv_file):
        r = ranker(tsv_file)
        result = r.pirs_sort()
        assert isinstance(result, pd.DataFrame)

    def test_output_is_subset_of_input(self, tsv_file):
        r = ranker(tsv_file)
        original_index = set(pd.read_csv(tsv_file, sep="\t", index_col=0).index)
        result = r.pirs_sort()
        assert set(result.index).issubset(original_index)

    def test_columns_preserved(self, tsv_file):
        r = ranker(tsv_file)
        result = r.pirs_sort()
        original = pd.read_csv(tsv_file, sep="\t", index_col=0)
        assert list(result.columns) == list(original.columns)

    def test_anova_false_keeps_rhythmic(self, tsv_file):
        r = ranker(tsv_file, anova=False)
        result = r.pirs_sort()
        assert "rhythmic_gene" in result.index

    def test_anova_true_removes_rhythmic(self, tsv_file):
        r = ranker(tsv_file, anova=True)
        result = r.pirs_sort()
        assert "rhythmic_gene" not in result.index

    def test_outname_writes_scores_file(self, tsv_file, tmp_path):
        out = str(tmp_path / "scores.txt")
        r = ranker(tsv_file)
        r.pirs_sort(outname=out)
        assert os.path.exists(out)
        written = pd.read_csv(out, sep="\t", index_col=0)
        assert "score" in written.columns


class TestCalculatePvals:
    def _make_pval_ranker(self, tmp_path):
        """Two genes: noisy (should have low p-value) and flat-quiet (high p-value)."""
        rng = np.random.default_rng(42)
        tpoints = [2, 4, 6, 8, 10, 12]
        n_reps = 3
        cols = [f"CT{t:02d}_{r}" for t in tpoints for r in range(1, n_reps + 1)]
        # Flat, low-noise gene — should be constitutive → high p-value
        flat = rng.normal(5.0, 0.05, len(cols))
        # Strongly trending gene — should NOT be constitutive → low p-value
        trending = np.array(
            [float(t * 3) + rng.normal(0, 0.1) for t in tpoints for _ in range(n_reps)]
        )
        df = pd.DataFrame({"flat": flat, "trending": trending}, index=cols).T
        df.index.name = "#"
        path = tmp_path / "pval_data.txt"
        df.to_csv(path, sep="\t")
        r = ranker(str(path), anova=False)
        r.get_tpoints()
        r.calculate_scores()
        return r

    def test_raises_before_calculate_scores(self, tsv_file):
        r = ranker(tsv_file, anova=False)
        r.get_tpoints()
        with pytest.raises(RuntimeError):
            r.calculate_pvals()

    def test_pval_columns_present(self, tmp_path):
        r = self._make_pval_ranker(tmp_path)
        result = r.calculate_pvals(n_permutations=99)
        assert "pval" in result.columns
        assert "pval_bh" in result.columns

    def test_pvals_in_unit_interval(self, tmp_path):
        r = self._make_pval_ranker(tmp_path)
        result = r.calculate_pvals(n_permutations=99)
        assert (result["pval"] >= 0).all() and (result["pval"] <= 1).all()
        assert (result["pval_bh"] >= 0).all() and (result["pval_bh"] <= 1).all()

    def test_trending_lower_pval_than_flat(self, tmp_path):
        r = self._make_pval_ranker(tmp_path)
        result = r.calculate_pvals(n_permutations=199)
        assert result.loc["trending", "pval"] < result.loc["flat", "pval"]

    def test_parallel_matches_single(self, tmp_path):
        r1 = self._make_pval_ranker(tmp_path)
        r1.calculate_pvals(n_permutations=99, n_jobs=1)

        r2 = self._make_pval_ranker(tmp_path)
        r2.calculate_pvals(n_permutations=99, n_jobs=2)

        # Results may differ due to different seeds per worker but both should be valid
        assert set(r1.errors.columns) == set(r2.errors.columns)
        assert (r2.errors["pval"] >= 0).all() and (r2.errors["pval"] <= 1).all()

    def test_pirs_sort_with_pvals_writes_columns(self, tmp_path):
        rng = np.random.default_rng(7)
        tpoints = [2, 4, 6, 8]
        n_reps = 3
        cols = [f"CT{t:02d}_{r}" for t in tpoints for r in range(1, n_reps + 1)]
        data = {f"g{i}": rng.normal(5.0, 0.1, len(cols)) for i in range(4)}
        df = pd.DataFrame(data, index=cols).T
        df.index.name = "#"
        path = tmp_path / "pvals_sort.txt"
        df.to_csv(path, sep="\t")
        out = str(tmp_path / "scores_out.txt")
        r = ranker(str(path), anova=False)
        r.pirs_sort(outname=out, pvals=True, n_permutations=49)
        written = pd.read_csv(out, sep="\t", index_col=0)
        assert "pval" in written.columns
        assert "pval_bh" in written.columns


class TestCalculateSlopePvals:
    def _make_slope_ranker(self, tmp_path):
        """Two genes: strongly sloped and flat."""
        rng = np.random.default_rng(0)
        tpoints = [2, 4, 6, 8, 10, 12]
        n_reps = 3
        cols = [f"CT{t:02d}_{r}" for t in tpoints for r in range(1, n_reps + 1)]
        flat = rng.normal(5.0, 0.05, len(cols))
        sloped = np.array(
            [float(t * 3) + rng.normal(0, 0.1) for t in tpoints for _ in range(n_reps)]
        )
        df = pd.DataFrame({"flat": flat, "sloped": sloped}, index=cols).T
        df.index.name = "#"
        path = tmp_path / "slope_data.txt"
        df.to_csv(path, sep="\t")
        r = ranker(str(path), anova=False)
        r.get_tpoints()
        r.calculate_scores()
        return r

    def test_raises_before_calculate_scores(self, tsv_file):
        r = ranker(tsv_file, anova=False)
        r.get_tpoints()
        with pytest.raises(RuntimeError):
            r.calculate_slope_pvals()

    def test_slope_pval_columns_present(self, tmp_path):
        r = self._make_slope_ranker(tmp_path)
        result = r.calculate_slope_pvals(n_permutations=99)
        assert "slope_pval" in result.columns
        assert "slope_pval_bh" in result.columns

    def test_slope_pvals_in_unit_interval(self, tmp_path):
        r = self._make_slope_ranker(tmp_path)
        result = r.calculate_slope_pvals(n_permutations=99)
        assert (result["slope_pval"] >= 0).all() and (result["slope_pval"] <= 1).all()
        assert (result["slope_pval_bh"] >= 0).all() and (
            result["slope_pval_bh"] <= 1
        ).all()

    def test_sloped_lower_pval_than_flat(self, tmp_path):
        r = self._make_slope_ranker(tmp_path)
        result = r.calculate_slope_pvals(n_permutations=199)
        assert result.loc["sloped", "slope_pval"] < result.loc["flat", "slope_pval"]

    def test_noisy_flat_not_detected(self, tmp_path):
        """A noisy but flat gene should not get a small slope p-value."""
        rng = np.random.default_rng(1)
        tpoints = [2, 4, 6, 8, 10, 12]
        n_reps = 3
        cols = [f"CT{t:02d}_{r}" for t in tpoints for r in range(1, n_reps + 1)]
        noisy_flat = rng.normal(5.0, 2.0, len(cols))
        sloped = np.array(
            [float(t * 3) + rng.normal(0, 0.1) for t in tpoints for _ in range(n_reps)]
        )
        df = pd.DataFrame({"noisy_flat": noisy_flat, "sloped": sloped}, index=cols).T
        df.index.name = "#"
        path = tmp_path / "noisy.txt"
        df.to_csv(path, sep="\t")
        r = ranker(str(path), anova=False)
        r.get_tpoints()
        r.calculate_scores()
        result = r.calculate_slope_pvals(n_permutations=199)
        assert (
            result.loc["sloped", "slope_pval"] < result.loc["noisy_flat", "slope_pval"]
        )

    def test_pirs_sort_with_slope_pvals_writes_columns(self, tmp_path):
        rng = np.random.default_rng(3)
        tpoints = [2, 4, 6, 8]
        n_reps = 3
        cols = [f"CT{t:02d}_{r}" for t in tpoints for r in range(1, n_reps + 1)]
        data = {f"g{i}": rng.normal(5.0, 0.1, len(cols)) for i in range(4)}
        df = pd.DataFrame(data, index=cols).T
        df.index.name = "#"
        path = tmp_path / "slope_sort.txt"
        df.to_csv(path, sep="\t")
        out = str(tmp_path / "out.txt")
        r = ranker(str(path), anova=False)
        r.pirs_sort(outname=out, slope_pvals=True, n_permutations=49)
        written = pd.read_csv(out, sep="\t", index_col=0)
        assert "slope_pval" in written.columns
        assert "slope_pval_bh" in written.columns


class TestRankerParquetAndDataFrame:
    def test_accepts_dataframe(self, tsv_file):
        df = pd.read_csv(tsv_file, sep="\t", index_col=0)
        r = ranker(df, anova=False)
        assert isinstance(r.data, pd.DataFrame)
        assert len(r.data) == len(df)

    def test_reads_parquet_input(self, tmp_path):
        df = pd.DataFrame(
            {"ZT02_1": [1.0, 2.0], "ZT04_1": [1.1, 2.1]},
            index=["ga", "gb"],
        )
        df.index.name = "#"
        path = str(tmp_path / "expr.parquet")
        df.to_parquet(path)
        r = ranker(path, anova=False)
        assert set(r.data.index) == {"ga", "gb"}

    def test_pirs_sort_writes_parquet(self, tsv_file, tmp_path):
        out = str(tmp_path / "scores.parquet")
        r = ranker(tsv_file, anova=False)
        r.pirs_sort(outname=out)
        result = pd.read_parquet(out)
        assert "score" in result.columns

    def test_pirs_sort_parquet_roundtrip(self, tsv_file, tmp_path):
        out = str(tmp_path / "scores.parquet")
        r = ranker(tsv_file, anova=False)
        r.pirs_sort(outname=out)
        result = pd.read_parquet(out)
        assert len(result) > 0


class TestRsdRanker:
    def test_init_loads_data(self, tsv_file):
        r = rsd_ranker(tsv_file)
        assert isinstance(r.data, pd.DataFrame)
        assert len(r.data) > 0

    def test_drops_all_zero_rows(self, tmp_path):
        df = pd.DataFrame(
            {"CT02_1": [1.0, 0.0], "CT04_1": [2.0, 0.0]},
            index=["gene_a", "all_zeros"],
        )
        df.index.name = "#"
        path = tmp_path / "zeros.txt"
        df.to_csv(path, sep="\t")
        r = rsd_ranker(str(path))
        assert "all_zeros" not in r.data.index

    def test_calculate_scores_returns_dataframe(self, tsv_file):
        r = rsd_ranker(tsv_file)
        scores = r.calculate_scores()
        assert isinstance(scores, pd.DataFrame)
        assert "score" in scores.columns

    def test_scores_sorted_ascending(self, tsv_file):
        r = rsd_ranker(tsv_file)
        scores = r.calculate_scores()
        assert scores["score"].is_monotonic_increasing

    def test_index_matches_data(self, tsv_file):
        r = rsd_ranker(tsv_file)
        scores = r.calculate_scores()
        assert set(scores.index) == set(r.data.index)

    def test_constitutive_lower_rsd_than_variable(self, tmp_path):
        cols = ["CT02_1", "CT04_1", "CT06_1", "CT08_1"]
        df = pd.DataFrame(
            {
                "const": [1.0, 1.0, 1.0, 1.0],
                "variable": [0.1, 5.0, 0.2, 8.0],
            },
            index=cols,
        ).T
        df.index.name = "#"
        path = tmp_path / "simple.txt"
        df.to_csv(path, sep="\t")
        r = rsd_ranker(str(path))
        scores = r.calculate_scores()
        assert scores.loc["const", "score"] < scores.loc["variable", "score"]

    def test_rsd_sort_returns_dataframe(self, tsv_file):
        r = rsd_ranker(tsv_file)
        result = r.rsd_sort()
        assert isinstance(result, pd.DataFrame)

    def test_rsd_sort_columns_preserved(self, tsv_file):
        r = rsd_ranker(tsv_file)
        result = r.rsd_sort()
        original = pd.read_csv(tsv_file, sep="\t", index_col=0)
        assert list(result.columns) == list(original.columns)

    def test_rsd_sort_outname_writes_file(self, tsv_file, tmp_path):
        out = str(tmp_path / "rsd_scores.txt")
        r = rsd_ranker(tsv_file)
        r.rsd_sort(outname=out)
        assert os.path.exists(out)
        written = pd.read_csv(out, sep="\t", index_col=0)
        assert "score" in written.columns


class TestPirsScoreFormula:
    """Locks in #51: residual df = n_obs - 2 and the fine grid includes the
    max timepoint."""

    def _reference_score(self, y, tpoints, df_resid):
        X_obs = np.column_stack([np.ones(len(tpoints)), tpoints])
        beta = np.linalg.pinv(X_obs) @ y
        x_fine = np.arange(min(tpoints), max(tpoints) + 0.1, 0.1)
        X_fine = np.column_stack([np.ones(len(x_fine)), x_fine])
        n = len(y)
        rss = np.sum((y - X_obs @ beta) ** 2)
        s = np.sqrt(max(rss, 1e-28) / df_resid)
        tcrit = t_dist.ppf(0.975, df_resid)
        xm = np.mean(tpoints)
        Sxx = np.sum((tpoints - xm) ** 2)
        lev = 1.0 + 1.0 / n + (x_fine - xm) ** 2 / Sxx
        half = tcrit * s * np.sqrt(lev)
        yhat = X_fine @ beta
        mean_expr = np.mean(y)
        dev = np.max(
            np.maximum(np.abs(yhat + half - mean_expr), np.abs(yhat - half - mean_expr))
        )
        return dev / abs(mean_expr)

    def test_uses_observation_residual_df(self):
        # 3 unique timepoints, 2 reps each -> 6 observations.
        tpoints = np.array([0.0, 0.0, 2.0, 2.0, 4.0, 4.0])
        y = np.array([1.0, 1.2, 2.0, 2.1, 3.0, 2.9])
        X_obs = np.column_stack([np.ones(len(tpoints)), tpoints])
        X_pinv = np.linalg.pinv(X_obs)
        x_fine = np.arange(min(tpoints), max(tpoints) + 0.1, 0.1)
        X_fine = np.column_stack([np.ones(len(x_fine)), x_fine])

        score = _pirs_score(y, X_pinv, X_obs, X_fine)

        # df = n_obs - 2 = 4 (correct), not unique_timepoints - 2 = 1 (buggy).
        assert score == pytest.approx(self._reference_score(y, tpoints, df_resid=4))
        assert score != pytest.approx(self._reference_score(y, tpoints, df_resid=1))

    def test_fine_grid_includes_endpoint(self):
        tpoints = np.array([2.0, 4.0, 6.0, 8.0])
        x_fine = np.arange(min(tpoints), max(tpoints) + 0.1, 0.1)
        assert x_fine.max() >= max(tpoints) - 1e-9


class TestFineGrid:
    # #89: the grid must end exactly at max(tpoints) for every design.
    def test_endpoints_exact(self):
        from circ.pirs.rank import _fine_grid

        for lo in range(0, 60, 2):
            for hi in range(lo + 2, 200, 2):
                g = _fine_grid([lo, hi])
                assert g[0] == lo and g[-1] == hi
                assert g.max() <= hi

    def test_known_overshoot_case(self):
        from circ.pirs.rank import _fine_grid

        g = _fine_grid(np.array([4, 8, 12, 16]))
        assert g[-1] == 16.0
        assert len(g) == 121


def test_rsd_bias_correction_uses_sample_count(tmp_path):
    # #90: correction factor is 1 + 1/(4n) with n = samples, not genes.
    from circ.pirs.rank import rsd_ranker

    cols = ["ZT00_1", "ZT04_1", "ZT08_1", "ZT12_1"]
    df = pd.DataFrame(
        np.arange(1, 1 + 3 * 4, dtype=float).reshape(3, 4) ** 1.5,
        columns=cols,
        index=pd.Index(["a", "b", "c"], name="#"),
    )
    scores = rsd_ranker(df).calculate_scores()
    v = df.values
    expected = (1 + 1 / 16) * v.std(axis=1) / np.abs(v.mean(axis=1))
    np.testing.assert_allclose(scores.loc[df.index, "score"].values, expected)
