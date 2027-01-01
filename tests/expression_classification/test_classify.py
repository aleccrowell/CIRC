"""Tests for circ.expression_classification.classify."""

import os
import types

import numpy as np
import pandas as pd
import pytest

from circ.expression_classification.classify import (
    Classifier,
    _make_pipeline_args,
    _REF_DIR,
)


# ---------------------------------------------------------------------------
# Unit tests: PIRS integration
# ---------------------------------------------------------------------------


class TestRunPirs:
    def test_returns_dataframe(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs()
        assert isinstance(scores, pd.DataFrame)

    def test_score_column_present(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs()
        assert "score" in scores.columns

    def test_all_genes_scored_without_anova(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, anova=False)
        scores = clf.run_pirs()
        raw = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        assert len(scores) == len(raw)

    def test_scores_are_non_negative(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs()
        assert (scores["score"] >= 0).all()

    def test_stores_pirs_scores(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        clf.run_pirs()
        assert clf.pirs_scores is not None

    def test_pvals_adds_columns(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs(pvals=True, n_permutations=49)
        assert "pval" in scores.columns
        assert "pval_bh" in scores.columns

    def test_slope_pvals_adds_columns(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs(slope_pvals=True, n_permutations=49)
        assert "slope_pval" in scores.columns
        assert "slope_pval_bh" in scores.columns

    def test_pvals_in_unit_interval(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs(pvals=True, slope_pvals=True, n_permutations=49)
        for col in ("pval", "pval_bh", "slope_pval", "slope_pval_bh"):
            assert (scores[col] >= 0).all() and (scores[col] <= 1).all()

    def test_no_pval_columns_without_flags(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        scores = clf.run_pirs()
        assert "pval" not in scores.columns
        assert "slope_pval" not in scores.columns


# ---------------------------------------------------------------------------
# Unit tests: BooteJTK integration
# ---------------------------------------------------------------------------


class TestRunBootjtk:
    def test_returns_dataframe(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        results = clf.run_bootjtk()
        assert isinstance(results, pd.DataFrame)

    def test_tau_mean_column_present(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        results = clf.run_bootjtk()
        assert "TauMean" in results.columns

    def test_gamma_bh_column_present(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        results = clf.run_bootjtk()
        assert "GammaBH" in results.columns

    def test_result_covers_all_genes(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        results = clf.run_bootjtk()
        raw = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        assert len(results) == len(raw)

    def test_no_temp_files_left_behind(self, simulated_expression_file, tmp_path):
        before = set(os.listdir(tmp_path))
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_bootjtk()
        after = set(os.listdir(tmp_path))
        assert before == after

    def test_stores_rhythm_results(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_bootjtk()
        assert clf.rhythm_results is not None


# ---------------------------------------------------------------------------
# Unit tests: classify()
# ---------------------------------------------------------------------------


class TestClassify:
    @pytest.fixture(autouse=True)
    def _prep(self, simulated_expression_file):
        self.clf = Classifier(simulated_expression_file, size=10, reps=2)
        self.clf.run_pirs()
        self.clf.run_bootjtk()

    def test_returns_dataframe(self):
        result = self.clf.classify()
        assert isinstance(result, pd.DataFrame)

    def test_label_column_present(self):
        result = self.clf.classify()
        assert "label" in result.columns

    def test_valid_labels_only(self):
        result = self.clf.classify()
        valid = {
            "constitutive",
            "rhythmic",
            "variable",
            "noisy_rhythmic",
            "unclassified",
        }
        assert set(result["label"].unique()).issubset(valid)

    def test_all_four_columns_present(self):
        result = self.clf.classify()
        for col in ("pirs_score", "tau_mean", "emp_p", "label"):
            assert col in result.columns

    def test_pirs_score_matches_run_pirs(self):
        result = self.clf.classify()
        shared = self.clf.pirs_scores.index.intersection(result.index)
        pd.testing.assert_series_equal(
            result.loc[shared, "pirs_score"],
            self.clf.pirs_scores.loc[shared, "score"].rename("pirs_score"),
            check_names=False,
        )

    def test_tau_mean_matches_bootjtk(self):
        result = self.clf.classify()
        shared = self.clf.rhythm_results.index.intersection(result.index)
        pd.testing.assert_series_equal(
            result.loc[shared, "tau_mean"],
            self.clf.rhythm_results.loc[shared, "TauMean"].rename("tau_mean"),
            check_names=False,
        )

    def test_raises_without_pirs(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        clf.run_bootjtk = lambda: None  # skip BooteJTK
        clf.rhythm_results = pd.DataFrame({"TauMean": [0.5]}, index=["g1"])
        with pytest.raises(RuntimeError, match="run_pirs"):
            clf.classify()

    def test_raises_without_bootjtk(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        clf.pirs_scores = pd.DataFrame({"score": [0.1]}, index=["g1"])
        with pytest.raises(RuntimeError, match="run_bootjtk"):
            clf.classify()

    def test_pirs_percentile_affects_stable_fraction(self):
        result_25 = self.clf.classify(pirs_percentile=25)
        result_75 = self.clf.classify(pirs_percentile=75)
        stable_labels = {"constitutive", "rhythmic"}
        n_stable_25 = result_25["label"].isin(stable_labels).sum()
        n_stable_75 = result_75["label"].isin(stable_labels).sum()
        assert n_stable_25 <= n_stable_75

    def test_tau_threshold_affects_rhythmic_fraction(self):
        result_low = self.clf.classify(tau_threshold=0.1, emp_p_threshold=1.0)
        result_high = self.clf.classify(tau_threshold=0.9, emp_p_threshold=1.0)
        rhythmic_labels = {"rhythmic", "noisy_rhythmic"}
        n_low = result_low["label"].isin(rhythmic_labels).sum()
        n_high = result_high["label"].isin(rhythmic_labels).sum()
        assert n_low >= n_high

    def test_slope_pval_columns_forwarded_to_classify(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_pirs(slope_pvals=True, n_permutations=49)
        clf.run_bootjtk()
        result = clf.classify()
        assert "slope_pval" in result.columns
        assert "slope_pval_bh" in result.columns

    def test_linear_label_emitted_with_slope_pvals(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_pirs(slope_pvals=True, n_permutations=49)
        clf.run_bootjtk()
        result = clf.classify(slope_pval_threshold=1.0)  # flag everything as sloped
        valid = {"constitutive", "rhythmic", "linear", "variable", "noisy_rhythmic"}
        assert set(result["label"].unique()).issubset(valid)
        assert "linear" in result["label"].values

    def test_linear_label_absent_without_slope_pvals(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_pirs()
        clf.run_bootjtk()
        result = clf.classify()
        assert "linear" not in result["label"].values

    def test_slope_threshold_affects_linear_count(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_pirs(slope_pvals=True, n_permutations=49)
        clf.run_bootjtk()
        result_strict = clf.classify(slope_pval_threshold=0.001)
        result_lenient = clf.classify(slope_pval_threshold=1.0)
        n_strict = (result_strict["label"] == "linear").sum()
        n_lenient = (result_lenient["label"] == "linear").sum()
        assert n_strict <= n_lenient


class TestNanPirsHandling:
    """PIRS drops some genes (all-zero rows, ANOVA filter), leaving NaN
    pirs_score after the union with BooteJTK results."""

    def _src(self):
        src = pd.DataFrame(
            [[1, 2, 3, 4], [4, 3, 2, 1], [2, 2.5, 2, 2.5], [0, 0, 0, 0]],
            index=["g1", "g2", "g3", "g_zero"],
            columns=["ZT00_1", "ZT06_1", "ZT12_1", "ZT18_1"],
        )
        src.index.name = "#"
        return src

    def test_all_zero_row_labeled_constitutive(self):
        # #38: PIRS drops the all-zero row (maximally constitutive); it must be
        # labeled constitutive, not variable/noisy_rhythmic.
        clf = Classifier(self._src())
        clf.pirs_scores = pd.DataFrame(
            {"score": [0.1, 0.2, 0.3]}, index=["g1", "g2", "g3"]
        )
        clf.pirs_scores.index.name = "#"
        clf.rhythm_results = pd.DataFrame(
            {"TauMean": [0.1] * 4}, index=["g1", "g2", "g3", "g_zero"]
        )
        out = clf.classify(pirs_percentile=80, tau_threshold=0.5)
        assert np.isnan(out.loc["g_zero", "pirs_score"])
        assert out.loc["g_zero", "label"] == "constitutive"

    def test_empty_pirs_scores_does_not_crash(self):
        # #47: every gene's pirs_score is NaN -> np.percentile on an empty array
        # used to raise IndexError.
        src = pd.DataFrame(
            [[1.0, 2.0, 3.0, 4.0]],
            index=["g1"],
            columns=["ZT00_1", "ZT06_1", "ZT12_1", "ZT18_1"],
        )
        src.index.name = "#"
        clf = Classifier(src)
        clf.pirs_scores = pd.DataFrame(
            {"score": pd.Series([], dtype=float)}, index=pd.Index([], name="#")
        )
        clf.rhythm_results = pd.DataFrame({"TauMean": [0.9]}, index=["g1"])
        out = clf.classify(pirs_percentile=50, tau_threshold=0.5)
        assert "label" in out.columns
        assert len(out) == 1


# ---------------------------------------------------------------------------
# Integration test: run_all()
# ---------------------------------------------------------------------------


class TestRunAll:
    def test_run_all_returns_dataframe(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_all()
        assert isinstance(result, pd.DataFrame)

    def test_run_all_sets_all_attributes(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_all()
        assert clf.pirs_scores is not None
        assert clf.rhythm_results is not None
        assert clf.classifications is not None

    def test_run_all_label_column(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_all()
        assert "label" in result.columns

    def test_run_all_no_unlabelled_rows(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_all()
        assert result["label"].notna().all()


# ---------------------------------------------------------------------------
# Unit tests: _make_pipeline_args helper
# ---------------------------------------------------------------------------


class TestClassifierDataFrameAndParquet:
    def test_accepts_dataframe_run_pirs(self, simulated_expression_file):
        df = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        clf = Classifier(df, anova=False)
        scores = clf.run_pirs()
        assert isinstance(scores, pd.DataFrame)
        assert len(scores) == len(df)

    def test_accepts_dataframe_run_all(self, simulated_expression_file):
        df = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        clf = Classifier(df, size=10, reps=2)
        result = clf.run_all()
        assert "label" in result.columns
        assert len(result) == len(df)

    def test_filename_none_for_dataframe(self, simulated_expression_file):
        df = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        clf = Classifier(df)
        assert clf.filename is None

    def test_filename_set_for_path(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file)
        assert clf.filename == simulated_expression_file

    def test_accepts_parquet_run_pirs(self, simulated_expression_file, tmp_path):
        df = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        path = str(tmp_path / "expr.parquet")
        df.to_parquet(path)
        clf = Classifier(path, anova=False)
        scores = clf.run_pirs()
        assert len(scores) == len(df)


# ---------------------------------------------------------------------------
# Unit tests: ECHO integration
# ---------------------------------------------------------------------------


class TestRunEcho:
    def test_exponential_envelope(self):
        t = np.arange(0, 49, 2)
        df = pd.DataFrame(
            [5 + np.exp(-0.06 * t / 2) * np.cos(2 * np.pi * t / 24)],
            columns=[f"ZT{i}_1" for i in t],
        )
        clf = Classifier(df)
        result = clf.run_echo(envelope="exponential")
        assert result["echo_gamma"].iloc[0] == pytest.approx(0.06, abs=1e-6)

    def test_returns_dataframe(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_echo()
        assert isinstance(result, pd.DataFrame)

    def test_stores_echo_results(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_echo()
        assert clf.echo_results is not None

    def test_expected_columns_present(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_echo()
        for col in (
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
        ):
            assert col in result.columns, f"Missing column: {col}"

    def test_amplitude_class_values(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_echo()
        valid = {"damped", "harmonic", "forced", None}
        for val in result["echo_amplitude_class"]:
            assert val in valid, f"Unexpected amplitude class: {val!r}"

    def test_result_covers_all_genes(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_echo()
        raw = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        assert len(result) == len(raw)

    def test_accepts_dataframe_source(self, simulated_expression_file):
        df = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        clf = Classifier(df, size=10, reps=2)
        result = clf.run_echo()
        assert len(result) == len(df)


class TestClassifyWithEcho:
    @pytest.fixture(autouse=True)
    def _prep(self, simulated_expression_file):
        self.clf = Classifier(simulated_expression_file, size=10, reps=2)
        self.clf.run_pirs()
        self.clf.run_bootjtk()
        self.clf.run_echo()

    def test_echo_columns_in_result(self):
        result = self.clf.classify(echo=True)
        assert "echo_amplitude_class" in result.columns
        assert "echo_gamma" in result.columns

    def test_echo_amplitude_class_values(self):
        result = self.clf.classify(echo=True)
        valid = {"damped", "harmonic", "forced", None}
        for val in result["echo_amplitude_class"]:
            assert val in valid

    def test_echo_absent_without_flag(self):
        result = self.clf.classify(echo=False)
        assert "echo_amplitude_class" not in result.columns

    def test_label_column_still_present(self):
        result = self.clf.classify(echo=True)
        assert "label" in result.columns

    def test_raises_without_run_echo(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_pirs()
        clf.run_bootjtk()
        with pytest.raises(RuntimeError, match="run_echo"):
            clf.classify(echo=True)

    def test_p_threshold_affects_amplitude_class_coverage(self):
        result_strict = self.clf.classify(echo=True, echo_p_threshold=0.001)
        result_lenient = self.clf.classify(echo=True, echo_p_threshold=1.0)
        n_strict = result_strict["echo_amplitude_class"].notna().sum()
        n_lenient = result_lenient["echo_amplitude_class"].notna().sum()
        assert n_strict <= n_lenient


class TestRunAllWithEcho:
    def test_run_all_accepts_existing_run_echo_override(
        self, simulated_expression_file
    ):
        class ExistingClassifier(Classifier):
            def run_echo(self, workers=1):
                return super().run_echo(workers)

        clf = ExistingClassifier(simulated_expression_file, size=10, reps=2)
        assert "echo_gamma" in clf.run_all(echo=True)

    def test_run_all_forwards_echo_envelope(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        expected = clf.run_echo(envelope="exponential")["echo_gamma"]
        result = clf.run_all(echo=True, echo_envelope="exponential")
        pd.testing.assert_series_equal(result["echo_gamma"], expected)

    def test_run_all_echo_adds_amplitude_class(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_all(echo=True)
        assert "echo_amplitude_class" in result.columns

    def test_run_all_echo_false_no_echo_cols(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        result = clf.run_all(echo=False)
        assert "echo_amplitude_class" not in result.columns

    def test_run_all_echo_sets_echo_results_attr(self, simulated_expression_file):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_all(echo=True)
        assert clf.echo_results is not None

    def test_run_all_echo_false_leaves_echo_results_none(
        self, simulated_expression_file
    ):
        clf = Classifier(simulated_expression_file, size=10, reps=2)
        clf.run_all(echo=False)
        assert clf.echo_results is None


class TestMakePipelineArgs:
    def test_returns_namespace(self):
        args = _make_pipeline_args(
            filename="/tmp/data.txt",
            ref_dir=_REF_DIR,
            reps=2,
            size=50,
            workers=1,
            basic=True,
        )
        assert isinstance(args, types.SimpleNamespace)

    def test_period_file_exists(self):
        args = _make_pipeline_args(
            filename="/tmp/data.txt",
            ref_dir=_REF_DIR,
            reps=2,
            size=50,
            workers=1,
            basic=True,
        )
        assert os.path.isfile(args.period), f"Missing ref file: {args.period}"

    def test_phase_file_exists(self):
        args = _make_pipeline_args(
            filename="/tmp/data.txt",
            ref_dir=_REF_DIR,
            reps=2,
            size=50,
            workers=1,
            basic=True,
        )
        assert os.path.isfile(args.phase), f"Missing ref file: {args.phase}"

    def test_width_file_exists(self):
        args = _make_pipeline_args(
            filename="/tmp/data.txt",
            ref_dir=_REF_DIR,
            reps=2,
            size=50,
            workers=1,
            basic=True,
        )
        assert os.path.isfile(args.width), f"Missing ref file: {args.width}"

    def test_reps_and_size_set(self):
        args = _make_pipeline_args(
            filename="/tmp/data.txt",
            ref_dir=_REF_DIR,
            reps=3,
            size=20,
            workers=2,
            basic=False,
        )
        assert args.reps == 3
        assert args.size == 20
        assert args.workers == 2
        assert args.basic is False


class TestBootjtkHandoff:
    """#93/#94: the temp-file round trip through BooteJTK must be lossless."""

    @pytest.fixture
    def awkward_frame(self, simulated_expression_file):
        df = pd.read_csv(simulated_expression_file, sep="\t", index_col=0)
        # Zero-padded numeric-looking string IDs, an unnamed index, and a NaN.
        df.index = pd.Index([f"{i:04d}" for i in range(len(df))], dtype=object)
        df.index.name = None
        df.iloc[0, 0] = np.nan
        return df

    def test_ids_round_trip_and_nan_does_not_crash(self, awkward_frame):
        clf = Classifier(awkward_frame, size=10, reps=2)
        res = clf.run_bootjtk()
        assert set(res.index) == set(awkward_frame.index)
        assert all(isinstance(g, str) for g in res.index)

    def test_classify_has_one_row_per_gene(self, awkward_frame):
        clf = Classifier(awkward_frame, size=10, reps=2)
        clf.run_pirs()
        clf.run_bootjtk()
        out = clf.classify()
        assert len(out) == len(awkward_frame)


def test_linear_call_uses_bh_slope_pvalue():
    # #109: 'linear' is decided on slope_pval_bh, like rhythmicity on GammaBH.
    idx = ["raw_only", "bh_sig"]
    src = pd.DataFrame(
        np.arange(1, 1 + 2 * 4, dtype=float).reshape(2, 4),
        index=idx,
        columns=["ZT00_1", "ZT06_1", "ZT12_1", "ZT18_1"],
    )
    clf = Classifier(src)
    clf.pirs_scores = pd.DataFrame(
        {
            "score": [5.0, 5.0],  # both non-stable
            "slope_pval": [0.01, 0.001],
            "slope_pval_bh": [0.30, 0.01],
        },
        index=idx,
    )
    clf.rhythm_results = pd.DataFrame(
        {"TauMean": [0.1, 0.1], "GammaBH": [0.9, 0.9]}, index=idx
    )
    labels = clf.classify(slope_pval_threshold=0.05)["label"]
    assert labels["raw_only"] != "linear"
    assert labels["bh_sig"] == "linear"
