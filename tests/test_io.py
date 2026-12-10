"""Tests for circ.io — shared expression I/O utilities."""

import numpy as np
import pandas as pd
import pytest

from circ.io import read_expression, sidecar_path, write_expression


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def expr_df():
    """Minimal RNAseq-style expression DataFrame."""
    df = pd.DataFrame(
        {"ZT02_1": [1.0, 2.0], "ZT04_1": [1.5, 2.5]},
        index=["g1", "g2"],
    )
    df.index.name = "#"
    return df


@pytest.fixture
def prot_df():
    """Minimal proteomics-style expression DataFrame with MultiIndex."""
    idx = pd.MultiIndex.from_tuples(
        [("pep_a", "prot_1"), ("pep_b", "prot_1")], names=["Peptide", "Protein"]
    )
    return pd.DataFrame({"ZT02_1": [1.0, 2.0], "ZT04_1": [1.5, 2.5]}, index=idx)


# ---------------------------------------------------------------------------
# read_expression
# ---------------------------------------------------------------------------


class TestReadExpression:
    def test_passthrough_dataframe(self, expr_df):
        result = read_expression(expr_df)
        pd.testing.assert_frame_equal(result, expr_df)

    def test_passthrough_returns_copy(self, expr_df):
        result = read_expression(expr_df)
        result.iloc[0, 0] = 999.0
        assert expr_df.iloc[0, 0] != 999.0

    def test_read_tsv_rnaseq(self, tmp_path, expr_df):
        path = str(tmp_path / "expr.txt")
        expr_df.to_csv(path, sep="\t")
        result = read_expression(path, data_type="r")
        pd.testing.assert_frame_equal(result, expr_df)

    def test_read_tsv_proteomics(self, tmp_path, prot_df):
        path = str(tmp_path / "prot.txt")
        prot_df.reset_index().to_csv(path, sep="\t", index=False)
        result = read_expression(path, data_type="p")
        assert isinstance(result.index, pd.MultiIndex)
        assert result.index.names == ["Peptide", "Protein"]

    def test_read_parquet_rnaseq(self, tmp_path, expr_df):
        path = str(tmp_path / "expr.parquet")
        expr_df.to_parquet(path)
        result = read_expression(path)
        pd.testing.assert_frame_equal(result, expr_df)

    def test_read_parquet_proteomics(self, tmp_path, prot_df):
        path = str(tmp_path / "prot.parquet")
        prot_df.to_parquet(path)
        result = read_expression(path, data_type="p")
        pd.testing.assert_frame_equal(result, prot_df)

    def test_read_parquet_uppercase_extension(self, tmp_path, expr_df):
        path = str(tmp_path / "expr.PARQUET")
        expr_df.to_parquet(path)
        result = read_expression(path)
        pd.testing.assert_frame_equal(result, expr_df)


# ---------------------------------------------------------------------------
# write_expression
# ---------------------------------------------------------------------------


class TestWriteExpression:
    def test_write_tsv(self, tmp_path, expr_df):
        path = str(tmp_path / "out.txt")
        write_expression(expr_df, path)
        result = pd.read_csv(path, sep="\t", index_col=0)
        pd.testing.assert_frame_equal(result, expr_df)

    def test_write_parquet(self, tmp_path, expr_df):
        path = str(tmp_path / "out.parquet")
        write_expression(expr_df, path)
        result = pd.read_parquet(path)
        pd.testing.assert_frame_equal(result, expr_df)

    def test_write_parquet_multiindex(self, tmp_path, prot_df):
        path = str(tmp_path / "prot.parquet")
        write_expression(prot_df, path)
        result = pd.read_parquet(path)
        pd.testing.assert_frame_equal(result, prot_df)

    def test_roundtrip_parquet(self, tmp_path, expr_df):
        path = str(tmp_path / "roundtrip.parquet")
        write_expression(expr_df, path)
        result = read_expression(path)
        pd.testing.assert_frame_equal(result, expr_df)

    def test_write_parquet_uppercase_extension(self, tmp_path, expr_df):
        path = str(tmp_path / "out.PARQUET")
        write_expression(expr_df, path)
        with open(path, "rb") as fh:
            assert fh.read(4) == b"PAR1"
        pd.testing.assert_frame_equal(read_expression(path), expr_df)


# ---------------------------------------------------------------------------
# sidecar_path
# ---------------------------------------------------------------------------


class TestSidecarPath:
    def test_preserves_parquet_extension(self):
        assert (
            sidecar_path("/data/out.parquet", "_trends") == "/data/out_trends.parquet"
        )

    def test_preserves_txt_extension(self):
        assert sidecar_path("/data/out.txt", "_perms") == "/data/out_perms.txt"

    def test_preserves_tsv_extension(self):
        assert sidecar_path("/data/result.tsv", "_tks") == "/data/result_tks.tsv"

    def test_no_directory_component(self):
        assert sidecar_path("out.parquet", "_bias") == "out_bias.parquet"


def test_read_parquet_without_index_restores_id_column(tmp_path):
    # #97: parquet written with the ID as a plain column (R/arrow, index=False).
    from circ.io import read_expression

    df = pd.DataFrame({"#": ["g1", "g2"], "ZT02_1": [1.0, 2.0], "ZT04_1": [3.0, 4.0]})
    path = tmp_path / "noindex.parquet"
    df.to_parquet(path, index=False)
    out = read_expression(path)
    assert list(out.index) == ["g1", "g2"]
    assert list(out.columns) == ["ZT02_1", "ZT04_1"]


def test_read_parquet_with_index_unchanged(tmp_path):
    from circ.io import read_expression

    df = pd.DataFrame({"ZT02_1": [1.0, 2.0]}, index=pd.Index(["a", "b"], name="#"))
    path = tmp_path / "idx.parquet"
    df.to_parquet(path)
    pd.testing.assert_frame_equal(read_expression(path), df)


def test_simulate_write_output_parquet_roundtrip(tmp_path):
    # #96: a .parquet out_name must produce a real parquet file.
    from circ.io import read_expression
    from circ.simulations import simulate

    sim = simulate(tpoints=4, nrows=10, nreps=2, rseed=1)
    out = str(tmp_path / "sim.parquet")
    sim.write_output(out_name=out)
    back = read_expression(out)
    assert back.shape == (10, 8)
    assert (tmp_path / "sim_true_classes.txt").exists()


def test_average_duplicate_ids_warns_and_averages():
    # #91
    from circ.io import average_duplicate_ids

    df = pd.DataFrame(
        {"ZT00_1": [1.0, 3.0, 5.0], "ZT12_1": [2.0, 4.0, 6.0]},
        index=pd.Index(["b", "a", "b"], name="#"),
    )
    with pytest.warns(UserWarning, match="1 duplicate"):
        out = average_duplicate_ids(df)
    assert list(out.index) == ["b", "a"]
    assert out.loc["b"].tolist() == [3.0, 4.0]


def test_ranker_handles_duplicate_ids():
    from circ.pirs.rank import ranker

    cols = [f"ZT{h:02d}_{r}" for h in (0, 6, 12, 18) for r in (1, 2)]
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.normal(10, 1, (4, len(cols))),
        index=pd.Index(["g1", "g2", "g1", "g3"], name="#"),
        columns=cols,
    )
    with pytest.warns(UserWarning):
        r = ranker(df, anova=False)
    scores = r.pirs_sort()
    assert sorted(scores.index) == ["g1", "g2", "g3"]
