"""Tests for the standalone `circ rhythm-calcp` pipeline argument parser."""

import os

from circ.rhythmicity import pipeline


class TestParserRefFileDefaults:
    """#41: default ref-file paths must resolve to files that actually exist
    in circ/rhythmicity/ref_files/, regardless of the current directory."""

    def test_period_default_exists(self):
        ns = pipeline.__create_parser__().parse_args([])
        assert os.path.isfile(ns.period)

    def test_phase_default_exists(self):
        ns = pipeline.__create_parser__().parse_args([])
        assert os.path.isfile(ns.phase)

    def test_width_default_exists(self):
        ns = pipeline.__create_parser__().parse_args([])
        assert os.path.isfile(ns.width)

    def test_defaults_live_in_ref_dir(self):
        ns = pipeline.__create_parser__().parse_args([])
        for path in (ns.period, ns.phase, ns.width):
            assert os.path.dirname(path) == pipeline._REF_DIR


def test_noreps_null_uses_real_data_sd(tmp_path):
    # #104: the null table's wnoise_* IDs never appear in the real data's CalcP
    # output; the SD must be estimated from the real data and applied to it.
    import types

    import numpy as np
    import pandas as pd

    from circ.rhythmicity.pipeline import _setup_noreps_args

    cols = ["ZT0", "ZT4", "ZT8", "ZT12"]
    real = pd.DataFrame(
        [[1.0, 3.0, 1.0, 3.0], [0.0, 0.0, 0.0, 0.0], [5.0, 9.0, 5.0, 9.0]],
        index=pd.Index(["a", "b", "c"], name="#"),
        columns=cols,
    )
    real_fn = tmp_path / "real.txt"
    real.to_csv(real_fn, sep="\t")
    null = pd.DataFrame(
        np.zeros((2, 4)), index=pd.Index(["wnoise_0", "wnoise_1"], name="#"), columns=cols
    )
    null_fn = tmp_path / "real_NULL1000.txt"
    null.to_csv(null_fn, sep="\t")
    jtk = pd.DataFrame({"ID": ["a", "b", "c"], "GammaP": [0.9, 0.1, 0.95]})
    jtk_fn = tmp_path / "jtk.txt"
    jtk.to_csv(jtk_fn, sep="\t", index=False)

    args = types.SimpleNamespace()
    _setup_noreps_args(str(null_fn), str(jtk_fn), args, sd_source_fn=str(real_fn))
    sds = pd.read_table(args.sds, index_col=0)
    assert list(sds.index) == ["wnoise_0", "wnoise_1"]
    expected = real.loc[["a", "c"]].std(axis=1).mean()
    np.testing.assert_allclose(sds.values, expected)
