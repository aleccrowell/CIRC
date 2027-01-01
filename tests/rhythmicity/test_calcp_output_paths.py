"""Regression for issue #148: headers and safe sibling output paths."""

import argparse

import numpy as np
import pandas as pd
import pytest

from circ.rhythmicity import CalcP


@pytest.mark.parametrize(
    "obs_name,null_name,obs_col,null_col",
    [
        ("results.txt", "null.txt", "TauMean", "TauMean"),
        ("boot_results.tsv", "boot_null.tsv", "TauMean", "TauMean"),
        ("boot_results.txt", "boot_null.txt", "Tau", "Tau"),
        ("results", "null", "TauMean", "Tau"),
        ("results.txt.backup", "null.txt", "Tau", "TauMean"),
    ],
)
def test_calcp_header_and_siblings(tmp_path, obs_name, null_name, obs_col, null_col):
    folder = tmp_path / "containing.txt"
    folder.mkdir()
    obs = folder / obs_name
    null = folder / null_name
    pd.DataFrame({"ID": ["a", "b"], obs_col: [0.3, 0.6]}).to_csv(
        obs, sep="\t", index=False
    )
    pd.DataFrame({null_col: np.random.default_rng(42).gamma(4, 0.1, 3000)}).to_csv(
        null, sep="\t", index=False
    )
    before = {p: p.read_bytes() for p in (obs, null)}
    CalcP.main(
        argparse.Namespace(
            filename=str(obs), null=str(null), fit=False, pvalue_method="hybrid"
        )
    )
    assert all(p.read_bytes() == b for p, b in before.items())
    result = folder / (obs.stem + "_GammaP" + obs.suffix)
    report = folder / (obs.stem + "_GammaFit" + obs.suffix)
    table = pd.read_table(result)
    assert list(table.ID) == ["a", "b"]
    assert {"P", "GammaP", "GammaBH", "PMethod"} <= set(table.columns)
    assert np.all(table.P.between(0, 1))
    assert "gamma_fit" in report.read_text()


@pytest.mark.parametrize(
    "name", ["data.txt", "data.tsv", "data", "data.pkl", "data.TXT"]
)
def test_available_output_path_never_changes_parent_or_existing_file(tmp_path, name):
    from circ.rhythmicity import BooteJTK

    parent = tmp_path / "folder.txt"
    parent.mkdir()
    original = parent / name
    second = parent / (original.stem + "_1" + original.suffix)
    expected = parent / (original.stem + "_2" + original.suffix)
    original.write_bytes(b"first")
    second.write_bytes(b"second")
    assert BooteJTK._available_output_path(str(original)) == str(expected)
    assert original.read_bytes() == b"first"
    assert second.read_bytes() == b"second"
    assert not expected.exists()


def test_calcp_pickle_detection_uses_final_suffix(tmp_path):
    import pickle

    parent = tmp_path / "folder.pkl"
    parent.mkdir()
    obs = parent / "results.txt"
    null = parent / "null.txt"
    pkl = parent / "null.PKL"
    taus = np.random.default_rng(42).gamma(4, 0.1, 3000)
    # Both columns are present, TauMean must be preferred.
    pd.DataFrame({"ID": ["a", "b"], "Tau": [0.9, 0.95], "TauMean": [0.3, 0.6]}).to_csv(
        obs, sep="\t", index=False
    )
    pd.DataFrame({"Tau": taus + 1, "TauMean": taus}).to_csv(null, sep="\t", index=False)
    with pkl.open("wb") as handle:
        pickle.dump((CalcP.fit_gamma_mom(taus), taus), handle)
    before = {p: p.read_bytes() for p in (obs, null, pkl)}
    outputs = []
    for path in (null, pkl):
        CalcP.main(
            argparse.Namespace(
                filename=str(obs), null=str(path), fit=False, pvalue_method="hybrid"
            )
        )
        table = pd.read_table(parent / "results_GammaP.txt")
        np.testing.assert_allclose(table.empP, CalcP.empP([0.3, 0.6], taus))
        outputs.append(table.P.to_numpy())
    np.testing.assert_allclose(outputs[0], outputs[1])
    assert all(p.read_bytes() == b for p, b in before.items())


@pytest.mark.parametrize(
    "alias", ["direct_null", "symlink_obs", "hardlink_null", "outputs"]
)
def test_calcp_refuses_to_overwrite_aliased_paths(tmp_path, alias):
    obs = tmp_path / "results.tsv"
    null = tmp_path / ("results_GammaP.tsv" if alias == "direct_null" else "null.tsv")
    output = tmp_path / "results_GammaP.tsv"
    report = tmp_path / "results_GammaFit.tsv"
    pd.DataFrame({"ID": ["a"], "TauMean": [0.3]}).to_csv(obs, sep="\t", index=False)
    pd.DataFrame({"TauMean": [0.1, 0.2, 0.4]}).to_csv(null, sep="\t", index=False)
    if alias == "symlink_obs":
        try:
            output.symlink_to(obs)
        except OSError:
            pytest.skip("symlink creation is unavailable")
    elif alias == "hardlink_null":
        try:
            output.hardlink_to(null)
        except OSError:
            pytest.skip("hardlink creation is unavailable")
    elif alias == "outputs":
        output.write_bytes(b"previous report")
        try:
            report.hardlink_to(output)
        except OSError:
            pytest.skip("hardlink creation is unavailable")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="aliases"):
        CalcP.main(
            argparse.Namespace(
                filename=str(obs), null=str(null), fit=False, pvalue_method="hybrid"
            )
        )
    assert set(tmp_path.iterdir()) == set(before)
    assert all(p.read_bytes() == b for p, b in before.items())
