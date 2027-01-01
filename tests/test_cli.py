"""Tests for the unified ``circ`` CLI dispatcher."""

import sys

import pytest

from circ import cli


@pytest.mark.parametrize("command", ["rhythm", "rhythm-calcp"])
def test_rhythm_subcommands_forward_flags(command, monkeypatch, capsys):
    # #95: flags after rhythm/rhythm-calcp must reach the BooteJTK parsers.
    monkeypatch.setattr(sys, "argv", ["circ", command, "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--filename" in out or "-f" in out
    assert f"circ {command}" in out


def test_rhythm_forwards_short_flags(monkeypatch):
    seen = {}

    def fake_cli():
        seen["argv"] = list(sys.argv)

    import circ.rhythmicity.BooteJTK as bj

    monkeypatch.setattr(bj, "cli", fake_cli)
    monkeypatch.setattr(sys, "argv", ["circ", "rhythm", "-f", "foo.txt", "-x", "out"])
    cli.main()
    assert seen["argv"][1:] == ["-f", "foo.txt", "-x", "out"]


def test_classify_forwards_pvalue_and_echo_flags(monkeypatch, tmp_path):
    # #113: the CLI can enable PIRS (slope) p-values and hence the 'linear' label.
    import pandas as pd

    from circ.expression_classification import classify as C

    seen = {}

    class FakeClassifier:
        def __init__(self, *a, **k):
            pass

        def run_all(self, **kw):
            seen.update(kw)
            return pd.DataFrame({"label": ["linear", "rhythmic"]}, index=["a", "b"])

    monkeypatch.setattr(C, "Classifier", FakeClassifier)
    out = str(tmp_path / "out.txt")
    args = ["circ", "classify", "-f", "in.txt", "-o", out]
    flags = ["--slope-pvals", "--pvals", "--n-permutations", "99"]
    monkeypatch.setattr(
        sys,
        "argv",
        args + flags + ["--slope-pval-threshold", "0.1"],
    )
    cli.main()
    assert seen["slope_pvals"] and seen["pvals"]
    assert seen["n_permutations"] == 99
    assert seen["slope_pval_threshold"] == 0.1
    assert seen["echo_envelope"] == "legacy"

    monkeypatch.setattr(
        sys, "argv", args + ["--echo", "--echo-envelope", "exponential"]
    )
    cli.main()
    assert seen["echo"] and seen["echo_envelope"] == "exponential"


def test_exponential_envelope_requires_echo(monkeypatch, capsys):
    args = ["circ", "classify", "-f", "in.txt", "-o", "out.txt"]
    monkeypatch.setattr(sys, "argv", args + ["--echo-envelope", "exponential"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "requires --echo" in capsys.readouterr().err
