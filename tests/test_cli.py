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
