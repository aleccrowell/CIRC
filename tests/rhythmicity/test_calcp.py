"""Tests for CalcP.py functions."""

import numpy as np
import pandas as pd
import scipy.stats as ss
import pytest

import circ.rhythmicity.CalcP as CalcP


class TestEmpP:
    def test_value_above_null_gets_low_p(self):
        # Data tau=0.9 is larger than all null taus → small empirical p
        taus = np.array([0.9])
        emps = np.array([0.1, 0.2, 0.3, 0.1, 0.0])
        ps = CalcP.empP(taus, emps)
        assert ps[0] < 0.5

    def test_value_below_null_gets_high_p(self):
        # Data tau=0.0 is at or below most null taus → large empirical p
        taus = np.array([0.0])
        emps = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        ps = CalcP.empP(taus, emps)
        assert ps[0] > 0.5

    def test_output_length_matches_input(self):
        taus = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        emps = np.linspace(0, 1, 100)
        ps = CalcP.empP(taus, emps)
        assert len(ps) == len(taus)

    def test_probabilities_in_valid_range(self):
        taus = np.linspace(0, 1, 20)
        emps = np.linspace(0, 1, 50)
        ps = CalcP.empP(taus, emps)
        assert all(0.0 < p <= 1.0 for p in ps)

    def test_known_value(self):
        # tau=1.0 exceeds all of [0.1, 0.2, 0.3, 0.4] → p = (0+1)/(4+1) = 0.2
        taus = np.array([1.0])
        emps = np.array([0.1, 0.2, 0.3, 0.4])
        ps = CalcP.empP(taus, emps)
        assert ps[0] == pytest.approx(1.0 / 5.0)

    def test_monotone_decreasing(self):
        # Higher tau should yield lower (or equal) empirical p
        emps = np.array([0.2, 0.4, 0.6, 0.3, 0.5])
        taus = np.array([0.1, 0.5, 0.9])
        ps = CalcP.empP(taus, emps)
        assert ps[0] >= ps[1] >= ps[2]


class TestPrepare:
    def test_returns_five_items(self):
        taus = np.random.default_rng(0).normal(0.4, 0.1, 200)
        result = CalcP.prepare(taus)
        assert len(result) == 5

    def test_keys_are_sorted(self):
        taus = np.random.default_rng(1).normal(0.5, 0.15, 300)
        keys, *_ = CalcP.prepare(taus)
        assert list(keys) == sorted(keys)

    def test_intvalues_sum_to_one(self):
        taus = np.random.default_rng(2).normal(0.5, 0.1, 200)
        _, intvalues, *_ = CalcP.prepare(taus)
        assert sum(intvalues) == pytest.approx(1.0, abs=1e-6)

    def test_p0_has_three_gamma_params(self):
        taus = np.random.default_rng(3).normal(0.5, 0.1, 200)
        _, _, _, p0, _ = CalcP.prepare(taus)
        assert len(p0) == 3

    def test_limit_is_float(self):
        taus = np.random.default_rng(4).normal(0.5, 0.1, 200)
        _, _, _, _, limit = CalcP.prepare(taus)
        assert isinstance(limit, float)

    def test_yerr_same_length_as_keys(self):
        taus = np.random.default_rng(5).normal(0.5, 0.1, 200)
        keys, _, yerr, _, _ = CalcP.prepare(taus)
        assert len(yerr) == len(keys)


class TestCombinePvalues:
    """CalcP --pvalue-method: hybrid default, legacy-min for compatibility."""

    def _setup(self):
        rng = np.random.default_rng(0)
        null = rng.gamma(4.0, 0.08, 1000)
        obs = np.array([0.1, 0.3, 0.6, null.max() + 0.05, null.max() + 0.3])
        emp = CalcP.empP(obs, null)
        gam = np.array([0.9, 0.4, 0.02, 5e-3, 1e-7])
        return obs, null, emp, gam

    def test_legacy_min_matches_original(self):
        obs, null, emp, gam = self._setup()
        np.testing.assert_allclose(
            CalcP.combine_pvalues(obs, null, emp, gam, "legacy-min"),
            np.minimum(emp, gam),
        )

    def test_hybrid_is_empirical_within_null_range(self):
        obs, null, emp, gam = self._setup()
        p = CalcP.combine_pvalues(obs, null, emp, gam, "hybrid")
        inside = obs <= null.max()
        np.testing.assert_allclose(p[inside], emp[inside])

    def test_hybrid_beyond_null_uses_gamma_capped_at_floor(self):
        obs, null, emp, gam = self._setup()
        p = CalcP.combine_pvalues(obs, null, emp, gam, "hybrid")
        floor = 1 / (len(null) + 1)
        assert p[3] == pytest.approx(floor)  # gamma 5e-3 > floor -> capped
        assert p[4] == pytest.approx(1e-7)  # resolved below the floor
        order = np.argsort(obs)
        assert np.all(np.diff(p[order]) <= 0)  # monotone in tau

    def test_unknown_method_raises(self):
        obs, null, emp, gam = self._setup()
        with pytest.raises(ValueError):
            CalcP.combine_pvalues(obs, null, emp, gam, "fisher")


def test_empP_matches_bruteforce():
    rng = np.random.default_rng(1)
    null = rng.normal(size=500)
    obs = np.r_[rng.normal(size=50), np.nan, null[:5]]
    brute = (np.sum(null[None, :] >= obs[:, None], axis=1) + 1) / (len(null) + 1)
    np.testing.assert_allclose(CalcP.empP(obs, null), brute)


class TestGammaFit:
    """#142: the moment fit is deterministic and cannot degenerate."""

    def test_mom_recovers_parameters(self):
        rng = np.random.default_rng(0)
        x = 0.2 + rng.gamma(4.0, 0.04, 200000)
        shape, loc, scale = CalcP.fit_gamma_mom(x)
        assert shape == pytest.approx(4.0, rel=0.05)
        assert loc == pytest.approx(0.2, abs=0.01)
        assert scale == pytest.approx(0.04, rel=0.05)

    def test_mom_deterministic_and_stable_to_tiny_perturbations(self):
        rng = np.random.default_rng(1)
        x = 0.25 + rng.gamma(3.5, 0.05, 5000)
        a = CalcP.fit_gamma_mom(x)
        assert CalcP.fit_gamma_mom(x) == a
        b = CalcP.fit_gamma_mom(x + rng.normal(0, 1e-6, x.size))
        np.testing.assert_allclose(a, b, rtol=1e-3)

    def test_mom_ignores_nan(self):
        rng = np.random.default_rng(2)
        x = 0.2 + rng.gamma(4.0, 0.04, 2000)
        assert CalcP.fit_gamma_mom(np.r_[x, np.nan]) == CalcP.fit_gamma_mom(x)

    def test_tail_check_flags_degenerate_fit(self):
        rng = np.random.default_rng(3)
        x = 0.2 + rng.gamma(4.0, 0.04, 10000)
        good = ss.gamma(*CalcP.fit_gamma_mom(x))
        rep = CalcP.gamma_tail_check(good, x)
        assert rep["ok"] and rep["worst_ratio"] < 1.5
        # The degenerate MLE solution seen in #142: shape < 1, loc at the minimum.
        bad = ss.gamma(0.4, x.min() - 1e-4, 1.1)
        rep = CalcP.gamma_tail_check(bad, x)
        assert not rep["ok"] and rep["worst_ratio"] > 10
        assert {"ratio_q0.9", "ratio_q0.99", "ratio_q0.999"} <= rep.keys()


def _run_calcp(tmp_path, monkeypatch, method, fit_override=None):
    import argparse

    rng = np.random.default_rng(4)
    null = 0.2 + rng.gamma(4.0, 0.04, 3000)
    obs = np.r_[0.2 + rng.gamma(4.0, 0.04, 50), np.linspace(0.6, 0.9, 10)]
    null_fn = tmp_path / "null_boot.txt"
    pd.DataFrame({"ID": [f"n{i}" for i in range(null.size)], "TauMean": null}).to_csv(
        null_fn, sep="\t", index=False
    )
    obs_fn = tmp_path / "sig_boot.txt"
    pd.DataFrame({"ID": [f"g{i}" for i in range(obs.size)], "TauMean": obs}).to_csv(
        obs_fn, sep="\t", index=False
    )
    calls = []
    for name in ("fit_gamma_mom", "fit_gamma_mle"):
        orig = getattr(CalcP, name)

        def spy(t, _n=name, _o=orig):
            calls.append(_n)
            return fit_override if fit_override is not None else _o(t)

        monkeypatch.setattr(CalcP, name, spy)
    CalcP.main(
        argparse.Namespace(
            filename=str(obs_fn), null=str(null_fn), fit=False, pvalue_method=method
        )
    )
    report = pd.read_table(tmp_path / "sig_boot_GammaFit.txt", index_col=0)["value"]
    return calls, report


@pytest.mark.parametrize(
    "method,expected", [("hybrid", "fit_gamma_mom"), ("gamma", "fit_gamma_mom"),
                        ("empirical", "fit_gamma_mom"), ("legacy-min", "fit_gamma_mle")]
)
def test_calcp_uses_mom_except_legacy_min(tmp_path, monkeypatch, method, expected):
    calls, report = _run_calcp(tmp_path, monkeypatch, method)
    assert calls == [expected]
    assert report["gamma_fit"] == ("mle" if method == "legacy-min" else "mom")
    assert report["pvalue_method"] == method
    assert report["fit_ok"] == "True"


def test_calcp_warns_and_reports_bad_fit(tmp_path, monkeypatch):
    with pytest.warns(UserWarning, match="disagrees with the null"):
        _, report = _run_calcp(tmp_path, monkeypatch, "gamma", fit_override=(0.4, 0.2, 1.1))
    assert report["fit_ok"] == "False"
    assert float(report["worst_ratio"]) > 10
