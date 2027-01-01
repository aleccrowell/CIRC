"""Expression classification integrating PIRS constitutiveness scores and BooteJTK rhythmicity."""

import os
import shutil
import tempfile
import types
from importlib.resources import files as _pkg_files
from pathlib import Path

import numpy as np
import pandas as pd

_REF_DIR = str(_pkg_files("circ.rhythmicity").joinpath("ref_files"))

# (pirs_stable, rhythmic) -> label  — used when slope p-values are not available
_LABEL_MAP = {
    (True, True): "rhythmic",
    (True, False): "constitutive",
    (False, True): "noisy_rhythmic",
    (False, False): "variable",
}

# (pirs_stable, sloped, rhythmic) -> label  — used when slope p-values are available
_LABEL_MAP_SLOPE = {
    (True, False, True): "rhythmic",
    (True, False, False): "constitutive",
    (True, True, True): "rhythmic",
    (True, True, False): "linear",
    (False, False, True): "noisy_rhythmic",
    (False, False, False): "variable",
    (False, True, True): "noisy_rhythmic",
    (False, True, False): "linear",
}


class Classifier:
    """Classify expression profiles by combining PIRS and BooteJTK.

    Genes are assigned one of five labels based on two independent axes:

    - **constitutive**: stable expression, not rhythmic, not sloped
    - **rhythmic**: stable-to-moderate expression, strong circadian rhythm
    - **linear**: significant linear slope, not rhythmic
    - **variable**: high PIRS score (non-constitutive), not rhythmic, not sloped
    - **noisy_rhythmic**: high PIRS score with detectable rhythm signal

    ``linear`` is only emitted when slope p-values have been computed via
    :meth:`run_pirs` with ``slope_pvals=True``.

    Parameters
    ----------
    filename : str
        Path to the tab-separated expression file.  Must have a ``#`` index
        column and ``ZT``- or ``CT``-prefixed sample columns.
    anova : bool
        Whether PIRS should ANOVA-filter differentially expressed genes
        before computing scores.  Defaults to ``False`` so all genes receive
        a PIRS score and can be classified.
    reps : int
        Replicates per timepoint passed to BooteJTK (default 2).
    size : int
        Bootstrap iterations per gene in BooteJTK (default 50).
    workers : int
        Parallel worker processes for BooteJTK.  0 = all CPUs (default 1).
    seed : int or None
        Seed for BooteJTK bootstrap draws, NA imputation and the null
        simulation, making runs reproducible.  ``None`` (default) draws fresh
        randomness each run.
    pvalue_method : str
        How CalcP turns the empirical and gamma-fit p-values into the reported
        p-value: ``"hybrid"`` (default), ``"empirical"``, ``"gamma"`` or
        ``"legacy-min"`` (original BooteJTK behaviour).
    null_size : int or None
        White-noise genes in the cached null distribution.  ``None`` uses
        ``circ.rhythmicity.pipeline.DEFAULT_NULL_SIZE`` (10000).
    """

    def __init__(
        self,
        source: str | Path | pd.DataFrame,
        *,
        anova: bool = False,
        reps: int = 2,
        size: int = 50,
        workers: int = 1,
        seed: int | None = None,
        pvalue_method: str = "hybrid",
        null_size: int | None = None,
    ) -> None:
        from circ.io import average_duplicate_ids, read_expression

        if isinstance(source, pd.DataFrame):
            self._source: pd.DataFrame = source.copy()
            self.filename: str | None = None
        else:
            self.filename = os.path.abspath(str(source))
            self._source = read_expression(self.filename)
        # One row per gene for PIRS, BooteJTK and ECHO alike (#91).
        self._source = average_duplicate_ids(self._source, "Classifier input")
        self.anova = anova
        self.reps = reps
        self.size = size
        self.workers = workers
        # Seed for BooteJTK bootstraps, NA imputation and the null simulation;
        # None = fresh randomness each run.
        self.seed = seed
        self.pvalue_method = pvalue_method
        self.null_size = null_size
        self.pirs_scores: pd.DataFrame | None = None
        self.rhythm_results: pd.DataFrame | None = None
        self.echo_results: pd.DataFrame | None = None
        self.classifications: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Individual analysis steps
    # ------------------------------------------------------------------

    def run_pirs(
        self,
        pvals: bool = False,
        slope_pvals: bool = False,
        n_permutations: int = 1000,
        n_jobs: int = 1,
    ) -> pd.DataFrame:
        """Compute PIRS constitutiveness scores for every gene.

        Parameters
        ----------
        pvals : bool
            Whether to compute PIRS permutation p-values (left-tail temporal
            structure test).  Adds ``pval`` and ``pval_bh`` columns.
        slope_pvals : bool
            Whether to compute slope permutation p-values (right-tail slope
            test).  Adds ``slope_pval`` and ``slope_pval_bh`` columns.
        n_permutations : int
            Shuffles per gene passed to the permutation methods (default 1000).
        n_jobs : int
            Parallel workers passed to the permutation methods (default 1).

        Returns
        -------
        pd.DataFrame
            DataFrame with index = gene IDs, column ``score``, and optionally
            ``pval``, ``pval_bh``, ``slope_pval``, ``slope_pval_bh``.
        """
        from circ.pirs.rank import ranker

        r = ranker(self._source, anova=self.anova)
        r.get_tpoints()
        if self.anova:
            r.remove_anova()
        r.calculate_scores()
        if pvals:
            r.calculate_pvals(n_permutations=n_permutations, n_jobs=n_jobs)
        if slope_pvals:
            r.calculate_slope_pvals(n_permutations=n_permutations, n_jobs=n_jobs)
        self.pirs_scores = r.errors
        return self.pirs_scores

    def run_bootjtk(self, basic: bool = True) -> pd.DataFrame:
        """Run the BooteJTK + CalcP pipeline and return empirical results.

        The pipeline runs in an isolated temporary directory so no files are
        written alongside the original input.  The temp directory is removed
        when the run completes.

        Parameters
        ----------
        basic : bool
            When ``True`` (default), skip Limma/Vash variance shrinkage and
            run BooteJTK on the raw data directly.

        Returns
        -------
        pd.DataFrame
            BooteJTK results with empirical p-values added by CalcP.  Index is
            gene ID; columns include ``TauMean``, ``PeriodMean``, ``PhaseMean``,
            ``GammaBH``, etc.
        """
        from circ.rhythmicity.pipeline import main as _pipeline_main

        workdir = tempfile.mkdtemp(prefix="circ_classify_")
        try:
            fn_copy = os.path.join(workdir, "input.txt")
            # BooteJTK's reader needs an explicit "NA" for missing values (it
            # splits on whitespace, so empty fields shift columns) and a header
            # cell of "#" or "ID".
            # Gene IDs are replaced by opaque tokens for the round trip: stages
            # inside the pipeline parse IDs with pandas, which turns "0001"
            # into 1 and would never match the PIRS results in classify().
            ids = list(self._source.index)
            tokens = [f"circgene{i}" for i in range(len(ids))]
            src = self._source.copy()
            src.index = pd.Index(tokens)
            src.to_csv(fn_copy, sep="\t", na_rep="NA", index_label="#")

            args = _make_pipeline_args(
                filename=fn_copy,
                ref_dir=_REF_DIR,
                reps=self.reps,
                size=self.size,
                workers=self.workers,
                basic=basic,
                seed=self.seed,
                pvalue_method=self.pvalue_method,
                null_size=self.null_size,
            )

            _pipeline_main(args)

            calcp_files = [f for f in os.listdir(workdir) if f.endswith("_GammaP.txt")]
            if not calcp_files:
                raise FileNotFoundError(
                    "BooteJTK/CalcP produced no *_GammaP.txt output in the "
                    f"working directory: {workdir}"
                )
            result_path = os.path.join(workdir, calcp_files[0])
            res = pd.read_csv(result_path, sep="\t", dtype={"ID": str})
            res = res.set_index("ID")
            lookup = dict(zip(tokens, ids))
            res.index = pd.Index(
                [lookup[g] for g in res.index],
                name="ID",
                dtype=self._source.index.dtype,
            )
            self.rhythm_results = res
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        return self.rhythm_results

    def run_echo(self, workers: int = 1, *, envelope: str = "legacy") -> pd.DataFrame:
        """Fit the ECHO amplitude-aware circadian model to every gene.

        Parameters
        ----------
        workers : int
            Parallel processes.  0 = all CPUs.  Default 1.
        envelope : {"legacy", "exponential"}
            The default uses normalised squared time. The exponential
            envelope reports γ per hour and leaves |γ| > 0.15 unclassified.

        Returns
        -------
        pd.DataFrame
            ECHO results indexed by gene ID.  Key columns include
            ``echo_gamma``, ``echo_amplitude_class``, ``echo_tau``,
            ``echo_p_bh``, ``echo_period``, ``echo_phase``.
        """
        from circ.rhythmicity.echo_fit import EchoFitter

        fitter = EchoFitter(self._source, reps=self.reps)
        self.echo_results = fitter.fit(workers=workers, envelope=envelope)
        return self.echo_results

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(
        self,
        pirs_percentile: float = 50,
        slope_pval_threshold: float = 0.05,
        tau_threshold: float = 0.5,
        emp_p_threshold: float = 0.05,
        echo: bool = False,
        echo_p_threshold: float = 0.05,
    ) -> pd.DataFrame:
        """Assign class labels using pre-computed PIRS and BooteJTK results.

        Call :meth:`run_pirs` and :meth:`run_bootjtk` first, or use
        :meth:`run_all` to do everything in one step.

        When slope p-values are present in ``pirs_scores`` (i.e. :meth:`run_pirs`
        was called with ``slope_pvals=True``), a five-label scheme is used that
        adds ``linear`` for genes with a significant slope that are not rhythmic.
        Otherwise the original four-label scheme is used.

        Parameters
        ----------
        pirs_percentile : float
            Genes whose PIRS score falls at or below this percentile of all
            scored genes are considered *stable* (default 50).
        slope_pval_threshold : float
            Maximum BH-corrected slope p-value (``slope_pval_bh``) for a gene
            to be called *sloped* (default 0.05).  Only applied when slope
            p-values are present; falls back to raw ``slope_pval`` if the BH
            column is missing.
        tau_threshold : float
            Minimum ``TauMean`` required to call a gene rhythmic (default 0.5).
        emp_p_threshold : float
            Maximum ``GammaBH`` FDR-corrected p-value for a rhythmicity call
            (default 0.05).  Only applied when ``GammaBH`` is present.
        echo : bool
            If ``True``, join ECHO amplitude-aware results onto the output.
            Requires :meth:`run_echo` to have been called first.  Adds columns
            ``echo_gamma``, ``echo_amplitude_class``, ``echo_tau``,
            ``echo_p_bh``, ``echo_period``, ``echo_phase``, ``echo_A``,
            ``echo_baseline``, ``echo_converged``.  ``echo_amplitude_class``
            is set to ``None`` for genes whose ECHO p-value exceeds
            ``echo_p_threshold``.
        echo_p_threshold : float
            Maximum BH-corrected ECHO p-value for an amplitude classification
            to be reported (default 0.05).

        Returns
        -------
        pd.DataFrame
            DataFrame indexed by gene ID with columns:

            * ``pirs_score`` – raw PIRS score
            * ``pval``, ``pval_bh`` – PIRS permutation p-values, if computed
            * ``slope_pval``, ``slope_pval_bh`` – slope p-values, if computed
            * ``tau_mean`` – BooteJTK ``TauMean``
            * ``emp_p`` – FDR-corrected p-value (``GammaBH``), if available
            * ``period_mean`` – estimated period, if available
            * ``phase_mean`` – estimated phase, if available
            * ``tau_std`` – bootstrap standard deviation of TauMean
            * ``phase_std`` – circular SD of phase estimate (hours)
            * ``n_boots`` – number of BooteJTK bootstrap iterations
            * ``label`` – one of ``constitutive``, ``rhythmic``, ``linear``,
              ``variable``, ``noisy_rhythmic``
            * ECHO columns – present when *echo=True*
        """
        if self.pirs_scores is None:
            raise RuntimeError("Call run_pirs() before classify().")
        if self.rhythm_results is None:
            raise RuntimeError("Call run_bootjtk() before classify().")
        if echo and self.echo_results is None:
            raise RuntimeError("Call run_echo() before classify(echo=True).")

        tau_col = "TauMean" if "TauMean" in self.rhythm_results.columns else "Tau"

        all_ids = self.pirs_scores.index.union(self.rhythm_results.index)
        result = pd.DataFrame(index=all_ids)
        result.index.name = self.pirs_scores.index.name

        result["pirs_score"] = self.pirs_scores["score"]

        for col in ("pval", "pval_bh", "slope_pval", "slope_pval_bh"):
            if col in self.pirs_scores.columns:
                result[col] = self.pirs_scores[col]

        result["tau_mean"] = self.rhythm_results[tau_col]

        for src_col, dst_col in [
            ("GammaBH", "emp_p"),
            ("PeriodMean", "period_mean"),
            ("PhaseMean", "phase_mean"),
            ("TauStdDev", "tau_std"),
            ("PhaseStdDev", "phase_std"),
            ("NumBoots", "n_boots"),
        ]:
            if src_col in self.rhythm_results.columns:
                result[dst_col] = self.rhythm_results[src_col]

        # Genes PIRS dropped (all-zero rows, or ANOVA-filtered) carry a NaN
        # pirs_score. Guard the percentile against an all-NaN column (#47),
        # which would otherwise raise IndexError on the empty array.
        scored = result["pirs_score"].dropna()
        pirs_cutoff = np.percentile(scored, pirs_percentile) if len(scored) else np.nan
        # NaN <= cutoff is False, so dropped genes default to non-stable.
        stable = result["pirs_score"] <= pirs_cutoff

        # PIRS drops all-zero (perfectly flat) rows precisely because they are
        # maximally constitutive; mark them stable so they aren't mislabeled
        # variable/noisy_rhythmic (#38). ANOVA-dropped genes are left non-stable.
        missing = result["pirs_score"].isna()
        if missing.any():
            common = result.index.intersection(self._source.index)
            all_zero = (self._source.loc[common] == 0).all(axis=1)
            stable.loc[all_zero.index[all_zero]] = True

        rhythmic = result["tau_mean"] >= tau_threshold
        if "emp_p" in result.columns:
            rhythmic = rhythmic & (result["emp_p"] <= emp_p_threshold)

        if "slope_pval" in result.columns:
            # BH-corrected, like the GammaBH rhythmicity test above (#109);
            # the raw p-value is only a fallback for frames without it.
            slope_col = (
                "slope_pval_bh" if "slope_pval_bh" in result.columns else "slope_pval"
            )
            sloped = result[slope_col] <= slope_pval_threshold
            result["label"] = [
                _LABEL_MAP_SLOPE.get((bool(s), bool(sl), bool(r)), "unclassified")
                for s, sl, r in zip(stable, sloped, rhythmic)
            ]
        else:
            result["label"] = [
                _LABEL_MAP.get((bool(s), bool(r)), "unclassified")
                for s, r in zip(stable, rhythmic)
            ]

        if echo and self.echo_results is not None:
            for col in self.echo_results.columns:
                result[col] = self.echo_results[col]
            # Clear amplitude class for genes below the ECHO significance threshold
            if (
                "echo_p_bh" in result.columns
                and "echo_amplitude_class" in result.columns
            ):
                non_sig = result["echo_p_bh"].isna() | (
                    result["echo_p_bh"] > echo_p_threshold
                )
                result.loc[non_sig, "echo_amplitude_class"] = None

        self.classifications = result
        return self.classifications

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def run_all(
        self,
        *,
        pvals: bool = False,
        slope_pvals: bool = False,
        n_permutations: int = 1000,
        n_jobs: int = 1,
        basic: bool = True,
        pirs_percentile: float = 50,
        slope_pval_threshold: float = 0.05,
        tau_threshold: float = 0.5,
        emp_p_threshold: float = 0.05,
        echo: bool = False,
        echo_p_threshold: float = 0.05,
        echo_envelope: str = "legacy",
    ) -> pd.DataFrame:
        """Run PIRS, BooteJTK, optionally ECHO, and classify in a single call.

        Parameters mirror those of the individual methods.  Set ``echo=True``
        to also run ECHO amplitude-aware fitting and include an
        ``echo_amplitude_class`` column in the output. ``echo_envelope``
        selects the envelope passed to :meth:`run_echo`.

        Returns
        -------
        pd.DataFrame
            Classification table as returned by :meth:`classify`.
        """
        self.run_pirs(
            pvals=pvals,
            slope_pvals=slope_pvals,
            n_permutations=n_permutations,
            n_jobs=n_jobs,
        )
        self.run_bootjtk(basic=basic)
        if echo:
            if echo_envelope == "legacy":
                # Preserve the call signature for existing run_echo overrides.
                self.run_echo(workers=self.workers)
            else:
                self.run_echo(workers=self.workers, envelope=echo_envelope)
        return self.classify(
            pirs_percentile=pirs_percentile,
            slope_pval_threshold=slope_pval_threshold,
            tau_threshold=tau_threshold,
            emp_p_threshold=emp_p_threshold,
            echo=echo,
            echo_p_threshold=echo_p_threshold,
        )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _make_pipeline_args(
    *,
    filename: str,
    ref_dir: str,
    reps: int,
    size: int,
    workers: int,
    basic: bool,
    seed: int | None = None,
    pvalue_method: str = "hybrid",
    null_size: int | None = None,
) -> types.SimpleNamespace:
    """Build the argparse-compatible namespace that pipeline.main() expects."""
    return types.SimpleNamespace(
        filename=filename,
        means="DEFAULT",
        sds="DEFAULT",
        ns="DEFAULT",
        prefix="classify",
        waveform="cosine",
        period=os.path.join(ref_dir, "period24.txt"),
        phase=os.path.join(ref_dir, "phases_00-22_by2.txt"),
        width=os.path.join(ref_dir, "asymmetries_02-22_by2.txt"),
        output="DEFAULT",
        pickle="DEFAULT",
        id_list="DEFAULT",
        null_list="DEFAULT",
        size=size,
        reps=reps,
        workers=workers,
        write=False,
        basic=basic,
        limma=False,
        vash=False,
        noreps=False,
        rnaseq=False,
        harding=False,
        normal=False,
        jtk="DEFAULT",
        fit=False,
        null="DEFAULT",
        seed=seed,
        pvalue_method=pvalue_method,
        null_size=null_size,
    )
