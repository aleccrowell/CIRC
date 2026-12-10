"""Shared I/O utilities for reading and writing expression data."""

from pathlib import Path

import pandas as pd


def read_expression(
    source: str | Path | pd.DataFrame, data_type: str = "r"
) -> pd.DataFrame:
    """Read an expression DataFrame from a file path, or return one unchanged.

    Parquet files (detected by ``.parquet`` extension) normally carry their own
    index; if they don't, a leading ``#``/``ID`` column (or ``Peptide``/
    ``Protein`` for ``data_type='p'``) becomes the index.  Tab-separated text files are read with the
    appropriate index column(s) for the given *data_type*.

    Parameters
    ----------
    source : str | Path | pd.DataFrame
        File path or an already-loaded DataFrame.  DataFrames are returned as
        a shallow copy with no further processing.
    data_type : str
        ``'r'`` — RNAseq-style; first column is the ``#`` gene ID index.
        ``'p'`` — proteomics-style; ``Peptide`` and ``Protein`` columns form a
        multi-index.  Only consulted for tab-separated text files.
    """
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = str(source)
    if Path(path).suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        # Files written without a pandas index (R/arrow, to_parquet(index=False))
        # carry the ID as an ordinary column; restore it as the index.
        if isinstance(df.index, pd.RangeIndex) and df.index.name is None:
            if data_type == "p" and {"Peptide", "Protein"} <= set(df.columns):
                df = df.set_index(["Peptide", "Protein"])
            elif len(df.columns) and df.columns[0] in ("#", "ID"):
                df = df.set_index(df.columns[0])
        return df
    if data_type == "p":
        return pd.read_csv(path, sep="\t").set_index(["Peptide", "Protein"])
    return pd.read_csv(path, sep="\t", header=0, index_col=0)


def average_duplicate_ids(df: pd.DataFrame, context: str = "") -> pd.DataFrame:
    """Average rows that share a gene ID, warning once; otherwise return *df*.

    Duplicate IDs make ``df.loc[gene]`` return a frame instead of a row and
    duplicate results downstream (#91). Order of first appearance is kept.
    """
    if not df.index.has_duplicates:
        return df
    import warnings

    n_dup = int(df.index.duplicated().sum())
    where = f" in {context}" if context else ""
    warnings.warn(
        f"{n_dup} duplicate gene ID row(s){where}; averaging rows that share an ID.",
        UserWarning,
        stacklevel=3,
    )
    levels = list(range(df.index.nlevels))
    return df.groupby(level=levels, sort=False).mean()


def write_expression(df: pd.DataFrame, path: str | Path) -> None:
    """Write an expression DataFrame to disk.

    Writes Apache Parquet when *path* ends with ``.parquet``; tab-separated
    text otherwise.

    Parameters
    ----------
    df : pd.DataFrame
    path : str | Path
    """
    path = str(path)
    if Path(path).suffix.lower() == ".parquet":
        df.to_parquet(path)
    else:
        df.to_csv(path, sep="\t")


def sidecar_path(main_path: str | Path, suffix: str) -> str:
    """Derive a sidecar file path that inherits the extension of the main output.

    Parameters
    ----------
    main_path : str | Path
        Path to the main output file, e.g. ``/data/out.parquet``.
    suffix : str
        String to insert before the extension, e.g. ``'_trends'``.

    Returns
    -------
    str
        Path with *suffix* prepended to the extension, e.g.
        ``/data/out_trends.parquet``.
    """
    p = Path(main_path)
    return str(p.with_name(p.stem + suffix + p.suffix))
