"""Local access to STRING's per-species bulk files.

CIRC never sends gene lists to STRING.  It uses STRING's **public bulk
downloads** for one organism, fetched once into a local cache (or copied
there by hand on machines without internet access), and does identifier
mapping, annotation lookup and network extraction locally:

=========================  ================================================
``protein.enrichment.terms``  protein → term (GO, Reactome, WikiPathways, …);
                              GO terms already include their ancestors
``protein.aliases``           other identifiers → STRING protein
``protein.info``              preferred gene name per protein
``protein.links``             interaction network with combined scores
=========================  ================================================

Files are looked for in ``data_dir/v{version}/`` (default
``~/.cache/circ/string``, or the ``CIRC_STRING_DIR`` environment variable)
under their original names, e.g. ``10090.protein.aliases.v12.5.txt.gz``.

STRING is licensed CC BY 4.0; cite Szklarczyk et al., *Nucleic Acids Res*
2023 (doi:10.1093/nar/gkac1000) when using these annotations.
"""

from __future__ import annotations

import gzip
import os
import shutil
import tempfile
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from circ.enrichment.gene_sets import GeneSets

STRING_VERSION = "12.5"
DOWNLOAD_URL = "https://stringdb-downloads.org/download/{kind}.v{version}/{taxon}.{kind}.v{version}.txt.gz"

#: Annotation categories used by default (all present in the bulk files).
DEFAULT_CATEGORIES = (
    "Biological Process (Gene Ontology)",
    "Molecular Function (Gene Ontology)",
    "Cellular Component (Gene Ontology)",
    "Reactome Pathways",
    "WikiPathways",
)

#: Circadian model organisms, by the taxon IDs STRING 12.5 uses.  Other
#: STRING organisms work when given their taxon ID.
SPECIES: dict[int, tuple[str, tuple[str, ...]]] = {
    9606: ("Homo sapiens", ("human",)),
    10090: ("Mus musculus", ("mouse",)),
    10116: ("Rattus norvegicus", ("rat",)),
    10036: ("Mesocricetus auratus", ("hamster", "syrian hamster", "golden hamster")),
    7227: ("Drosophila melanogaster", ("fly", "fruit fly", "drosophila")),
    7955: ("Danio rerio", ("zebrafish",)),
    367110: (
        "Neurospora crassa OR74A",
        ("neurospora", "neurospora crassa", "n. crassa"),
    ),
    3702: ("Arabidopsis thaliana", ("arabidopsis",)),
    3055: ("Chlamydomonas reinhardtii", ("chlamydomonas",)),
    70448: ("Ostreococcus tauri", ("ostreococcus",)),
    1140: (
        "Synechococcus elongatus PCC 7942",
        ("synechococcus", "synechococcus elongatus", "s. elongatus"),
    ),
    4932: ("Saccharomyces cerevisiae", ("yeast", "budding yeast")),
    6239: ("Caenorhabditis elegans", ("worm", "c. elegans")),
}

#: Species-level taxon IDs that STRING files under a strain ID.
_TAXON_ALIASES = {5141: 367110, 32046: 1140, 559292: 4932}

#: Alias sources used only when no other identifier matches (they can point
#: to the wrong gene).
_WEAK_SOURCE_MARKERS = ("synonym", "archive")


def _name_lookup() -> dict[str, int]:
    lookup: dict[str, int] = {}
    for taxon, (name, common) in SPECIES.items():
        lname = name.lower()
        lookup[lname] = taxon
        lookup[" ".join(lname.split()[:2])] = taxon  # genus species, no strain
        for c in common:
            lookup[c] = taxon
    return lookup


def resolve_species(species: int | str) -> int:
    """Return the STRING taxon ID for a taxon ID or an organism name.

    Accepts any STRING taxon ID, the species-level IDs STRING files under a
    strain (e.g. 5141 → 367110 for *Neurospora crassa*), and the scientific
    or common names in :data:`SPECIES` (case-insensitive).
    """
    if isinstance(species, int) or (
        isinstance(species, str) and species.strip().isdigit()
    ):
        taxon = int(species)
        return _TAXON_ALIASES.get(taxon, taxon)
    key = " ".join(str(species).strip().lower().split())
    lookup = _name_lookup()
    if key in lookup:
        return lookup[key]
    known = ", ".join(f"{n} ({t})" for t, (n, _) in SPECIES.items())
    raise ValueError(
        f"Unknown species {species!r}. Pass a STRING taxon ID, or one of: {known}"
    )


def default_data_dir() -> Path:
    return Path(
        os.environ.get("CIRC_STRING_DIR", Path.home() / ".cache" / "circ" / "string")
    )


def _read_tsv(path: Path, delimiter: str = "\t") -> pa.Table:
    return pacsv.read_csv(
        path,
        parse_options=pacsv.ParseOptions(delimiter=delimiter, quote_char=False),
        read_options=pacsv.ReadOptions(block_size=1 << 24),
        convert_options=pacsv.ConvertOptions(strings_can_be_null=False),
    )


@dataclass
class StringData:
    """STRING bulk data for one organism, read from a local directory.

    Parameters
    ----------
    species : int or str
        STRING taxon ID or organism name (see :func:`resolve_species`).
    data_dir : path, optional
        Directory holding ``v{version}/`` with the bulk files.
    download : bool
        Fetch missing files from STRING's public download server.  With
        ``False``, a missing file raises ``FileNotFoundError`` naming the URL
        to download by hand.  Only the public file is requested; no user data
        is sent.
    version : str
        STRING version (default ``"12.5"``).
    """

    species: int | str
    data_dir: str | Path | None = None
    download: bool = True
    version: str = STRING_VERSION

    def __post_init__(self) -> None:
        self.taxon = resolve_species(self.species)
        self.dir = Path(self.data_dir or default_data_dir()) / f"v{self.version}"

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def url(self, kind: str) -> str:
        return DOWNLOAD_URL.format(kind=kind, version=self.version, taxon=self.taxon)

    def path(self, kind: str) -> Path:
        """Local path of a bulk file, downloading it first if allowed."""
        p = self.dir / f"{self.taxon}.{kind}.v{self.version}.txt.gz"
        if p.exists():
            return p
        if not self.download:
            raise FileNotFoundError(
                f"{p} not found. Download it from {self.url(kind)} (or set "
                "download=True) and place it there."
            )
        self.dir.mkdir(parents=True, exist_ok=True)
        _download(self.url(kind), p)
        return p

    # ------------------------------------------------------------------
    # Identifier mapping
    # ------------------------------------------------------------------

    def map_ids(self, ids: Iterable) -> tuple[dict[str, list[str]], pd.DataFrame]:
        """Map user gene IDs to STRING protein IDs, locally.

        Matching order: STRING protein IDs; preferred gene names; any alias
        (synonym/archive sources only if nothing else matches); finally a
        case-insensitive retry.  A user ID matching several proteins keeps all
        of them (reported as ``ambiguous``).

        Returns
        -------
        mapping : dict[str, list[str]]
            User ID (as string) → STRING protein IDs.
        report : pd.DataFrame
            One row per input ID: ``string_ids``, ``matched_via``, ``status``
            (``mapped`` / ``ambiguous`` / ``unmapped``).
        """
        orig = {str(g): g for g in ids}
        keys = list(orig)
        info = _read_tsv(self.path("protein.info")).select([0, 1])
        info = info.rename_columns(["string_id", "name"])
        aliases = _read_tsv(self.path("protein.aliases")).rename_columns(
            ["string_id", "alias", "source"]
        )

        prefix = f"{self.taxon}."
        cand: dict[str, tuple[set[str], str]] = {}

        def add(table: pa.Table, col: str, via: str, lower: bool = False) -> None:
            remaining = [k for k in keys if k not in cand]
            if not remaining:
                return
            probe = [k.lower() for k in remaining] if lower else remaining
            values = pc.utf8_lower(table[col]) if lower else table[col]
            hit = table.filter(pc.is_in(values, value_set=pa.array(probe)))
            if hit.num_rows == 0:
                return
            df = hit.to_pandas()
            df["key"] = df[col].str.lower() if lower else df[col]
            back = {p: k for k, p in zip(remaining, probe)} if lower else None
            for key, grp in df.groupby("key"):
                user = back[key] if back else key
                cand[user] = (set(grp["string_id"]), via)

        # 1. STRING protein IDs given directly
        all_ids = set(info["string_id"].to_pylist())
        for k in keys:
            if k in all_ids:
                cand[k] = ({k}, "string_id")
            elif prefix + k in all_ids:
                cand[k] = ({prefix + k}, "string_id")
        # 2. preferred names, 3. strong aliases, 4. weak aliases, 5. case-insensitive
        add(info, "name", "preferred_name")
        weak = pc.or_(
            *[
                pc.match_substring(pc.utf8_lower(aliases["source"]), m)
                for m in _WEAK_SOURCE_MARKERS
            ]
        )
        add(aliases.filter(pc.invert(weak)), "alias", "alias")
        add(aliases.filter(weak), "alias", "alias_synonym")
        add(info, "name", "preferred_name_ci", lower=True)
        add(aliases.filter(pc.invert(weak)), "alias", "alias_ci", lower=True)

        mapping = {k: sorted(v[0]) for k, v in cand.items()}
        report = pd.DataFrame(
            {
                "string_ids": [",".join(mapping.get(k, [])) for k in keys],
                "matched_via": [cand[k][1] if k in cand else "" for k in keys],
                "status": [
                    "unmapped"
                    if k not in cand
                    else ("ambiguous" if len(cand[k][0]) > 1 else "mapped")
                    for k in keys
                ],
            },
            index=pd.Index([orig[k] for k in keys], name="gene"),
        )
        return mapping, report

    # ------------------------------------------------------------------
    # Annotations and network
    # ------------------------------------------------------------------

    def categories(self) -> list[str]:
        """Annotation categories present for this organism."""
        tb = _read_tsv(self.path("protein.enrichment.terms")).select([1])
        return sorted(pc.unique(tb.column(0)).to_pylist())

    def gene_sets(
        self,
        ids: Iterable,
        categories: Iterable[str] | None = DEFAULT_CATEGORIES,
        *,
        warn_unmapped: float = 0.2,
    ) -> GeneSets:
        """Annotation gene sets keyed by **your** gene IDs.

        Parameters
        ----------
        ids : iterable
            Gene IDs as in your CIRC results (normally every gene scored, i.e.
            the enrichment background).
        categories : iterable of str or None
            Categories to load (``None`` = all, see :meth:`categories`).
        warn_unmapped : float
            Warn when more than this fraction of IDs cannot be mapped.
        """
        mapping, report = self.map_ids(ids)
        frac = (report["status"] == "unmapped").mean() if len(report) else 0.0
        if frac > warn_unmapped:
            warnings.warn(
                f"{frac:.0%} of gene IDs could not be mapped to STRING "
                f"{self.version} proteins for taxon {self.taxon}; check the "
                "identifier type and species. See StringData.map_ids for details.",
                UserWarning,
                stacklevel=2,
            )
        to_user: dict[str, set[str]] = {}
        for user, prots in mapping.items():
            for p in prots:
                to_user.setdefault(p, set()).add(user)

        tb = _read_tsv(self.path("protein.enrichment.terms")).rename_columns(
            ["string_id", "category", "term", "description"]
        )
        mask = pc.is_in(tb["string_id"], value_set=pa.array(list(to_user)))
        if categories is not None:
            mask = pc.and_(
                mask, pc.is_in(tb["category"], value_set=pa.array(list(categories)))
            )
        df = tb.filter(mask).to_pandas()
        gs = GeneSets.from_long(
            df,
            gene_col="string_id",
            term_col="term",
            category_col="category",
            description_col="description",
        )
        return gs.map_genes(to_user)

    def network(self, ids: Iterable, *, min_score: int = 400) -> pd.DataFrame:
        """Interaction edges among *ids* (your gene IDs), from ``protein.links``.

        ``min_score`` is STRING's combined score (0–1000; 400 = "medium
        confidence", 700 = "high").  Returns columns ``gene1``, ``gene2``,
        ``score`` with each undirected edge once.
        """
        mapping, _ = self.map_ids(ids)
        to_user: dict[str, set[str]] = {}
        for user, prots in mapping.items():
            for p in prots:
                to_user.setdefault(p, set()).add(user)
        tb = _read_tsv(self.path("protein.links"), delimiter=" ")
        tb = tb.rename_columns(["p1", "p2", "score"])
        prots = pa.array(list(to_user))
        tb = tb.filter(
            pc.and_(
                pc.and_(
                    pc.is_in(tb["p1"], value_set=prots),
                    pc.is_in(tb["p2"], value_set=prots),
                ),
                pc.greater_equal(tb["score"], min_score),
            )
        )
        edges: dict[tuple[str, ...], int] = {}
        for p1, p2, s in zip(*(tb[c].to_pylist() for c in ("p1", "p2", "score"))):
            for u1 in to_user[p1]:
                for u2 in to_user[p2]:
                    if u1 == u2:
                        continue
                    key = tuple(sorted((u1, u2)))
                    edges[key] = max(edges.get(key, 0), s)
        return pd.DataFrame(
            [(a, b, s) for (a, b), s in sorted(edges.items())],
            columns=["gene1", "gene2", "score"],
        )


def _download(url: str, dest: Path) -> None:
    """Fetch a public STRING file to *dest* atomically and check it is gzip."""
    req = urllib.request.Request(url, headers={"User-Agent": "circ-enrichment"})
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(req, timeout=60) as r:
            shutil.copyfileobj(r, out, length=1 << 20)
        with gzip.open(tmp, "rb") as fh:
            fh.read(1)
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def string_gene_sets(
    results: pd.DataFrame | Iterable,
    species: int | str,
    *,
    categories: Iterable[str] | None = DEFAULT_CATEGORIES,
    data_dir: str | Path | None = None,
    download: bool = True,
) -> GeneSets:
    """Gene sets from STRING for every gene in *results* (index or iterable)."""
    ids = results.index if isinstance(results, pd.DataFrame) else results
    return StringData(species, data_dir=data_dir, download=download).gene_sets(
        ids, categories
    )
