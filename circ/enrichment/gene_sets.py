"""Gene-set collections for enrichment analysis.

A :class:`GeneSets` holds term → member-gene mappings plus per-term metadata
(category, description).  It can be built from a GMT file, a plain dict, or a
long table of (gene, term) rows — the format of STRING's per-species
``protein.enrichment.terms`` files.  Everything is local: nothing is sent to
any external service.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


@dataclass(frozen=True)
class GeneSets:
    """Term → genes mapping with term metadata.

    Attributes
    ----------
    sets : dict[str, frozenset[str]]
        Member gene IDs per term (IDs are stored as strings).
    info : pd.DataFrame
        Indexed by term, columns ``category`` and ``description``.
    """

    sets: dict[str, frozenset[str]]
    info: pd.DataFrame = field(repr=False)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(
        cls,
        mapping: Mapping[str, Iterable],
        *,
        category: str = "custom",
        descriptions: Mapping[str, str] | None = None,
    ) -> "GeneSets":
        """Build from ``{term: genes}``; all terms get *category*."""
        sets = {
            str(t): frozenset(str(g) for g in genes) for t, genes in mapping.items()
        }
        descriptions = descriptions or {}
        info = pd.DataFrame(
            {
                "category": [category] * len(sets),
                "description": [descriptions.get(t, t) for t in sets],
            },
            index=pd.Index(list(sets), name="term"),
        )
        return cls(sets, info)

    @classmethod
    def from_gmt(cls, path: str | Path, *, category: str | None = None) -> "GeneSets":
        """Read a GMT file (``term<TAB>description<TAB>gene1<TAB>gene2 …``).

        *category* defaults to the file name without extension.
        """
        path = Path(path)
        category = category or path.stem
        sets: dict[str, set[str]] = {}
        desc: dict[str, str] = {}
        with open(path) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2 or not parts[0]:
                    continue
                term = parts[0]
                desc[term] = parts[1] or term
                sets.setdefault(term, set()).update(g for g in parts[2:] if g)
        return cls.from_dict(sets, category=category, descriptions=desc)

    @classmethod
    def from_long(
        cls,
        df: pd.DataFrame,
        *,
        gene_col: str,
        term_col: str,
        category_col: str | None = None,
        description_col: str | None = None,
        category: str = "custom",
    ) -> "GeneSets":
        """Build from a long table with one (gene, term) pair per row."""
        d = df[[gene_col, term_col]].astype(str)
        sets = {t: frozenset(g) for t, g in d.groupby(term_col, sort=False)[gene_col]}
        meta_cols = [c for c in (category_col, description_col) if c]
        meta = (
            df[[term_col] + meta_cols].astype({term_col: str}).drop_duplicates(term_col)
        ).set_index(term_col)
        info = pd.DataFrame(index=pd.Index(list(sets), name="term"))
        info["category"] = meta[category_col] if category_col else category
        info["description"] = (
            meta[description_col] if description_col else info.index.to_series()
        )
        info["description"] = info["description"].fillna(info.index.to_series())
        return cls(sets, info)

    # ------------------------------------------------------------------
    # Accessors / transforms
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.sets)

    @property
    def categories(self) -> list[str]:
        return list(pd.unique(self.info["category"]))

    def filter(self, categories: Iterable[str]) -> "GeneSets":
        """Keep only terms in the given categories."""
        keep = set(categories)
        terms = [t for t in self.sets if self.info.at[t, "category"] in keep]
        return GeneSets({t: self.sets[t] for t in terms}, self.info.loc[terms])

    def map_genes(self, mapping: Mapping[str, str | Iterable[str]]) -> "GeneSets":
        """Rename member genes (e.g. STRING protein IDs → user gene IDs).

        Values may be a single ID or several (one protein can correspond to
        more than one of your IDs).  Genes absent from *mapping* are dropped;
        members mapping to the same ID collapse to one.
        """

        def targets(g: str) -> Iterable[str]:
            v = mapping[g]
            return (v,) if isinstance(v, str) else v

        sets = {
            t: frozenset(u for g in genes if g in mapping for u in targets(g))
            for t, genes in self.sets.items()
        }
        return GeneSets(sets, self.info)

    def __add__(self, other: "GeneSets") -> "GeneSets":
        sets = {**self.sets, **other.sets}
        info = pd.concat([self.info, other.info])
        info = info[~info.index.duplicated(keep="last")]
        return GeneSets(sets, info.loc[list(sets)])
