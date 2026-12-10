"""Functional enrichment of CIRC results (optional module).

.. autosummary::
   GeneSets
   ora
   enrich_groups
   StringData
   string_gene_sets
   psea

All statistics run locally.  Gene sets come from files you supply (GMT,
dict, long table) or from STRING's public per-species bulk downloads, which
are fetched once and cached; no gene lists are sent to any external service.
The default background is every gene CIRC scored.
"""

from circ.enrichment.gene_sets import GeneSets
from circ.enrichment.ora import ORA_COLUMNS, enrich_groups, ora
from circ.enrichment.psea import PSEA_COLUMNS, psea
from circ.enrichment.string_db import (
    DEFAULT_CATEGORIES,
    SPECIES,
    STRING_VERSION,
    StringData,
    resolve_species,
    string_gene_sets,
)

__all__ = [
    "GeneSets",
    "ora",
    "enrich_groups",
    "ORA_COLUMNS",
    "psea",
    "PSEA_COLUMNS",
    "StringData",
    "string_gene_sets",
    "resolve_species",
    "SPECIES",
    "STRING_VERSION",
    "DEFAULT_CATEGORIES",
]
