"""Functional enrichment of CIRC results (optional module).

Phase 1 — local over-representation analysis:

.. autosummary::
   GeneSets
   ora
   enrich_groups

All statistics run locally against gene sets you supply (GMT file, dict, or
a long gene/term table); no gene lists are sent to any external service.
The default background is every gene CIRC scored.
"""

from circ.enrichment.gene_sets import GeneSets
from circ.enrichment.ora import ORA_COLUMNS, enrich_groups, ora

__all__ = ["GeneSets", "ora", "enrich_groups", "ORA_COLUMNS"]
