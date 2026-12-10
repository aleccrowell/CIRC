# circ.enrichment — functional enrichment of CIRC results

Tests which annotation terms (GO, pathways, domains, …) are over-represented
among the genes in each CIRC group: expression labels, ECHO amplitude classes,
or comparison status (gained / lost / …).  Everything runs **locally**: gene
lists are never sent to an external service.

> Status: phase 1 of [#22](https://github.com/aleccrowell/CIRC/issues/22).
> Gene sets currently come from files you supply.  Built-in STRING
> annotations for the circadian model organisms and phase set enrichment
> analysis (PSEA) are planned next.

## Gene sets

```python
from circ.enrichment import GeneSets

gs = GeneSets.from_gmt("c5.go.bp.gmt")               # GMT: term, description, genes…
gs = GeneSets.from_dict({"clock": ["Per1", "Per2", "Cry1"]}, category="custom")
gs = GeneSets.from_long(df, gene_col="gene", term_col="term",
                        category_col="category", description_col="description")

gs = gs.filter(["Biological Process (Gene Ontology)"])  # keep some categories
gs = gs.map_genes(id_map)                               # rename member IDs
gs = gs_go + gs_reactome                                # combine collections
```

Member IDs must use the same identifiers as your CIRC results (the gene ID
index).  IDs are compared as strings, so numeric IDs work.

## Over-representation analysis

```python
from circ.enrichment import enrich_groups, ora

# One test per group; background = every gene in `result`
enr = enrich_groups(result, gs, group_col="label")
enr = enrich_groups(result, gs, group_col="echo_amplitude_class")
enr = enrich_groups(comparison, gs, group_col="rhythmicity_status")

# A single gene list against an explicit background
r = ora(study=my_genes, background=result.index, gene_sets=gs)
```

- **Test:** one-sided hypergeometric (equivalent to a one-sided Fisher exact
  test), with Benjamini–Hochberg correction within each annotation category
  (`correct_by="all"` corrects across all tested terms instead).
- **Background:** defaults to every gene CIRC scored.  Use the genes that
  were measured, not the whole genome — a genome background inflates
  significance.  Term sizes are counted within the background.
- **Term size filter:** `min_size=5`, `max_size=500` background members.

Output columns: `group`, `term`, `category`, `description`, `study_count`,
`study_size`, `term_size`, `background_size`, `expected`,
`fold_enrichment`, `pvalue`, `padj`, `genes` (comma-separated study genes in
the term).  Terms with no study genes are omitted unless `report_all=True`
(they are always included in the multiple-testing correction).

## Plots

```python
import circ.visualization as viz

viz.enrichment_dotplot(enr, n_terms=10, padj_threshold=0.05)  # size = genes, colour = −log10 padj
viz.enrichment_heatmap(enr, n_terms=10, padj_threshold=0.05)  # group × term, significant cells only
```
