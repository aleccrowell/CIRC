# circ.enrichment — functional enrichment of CIRC results

Tests which annotation terms (GO, pathways, domains, …) are over-represented
among the genes in each CIRC group: expression labels, ECHO amplitude classes,
or comparison status (gained / lost / …).  Everything runs **locally**: gene
lists are never sent to an external service.

> Status: phases 1–2 of [#22](https://github.com/aleccrowell/CIRC/issues/22).
> Phase set enrichment analysis (PSEA) is planned next.

## Quick start (STRING annotations)

```python
from circ.enrichment import string_gene_sets, enrich_groups, StringData
import circ.visualization as viz

# Annotations for every gene CIRC scored (GO + Reactome + WikiPathways)
gs = string_gene_sets(result, species="mouse")
enr = enrich_groups(result, gs, group_col="label")
viz.enrichment_dotplot(enr)

# Interaction network for the rhythmic genes in a term
sd = StringData("mouse")
genes = enr.query("group == 'rhythmic'").iloc[0]["genes"].split(",")
viz.enrichment_network(sd.network(genes, min_score=700), labels=result["label"])
```

## STRING annotations — local and private

CIRC uses STRING's **public per-species bulk files**, not its web API.  The
four files for an organism are downloaded once (only the public file is
requested — no gene lists are sent anywhere) into
`~/.cache/circ/string/v12.5/` (override with `data_dir=` or the
`CIRC_STRING_DIR` environment variable).  Identifier mapping, enrichment and
networks then run locally.

**Offline machines:** download the files elsewhere and copy them into the
data directory under their original names, then use `download=False`.  A
missing file raises an error naming the URL to fetch.  For an organism with
taxon `T`:

```
https://stringdb-downloads.org/download/protein.info.v12.5/T.protein.info.v12.5.txt.gz
https://stringdb-downloads.org/download/protein.aliases.v12.5/T.protein.aliases.v12.5.txt.gz
https://stringdb-downloads.org/download/protein.enrichment.terms.v12.5/T.protein.enrichment.terms.v12.5.txt.gz
https://stringdb-downloads.org/download/protein.links.v12.5/T.protein.links.v12.5.txt.gz
```

(`protein.links` is only needed for networks.)  Sizes: ~17 MB in total for
*N. crassa*, ~125 MB for mouse.  Loading mouse annotations for ~20k genes
takes ~20 s and ~2.5 GB of memory.

### Species

Circadian model organisms can be named; any other STRING organism works by
taxon ID.

| Organism | `species=` | STRING taxon |
|---|---|---|
| Human | `"human"` | 9606 |
| Mouse | `"mouse"` | 10090 |
| Rat | `"rat"` | 10116 |
| Syrian hamster | `"hamster"` | 10036 |
| *Drosophila melanogaster* | `"fly"` | 7227 |
| Zebrafish | `"zebrafish"` | 7955 |
| *Neurospora crassa* OR74A | `"neurospora"` | 367110 |
| *Arabidopsis thaliana* | `"arabidopsis"` | 3702 |
| *Chlamydomonas reinhardtii* | `"chlamydomonas"` | 3055 |
| *Ostreococcus tauri* | `"ostreococcus"` | 70448 |
| *Synechococcus elongatus* PCC 7942 | `"synechococcus"` | 1140 |
| *Saccharomyces cerevisiae* | `"yeast"` | 4932 |
| *Caenorhabditis elegans* | `"worm"` | 6239 |

Scientific names work too.  STRING files some species under a strain ID;
the species-level IDs are translated (e.g. `5141` → `367110` for
*Neurospora*).

### Identifiers

Your gene IDs are matched to STRING proteins in this order: STRING protein
IDs; STRING's preferred gene name; any other identifier STRING lists
(Ensembl gene/protein, UniProt, Entrez, RefSeq, locus tags such as
*Neurospora* `NCU` numbers, …); synonym and archived IDs only if nothing else
matches; finally a case-insensitive retry.  `StringData(...).map_ids(ids)`
returns the mapping plus a per-gene report (`mapped` / `ambiguous` /
`unmapped`, and how each matched); `gene_sets()` warns when more than 20 %
of IDs do not map.

### Categories

By default: GO Biological Process, Molecular Function and Cellular
Component, Reactome and WikiPathways.  GO terms already include their
ancestors.  `StringData(...).categories()` lists everything available for an
organism (InterPro, Pfam, SMART, UniProt keywords, COMPARTMENTS, TISSUES,
phenotype ontologies, …); pass `categories=None` for all.  The bulk files do
**not** include KEGG — supply KEGG gene sets as a GMT file if you have access.

STRING data are licensed CC BY 4.0.  Please cite: Szklarczyk D, et al. "The
STRING database in 2023: protein–protein association networks and functional
enrichment analyses for any sequenced genome of interest." *Nucleic Acids
Res* 2023 51(D1): D638–D646. doi:10.1093/nar/gkac1000

## Gene sets from your own files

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
viz.enrichment_network(edges, labels=result["label"])         # STRING network, nodes by label
```
