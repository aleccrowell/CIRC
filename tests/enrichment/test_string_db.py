"""Tests for circ.enrichment.string_db, using tiny files in STRING's formats.

No test touches the network: downloads are exercised with a fake urlopen.
Set CIRC_TEST_STRING_DOWNLOAD=1 to also run a real download (N. crassa,
~17 MB).
"""

import gzip
import io
import os

import pandas as pd
import pytest

import circ.enrichment.string_db as sdb
from circ.enrichment import StringData, enrich_groups, resolve_species, string_gene_sets

TAXON = 10090
V = sdb.STRING_VERSION

INFO = """#string_protein_id\tpreferred_name\tprotein_size\tannotation
10090.P1\tPer1\t100\tPeriod 1.
10090.P2\tPer2\t100\tPeriod 2.
10090.P3\tCry1\t100\tCryptochrome 1.
10090.P4\tActb\t100\tActin.
10090.P5\tGapdh\t100\tGAPDH.
"""
ALIASES = """#string_protein_id\talias\tsource
10090.P1\tENSMUSG01\tEnsembl_gene
10090.P1\tQ1\tUniProt_AC
10090.P2\tENSMUSG02\tEnsembl_gene
10090.P3\tENSMUSG03\tEnsembl_gene
10090.P3\tPhll1\tEnsembl_external_synonym_MGI
10090.P4\tENSMUSG04\tEnsembl_gene
10090.P5\tENSMUSG05\tEnsembl_gene
10090.P4\tShared\tKEGG_NAME
10090.P5\tShared\tKEGG_NAME
10090.P2\tPer1\tKEGG_NAME_SYNONYM
"""
TERMS = """#string_protein_id\tcategory\tterm\tdescription
10090.P1\tBiological Process (Gene Ontology)\tGO:0007623\tCircadian rhythm
10090.P2\tBiological Process (Gene Ontology)\tGO:0007623\tCircadian rhythm
10090.P3\tBiological Process (Gene Ontology)\tGO:0007623\tCircadian rhythm
10090.P1\tBiological Process (Gene Ontology)\tGO:0048511\tRhythmic process
10090.P4\tCellular Component (Gene Ontology)\tGO:0005856\tCytoskeleton
10090.P4\tThe Mammalian Phenotype Ontology (Monarch)\tMP:1\tSome phenotype
10090.P5\tReactome Pathways\tMMU-1\tGlycolysis
"""
LINKS = """protein1 protein2 combined_score
10090.P1 10090.P2 950
10090.P2 10090.P1 950
10090.P1 10090.P3 500
10090.P3 10090.P1 500
10090.P4 10090.P5 300
10090.P5 10090.P4 300
"""


def _write(d, kind, text):
    vdir = d / f"v{V}"
    vdir.mkdir(parents=True, exist_ok=True)
    with gzip.open(vdir / f"{TAXON}.{kind}.v{V}.txt.gz", "wt") as fh:
        fh.write(text)


@pytest.fixture
def string_dir(tmp_path):
    for kind, text in [
        ("protein.info", INFO),
        ("protein.aliases", ALIASES),
        ("protein.enrichment.terms", TERMS),
        ("protein.links", LINKS),
    ]:
        _write(tmp_path, kind, text)
    return tmp_path


class TestResolveSpecies:
    @pytest.mark.parametrize(
        "name,taxon",
        [
            ("mouse", 10090),
            ("Mus musculus", 10090),
            ("Neurospora crassa", 367110),
            ("n. crassa", 367110),
            (5141, 367110),  # species ID -> STRING's strain ID
            ("367110", 367110),
            ("Synechococcus elongatus", 1140),
            ("yeast", 4932),
            (511145, 511145),  # any STRING taxon passes through
        ],
    )
    def test_names_and_ids(self, name, taxon):
        assert resolve_species(name) == taxon

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown species"):
            resolve_species("unicorn")


class TestMapIds:
    def test_matching_order_and_report(self, string_dir):
        sd = StringData("mouse", data_dir=string_dir, download=False)
        ids = ["Per1", "ENSMUSG03", "10090.P4", "P5", "Phll1", "per2", "Shared", "nope"]
        m, rep = sd.map_ids(ids)
        # Preferred name wins over the KEGG synonym that points Per1 at P2.
        assert m["Per1"] == ["10090.P1"] and rep.at["Per1", "matched_via"] == "preferred_name"
        assert m["ENSMUSG03"] == ["10090.P3"]
        assert m["10090.P4"] == ["10090.P4"] and m["P5"] == ["10090.P5"]
        assert rep.at["Phll1", "matched_via"] == "alias_synonym"
        assert m["per2"] == ["10090.P2"] and rep.at["per2", "matched_via"] == "preferred_name_ci"
        assert rep.at["Shared", "status"] == "ambiguous"
        assert rep.at["nope", "status"] == "unmapped"


class TestGeneSets:
    def test_keyed_by_user_ids_with_default_categories(self, string_dir):
        sd = StringData(TAXON, data_dir=string_dir, download=False)
        gs = sd.gene_sets(["Per1", "ENSMUSG02", "Cry1", "Actb", "Gapdh"])
        assert gs.sets["GO:0007623"] == frozenset({"Per1", "ENSMUSG02", "Cry1"})
        assert gs.info.at["GO:0007623", "description"] == "Circadian rhythm"
        assert "MP:1" not in gs.sets  # phenotype ontology not a default category
        assert "MMU-1" in gs.sets

    def test_all_categories_and_listing(self, string_dir):
        sd = StringData(TAXON, data_dir=string_dir, download=False)
        assert "The Mammalian Phenotype Ontology (Monarch)" in sd.categories()
        gs = sd.gene_sets(["Actb"], categories=None)
        assert "MP:1" in gs.sets

    def test_warns_when_many_ids_unmapped(self, string_dir):
        sd = StringData(TAXON, data_dir=string_dir, download=False)
        with pytest.warns(UserWarning, match="could not be mapped"):
            sd.gene_sets(["Per1", "x1", "x2", "x3"])

    def test_end_to_end_with_enrich_groups(self, string_dir):
        res = pd.DataFrame(
            {"label": ["rhythmic"] * 3 + ["constitutive"] * 2},
            index=["Per1", "Per2", "Cry1", "Actb", "Gapdh"],
        )
        gs = string_gene_sets(res, "mouse", data_dir=string_dir, download=False)
        enr = enrich_groups(res, gs, min_size=1)
        top = enr[enr["group"] == "rhythmic"].iloc[0]
        assert top["term"] == "GO:0007623" and top["study_count"] == 3


class TestNetwork:
    def test_edges_deduplicated_and_thresholded(self, string_dir):
        sd = StringData(TAXON, data_dir=string_dir, download=False)
        net = sd.network(["Per1", "Per2", "Cry1", "Actb", "Gapdh"], min_score=400)
        assert list(map(tuple, net[["gene1", "gene2"]].values)) == [
            ("Cry1", "Per1"),
            ("Per1", "Per2"),
        ]
        assert net.set_index(["gene1", "gene2"]).loc[("Per1", "Per2"), "score"] == 950


class TestFiles:
    def test_missing_file_offline_names_the_url(self, tmp_path):
        sd = StringData("neurospora", data_dir=tmp_path, download=False)
        with pytest.raises(FileNotFoundError, match="367110.protein.info.v12.5"):
            sd.path("protein.info")
        assert sd.url("protein.info") == (
            "https://stringdb-downloads.org/download/protein.info.v12.5/"
            "367110.protein.info.v12.5.txt.gz"
        )

    def test_download_writes_atomically_and_requests_only_the_file(
        self, tmp_path, monkeypatch
    ):
        requested = []
        payload = gzip.compress(INFO.encode())

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            requested.append((req.full_url, req.data))
            return FakeResponse(payload)

        monkeypatch.setattr(sdb.urllib.request, "urlopen", fake_urlopen)
        sd = StringData(TAXON, data_dir=tmp_path)
        p = sd.path("protein.info")
        assert p.exists() and not list(p.parent.glob("*.part"))
        assert requested == [(sd.url("protein.info"), None)]  # GET, no payload

    def test_corrupt_download_is_not_kept(self, tmp_path, monkeypatch):
        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(
            sdb.urllib.request,
            "urlopen",
            lambda req, timeout=None: FakeResponse(b"<html>error</html>"),
        )
        sd = StringData(TAXON, data_dir=tmp_path)
        with pytest.raises(Exception):
            sd.path("protein.info")
        assert not list((tmp_path / f"v{V}").glob("*"))


@pytest.mark.skipif(
    not os.environ.get("CIRC_TEST_STRING_DOWNLOAD"),
    reason="set CIRC_TEST_STRING_DOWNLOAD=1 to download real STRING files",
)
def test_real_neurospora_download(tmp_path):
    sd = StringData("neurospora", data_dir=tmp_path)
    m, rep = sd.map_ids(["NCU02265", "frq", "wc-1"])
    assert (rep["status"] == "mapped").all()
    gs = sd.gene_sets(["NCU02265", "wc-1", "NCU00902"])
    assert "GO:0007623" in gs.sets
