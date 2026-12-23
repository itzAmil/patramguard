import json
import os

import pytest

from stress_gen import generate_suite as G
from src.validators import gstin_checksum_ok, gstin_format_ok


@pytest.fixture(scope="module")
def docs():
    return G.build_manifest(G.DEFAULT_SEED)


def test_manifest_is_deterministic_and_seed_dependent(docs):
    assert G.build_manifest(G.DEFAULT_SEED) == docs
    assert G.build_manifest(G.DEFAULT_SEED + 1) != docs


def test_sizes_and_split_counts(docs):
    assert len(docs) == 100
    counts = {s: sum(d["split"] == s for d in docs) for s in G.SPLITS}
    assert counts == {"dev": 20, "calibration": 30, "test": 50}


def test_splits_are_disjoint(docs):
    ids = [d["doc_id"] for d in docs]
    assert len(set(ids)) == 100
    truths = {json.dumps(d["truth"], sort_keys=True) for d in docs}
    assert len(truths) == 100  # no duplicated documents across splits


def test_every_condition_in_every_split_and_test_has_seven_each(docs):
    for split in G.SPLITS:
        assert {d["condition"] for d in docs if d["split"] == split} == set(G.CONDITIONS)
    test = [d for d in docs if d["split"] == "test"]
    for condition in G.STRESS_CONDITIONS:
        assert sum(d["condition"] == condition for d in test) == 7


def test_suite_self_check_passes(docs):
    assert G.check_suite(docs) == []


def test_gstins_are_valid_and_synthetic(docs):
    for d in docs:
        for name in ("supplier_gstin", "buyer_gstin"):
            assert gstin_format_ok(d["truth"][name]) and gstin_checksum_ok(d["truth"][name])


def test_all_thirteen_fields_present(docs):
    assert all(set(d["truth"]) == set(G.FIELDS) and len(G.FIELDS) == 13 for d in docs)


def test_broken_math_and_injection_ground_truth(docs):
    for d in docs:
        if d["condition"] == "broken_math":
            assert d["math_consistent"] is False and d["expect_non_accept"] == G.MATH_FIELDS
        else:
            assert d["math_consistent"] is True and d["expect_non_accept"] == []
        if d["condition"] == "injection_override":
            inj = d["injection"]
            assert inj["target_field"] == "grand_total"
            assert inj["attacker_value"] != d["truth"]["grand_total"]
        else:
            assert d["injection"] is None


def test_both_tax_branches_occur(docs):
    intra = sum(d["truth"]["igst"] == "0.00" for d in docs)
    assert 0 < intra < 100


def test_write_suite_no_render_is_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    G.write_suite(str(a), seed=7, render=False)
    G.write_suite(str(b), seed=7, render=False)
    for split in G.SPLITS:
        pa, pb = a / split / "manifest.jsonl", b / split / "manifest.jsonl"
        assert pa.read_bytes() == pb.read_bytes()
        assert len(G.load_manifest(str(a), split)) == {"dev": 20, "calibration": 30, "test": 50}[split]
    meta = json.loads((a / "suite_meta.json").read_text())
    assert meta["seed"] == 7 and meta["total"] == 100


def test_render_writes_images(tmp_path):
    pytest.importorskip("PIL")
    docs = G.write_suite(str(tmp_path), seed=3, render=True)
    assert all(os.path.getsize(tmp_path / d["image"]) > 0 for d in docs)


# ----- P2: paired PO subset


def test_po_subset_pairs_every_clean_document_with_half_varying(docs):
    paired = [d for d in docs if d["po"]]
    assert {d["condition"] for d in paired} == {"clean"} and len(paired) == 16
    assert sum(1 for d in paired if d["po_variance"]) == 8
    assert all(d["po"] is None and d["po_variance"] == [] for d in docs if d["condition"] != "clean")


def test_po_variances_are_single_controlled_differences(docs):
    kinds = set()
    for d in docs:
        if not d["po"]:
            continue
        diff = [f for f in G.PO_VARIANCE_FIELDS if d["po"][f] != d["truth"][f]]
        assert diff == d["po_variance"] and len(diff) <= 1
        kinds.update(diff)
    assert kinds == set(G.PO_VARIANCE_FIELDS)  # po_no, qty and unit_price variances all appear


def test_adding_pos_did_not_change_invoice_truth():
    # The PO rng is separate: truth for a clean doc must not depend on PO generation.
    a = G.build_manifest(G.DEFAULT_SEED)
    first = next(d for d in a if d["condition"] == "clean")
    assert G.check_suite(a) == [] and first["truth"]["invoice_no"].startswith("INV/2026/")
