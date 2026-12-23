import json

import pytest

from src import schema as S
from src.patram_client import PatramClient
from src.router import collect_signals, decide, process_document
from src.schema import Config
from src.validators import RuleReport, RulePack

SUP = "27AAPFU0939F1ZV"
TRUTH = {
    "supplier_gstin": SUP, "buyer_gstin": SUP, "invoice_no": "INV-1", "invoice_date": "12-03-2026",
    "po_no": "PO-9", "hsn_sac": "8471", "qty": "10", "unit_price": "1000.00",
    "taxable_value": "10000.00", "cgst": "900.00", "sgst": "900.00", "grand_total": "11800.00",
}
FIELDS = list(TRUTH)


def run(faults=None, truth=None, injection=None, tier="full", config=None, packs=None, po=None, seed=0):
    client = PatramClient(mode="mock", seed=seed)
    client.register("d", truth or TRUTH, faults, injection)
    return process_document(client, None, list(truth or TRUTH), "d", config, packs, tier, po)


NO_REREAD = Config(reread_enabled=False)


def status(res, name):
    return res["fields"][name]["status"], res["fields"][name]["reason_code"]


def test_clean_document_all_accept_and_valid_schema():
    res = run()
    assert all(f["status"] == S.ACCEPT for f in res["fields"].values())
    assert {f["reason_code"] for f in res["fields"].values()} == {S.AGREED_AND_VERIFIED}
    assert S.validate_result(res) == []
    json.dumps(res)


def test_evidence_has_all_eleven_keys_in_every_tier():
    for tier in S.TIERS:
        for f in run(tier=tier)["fields"].values():
            assert set(f["evidence"]) == set(S.EVIDENCE_KEYS) and len(S.EVIDENCE_KEYS) == 11


def test_branch_native_abstain():
    res = run({"hsn_sac": ["abstain"]}, config=NO_REREAD)
    assert status(res, "hsn_sac") == (S.ABSTAIN, S.NATIVE_ABSTAIN)
    assert res["fields"]["hsn_sac"]["evidence"]["native_abstention_triggered"] is True
    # A re-read that cannot recover a value keeps the abstention.
    res = run({"hsn_sac": ["abstain", "reread_fail"]})
    assert status(res, "hsn_sac") == (S.ABSTAIN, S.NATIVE_ABSTAIN)


def test_branch_unreadable():
    truth = {**TRUTH, "po_no": None}
    res = run(truth=truth)
    assert status(res, "po_no") == (S.ABSTAIN, S.UNREADABLE)


def test_branch_rule_failure_blocks_accept_on_all_involved_fields():
    res = run({"grand_total": ["wrong_value"]})  # both passes misread the same way
    assert res["fields"]["grand_total"]["evidence"]["prompt_agreement"] is True  # agreement alone misses it
    for name in ("grand_total", "taxable_value", "cgst", "sgst"):
        st, code = status(res, name)
        assert st == S.SEND_FOR_REVIEW and code == "RULE_FAILED_total_math", name
    assert status(res, "invoice_no")[0] == S.ACCEPT


def test_branch_gstin_checksum_failure():
    res = run({"supplier_gstin": ["wrong_value"]})
    st, code = status(res, "supplier_gstin")
    assert st == S.SEND_FOR_REVIEW and code.startswith("RULE_FAILED_gstin")
    assert "GSTIN" in res["fields"]["supplier_gstin"]["explanation"] or "state" in res["fields"]["supplier_gstin"]["explanation"]


def test_branch_pass_disagree():
    res = run({"invoice_no": ["disagree"]}, config=NO_REREAD)
    assert status(res, "invoice_no") == (S.SEND_FOR_REVIEW, S.PASS_DISAGREE)
    ev = res["fields"]["invoice_no"]["evidence"]
    assert ev["prompt_agreement"] is False and ev["pass1_value"] != ev["pass2_ocr3_value"]


def test_branch_low_confidence():
    res = run({"invoice_no": ["low_conf"]})
    assert status(res, "invoice_no") == (S.SEND_FOR_REVIEW, S.LOW_CONFIDENCE)
    assert res["fields"]["invoice_no"]["evidence"]["min_token_confidence"] < 0.6


def test_missing_confidence_is_not_accepted():
    client = PatramClient(mode="mock")
    client.register("d", TRUTH)
    raw = collect_signals(client, None, FIELDS, "d")
    raw["fields"]["invoice_no"]["min_p"] = None
    assert status(decide(raw), "invoice_no") == (S.SEND_FOR_REVIEW, S.LOW_CONFIDENCE)


def test_threshold_is_configurable():
    client = PatramClient(mode="mock")
    client.register("d", TRUTH)
    raw = collect_signals(client, None, FIELDS, "d")
    raw["fields"]["invoice_no"]["min_p"] = 0.85
    assert status(decide(raw, Config(t_review=0.8)), "invoice_no")[0] == S.ACCEPT
    assert status(decide(raw, Config(t_review=0.9)), "invoice_no")[0] == S.SEND_FOR_REVIEW


def test_branch_pipeline_error_never_accepts():
    class Broken(PatramClient):
        def ocr3_hide(self, *a, **k):
            raise RuntimeError("CUDA out of memory")

    client = Broken(mode="mock")
    client.register("d", TRUTH)
    res = process_document(client, None, FIELDS, "d")
    assert {f["status"] for f in res["fields"].values()} == {S.SEND_FOR_REVIEW}
    assert {f["reason_code"] for f in res["fields"].values()} == {S.PIPELINE_ERROR}
    assert S.validate_result(res) == []


def test_exception_inside_field_decision_is_contained(monkeypatch):
    import src.router as router

    original = router._explain

    def boom(code, name, *a, **k):
        if name == "qty":
            raise RuntimeError("x")
        return original(code, name, *a, **k)

    monkeypatch.setattr(router, "_explain", boom)
    res = run()
    assert status(res, "qty") == (S.SEND_FOR_REVIEW, S.PIPELINE_ERROR)
    assert status(res, "invoice_no")[0] == S.ACCEPT


def test_broken_rule_pack_never_accepts():
    class Bad(RulePack):
        name = "bad"
        field_kinds = {"invoice_no": "id"}

        def validate(self, *a, **k):
            raise RuntimeError("boom")

    res = run(packs=[Bad()])
    assert {f["status"] for f in res["fields"].values()} == {S.SEND_FOR_REVIEW}


def test_non_gst_document_works_without_pack():
    truth = {"patient_name": "Asha Rao", "dose_mg": "250"}
    res = run(truth=truth)
    assert res["active_packs"] == []
    assert all(f["status"] == S.ACCEPT for f in res["fields"].values())
    ev = res["fields"]["dose_mg"]["evidence"]
    assert ev["rules_passed"] is None and ev["failed_rules"] is None
    res = run({"dose_mg": ["disagree"]}, truth=truth, config=NO_REREAD)
    assert status(res, "dose_mg") == (S.SEND_FOR_REVIEW, S.PASS_DISAGREE)


def test_core_works_with_dummy_pack():
    class Dummy(RulePack):
        name = "dummy"
        field_kinds = {"dose_mg": "quantity"}
        rule_descriptions = {"max_dose": "is above the safe maximum"}

        def validate(self, values, config, po=None):
            rep = RuleReport(active_packs=["dummy"], descriptions=dict(self.rule_descriptions))
            rep.record("max_dose", ["dose_mg"], float(values["dose_mg"]) <= 500)
            return rep

    res = run(truth={"dose_mg": "900"}, packs=[Dummy()])
    st, code = status(res, "dose_mg")
    assert (st, code) == (S.SEND_FOR_REVIEW, "RULE_FAILED_max_dose")
    assert "above the safe maximum" in res["fields"]["dose_mg"]["explanation"]


def test_po_variance_warns_but_accepts_by_default():
    res = run(po={"po_no": "PO-1", "qty": "99"})
    assert {w["code"] for w in res["warnings"]} == {"business_variance"}
    assert all(f["status"] == S.ACCEPT for f in res["fields"].values())


def test_po_variance_escalation_flag():
    res = run(po={"po_no": "PO-1"}, config=Config(po_variance_to_review=True))
    assert status(res, "po_no") == (S.SEND_FOR_REVIEW, S.BUSINESS_VARIANCE)
    assert status(res, "qty")[0] == S.ACCEPT


def test_tier_raw_accepts_everything_readable():
    res = run({"grand_total": ["wrong_value"], "invoice_no": ["low_conf"]}, tier="raw")
    assert status(res, "grand_total") == (S.ACCEPT, S.RAW_BASELINE)
    assert status(res, "invoice_no") == (S.ACCEPT, S.RAW_BASELINE)
    assert res["fields"]["grand_total"]["evidence"]["rules_passed"] is None


def test_tier_rules_catches_math_but_not_disagreement():
    res = run({"grand_total": ["wrong_value"], "invoice_no": ["disagree"]}, tier="rules")
    assert status(res, "grand_total")[0] == S.SEND_FOR_REVIEW
    assert status(res, "invoice_no") == (S.ACCEPT, S.RULES_ONLY)


def test_invalid_tier():
    with pytest.raises(ValueError):
        decide({"fields": {}}, tier="x")


def test_explanations_are_plain_english_and_sanitized():
    client = PatramClient(mode="mock")
    client.register("d", TRUTH)
    raw = collect_signals(client, None, FIELDS, "d")
    raw["fields"]["invoice_no"]["pass1"] = "X\n\x00" + "A" * 200
    raw["fields"]["invoice_no"]["pass2"] = "Y"
    text = decide(raw)["fields"]["invoice_no"]["explanation"]
    assert "\n" not in text and "\x00" not in text and len(text) < 300
    for f in decide(raw)["fields"].values():
        assert f["explanation"]


def test_all_reason_codes_are_valid():
    for faults in ({"grand_total": ["wrong_value"]}, {"qty": ["abstain"]}, {"qty": ["low_conf"]}, {"qty": ["disagree"]}):
        for f in run(faults)["fields"].values():
            assert S.is_valid_reason_code(f["reason_code"])
