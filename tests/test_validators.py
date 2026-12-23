import pytest

from src.normalize import agree
from src.schema import Config
from src.validators import (
    GstIndia,
    gstin_checksum_char,
    gstin_checksum_ok,
    gstin_format_ok,
    run_packs,
)

SUP = "27AAPFU0939F1ZV"  # published sample GSTINs with valid checksums
BUY_SAME = "27AAPFU0939F1ZV"
BUY_OTHER = "29AAGCB7383J1Z4"

CFG = Config()
PACK = GstIndia()


def good_intra(**over):
    v = {
        "supplier_gstin": SUP, "buyer_gstin": BUY_SAME, "invoice_no": "INV-1", "invoice_date": "12-03-2026",
        "po_no": "PO-9", "hsn_sac": "8471", "qty": "10", "unit_price": "1000.00",
        "taxable_value": "10000.00", "cgst": "900.00", "sgst": "900.00", "grand_total": "11800.00",
    }
    v.update(over)
    return v


def good_inter(**over):
    v = good_intra(buyer_gstin=BUY_OTHER, cgst=None, sgst=None, igst="1800.00")
    v.update(over)
    return {k: x for k, x in v.items() if x is not None}


def validate(values, cfg=CFG, po=None):
    return run_packs([PACK], values, cfg, po)


# ----- GSTIN


def test_gstin_valid_examples():
    for g in (SUP, BUY_OTHER):
        assert gstin_format_ok(g) and gstin_checksum_ok(g)


def test_gstin_checksum_detects_single_char_errors():
    for i in range(14):
        original = SUP[i]
        replacement = "1" if original != "1" else "2"
        broken = SUP[:i] + replacement + SUP[i + 1:]
        assert not gstin_checksum_ok(broken) or broken == SUP


def test_gstin_format_is_separate_from_checksum():
    bad_checksum = SUP[:14] + ("A" if SUP[14] != "A" else "B")
    assert gstin_format_ok(bad_checksum) and not gstin_checksum_ok(bad_checksum)
    assert not gstin_format_ok("27AAPFU0939F1Z")  # too short
    assert not gstin_format_ok("27aapfu0939f1zv")  # lowercase not allowed by regex
    assert not gstin_format_ok("27AAPFU0939F1XV")  # 14th char must be Z


def test_gstin_rules_reported_separately():
    bad = SUP[:14] + ("A" if SUP[14] != "A" else "B")
    rep = validate({"supplier_gstin": bad})
    assert rep.passed("supplier_gstin") == ["gstin_format", "gstin_state_code"]
    assert rep.failed("supplier_gstin") == ["gstin_checksum"]
    rep = validate({"supplier_gstin": "123"})
    assert rep.failed("supplier_gstin") == ["gstin_format"]  # checksum/state skipped


def test_gstin_state_code():
    g = "00" + SUP[2:14]
    g = g + gstin_checksum_char(g)
    assert "gstin_state_code" in validate({"supplier_gstin": g}).failed("supplier_gstin")
    assert "gstin_state_code" in validate({"supplier_gstin": SUP}).passed("supplier_gstin")


# ----- simple formats


@pytest.mark.parametrize("code,ok", [("8471", True), ("847130", True), ("84713010", True), ("847", False), ("84A1", False), ("99-83-14", False), ("99 83 14", True)])
def test_hsn_sac(code, ok):
    rep = validate({"hsn_sac": code})
    assert ("hsn_sac_format" in rep.passed("hsn_sac")) == ok


@pytest.mark.parametrize("d,ok", [("12-03-2026", True), ("2026-03-12", True), ("12 Mar 2026", True), ("31-02-2026", False), ("hello", False)])
def test_date_valid(d, ok):
    rep = validate({"invoice_date": d})
    assert ("date_valid" in rep.passed("invoice_date")) == ok


def test_numeric_format():
    rep = validate({"grand_total": "abc"})
    assert rep.failed("grand_total") == ["numeric_format"]
    assert validate({"grand_total": "₹ 11,800.00"}).passed("grand_total") == ["numeric_format"]


# ----- math


def test_full_intra_invoice_passes_everything():
    rep = validate(good_intra())
    assert all(not rep.failed(n) for n in good_intra())
    for rule in ("line_math", "tax_rate_consistency", "total_math"):
        assert rule in rep.passed("taxable_value")
    assert "tax_split_branch" in rep.passed("cgst")
    assert "buyer_supplier_state" in rep.passed("supplier_gstin")
    assert rep.warnings == []


def test_full_inter_invoice_passes_everything():
    rep = validate(good_inter())
    assert all(not rep.failed(n) for n in good_inter())
    assert "buyer_supplier_state" in rep.passed("buyer_gstin")


@pytest.mark.parametrize("delta,ok", [("0", True), ("1.00", True), ("-1.00", True), ("1.01", False), ("-1.01", False)])
def test_total_math_tolerance_edges_default(delta, ok):
    from decimal import Decimal

    total = str(Decimal("11800.00") + Decimal(delta))
    rep = validate(good_intra(grand_total=total))
    assert ("total_math" in rep.passed("grand_total")) == ok


def test_tolerance_two_rupees_and_range():
    assert "total_math" in validate(good_intra(grand_total="11802.00"), Config(tolerance=2.0)).passed("grand_total")
    assert "total_math" in validate(good_intra(grand_total="11802.00")).failed("grand_total")
    for bad in (0.5, 2.5):
        with pytest.raises(ValueError):
            Config(tolerance=bad)


def test_line_math_failure_marks_all_involved_fields():
    rep = validate(good_intra(qty="11"))
    for n in ("qty", "unit_price", "taxable_value"):
        assert "line_math" in rep.failed(n)


def test_line_math_with_discount():
    ok = validate(good_intra(discount="500.00", taxable_value="9500.00", cgst="855.00", sgst="855.00", grand_total="11210.00"))
    assert "line_math" in ok.passed("discount") and not ok.failed("grand_total")
    bad = validate(good_intra(discount="500.00"))  # taxable not reduced
    assert "line_math" in bad.failed("taxable_value")


def test_cess_included_in_total():
    rep = validate(good_intra(cess="100.00", grand_total="11900.00"))
    assert "total_math" in rep.passed("cess")
    assert "total_math" in validate(good_intra(cess="100.00")).failed("cess")


def test_branching_rules():
    mixed = validate(good_intra(igst="1800.00", grand_total="13600.00"))
    assert "tax_split_branch" in mixed.failed("igst")
    unequal = validate(good_intra(sgst="800.00", grand_total="11700.00"))
    assert "tax_split_branch" in unequal.failed("sgst")
    only_cgst = validate({k: v for k, v in good_intra().items() if k != "sgst"})
    assert "tax_split_branch" in only_cgst.failed("cgst")


def test_zero_rated_invoice_passes():
    rep = validate(good_intra(cgst="0", sgst="0", grand_total="10000.00"))
    assert not any(rep.failed(n) for n in ("cgst", "sgst", "grand_total", "taxable_value"))


# ----- mixed-rate and place-of-supply safety


def test_mixed_rate_invoice_is_not_flagged():
    # 10000 at 5% (500) + 10000 at 18% (1800) = 2300 tax on 20000: effective 11.5%, no single slab.
    v = good_intra(qty="20", unit_price="1000.00", taxable_value="20000.00", cgst="1150.00", sgst="1150.00", grand_total="22300.00")
    rep = validate(v)
    assert "tax_rate_consistency" not in rep.failed("taxable_value")
    assert "tax_rate_consistency" not in rep.passed("taxable_value")  # skipped, no false evidence
    assert not rep.failed("grand_total")


def test_single_rate_assumption_flags_non_slab():
    v = good_intra(qty="20", unit_price="1000.00", taxable_value="20000.00", cgst="1150.00", sgst="1150.00", grand_total="22300.00")
    rep = validate(v, Config(assume_single_rate=True))
    assert "tax_rate_consistency" in rep.failed("taxable_value")


def test_tax_over_top_slab_fails_even_when_mixed_allowed():
    rep = validate(good_intra(cgst="2000.00", sgst="2000.00", grand_total="14000.00"))
    assert "tax_rate_consistency" in rep.failed("cgst")


def test_place_of_supply_mismatch_is_warning_not_failure():
    rep = validate(good_intra(buyer_gstin=BUY_OTHER))  # different states but CGST+SGST charged
    assert not rep.failed("buyer_gstin") and not rep.failed("supplier_gstin")
    assert "buyer_supplier_state" not in rep.passed("buyer_gstin")
    assert [w["code"] for w in rep.warnings] == ["place_of_supply_mismatch"]


# ----- pack activation


def test_pack_inactive_for_non_gst_fields():
    rep = validate({"patient_name": "A", "dose": "5"})
    assert rep.active_packs == [] and rep.per_field == {}


def test_pack_inactive_for_empty_values():
    assert not PACK.applies({"grand_total": None, "invoice_no": "  "})


def test_pack_active_with_single_field_and_skips_rules_needing_others():
    rep = validate({"grand_total": "500"})
    assert rep.active_packs == ["gst_india"]
    assert rep.failed("grand_total") == [] and rep.passed("grand_total") == ["numeric_format"]


def test_no_tax_fields_skips_total_math():
    rep = validate({"taxable_value": "100", "grand_total": "500"})
    assert "total_math" not in rep.failed("grand_total")


# ----- PO variance


def test_po_variance_is_warning_only():
    rep = validate(good_intra(), po={"po_no": "PO-7", "qty": "12", "unit_price": "1000"})
    codes = {(w["code"], w["field"]) for w in rep.warnings}
    assert codes == {("business_variance", "po_no"), ("business_variance", "qty")}
    assert not any(rep.failed(n) for n in good_intra())


def test_po_match_has_no_warning():
    assert validate(good_intra(), po={"po_no": "po-9", "qty": "10.0", "unit_price": "1,000"}).warnings == []


# ----- normalization


@pytest.mark.parametrize("a,b,kind", [
    ("₹ 11,800.00", "11800", "amount"), ("Rs. 5", "5.00", "amount"), ("10", "10.0", "quantity"),
    ("12/03/2026", "2026-03-12", "date"), (" inv 1 ", "INV1", "id"), ("Hello  World", "hello world", "text"),
    ("11800.00", "11800", "auto"),
])
def test_agree_true(a, b, kind):
    assert agree(a, b, kind)


@pytest.mark.parametrize("a,b,kind", [("11800", "11801", "amount"), (None, None, "text"), ("", "x", "text"), ("abc", "11", "amount")])
def test_agree_false(a, b, kind):
    assert not agree(a, b, kind)
