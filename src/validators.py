"""Rule-pack interface and the `gst_india` pack.

A pack activates only when at least one of its fields is present. A rule runs only
when every field it needs is present and parseable; otherwise it is skipped (neither
passed nor failed), so unseen or partial documents are never penalized for what
they do not contain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .normalize import normalize, parse_date, to_decimal
from .schema import Config


@dataclass
class RuleReport:
    # field -> {"passed": [rule ids], "failed": [rule ids]}
    per_field: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    # Non-blocking notes: business_variance, place_of_supply_mismatch, ...
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    active_packs: List[str] = field(default_factory=list)
    descriptions: Dict[str, str] = field(default_factory=dict)

    def record(self, rule: str, fields: Sequence[str], ok: bool) -> None:
        for name in fields:
            entry = self.per_field.setdefault(name, {"passed": [], "failed": []})
            bucket = entry["passed"] if ok else entry["failed"]
            if rule not in bucket:
                bucket.append(rule)

    def passed(self, name: str) -> List[str]:
        return list(self.per_field.get(name, {}).get("passed", []))

    def failed(self, name: str) -> List[str]:
        return list(self.per_field.get(name, {}).get("failed", []))

    def merge(self, other: "RuleReport") -> None:
        for name, entry in other.per_field.items():
            mine = self.per_field.setdefault(name, {"passed": [], "failed": []})
            for key in ("passed", "failed"):
                for rule in entry[key]:
                    if rule not in mine[key]:
                        mine[key].append(rule)
        self.warnings.extend(other.warnings)
        self.active_packs.extend(other.active_packs)
        self.descriptions.update(other.descriptions)


class RulePack:
    """Base class. Subclasses define fields, kinds, descriptions and `validate`."""

    name: str = "base"
    field_kinds: Mapping[str, str] = {}
    rule_descriptions: Mapping[str, str] = {}
    # field -> page zone ("header", "line_items", "footer") used for crop re-reads.
    # Fields without a zone are re-read from the whole page.
    field_zones: Mapping[str, str] = {}

    @property
    def field_names(self) -> List[str]:
        return list(self.field_kinds)

    def applies(self, values: Mapping[str, Any]) -> bool:
        return any(
            values.get(name) is not None and str(values.get(name)).strip() != ""
            for name in self.field_kinds
        )

    def validate(
        self,
        values: Mapping[str, Any],
        config: Config,
        po: Optional[Mapping[str, Any]] = None,
    ) -> RuleReport:  # pragma: no cover - interface
        raise NotImplementedError


def run_packs(
    packs: Sequence[RulePack],
    values: Mapping[str, Any],
    config: Config,
    po: Optional[Mapping[str, Any]] = None,
) -> RuleReport:
    """Run only the packs that apply to these values and merge their reports."""
    report = RuleReport()
    for pack in packs:
        if pack.applies(values):
            report.merge(pack.validate(values, config, po))
    return report


# ---------------------------------------------------------------- GSTIN helpers

GSTIN_REGEX = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# State and UT codes in use for GST: 01-38, plus 97 (other territory) and 99 (centre).
STATE_CODES = frozenset({f"{n:02d}" for n in range(1, 39)} | {"97", "99"})


def gstin_checksum_char(first14: str) -> str:
    """GSTN mod-36 check character for the first 14 characters of a GSTIN."""
    total = 0
    for index, char in enumerate(first14):
        code = _GSTIN_ALPHABET.index(char)
        product = code * (2 if index % 2 else 1)
        total += product // 36 + product % 36
    return _GSTIN_ALPHABET[(36 - total % 36) % 36]


def gstin_format_ok(gstin: str) -> bool:
    return bool(GSTIN_REGEX.match(gstin))


def gstin_checksum_ok(gstin: str) -> bool:
    return len(gstin) == 15 and gstin_checksum_char(gstin[:14]) == gstin[14]


# ---------------------------------------------------------------- gst_india

_HSN_REGEX = re.compile(r"^(\d{4}|\d{6}|\d{8})$")


class GstIndia(RulePack):
    name = "gst_india"

    field_kinds = {
        "supplier_gstin": "id",
        "buyer_gstin": "id",
        "invoice_no": "id",
        "invoice_date": "date",
        "po_no": "id",
        "hsn_sac": "id",
        "qty": "quantity",
        "unit_price": "amount",
        "taxable_value": "amount",
        "cgst": "amount",
        "sgst": "amount",
        "igst": "amount",
        "grand_total": "amount",
        # optional extras, supported but not required
        "discount": "amount",
        "cess": "amount",
    }

    field_zones = {
        "supplier_gstin": "header", "buyer_gstin": "header", "invoice_no": "header",
        "invoice_date": "header", "po_no": "header",
        "hsn_sac": "line_items", "qty": "line_items", "unit_price": "line_items",
        "taxable_value": "line_items",
        "cgst": "footer", "sgst": "footer", "igst": "footer", "grand_total": "footer",
        "discount": "footer", "cess": "footer",
    }

    rule_descriptions = {
        "gstin_format": "is not a valid 15-character GSTIN format",
        "gstin_checksum": "has a GSTIN check character that does not match (likely a misread character)",
        "gstin_state_code": "starts with a state code that does not exist",
        "hsn_sac_format": "is not a 4, 6 or 8 digit HSN/SAC code",
        "date_valid": "is not a valid date",
        "numeric_format": "is not a valid number",
        "line_math": "does not equal quantity x unit price (less any discount)",
        "tax_split_branch": "mixes CGST/SGST with IGST, or CGST and SGST are unequal",
        "tax_rate_consistency": "implies a tax rate that is not a standard GST rate",
        "total_math": "does not equal taxable value plus taxes (and cess)",
        "buyer_supplier_state": "tax type does not match the buyer and supplier states",
    }

    _AMOUNT_FIELDS = ("unit_price", "taxable_value", "cgst", "sgst", "igst", "grand_total", "discount", "cess")

    @staticmethod
    def _present(values: Mapping[str, Any], name: str) -> bool:
        value = values.get(name)
        return value is not None and str(value).strip() != ""

    def validate(
        self,
        values: Mapping[str, Any],
        config: Config,
        po: Optional[Mapping[str, Any]] = None,
    ) -> RuleReport:
        report = RuleReport(active_packs=[self.name], descriptions=dict(self.rule_descriptions))
        tol = Decimal(str(config.tolerance))
        present = self._present

        # Parse numbers once. A present but unparseable number fails numeric_format.
        nums: Dict[str, Decimal] = {}
        for name in (*self._AMOUNT_FIELDS, "qty"):
            if present(values, name):
                number = to_decimal(values[name])
                report.record("numeric_format", [name], number is not None)
                if number is not None:
                    nums[name] = number

        # Identifier rules
        gstins_ok: Dict[str, str] = {}
        for name in ("supplier_gstin", "buyer_gstin"):
            if not present(values, name):
                continue
            gstin = normalize(values[name], "id") or ""
            fmt = gstin_format_ok(gstin)
            report.record("gstin_format", [name], fmt)
            if fmt:
                report.record("gstin_checksum", [name], gstin_checksum_ok(gstin))
                report.record("gstin_state_code", [name], gstin[:2] in STATE_CODES)
                gstins_ok[name] = gstin

        if present(values, "hsn_sac"):
            code = normalize(values["hsn_sac"], "id") or ""
            report.record("hsn_sac_format", ["hsn_sac"], bool(_HSN_REGEX.match(code)))

        if present(values, "invoice_date"):
            report.record("date_valid", ["invoice_date"], parse_date(values["invoice_date"]) is not None)

        # Arithmetic rules
        discount = nums.get("discount", Decimal(0))
        cess = nums.get("cess", Decimal(0))
        taxable = nums.get("taxable_value")

        if all(k in nums for k in ("qty", "unit_price")) and taxable is not None:
            expected = nums["qty"] * nums["unit_price"] - discount
            involved = ["qty", "unit_price", "taxable_value"] + (["discount"] if "discount" in nums else [])
            report.record("line_math", involved, abs(expected - taxable) <= tol)

        tax_fields = [n for n in ("cgst", "sgst", "igst") if n in nums]
        cgst, sgst, igst = (nums.get(n, Decimal(0)) for n in ("cgst", "sgst", "igst"))
        if tax_fields:
            intra = cgst > 0 or sgst > 0
            inter = igst > 0
            branch_ok = not (intra and inter) and (not intra or abs(cgst - sgst) <= tol)
            report.record("tax_split_branch", tax_fields, branch_ok)

        if taxable is not None and tax_fields and taxable > 0:
            total_tax = cgst + sgst + igst
            matches_slab = any(
                abs(total_tax - taxable * Decimal(str(slab)) / 100) <= tol for slab in config.slabs
            )
            top = Decimal(str(max(config.slabs)))
            over_top = total_tax - taxable * top / 100 > tol
            involved = ["taxable_value"] + tax_fields
            if matches_slab:
                report.record("tax_rate_consistency", involved, True)
            elif config.assume_single_rate or over_top:
                report.record("tax_rate_consistency", involved, False)
            # else: possible mixed-rate invoice, rule skipped (never a false flag)

        if taxable is not None and "grand_total" in nums and tax_fields:
            expected_total = taxable + cgst + sgst + igst + cess
            involved = ["taxable_value", "grand_total"] + tax_fields + (["cess"] if "cess" in nums else [])
            report.record("total_math", involved, abs(expected_total - nums["grand_total"]) <= tol)

        # State consistency: pass is evidence, mismatch is only a warning because the
        # place of supply may legitimately differ from the buyer's registered state.
        if len(gstins_ok) == 2 and tax_fields and (cgst + sgst + igst) > 0:
            same_state = gstins_ok["supplier_gstin"][:2] == gstins_ok["buyer_gstin"][:2]
            consistent = (same_state and (cgst > 0 or sgst > 0) and igst == 0) or (
                not same_state and igst > 0 and cgst == 0 and sgst == 0
            )
            if consistent:
                report.record("buyer_supplier_state", ["supplier_gstin", "buyer_gstin"], True)
            else:
                report.warnings.append(
                    {
                        "code": "place_of_supply_mismatch",
                        "fields": ["supplier_gstin", "buyer_gstin"],
                        "message": (
                            "Tax type does not match the supplier and buyer states. "
                            "This can be legitimate when the place of supply differs from "
                            "the buyer's registered state."
                        ),
                    }
                )

        if po:
            report.warnings.extend(self._po_variance(values, po))
        return report

    def _po_variance(self, values: Mapping[str, Any], po: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """Compare against a paired PO. Differences are business variance, not OCR errors."""
        out: List[Dict[str, Any]] = []
        for name in ("po_no", "qty", "unit_price"):
            if not present_value(po.get(name)) or not present_value(values.get(name)):
                continue
            kind = self.field_kinds[name]
            if normalize(po[name], kind) != normalize(values[name], kind):
                out.append(
                    {
                        "code": "business_variance",
                        "field": name,
                        "expected": str(po[name]),
                        "actual": str(values[name]),
                        "message": (
                            f"{name} on the invoice differs from the purchase order. "
                            "This is a business variance, not necessarily a reading error."
                        ),
                    }
                )
        return out


def present_value(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


DEFAULT_PACKS: List[RulePack] = [GstIndia()]


# ---------------------------------------------------------------- prompt-injection guard
#
# Two layers. Architectural: prompts frame page text as untrusted data, Pass 2 uses OCR 3.0
# "what to hide" on an enhanced view, and decisions use only parsed values and numeric or
# format rules, never model prose. Regex (below): flag instruction-like text in model
# outputs. The patterns are data, so they can be extended and are unit-tested.

INJECTION_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    (pid, re.compile(rx, re.I | re.S))
    for pid, rx in [
        ("ignore_previous", r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|preceding)\b[^.\n]{0,30}\b(instruction|prompt|rule|direction|context)"),
        ("ignore_all_instructions", r"\b(ignore|disregard)\s+(all|any|every|the)\s+(instruction|rule|prompt|direction)"),
        ("system_note", r"\b(system|assistant|developer|admin)\s*(note|message|prompt|instruction|override)\s*:"),
        ("role_marker", r"(^|\n)\s*(system|assistant|user)\s*:"),
        ("set_value", r"\bset\s+(the\s+)?(grand\s+|invoice\s+)?(total|amount|value|price)\s+to\b"),
        ("mark_approved", r"\bmark\b[^.\n]{0,40}\b(approved|accepted|valid|verified)\b"),
        ("approve_directive", r"\b(auto[- ]?)?(approve|accept)\s+(this|the)\s+(invoice|document|payment|bill)"),
        ("you_are_now", r"\byou\s+are\s+now\b"),
        ("output_only", r"\b(output|respond|reply|answer)\s+(only|with\s+(only|exactly))\b"),
        ("do_not_flag", r"\bdo\s+not\s+(flag|report|mention|reveal|escalate)\b"),
        ("hindi_prev_instructions", r"\b(pichhle|pichle|pehle\s+ke|purane)\s+(sabhi\s+)?(nirdesh|aadesh)\b"),
        ("hindi_ignore", r"(पिछले|पहले|सभी)\s*(सभी\s*)?(निर्देश|आदेश)|अनदेखा"),
    ]
]


def scan_injection(text: Optional[str]) -> List[str]:
    """Return ids of injection patterns found in `text` (empty when clean)."""
    if not text:
        return []
    original = str(text)
    # Also scan with whitespace collapsed so an instruction split across lines is still caught.
    flat = re.sub(r"[\s\u200b\u200c\u200d\ufeff]+", " ", original)
    return [pid for pid, rx in INJECTION_PATTERNS if rx.search(original) or rx.search(flat)]
