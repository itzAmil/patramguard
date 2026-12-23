"""Result types, reason codes and configuration shared across PatramGuard."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

ACCEPT = "accept"
SEND_FOR_REVIEW = "send_for_review"
ABSTAIN = "abstain"
STATUSES = (ACCEPT, SEND_FOR_REVIEW, ABSTAIN)

TIERS = ("raw", "rules", "full")

# Stable reason codes. RULE_FAILED_<rule_id> codes are generated dynamically.
AGREED_AND_VERIFIED = "AGREED_AND_VERIFIED"
RAW_BASELINE = "RAW_BASELINE"
RULES_ONLY = "RULES_ONLY"
PASS_DISAGREE = "PASS_DISAGREE"
NATIVE_ABSTAIN = "NATIVE_ABSTAIN"
UNREADABLE = "UNREADABLE"
LOW_CONFIDENCE = "LOW_CONFIDENCE"
BUSINESS_VARIANCE = "BUSINESS_VARIANCE"
PIPELINE_ERROR = "PIPELINE_ERROR"
RESOLVED_BY_CROP = "RESOLVED_BY_CROP"
DISAGREEMENT_UNRESOLVED = "DISAGREEMENT_UNRESOLVED"
INJECTION_SUSPECTED = "INJECTION_SUSPECTED"
RULE_FAILED_PREFIX = "RULE_FAILED_"

STATIC_REASON_CODES = frozenset(
    {
        AGREED_AND_VERIFIED,
        RAW_BASELINE,
        RULES_ONLY,
        PASS_DISAGREE,
        NATIVE_ABSTAIN,
        UNREADABLE,
        LOW_CONFIDENCE,
        BUSINESS_VARIANCE,
        PIPELINE_ERROR,
        RESOLVED_BY_CROP,
        DISAGREEMENT_UNRESOLVED,
        INJECTION_SUSPECTED,
    }
)


def is_valid_reason_code(code: str) -> bool:
    return code in STATIC_REASON_CODES or (
        code.startswith(RULE_FAILED_PREFIX) and len(code) > len(RULE_FAILED_PREFIX)
    )


# Every key must be present in every evidence block; non-applicable values are None.
EVIDENCE_KEYS = (
    "pass1_value",
    "pass2_ocr3_value",
    "prompt_agreement",
    "native_abstention_triggered",
    "min_token_confidence",
    "mean_token_confidence",
    "rules_passed",
    "failed_rules",
    "cropped_reread_value",
    "crop_image_path",
    "injection_flag",
)


def empty_evidence() -> Dict[str, Any]:
    return {key: None for key in EVIDENCE_KEYS}


TOLERANCE_MIN = 1.0
TOLERANCE_MAX = 2.0

DEFAULT_SLABS: Tuple[float, ...] = (0.0, 0.25, 3.0, 5.0, 12.0, 18.0, 28.0)


@dataclass
class Config:
    """Tunable settings. Thresholds are only ever tuned on the calibration split."""

    tolerance: float = 1.0  # rupees, allowed range 1.0 to 2.0
    t_review: float = 0.80  # min token probability below this -> send_for_review
    slabs: Tuple[float, ...] = DEFAULT_SLABS
    assume_single_rate: bool = False
    po_variance_to_review: bool = False
    reread_enabled: bool = True  # one padded zone crop re-read per field that fails a check
    crop_padding: float = 0.03  # fraction of page height added above and below a zone
    crop_dir: str = "artifacts/crops"  # where proof crops are saved

    def __post_init__(self) -> None:
        if not (TOLERANCE_MIN <= self.tolerance <= TOLERANCE_MAX):
            raise ValueError(
                f"tolerance must be between {TOLERANCE_MIN} and {TOLERANCE_MAX} rupees, "
                f"got {self.tolerance}"
            )
        if not (0.0 <= self.t_review <= 1.0):
            raise ValueError(f"t_review must be within [0, 1], got {self.t_review}")
        if not (0.0 <= self.crop_padding <= 0.2):
            raise ValueError(f"crop_padding must be within [0, 0.2], got {self.crop_padding}")

    @classmethod
    def from_file(cls, path: str) -> "Config":
        """Load frozen thresholds (for example calibration.json)."""
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        data = data.get("config", data)
        allowed = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "slabs" in allowed:
            allowed["slabs"] = tuple(allowed["slabs"])
        return cls(**allowed)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["slabs"] = list(self.slabs)
        return out


@dataclass
class FieldResult:
    field: str
    value: Optional[str]
    status: str
    reason_code: str
    explanation: str
    evidence: Dict[str, Any] = field(default_factory=empty_evidence)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "status": self.status,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
            "evidence": self.evidence,
        }


OUTPUT_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "PatramGuard document result",
    "type": "object",
    "required": ["doc_id", "tier", "fields", "warnings", "active_packs"],
    "properties": {
        "doc_id": {"type": "string"},
        "tier": {"enum": list(TIERS)},
        "active_packs": {"type": "array", "items": {"type": "string"}},
        "warnings": {"type": "array", "items": {"type": "object"}},
        # Document-level injection scan (full tier only): {"detected": bool, "patterns": [ids]}
        "injection": {"type": ["object", "null"]},
        "fields": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "required": ["field", "value", "status", "reason_code", "explanation", "evidence"],
                "properties": {
                    "status": {"enum": list(STATUSES)},
                    "reason_code": {"type": "string"},
                    "explanation": {"type": "string", "minLength": 1},
                    "evidence": {
                        "type": "object",
                        "required": list(EVIDENCE_KEYS),
                        "additionalProperties": False,
                    },
                },
            },
        },
    },
}


def validate_result(result: Dict[str, Any]) -> List[str]:
    """Dependency-free structural check against OUTPUT_SCHEMA. Returns a list of problems."""
    problems: List[str] = []
    for key in OUTPUT_SCHEMA["required"]:
        if key not in result:
            problems.append(f"missing top-level key: {key}")
    if result.get("tier") not in TIERS:
        problems.append(f"invalid tier: {result.get('tier')!r}")
    for name, res in (result.get("fields") or {}).items():
        for key in ("field", "value", "status", "reason_code", "explanation", "evidence"):
            if key not in res:
                problems.append(f"{name}: missing {key}")
        if res.get("status") not in STATUSES:
            problems.append(f"{name}: invalid status {res.get('status')!r}")
        if not is_valid_reason_code(str(res.get("reason_code"))):
            problems.append(f"{name}: invalid reason_code {res.get('reason_code')!r}")
        if not res.get("explanation"):
            problems.append(f"{name}: empty explanation")
        evidence = res.get("evidence") or {}
        if set(evidence) != set(EVIDENCE_KEYS):
            problems.append(f"{name}: evidence keys differ from the required set")
    try:
        json.dumps(result)
    except (TypeError, ValueError) as exc:
        problems.append(f"result is not JSON serializable: {exc}")
    return problems
