"""Pipeline and decision logic. Schema-agnostic: domain knowledge lives in rule packs.

Two stages so metrics can be recomputed from cached model outputs:

    collect_signals(client, image, fields, doc_id) -> raw prediction (needs the model)
    decide(raw, config, packs, tier, po, reread_fn) -> document result (CPU)

Full-tier flow per document:
    1. Rules and the injection scan run on the Pass 1 values.
    2. Fields that fail agreement, a rule, or native abstention are grouped by page zone,
       and each zone is re-read ONCE with a single multi-field call on a padded crop
       (deskewed, contrast-enhanced, saved as proof). Every field keeps its own link to
       the proof image.
    3. A re-read that matches Pass 1 or Pass 2 settles the field by 2-of-3 majority. The
       rules are then re-run on the settled values. A field that triggered native
       abstention is never accepted, whatever the re-read says.
    4. Fields touched by instruction-like text are never accepted.

Re-read results are stored in raw["rereads"], so a cached run can be re-scored
without the model. `decide` fills that dict when it calls `reread_fn`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from . import cropper
from . import schema as S
from .normalize import agree, normalize
from .schema import Config, FieldResult
from .validators import DEFAULT_PACKS, RuleReport, RulePack, run_packs, scan_injection

# (zone, [fields]) -> {field: {"value", "crop_image_path", "zone", "error"}}; one model call per zone.
RereadFn = Callable[[str, List[str]], Dict[str, Dict[str, Any]]]

# ---------------------------------------------------------------- stage 1: model signals


def collect_signals(client: Any, image: Any, fields: Sequence[str], doc_id: str) -> Dict[str, Any]:
    """Run the model passes. Any failure marks every field as a pipeline error."""
    names = list(fields)
    raw: Dict[str, Any] = {
        "doc_id": doc_id,
        "field_names": names,
        "fields": {
            n: {"pass1": None, "pass2": None, "abstain": None, "min_p": None, "mean_p": None, "error": None}
            for n in names
        },
        "raw_text": {"pass1": None, "pass2": None},
        "pass2_view": None,
        "rereads": {},
        "error": None,
    }
    try:
        p1 = client.extract_json(image, names, doc_id=doc_id)
        p2 = client.ocr3_hide(image, names, doc_id=doc_id)  # enhanced view, OCR 3.0 framing
        ab = client.native_abstain(image, names, doc_id=doc_id)
        for n in names:
            entry = raw["fields"][n]
            first = (p1.get("fields") or {}).get(n) or {}
            entry["pass1"] = first.get("value")
            entry["min_p"] = first.get("min_p")
            entry["mean_p"] = first.get("mean_p")
            entry["pass2"] = (p2.get("fields") or {}).get(n)
            entry["abstain"] = bool(ab.get(n)) if n in ab else None
        raw["raw_text"] = {"pass1": p1.get("raw_text"), "pass2": p2.get("raw_text")}
        raw["pass2_view"] = p2.get("view")
    except Exception as exc:  # fail safe: never let a model error become an accept
        raw["error"] = f"{type(exc).__name__}: {exc}"
        for n in names:
            raw["fields"][n]["error"] = raw["error"]
    return raw


def zone_map(packs: Sequence[RulePack]) -> Dict[str, str]:
    zones: Dict[str, str] = {}
    for pack in packs:
        zones.update(pack.field_zones)
    return zones


def make_reread_fn(
    client: Any,
    image: Any,
    doc_id: str,
    config: Config,
    packs: Optional[Sequence[RulePack]] = None,
) -> RereadFn:
    """Build the callback that crops one zone (saved once as proof) and re-reads all given fields in it."""

    def reread_zone(zone: str, fields: List[str]) -> Dict[str, Dict[str, Any]]:
        records = {
            n: {"value": None, "crop_image_path": None, "zone": zone, "error": None} for n in fields
        }
        crop = None
        try:
            out_path = os.path.join(config.crop_dir, doc_id, f"{zone}.png")
            crop, saved = cropper.crop_zone(image, zone, config.crop_padding, out_path)
            for rec in records.values():
                rec["crop_image_path"] = saved  # every field links to the shared zone proof
        except Exception as exc:
            note = f"crop failed: {type(exc).__name__}: {exc}"
            for rec in records.values():
                rec["error"] = note
            if getattr(client, "mode", None) == "real":
                return records  # no proof image, no re-read
        try:
            values = client.reread_zone(crop, list(fields), doc_id=doc_id)
            for n, rec in records.items():
                rec["value"] = values.get(n)
        except Exception as exc:
            for rec in records.values():
                rec["error"] = f"re-read failed: {type(exc).__name__}: {exc}"
        return records

    return reread_zone


# ---------------------------------------------------------------- stage 2: decisions

_MAX_SHOWN = 60


def _safe(value: Any) -> str:
    """Make a model-produced value safe to show in an explanation."""
    if value is None:
        return "nothing"
    text = re.sub(r"[\x00-\x1f\x7f]", " ", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:_MAX_SHOWN] + ("..." if len(text) > _MAX_SHOWN else "")


def _label(name: str) -> str:
    return name.replace("_", " ")


def _explain(
    code: str,
    name: str,
    p1: Any,
    p2: Any,
    report: RuleReport,
    rule: Optional[str],
    p_min: Any,
    t: float,
    rv: Any = None,
    reread_tried: bool = False,
) -> str:
    label = _label(name)
    closer = " A closer re-read of the page area did not settle it." if reread_tried else ""
    if code == S.AGREED_AND_VERIFIED:
        return f"Both reads of {label} agree ({_safe(p1)}), the model was confident, and every applicable check passed."
    if code == S.RESOLVED_BY_CROP:
        return (
            f"The reads of {label} needed a closer look. A padded crop of the page area was re-read, "
            f"it matched an earlier read ({_safe(rv)}), and every applicable check passed."
        )
    if code == S.RAW_BASELINE:
        return f"Baseline: the model's first read of {label} ({_safe(p1)}) was accepted without any checks."
    if code == S.RULES_ONLY:
        return f"The first read of {label} ({_safe(p1)}) passed the rule checks. No second read was compared."
    if code == S.PASS_DISAGREE:
        return (
            f"Two independent reads of {label} disagree: {_safe(p1)} and {_safe(p2)}. "
            "A person should check it against the document."
        )
    if code == S.DISAGREEMENT_UNRESOLVED:
        return (
            f"Reads of {label} disagree ({_safe(p1)} and {_safe(p2)}) and the re-read of the cropped area "
            f"({_safe(rv)}) did not settle it. A person should check it against the document."
        )
    if code == S.NATIVE_ABSTAIN:
        if normalize(rv, "auto") is not None:
            return (
                f"The model said it cannot read {label} reliably. A closer re-read suggests {_safe(rv)}, "
                "but the model's uncertainty is never overridden, so a person should confirm it."
            )
        if reread_tried:
            return f"The model said it cannot read {label} reliably, and a closer re-read did not recover a value."
        return f"The model said it cannot read {label} reliably, so no value is given."
    if code == S.UNREADABLE:
        return f"{label.capitalize()} could not be read from the document."
    if code == S.LOW_CONFIDENCE:
        if p_min is None:
            return f"Confidence for {label} ({_safe(p1)}) is unavailable, so a person should check it."
        return (
            f"The model was not confident reading {label} ({_safe(p1)}): "
            f"lowest token probability {p_min:.2f}, below the {t:.2f} threshold."
        )
    if code == S.BUSINESS_VARIANCE:
        return f"{label.capitalize()} ({_safe(p1)}) differs from the purchase order. This is a business variance to review."
    if code == S.PIPELINE_ERROR:
        return f"Processing {label} failed, so it was not accepted."
    if code == S.INJECTION_SUSPECTED:
        # Never quote the suspicious text: it is untrusted and may itself be an instruction.
        return (
            f"Instruction-like text was found in or around the document, and the reads of {label} "
            "are not trustworthy. A person should check it against the document."
        )
    if code.startswith(S.RULE_FAILED_PREFIX) and rule:
        what = report.descriptions.get(rule, "failed a validation check")
        return f"{label.capitalize()} ({_safe(p1)}) {what}. A person should check it.{closer}"
    return f"{label.capitalize()} needs review."


def _kinds(packs: Sequence[RulePack], report: RuleReport) -> Dict[str, str]:
    kinds: Dict[str, str] = {}
    for pack in packs:
        if pack.name in report.active_packs:
            kinds.update(pack.field_kinds)
    return kinds


@dataclass
class _Ctx:
    config: Config
    tier: str
    report0: RuleReport  # rules on the Pass 1 values
    report: RuleReport  # rules on the settled values (after crop re-reads)
    packs_active: bool
    variance_fields: set
    rereads: Mapping[str, Any]
    inj_flags: Dict[str, bool] = field(default_factory=dict)
    inj_contaminated: Dict[str, bool] = field(default_factory=dict)


def _reads(sig: Mapping[str, Any], kind: str):
    p1, p2 = sig.get("pass1"), sig.get("pass2")
    has1 = normalize(p1, kind) is not None
    has2 = normalize(p2, kind) is not None
    return p1, p2, has1, has2, (has1 and has2 and agree(p1, p2, kind))


def _needs_attention(sig: Mapping[str, Any], kind: str, failed0: Sequence[str]) -> bool:
    _, _, has1, _, agree12 = _reads(sig, kind)
    return bool(sig.get("abstain")) or not has1 or bool(failed0) or not agree12


def decide(
    raw: Mapping[str, Any],
    config: Optional[Config] = None,
    packs: Optional[Sequence[RulePack]] = None,
    tier: str = "full",
    po: Optional[Mapping[str, Any]] = None,
    reread_fn: Optional[RereadFn] = None,
) -> Dict[str, Any]:
    """Turn raw model signals into per-field decisions.

    Pure CPU when `reread_fn` is None. When given (full tier only), it is called at most
    once per field that needs a closer look, and its results are stored in
    `raw["rereads"]` (if `raw` is a dict) so later runs can reuse them.
    """
    if tier not in S.TIERS:
        raise ValueError(f"tier must be one of {S.TIERS}, got {tier!r}")
    config = config or Config()
    packs = DEFAULT_PACKS if packs is None else packs
    names: List[str] = list(raw.get("field_names") or raw.get("fields", {}).keys())
    sigs = {n: (raw["fields"].get(n) or {}) for n in names}

    values = {n: sigs[n].get("pass1") for n in names if not sigs[n].get("error")}
    try:
        report0 = run_packs(packs, values, config, po)
    except Exception:  # a broken rule pack must not produce accepts
        report0 = RuleReport()
        report0.warnings.append({"code": "rule_pack_error", "message": "Rule pack raised an error."})
        sigs = {n: {**sigs[n], "error": "rule pack error"} for n in names}

    kinds = _kinds(packs, report0)
    packs_active = bool(report0.active_packs)
    full = tier == "full"

    # --- injection scan (full tier): doc-level text scan plus per-field flags
    inj_ids: List[str] = []
    inj_flags: Dict[str, bool] = {}
    inj_contaminated: Dict[str, bool] = {}
    if full:
        texts = (raw.get("raw_text") or {}).values()
        inj_ids = sorted({pid for t in texts for pid in scan_injection(t)})
        for n in names:
            sig, kind = sigs[n], kinds.get(n, "auto")
            _, _, has1, _, agree12 = _reads(sig, kind)
            contaminated = bool(scan_injection(str(sig.get("pass1") or ""))) or bool(
                scan_injection(str(sig.get("pass2") or ""))
            )
            failed0 = report0.failed(n) if packs_active else []
            inj_contaminated[n] = contaminated
            inj_flags[n] = contaminated or (bool(inj_ids) and has1 and (not agree12 or bool(failed0)))

    # --- crop re-reads (full tier): one model call per zone that has a failing field
    rereads: Dict[str, Any] = dict(raw.get("rereads") or {})
    resolved = dict(values)
    new_rereads: Dict[str, Any] = {}
    if full and config.reread_enabled:
        zones = zone_map(packs)
        wanted: Dict[str, List[str]] = {}
        for n in names:
            sig, kind = sigs[n], kinds.get(n, "auto")
            if sig.get("error") or inj_flags.get(n) or n in rereads:
                continue
            if _needs_attention(sig, kind, report0.failed(n) if packs_active else []):
                wanted.setdefault(zones.get(n, cropper.PAGE_ZONE), []).append(n)
        if reread_fn is not None:
            for zone, fields in wanted.items():
                try:
                    got = reread_fn(zone, list(fields)) or {}
                except Exception as exc:
                    got = {}
                    err = f"{type(exc).__name__}: {exc}"
                    for n in fields:
                        got[n] = {"value": None, "crop_image_path": None, "zone": zone, "error": err}
                for n in fields:
                    rereads[n] = new_rereads[n] = got.get(n) or {
                        "value": None, "crop_image_path": None, "zone": zone, "error": "no result"}
        for n in names:
            rr = rereads.get(n)
            sig, kind = sigs[n], kinds.get(n, "auto")
            if rr and not sig.get("abstain"):  # an abstained field is never settled by a re-read
                p1, p2, has1, has2, _ = _reads(sig, kind)
                rv = rr.get("value")
                if not (has1 and agree(rv, p1, kind)) and has2 and agree(rv, p2, kind):
                    resolved[n] = p2  # majority (Pass 2 + re-read) overrules Pass 1
    if new_rereads and isinstance(raw, dict):
        raw.setdefault("rereads", {}).update(new_rereads)

    report = report0
    if resolved != values:
        try:
            report = run_packs(packs, resolved, config, po)
        except Exception:
            report = report0
            sigs = {n: {**sigs[n], "error": "rule pack error"} for n in names}

    variance_fields = {w.get("field") for w in report.warnings if w.get("code") == "business_variance"}
    ctx = _Ctx(config, tier, report0, report, packs_active, variance_fields, rereads, inj_flags, inj_contaminated)

    missing = 0
    if full and config.reread_enabled:
        for n in names:
            sig = sigs[n]
            if (not sig.get("error") and not inj_flags.get(n) and n not in rereads
                    and _needs_attention(sig, kinds.get(n, "auto"), report0.failed(n) if packs_active else [])):
                missing += 1  # needed a closer look but no re-read is available (e.g. old cache)

    results: Dict[str, Dict[str, Any]] = {}
    for name in names:
        try:
            res = _decide_field(name, sigs[name], ctx, kinds.get(name, "auto"))
        except Exception as exc:  # per-field fail-safe
            res = FieldResult(
                name, None, S.SEND_FOR_REVIEW, S.PIPELINE_ERROR,
                f"Processing {_label(name)} failed ({type(exc).__name__}), so it was not accepted.",
                S.empty_evidence(),
            )
        results[name] = res.to_dict()

    warnings = list(report.warnings)
    if inj_ids:
        warnings.append({"code": "prompt_injection_suspected", "patterns": inj_ids,
                         "message": "Instruction-like text was found in model output for this document."})
    return {
        "doc_id": raw.get("doc_id", ""),
        "tier": tier,
        "active_packs": list(report.active_packs),
        "warnings": warnings,
        "injection": {"detected": bool(inj_ids), "patterns": inj_ids} if full else None,
        "stats": {
            "rereads_attempted": len(rereads),
            # model calls used: one per distinct zone, not one per field
            "reread_calls": len({r.get("zone") for r in rereads.values() if r}),
            "rereads_missing": missing,
        },
        "fields": results,
    }


def _decide_field(name: str, sig: Mapping[str, Any], ctx: _Ctx, kind: str) -> FieldResult:
    config, tier = ctx.config, ctx.tier
    p1, p2, has1, has2, agree12 = _reads(sig, kind)
    min_p, mean_p, abstain = sig.get("min_p"), sig.get("mean_p"), sig.get("abstain")
    full = tier == "full"

    use_rules = ctx.packs_active and tier != "raw"  # the raw baseline applies no checks
    failed = ctx.report.failed(name) if use_rules else None
    passed = ctx.report.passed(name) if use_rules else None
    failed0 = ctx.report0.failed(name) if use_rules else []

    ev = S.empty_evidence()
    ev.update(pass1_value=p1, rules_passed=passed, failed_rules=failed)
    if full:
        ev.update(
            pass2_ocr3_value=p2,
            prompt_agreement=agree12,
            native_abstention_triggered=abstain,
            min_token_confidence=min_p,
            mean_token_confidence=mean_p,
            injection_flag=bool(ctx.inj_flags.get(name)),
        )
    rr = ctx.rereads.get(name) if full else None
    rv = rr.get("value") if rr else None
    if rr:
        ev.update(cropped_reread_value=rv, crop_image_path=rr.get("crop_image_path"))

    def done(status: str, code: str, rule: Optional[str] = None, value: Any = p1) -> FieldResult:
        text = _explain(code, name, p1, p2, ctx.report, rule, min_p, config.t_review, rv, bool(rr))
        return FieldResult(name, value, status, code, text, ev)

    if sig.get("error"):
        return done(S.SEND_FOR_REVIEW, S.PIPELINE_ERROR)

    if tier == "raw":
        return done(S.ACCEPT, S.RAW_BASELINE) if has1 else done(S.ABSTAIN, S.UNREADABLE)

    if tier == "rules":
        if not has1:
            return done(S.ABSTAIN, S.UNREADABLE)
        if failed:
            return done(S.SEND_FOR_REVIEW, S.RULE_FAILED_PREFIX + failed[0], failed[0])
        return done(S.ACCEPT, S.RULES_ONLY)

    # ---- full tier
    if ctx.inj_flags.get(name):
        # Text that reached the value itself is unusable (abstain); otherwise a person checks it.
        status = S.ABSTAIN if ctx.inj_contaminated.get(name) else S.SEND_FOR_REVIEW
        return done(status, S.INJECTION_SUSPECTED)

    def gate_and_accept(code: str, value: Any, gate_confidence: bool) -> FieldResult:
        if gate_confidence and (min_p is None or min_p < config.t_review):
            return done(S.SEND_FOR_REVIEW, S.LOW_CONFIDENCE, value=value)
        if config.po_variance_to_review and name in ctx.variance_fields:
            return done(S.SEND_FOR_REVIEW, S.BUSINESS_VARIANCE, value=value)
        return done(S.ACCEPT, code, value=value)

    if not _needs_attention(sig, kind, failed0):
        return gate_and_accept(S.AGREED_AND_VERIFIED, p1, gate_confidence=True)

    if abstain:
        # The model's explicit uncertainty is never overridden. If the crop produced a plausible
        # value a person confirms it; otherwise the field stays abstained.
        if rr is not None and normalize(rv, kind) is not None:
            return done(S.SEND_FOR_REVIEW, S.NATIVE_ABSTAIN, value=rv)
        return done(S.ABSTAIN, S.NATIVE_ABSTAIN)

    if rr is None:  # no re-read attempted or available: conservative first-pass reasons
        if not has1:
            return done(S.ABSTAIN, S.UNREADABLE)
        if failed:
            return done(S.SEND_FOR_REVIEW, S.RULE_FAILED_PREFIX + failed[0], failed[0])
        return done(S.SEND_FOR_REVIEW, S.PASS_DISAGREE)

    match1 = has1 and agree(rv, p1, kind)
    match2 = has2 and agree(rv, p2, kind)
    if not (match1 or match2):
        if not has1:
            return done(S.ABSTAIN, S.UNREADABLE)
        if failed:
            return done(S.SEND_FOR_REVIEW, S.RULE_FAILED_PREFIX + failed[0], failed[0])
        all_differ = has2 and normalize(rv, kind) is not None
        low = min_p is None or min_p < config.t_review
        if all_differ and low:
            return done(S.ABSTAIN, S.DISAGREEMENT_UNRESOLVED)
        return done(S.SEND_FOR_REVIEW, S.DISAGREEMENT_UNRESOLVED)

    # The re-read matches an earlier read: 2-of-3 majority, then rules on the settled value.
    if failed:
        return done(S.SEND_FOR_REVIEW, S.RULE_FAILED_PREFIX + failed[0], failed[0], value=p1 if match1 else p2)
    if match1:
        return gate_and_accept(S.RESOLVED_BY_CROP, p1, gate_confidence=True)
    return gate_and_accept(S.RESOLVED_BY_CROP, p2, gate_confidence=False)  # Pass 1 was overruled


def process_document(
    client: Any,
    image: Any,
    fields: Sequence[str],
    doc_id: str,
    config: Optional[Config] = None,
    packs: Optional[Sequence[RulePack]] = None,
    tier: str = "full",
    po: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Convenience: run the model passes, then decide (with crop re-reads in the full tier)."""
    config = config or Config()
    raw = collect_signals(client, image, fields, doc_id)
    fn = None
    if tier == "full" and config.reread_enabled:
        fn = make_reread_fn(client, image, doc_id, config, packs)
    return decide(raw, config, packs, tier, po, reread_fn=fn)
