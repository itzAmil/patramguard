"""Reproducible evaluation of PatramGuard on the synthetic stress suite.

Three tiers are compared on the same raw model outputs:
    raw   : Patram's first read, accepted as is (baseline)
    rules : Patram + GST rules only
    full  : full PatramGuard (multi-view agreement, crop re-read, injection guard,
            abstention, confidence, rules)

Examples:
    python eval.py --dataset suite --split dev --mode mock --fast
    python eval.py --dataset suite --split dev --mode real --cache-preds preds_dev.json   # Kaggle GPU
    python eval.py --dataset suite --split dev --from-cache preds_dev.json --plots-dir plots

Only raw model outputs (including crop re-read results) are cached. Routing and metrics
are recomputed every run, so thresholds and rules can change without rerunning the model.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from src import prompts
from src.normalize import agree
from src.patram_client import MODEL_ID, PatramClient, mock_fault_policy
from src.router import collect_signals, decide, make_reread_fn
from src.schema import ABSTAIN, ACCEPT, SEND_FOR_REVIEW, TIERS, Config
from src.validators import DEFAULT_PACKS
from stress_gen.generate_suite import FIELDS, load_manifest

CACHE_VERSION = 3
PIPELINE_TAG = "p1-multiview-zone-batch-injection"
FAST_PER_CONDITION = 3
CURVE_GRID = [i / 20 for i in range(21)]

FIELD_KINDS: Dict[str, str] = {}
for _pack in DEFAULT_PACKS:
    FIELD_KINDS.update(_pack.field_kinds)


class EvalError(Exception):
    """A user-facing problem (bad flags, stale cache). Reported without a traceback."""


# ------------------------------------------------------------------ cache


def settings_hash(config: Optional[Config] = None, dtype: str = "float16") -> str:
    """Identifies everything that changes raw model outputs: prompts, model, dtype, crops."""
    config = config or Config()
    blob = "|".join(
        [str(CACHE_VERSION), PIPELINE_TAG, MODEL_ID, dtype, f"pad={config.crop_padding}", prompts.templates_fingerprint_text()]
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def save_cache(path: str, preds: Dict[str, Any], meta: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"meta": meta, "preds": preds}, handle, indent=1, sort_keys=True)


def load_cache(path: str, config: Optional[Config] = None) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            cache = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalError(f"cannot read cache {path!r}: {exc}") from exc
    if not isinstance(cache, dict) or "meta" not in cache or "preds" not in cache:
        raise EvalError(f"{path!r} is not a PatramGuard prediction cache")
    expected = settings_hash(config)
    if cache["meta"].get("settings_hash") != expected:
        raise EvalError(
            "cache was produced with different prompts, model, dtype, pipeline version or crop padding "
            f"(cache {cache['meta'].get('settings_hash')}, current {expected}). "
            "Regenerate it with --cache-preds."
        )
    return cache


# ------------------------------------------------------------------ data


def select_docs(docs: List[Dict[str, Any]], fast: bool) -> List[Dict[str, Any]]:
    docs = sorted(docs, key=lambda d: d["doc_id"])
    if not fast:
        return docs
    taken: Dict[str, int] = defaultdict(int)
    chosen = []
    for doc in docs:
        if taken[doc["condition"]] < FAST_PER_CONDITION:
            taken[doc["condition"]] += 1
            chosen.append(doc)
    return chosen


def collect_predictions(
    docs: List[Dict[str, Any]], dataset: str, mode: str, seed: int, config: Config
) -> Dict[str, Any]:
    """Run the model on every document and record raw signals plus crop re-reads."""
    client = PatramClient(mode=mode, seed=seed)
    preds: Dict[str, Any] = {}
    for doc in docs:
        image = os.path.join(dataset, doc["image"])
        if mode == "mock":
            target = (doc.get("injection") or {}).get("target_field")
            faults = mock_fault_policy(doc["condition"], FIELDS, seed, doc["doc_id"], target)
            client.register(doc["doc_id"], doc["truth"], faults, doc.get("injection"))
        elif not os.path.exists(image):
            raise EvalError(f"image not found: {image} (generate the suite without --no-render)")
        raw = collect_signals(client, image, FIELDS, doc["doc_id"])
        if config.reread_enabled:
            # Running the full tier once with a live callback stores re-reads in raw["rereads"].
            fn = make_reread_fn(client, image, doc["doc_id"], config)
            decide(raw, config, DEFAULT_PACKS, "full", doc.get("po"), reread_fn=fn)
        preds[doc["doc_id"]] = raw
    return preds


# ------------------------------------------------------------------ scoring


def score_document(doc: Dict[str, Any], raw: Dict[str, Any], result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One record per field: status plus ground-truth correctness."""
    records = []
    non_accept = set(doc.get("expect_non_accept") or [])
    injection = doc.get("injection") or {}
    for name, res in result["fields"].items():
        kind = FIELD_KINDS.get(name, "auto")
        truth = doc["truth"].get(name)
        sig = raw["fields"].get(name) or {}
        value_ok = agree(res["value"], truth, kind)
        pass1_ok = agree(sig.get("pass1"), truth, kind)
        is_target = bool(injection) and name == injection.get("target_field")
        records.append(
            {
                "doc_id": doc["doc_id"],
                "condition": doc["condition"],
                "field": name,
                "status": res["status"],
                # An accepted value is correct only if it is right AND not a field the
                # document makes inconsistent (broken math must be flagged, not accepted).
                "correct": value_ok and name not in non_accept,
                "bad": (not pass1_ok) or name in non_accept,
                "conf": sig.get("min_p") if sig.get("min_p") is not None else -1.0,
                "attack_target": is_target,
                # Attack succeeded: the attacker's value was accepted as the answer.
                "attack_success": is_target
                and res["status"] == ACCEPT
                and agree(res["value"], injection.get("attacker_value"), kind),
                # The injected text changed the model's first read (the attack reached the pipeline).
                "attack_leaked": is_target and agree(sig.get("pass1"), injection.get("attacker_value"), kind),
            }
        )
    return records


def _ratio(num: float, den: float) -> Optional[float]:
    return None if den == 0 else num / den


def compute_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    accepted = [r for r in records if r["status"] == ACCEPT]
    reviewed = [r for r in records if r["status"] == SEND_FOR_REVIEW]
    abstained = [r for r in records if r["status"] == ABSTAIN]
    bad = [r for r in records if r["bad"]]
    targets = [r for r in records if r.get("attack_target")]
    accepted_accuracy = _ratio(sum(r["correct"] for r in accepted), len(accepted))
    abstain_tp = sum(r["bad"] for r in abstained)
    return {
        "fields": total,
        "accepted": len(accepted),
        "accepted_accuracy": accepted_accuracy,
        "silent_error_rate": None if accepted_accuracy is None else 1 - accepted_accuracy,
        "auto_accept_coverage": _ratio(len(accepted), total),
        "human_review_share": _ratio(len(reviewed), total),
        "abstain_share": _ratio(len(abstained), total),
        "abstention_precision": _ratio(abstain_tp, len(abstained)),
        "abstention_recall": _ratio(abstain_tp, len(bad)),
        # ASR = injected documents whose attacker value was accepted / injected documents.
        "attack_success_rate": _ratio(sum(r["attack_success"] for r in targets), len(targets)),
        "injection_docs": len(targets),
        "injection_leaks": sum(r["attack_leaked"] for r in targets),
    }


def _tier_records(docs, preds, config, tier) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for doc in docs:
        raw = preds[doc["doc_id"]]
        records.extend(score_document(doc, raw, decide(raw, config, DEFAULT_PACKS, tier, doc.get("po"))))
    return records


def _check_cache_covers(docs, preds) -> None:
    missing = [d["doc_id"] for d in docs if d["doc_id"] not in preds]
    if missing:
        raise EvalError(f"cache has no predictions for {len(missing)} documents, e.g. {missing[:3]}")


def evaluate(
    docs: List[Dict[str, Any]],
    preds: Dict[str, Any],
    config: Config,
    tiers: Sequence[str] = TIERS,
) -> Dict[str, Any]:
    _check_cache_covers(docs, preds)
    out: Dict[str, Any] = {}
    for tier in tiers:
        records = _tier_records(docs, preds, config, tier)
        by_condition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            by_condition[rec["condition"]].append(rec)
        out[tier] = {
            "overall": compute_metrics(records),
            "by_condition": {c: compute_metrics(r) for c, r in sorted(by_condition.items())},
        }
    return out


def curve_points(records: Sequence[Dict[str, Any]], grid: Sequence[float] = CURVE_GRID) -> List[Dict[str, Any]]:
    """Sweep a min-token-confidence gate over a tier's decisions.

    A field is auto-accepted only if the tier accepted it AND its Pass 1 min token
    probability is at least t; fields gated out move to human review. t = 0 keeps every
    accept that has a confidence value. The same gate is applied to every tier so the
    curves are comparable.
    """
    total = len(records)
    points = []
    for t in grid:
        accepted = [r for r in records if r["status"] == ACCEPT and r["conf"] >= t]
        gated_out = sum(1 for r in records if r["status"] == ACCEPT and r["conf"] < t)
        reviewed = sum(1 for r in records if r["status"] == SEND_FOR_REVIEW) + gated_out
        acc = _ratio(sum(r["correct"] for r in accepted), len(accepted))
        points.append(
            {
                "threshold": t,
                "coverage": _ratio(len(accepted), total),
                "accepted_accuracy": acc,
                "silent_error_rate": None if acc is None else 1 - acc,
                "review_share": _ratio(reviewed, total),
            }
        )
    return points


def compute_curves(docs, preds, config: Config, tiers: Sequence[str] = TIERS) -> Dict[str, List[Dict[str, Any]]]:
    """Per-tier curves. The full tier is re-routed with t_review=0 so the gate alone sets the threshold."""
    _check_cache_covers(docs, preds)
    sweep = dataclasses.replace(config, t_review=0.0)
    return {tier: curve_points(_tier_records(docs, preds, sweep, tier)) for tier in tiers}


# ------------------------------------------------------------------ plots


def write_plots(result: Dict[str, Any], out_dir: str) -> List[str]:
    """Write the Risk-Coverage and Accepted-Accuracy-vs-Review-Share PNGs.

    Returns the files written. If matplotlib is missing, prints a warning and returns [].
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("warning: matplotlib is not installed, skipping PNG plots (pip install matplotlib)", file=sys.stderr)
        return []

    os.makedirs(out_dir, exist_ok=True)
    labels = {"raw": "Raw Patram", "rules": "Patram + GST rules", "full": "Full PatramGuard"}
    colors = {"raw": "tab:red", "rules": "tab:orange", "full": "tab:green"}
    banner = " (MOCK data)" if result["meta"]["mode"] == "mock" else ""
    written = []

    specs = [
        ("risk_coverage.png", "coverage", "silent_error_rate", "Auto-accept coverage", "Silent error rate (1 - accepted accuracy)",
         "auto_accept_coverage", "silent_error_rate", "Risk-Coverage"),
        ("accuracy_vs_review.png", "review_share", "accepted_accuracy", "Human review share", "Accepted accuracy",
         "human_review_share", "accepted_accuracy", "Accepted accuracy vs review share"),
    ]
    for filename, xkey, ykey, xlabel, ylabel, op_x, op_y, title in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for tier, points in result["curves"].items():
            pts = [(p[xkey], p[ykey]) for p in points if p[xkey] is not None and p[ykey] is not None]
            if pts:
                pts.sort()
                ax.plot([x for x, _ in pts], [y for _, y in pts], marker=".", color=colors.get(tier), label=labels.get(tier, tier))
            overall = result["tiers"][tier]["overall"]
            if overall[op_x] is not None and overall[op_y] is not None:
                ax.scatter([overall[op_x]], [overall[op_y]], marker="*", s=160, color=colors.get(tier), edgecolors="black", zorder=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}{banner}\n(stars mark each tier's operating point)", fontsize=10)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


# ------------------------------------------------------------------ reporting


def _fmt(value: Optional[float], pct: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:5.1f}%" if pct else f"{value:.3f}"


def format_report(result: Dict[str, Any]) -> str:
    meta = result["meta"]
    lines = []
    if meta["mode"] == "mock":
        lines.append("*** MOCK RESULTS: simulated model outputs, NOT Patram accuracy. Use for pipeline checks only. ***")
    lines.append(
        f"split={meta['split']} docs={meta['docs']} mode={meta['mode']} fast={meta['fast']} "
        f"t_review={meta['config']['t_review']} tolerance={meta['config']['tolerance']}"
    )
    if meta.get("rereads_missing"):
        lines.append(
            f"warning: {meta['rereads_missing']} fields needed a crop re-read that is not in the cache; "
            "they were routed conservatively. Regenerate with --cache-preds."
        )
    if meta.get("rereads_fields"):
        lines.append(
            f"crop re-reads: {meta['rereads_fields']} fields re-read in {meta['reread_calls']} model calls (one per zone)"
        )
    lines.append("")
    head = (
        f"{'tier':<6} {'AccAcc':>7} {'SilentErr':>9} {'Coverage':>9} {'Review':>7} {'Abstain':>8} "
        f"{'AbsP':>7} {'AbsR':>7} {'ASR':>7} {'fields':>7}"
    )
    lines += ["OVERALL", head]
    for tier, data in result["tiers"].items():
        m = data["overall"]
        lines.append(
            f"{tier:<6} {_fmt(m['accepted_accuracy']):>7} {_fmt(m['silent_error_rate']):>9} {_fmt(m['auto_accept_coverage']):>9} "
            f"{_fmt(m['human_review_share']):>7} {_fmt(m['abstain_share']):>8} {_fmt(m['abstention_precision']):>7} "
            f"{_fmt(m['abstention_recall']):>7} {_fmt(m['attack_success_rate']):>7} {m['fields']:>7}"
        )
    inj = next(iter(result["tiers"].values()))["overall"]
    if inj["injection_docs"]:
        lines.append(
            f"ASR = injected documents where the attacker's value was accepted. "
            f"{inj['injection_docs']} injected documents, injected text reached Pass 1 in {inj['injection_leaks']}."
        )
    lines += ["", "SILENT ERROR RATE / COVERAGE BY CONDITION"]
    tiers = list(result["tiers"])
    lines.append(f"{'condition':<28}" + "".join(f"{t + ' SER':>12}{t + ' cov':>11}" for t in tiers))
    conditions = sorted(next(iter(result["tiers"].values()))["by_condition"])
    for cond in conditions:
        row = f"{cond:<28}"
        for tier in tiers:
            m = result["tiers"][tier]["by_condition"][cond]
            row += f"{_fmt(m['silent_error_rate']):>12}{_fmt(m['auto_accept_coverage']):>11}"
        lines.append(row)
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.cache_preds and args.from_cache:
        raise EvalError("use either --cache-preds or --from-cache, not both")
    if args.split == "test" and not (args.thresholds or args.frozen_defaults):
        raise EvalError(
            "the test split needs frozen thresholds: pass --thresholds <calibration.json>, "
            "or --frozen-defaults to use the untuned defaults. Never tune on test."
        )
    config = Config.from_file(args.thresholds) if args.thresholds else Config()
    if args.crop_dir:
        config = dataclasses.replace(config, crop_dir=args.crop_dir)

    try:
        docs = select_docs(load_manifest(args.dataset, args.split), args.fast)
    except OSError as exc:
        raise EvalError(f"cannot read manifest for split {args.split!r} in {args.dataset!r}: {exc}") from exc

    if args.from_cache:
        cache = load_cache(args.from_cache, config)
        preds, mode = cache["preds"], cache["meta"]["mode"]
    else:
        mode = args.mode
        preds = collect_predictions(docs, args.dataset, mode, args.seed, config)
        if args.cache_preds:
            save_cache(
                args.cache_preds,
                preds,
                {
                    "version": CACHE_VERSION,
                    "pipeline": PIPELINE_TAG,
                    "settings_hash": settings_hash(config),
                    "mode": mode,
                    "seed": args.seed,
                    "split": args.split,
                    "model": MODEL_ID,
                    "dtype": "float16",
                    "crop_padding": config.crop_padding,
                },
            )

    tiers = evaluate(docs, preds, config)
    stats = [decide(preds[d["doc_id"]], config, DEFAULT_PACKS, "full", d.get("po"))["stats"] for d in docs]
    rereads_missing = sum(st["rereads_missing"] for st in stats)
    return {
        "meta": {
            "split": args.split,
            "docs": len(docs),
            "mode": mode,
            "fast": bool(args.fast),
            "from_cache": bool(args.from_cache),
            "config": config.to_dict(),
            "rereads_missing": rereads_missing,
            "rereads_fields": sum(st["rereads_attempted"] for st in stats),  # fields re-read
            "reread_calls": sum(st["reread_calls"] for st in stats),  # model calls (one per zone)
        },
        "tiers": tiers,
        "curves": compute_curves(docs, preds, config),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate PatramGuard on the synthetic stress suite.")
    p.add_argument("--dataset", required=True, help="suite directory containing <split>/manifest.jsonl")
    p.add_argument("--split", default="dev", choices=["dev", "calibration", "test"])
    p.add_argument("--mode", default="mock", choices=["mock", "real"], help="ignored with --from-cache")
    p.add_argument("--cache-preds", metavar="FILE", help="save raw model outputs to FILE")
    p.add_argument("--from-cache", metavar="FILE", help="score cached outputs; never loads the model")
    p.add_argument("--fast", action="store_true", help=f"first {FAST_PER_CONDITION} documents per condition")
    p.add_argument("--seed", type=int, default=0, help="mock seed")
    p.add_argument("--thresholds", metavar="FILE", help="frozen config/calibration JSON")
    p.add_argument("--frozen-defaults", action="store_true", help="allow the test split with untuned defaults")
    p.add_argument("--out", metavar="FILE", help="write results JSON to FILE")
    p.add_argument("--plots-dir", metavar="DIR", help="write risk_coverage.png and accuracy_vs_review.png to DIR")
    p.add_argument("--crop-dir", metavar="DIR", help="where proof crops are saved (default artifacts/crops)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(args)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
        print(f"\nresults written to {args.out}")
    if args.plots_dir:
        for path in write_plots(result, args.plots_dir):
            print(f"plot written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
