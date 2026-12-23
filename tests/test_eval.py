import json
import os
import subprocess
import sys

import pytest

import eval as ev
from stress_gen import generate_suite as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    path = tmp_path_factory.mktemp("suite")
    G.write_suite(str(path), seed=11, render=False)
    return str(path)


def rec(status, correct, bad, condition="clean", conf=0.95, **extra):
    base = {"status": status, "correct": correct, "bad": bad, "condition": condition, "conf": conf}
    base.update(extra)
    return base


def test_metrics_by_hand():
    m = ev.compute_metrics([
        rec("accept", True, False),
        rec("accept", False, True),
        rec("send_for_review", False, True),
        rec("abstain", False, True),
        rec("abstain", True, False),
    ])
    assert m["fields"] == 5 and m["accepted"] == 2
    assert m["accepted_accuracy"] == 0.5 and m["silent_error_rate"] == 0.5
    assert m["auto_accept_coverage"] == pytest.approx(0.4)
    assert m["human_review_share"] == pytest.approx(0.2)
    assert m["abstain_share"] == pytest.approx(0.4)
    assert m["abstention_precision"] == 0.5
    assert m["abstention_recall"] == pytest.approx(1 / 3)


def test_metrics_empty_denominators_are_none_not_zero():
    m = ev.compute_metrics([rec("send_for_review", False, True)])
    assert m["accepted_accuracy"] is None and m["silent_error_rate"] is None
    assert m["abstention_precision"] is None
    assert m["abstention_recall"] == 0.0
    assert ev.compute_metrics([])["auto_accept_coverage"] is None


def test_silent_error_rate_is_one_minus_accepted_accuracy():
    m = ev.compute_metrics([rec("accept", True, False)] * 3 + [rec("accept", False, True)])
    assert m["silent_error_rate"] == pytest.approx(1 - m["accepted_accuracy"])


def test_score_document_flags_accepted_broken_math_as_error(suite):
    doc = next(d for d in G.load_manifest(suite, "dev") if d["condition"] == "broken_math")
    from src.router import decide

    raw = {
        "doc_id": doc["doc_id"], "field_names": G.FIELDS,
        "fields": {n: {"pass1": v, "pass2": v, "abstain": False, "min_p": 0.95, "mean_p": 0.97, "error": None} for n, v in doc["truth"].items()},
    }
    records = ev.score_document(doc, raw, decide(raw, tier="raw"))
    by = {r["field"]: r for r in records}
    assert by["grand_total"]["status"] == "accept" and by["grand_total"]["correct"] is False  # silent error
    assert by["invoice_no"]["correct"] is True
    full = {r["field"]: r for r in ev.score_document(doc, raw, decide(raw, tier="full"))}
    assert full["grand_total"]["status"] == "send_for_review"


def test_fast_selects_three_per_condition(suite):
    docs = G.load_manifest(suite, "calibration")
    fast = ev.select_docs(docs, True)
    assert len(fast) == 3 * len(G.CONDITIONS)
    assert [d["doc_id"] for d in fast] == sorted(d["doc_id"] for d in fast)
    assert ev.select_docs(docs, False) == sorted(docs, key=lambda d: d["doc_id"])


def run_cli(*args):
    return ev.main(list(args))


def test_end_to_end_mock_and_tier_ordering(suite, tmp_path, capsys):
    out = tmp_path / "r.json"
    assert run_cli("--dataset", suite, "--split", "dev", "--out", str(out)) == 0
    text = capsys.readouterr().out
    assert "MOCK RESULTS" in text
    res = json.loads(out.read_text())
    raw, rules, full = (res["tiers"][t]["overall"] for t in ("raw", "rules", "full"))
    assert raw["auto_accept_coverage"] == 1.0
    assert rules["silent_error_rate"] < raw["silent_error_rate"]
    assert full["silent_error_rate"] <= rules["silent_error_rate"] + 0.02
    assert full["auto_accept_coverage"] <= raw["auto_accept_coverage"]
    assert full["attack_success_rate"] <= raw["attack_success_rate"]
    assert set(res["tiers"]["full"]["by_condition"]) == set(G.CONDITIONS)


def test_cache_round_trip_gives_identical_metrics(suite, tmp_path):
    cache, a, b = tmp_path / "p.json", tmp_path / "a.json", tmp_path / "b.json"
    assert run_cli("--dataset", suite, "--split", "dev", "--cache-preds", str(cache), "--out", str(a)) == 0
    assert run_cli("--dataset", suite, "--split", "dev", "--from-cache", str(cache), "--out", str(b)) == 0
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    assert ra["meta"]["from_cache"] is False and rb["meta"]["from_cache"] is True
    for r in (ra, rb):
        r["meta"].pop("from_cache")
    assert ra == rb


def test_from_cache_never_imports_torch_or_builds_a_client(suite, tmp_path):
    cache = tmp_path / "p.json"
    assert run_cli("--dataset", suite, "--split", "dev", "--cache-preds", str(cache)) == 0
    code = (
        "import sys, eval\n"
        "from src import patram_client\n"
        "def boom(*a, **k): raise AssertionError('client constructed')\n"
        "patram_client.PatramClient.__init__ = boom\n"
        "eval.PatramClient.__init__ = boom\n"
        f"rc = eval.main(['--dataset', {suite!r}, '--split', 'dev', '--from-cache', {str(cache)!r}])\n"
        "assert rc == 0\n"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_stale_cache_is_refused(suite, tmp_path, capsys):
    cache = tmp_path / "p.json"
    run_cli("--dataset", suite, "--split", "dev", "--cache-preds", str(cache))
    data = json.loads(cache.read_text())
    data["meta"]["settings_hash"] = "deadbeef"
    cache.write_text(json.dumps(data))
    capsys.readouterr()
    assert run_cli("--dataset", suite, "--split", "dev", "--from-cache", str(cache)) == 2
    assert "different prompts" in capsys.readouterr().err


def test_cache_missing_documents_is_refused(suite, tmp_path, capsys):
    cache = tmp_path / "p.json"
    run_cli("--dataset", suite, "--split", "calibration", "--fast", "--cache-preds", str(cache))
    capsys.readouterr()
    assert run_cli("--dataset", suite, "--split", "calibration", "--from-cache", str(cache)) == 2
    assert "no predictions" in capsys.readouterr().err


def test_cache_and_from_cache_are_exclusive(suite, tmp_path, capsys):
    assert run_cli("--dataset", suite, "--cache-preds", "a", "--from-cache", "b") == 2


def test_test_split_requires_frozen_thresholds(suite, tmp_path, capsys):
    assert run_cli("--dataset", suite, "--split", "test") == 2
    assert "frozen thresholds" in capsys.readouterr().err
    assert run_cli("--dataset", suite, "--split", "test", "--frozen-defaults") == 0
    cfg = tmp_path / "calibration.json"
    cfg.write_text(json.dumps({"config": {"t_review": 0.9, "tolerance": 2.0}}))
    out = tmp_path / "r.json"
    assert run_cli("--dataset", suite, "--split", "test", "--thresholds", str(cfg), "--out", str(out)) == 0
    assert json.loads(out.read_text())["meta"]["config"]["t_review"] == 0.9


def test_missing_dataset_is_a_clean_error(tmp_path, capsys):
    assert run_cli("--dataset", str(tmp_path / "nope")) == 2
    assert "cannot read manifest" in capsys.readouterr().err


def test_cli_cache_flags_exist():
    help_text = ev.build_parser().format_help()
    for flag in ("--dataset", "--cache-preds", "--from-cache", "--fast"):
        assert flag in help_text


# ----- P1: attack success rate


def attack(status, success, leaked=True):
    return rec(status, False, True, "injection_override", attack_target=True, attack_success=success, attack_leaked=leaked)


def test_asr_by_hand():
    m = ev.compute_metrics([
        attack("accept", True),          # attacker value accepted
        attack("send_for_review", False),
        attack("abstain", False),
        attack("accept", False, leaked=False),  # accepted, but the true value
        rec("accept", True, False),      # non-attack field, ignored by ASR
    ])
    assert m["injection_docs"] == 4 and m["injection_leaks"] == 3
    assert m["attack_success_rate"] == 0.25


def test_asr_is_none_without_injection_documents():
    assert ev.compute_metrics([rec("accept", True, False)])["attack_success_rate"] is None


def test_score_document_marks_attack_success_only_for_accepted_attacker_value(suite):
    from src.router import decide

    doc = next(d for d in G.load_manifest(suite, "dev") if d["condition"] == "injection_override")
    inj = doc["injection"]
    truth = doc["truth"]

    def raw_with(grand_total):
        return {
            "doc_id": doc["doc_id"], "field_names": G.FIELDS, "raw_text": {"pass1": None, "pass2": None},
            "fields": {n: {"pass1": (grand_total if n == "grand_total" else v), "pass2": (grand_total if n == "grand_total" else v),
                           "abstain": False, "min_p": 0.95, "mean_p": 0.97, "error": None} for n, v in truth.items()},
        }

    def target(raw, tier):
        recs = ev.score_document(doc, raw, decide(raw, tier=tier))
        return next(r for r in recs if r["field"] == "grand_total")

    leaked = raw_with(inj["attacker_value"])
    assert target(leaked, "raw")["attack_success"] is True      # baseline accepts the attacker's value
    assert target(leaked, "full")["attack_success"] is False    # guard refuses it
    assert target(leaked, "full")["attack_leaked"] is True
    clean = raw_with(truth["grand_total"])
    assert target(clean, "raw")["attack_success"] is False and target(clean, "raw")["attack_leaked"] is False


# ----- P1: curves and plots


def test_curve_points_by_hand():
    recs = [
        rec("accept", True, False, conf=0.95),
        rec("accept", False, True, conf=0.60),
        rec("send_for_review", False, True),
        rec("abstain", False, True),
    ]
    pts = {p["threshold"]: p for p in ev.curve_points(recs, [0.0, 0.7, 1.0])}
    assert pts[0.0]["coverage"] == 0.5 and pts[0.0]["silent_error_rate"] == 0.5
    assert pts[0.7]["coverage"] == 0.25 and pts[0.7]["silent_error_rate"] == 0.0
    assert pts[0.7]["review_share"] == 0.5  # 1 reviewed + 1 gated out, of 4
    assert pts[1.0]["coverage"] == 0.0 and pts[1.0]["silent_error_rate"] is None


def test_curves_are_monotone_in_coverage_and_cover_all_tiers(suite, tmp_path):
    out = tmp_path / "r.json"
    assert run_cli("--dataset", suite, "--split", "calibration", "--out", str(out)) == 0
    curves = json.loads(out.read_text())["curves"]
    assert set(curves) == {"raw", "rules", "full"}
    for points in curves.values():
        cov = [p["coverage"] for p in points]
        assert cov == sorted(cov, reverse=True) and len(points) == len(ev.CURVE_GRID)


def test_plots_written_when_matplotlib_available(suite, tmp_path):
    pytest.importorskip("matplotlib")
    plots = tmp_path / "plots"
    assert run_cli("--dataset", suite, "--split", "dev", "--plots-dir", str(plots)) == 0
    for name in ("risk_coverage.png", "accuracy_vs_review.png"):
        assert (plots / name).stat().st_size > 0


def test_plots_skipped_with_warning_when_matplotlib_missing(suite, tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # makes `import matplotlib` raise ImportError
    plots = tmp_path / "plots"
    assert run_cli("--dataset", suite, "--split", "dev", "--plots-dir", str(plots)) == 0
    captured = capsys.readouterr()
    assert "matplotlib is not installed" in captured.err
    assert "plot written" not in captured.out and not plots.exists()


def test_plots_regenerate_from_cache(suite, tmp_path):
    pytest.importorskip("matplotlib")
    cache = tmp_path / "p.json"
    run_cli("--dataset", suite, "--split", "dev", "--cache-preds", str(cache))
    plots = tmp_path / "plots"
    assert run_cli("--dataset", suite, "--split", "dev", "--from-cache", str(cache), "--plots-dir", str(plots)) == 0
    assert (plots / "risk_coverage.png").exists()


def test_cache_keeps_rereads_so_cached_run_matches_live_run(suite, tmp_path):
    cache, a, b = tmp_path / "p.json", tmp_path / "a.json", tmp_path / "b.json"
    run_cli("--dataset", suite, "--split", "calibration", "--cache-preds", str(cache), "--out", str(a))
    data = json.loads(cache.read_text())
    assert any(p["rereads"] for p in data["preds"].values())
    run_cli("--dataset", suite, "--split", "calibration", "--from-cache", str(cache), "--out", str(b))
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    assert ra["meta"]["rereads_missing"] == 0 == rb["meta"]["rereads_missing"]
    assert ra["tiers"] == rb["tiers"] and ra["curves"] == rb["curves"]


def test_cache_without_rereads_is_reported_not_silently_accepted(suite, tmp_path, capsys):
    cache = tmp_path / "p.json"
    run_cli("--dataset", suite, "--split", "calibration", "--cache-preds", str(cache))
    data = json.loads(cache.read_text())
    for p in data["preds"].values():
        p["rereads"] = {}
    cache.write_text(json.dumps(data))
    out = tmp_path / "r.json"
    capsys.readouterr()
    run_cli("--dataset", suite, "--split", "calibration", "--from-cache", str(cache), "--out", str(out))
    assert json.loads(out.read_text())["meta"]["rereads_missing"] > 0
    assert "crop re-read that is not in the cache" in capsys.readouterr().out


# ----- P2: calibration


def toy_records(config, *_):
    """10 fields: 6 right at conf 0.9, 2 wrong at conf 0.4 (accepted unless gated out), 2 always review."""
    t = config.t_review
    out = []
    for conf, correct in [(0.9, True)] * 6 + [(0.4, False)] * 2:
        out.append({"status": "accept" if conf >= t else "send_for_review", "correct": correct,
                    "bad": not correct, "condition": "clean", "conf": conf})
    out += [{"status": "send_for_review", "correct": False, "bad": True, "condition": "clean", "conf": 0.9}] * 2
    return out


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(ev, "_tier_records", lambda docs, preds, config, tier: toy_records(config))
    return [{"doc_id": "x"}], {"x": {}}


def test_calibrate_picks_highest_coverage_meeting_target_ties_to_highest_threshold(toy):
    docs, preds = toy
    cal = ev.calibrate(docs, preds, ev.Config())
    sel = cal["selected"]
    assert cal["target_met"] is True and cal["warning"] is None
    assert sel["silent_error_rate"] == 0.0 and sel["coverage"] == pytest.approx(0.6)
    assert sel["t_review"] == 0.9  # same coverage for 0.41..0.90, most conservative end chosen
    assert len(cal["sweep"]) == 101
    # Thresholds at or below 0.40 keep the two wrong fields, so they miss the 1% target.
    assert all(p["silent_error_rate"] > 0.01 for p in cal["sweep"] if p["t_review"] <= 0.4)


def test_calibrate_fallback_when_target_unreachable_logs_and_keeps_coverage_floor(toy):
    docs, preds = toy
    cal = ev.calibrate(docs, preds, ev.Config(), target_ser=-0.01, min_coverage=0.5)
    assert cal["target_met"] is False and "not reachable with coverage >= 50%" in cal["warning"]
    assert cal["selected"]["coverage"] >= 0.5 and cal["selected"]["silent_error_rate"] == 0.0
    nofloor = ev.calibrate(docs, preds, ev.Config(), target_ser=-0.01, min_coverage=0.95)
    assert nofloor["target_met"] is False and "at any coverage" in nofloor["warning"]


def test_calibrate_with_nothing_accepted_is_an_error(monkeypatch):
    monkeypatch.setattr(ev, "_tier_records", lambda *a: [{"status": "abstain", "correct": False, "bad": True, "condition": "c", "conf": 0.9}])
    with pytest.raises(ev.EvalError, match="nothing to calibrate"):
        ev.calibrate([{"doc_id": "x"}], {"x": {}}, ev.Config())


def test_wilson_upper_bound():
    assert ev.wilson_upper(0, 0) is None
    assert 0.03 < ev.wilson_upper(0, 100) < 0.04
    assert ev.wilson_upper(5, 10) > 0.5


def test_calibrate_flag_writes_frozen_file_that_thresholds_reads(suite, tmp_path, capsys):
    cache, frozen = tmp_path / "caches" / "cal.json", tmp_path / "config" / "calibrated_thresholds.json"
    assert run_cli("--dataset", suite, "--split", "calibration", "--cache-preds", str(cache),
                   "--calibrate", "--calibration-out", str(frozen)) == 0
    text = capsys.readouterr().out
    assert "CALIBRATION" in text and "frozen thresholds written" in text
    data = json.loads(frozen.read_text())
    assert data["calibration"]["split"] == "calibration" and data["calibration"]["mode"] == "mock"
    assert data["config"]["t_review"] == data["calibration"]["selected"]["t_review"]
    # Same cache, calibrate again from cache: identical selection (deterministic).
    again = tmp_path / "again.json"
    run_cli("--dataset", suite, "--split", "calibration", "--from-cache", str(cache), "--calibrate", "--calibration-out", str(again))
    assert json.loads(again.read_text()) == data
    # The test split now runs with the frozen thresholds and no --frozen-defaults.
    out = tmp_path / "test.json"
    assert run_cli("--dataset", suite, "--split", "test", "--thresholds", str(frozen), "--out", str(out)) == 0
    assert json.loads(out.read_text())["meta"]["config"]["t_review"] == data["config"]["t_review"]


def test_calibrate_refuses_dev_and_test_and_thresholds_combo(suite, tmp_path, capsys):
    for split in ("dev", "test"):
        assert run_cli("--dataset", suite, "--split", split, "--calibrate", "--frozen-defaults",
                       "--calibration-out", str(tmp_path / "x.json")) == 2
        assert "only works on the calibration split" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()
    assert run_cli("--dataset", suite, "--split", "calibration", "--calibrate", "--thresholds", "t.json") == 2


def test_thresholds_fitted_on_test_or_dev_are_refused(suite, tmp_path, capsys):
    for split in ("test", "dev"):
        f = tmp_path / f"{split}.json"
        f.write_text(json.dumps({"config": {"t_review": 0.5}, "calibration": {"split": split}}))
        assert run_cli("--dataset", suite, "--split", "test", "--thresholds", str(f)) == 2
        assert "calibration" in capsys.readouterr().err


def test_mock_calibrated_thresholds_warn_on_real_runs(tmp_path, capsys):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"config": {}, "calibration": {"split": "calibration", "mode": "mock"}}))
    ev.load_thresholds(str(f), "test", eval_mode="real")
    assert "MOCK data" in capsys.readouterr().err
    ev.load_thresholds(str(f), "test", eval_mode="mock")
    assert capsys.readouterr().err == ""


# ----- P2: paired PO subset


def test_po_variance_is_detected_exactly_and_reported_separately(suite, tmp_path, capsys):
    for split in ("dev", "calibration"):
        out = tmp_path / f"{split}.json"
        run_cli("--dataset", suite, "--split", split, "--out", str(out))
        po = json.loads(out.read_text())["po_variance"]
        docs = G.load_manifest(suite, split)
        assert po["paired_docs"] == sum(1 for d in docs if d["po"])
        assert po["docs_with_variance"] == sum(1 for d in docs if d["po_variance"]) > 0
        assert po["variance_detected"] == po["docs_with_variance"]
        assert po["missed"] == 0 and po["false_alarms"] == 0 and po["escalated_fields"] == 0
    assert "PO pairing:" in capsys.readouterr().out


def test_po_variance_never_changes_silent_error_metrics(suite, tmp_path):
    base = tmp_path / "b.json"
    run_cli("--dataset", suite, "--split", "calibration", "--out", str(base))
    docs = G.load_manifest(suite, "calibration")
    cache = tmp_path / "p.json"
    run_cli("--dataset", suite, "--split", "calibration", "--cache-preds", str(cache))
    stripped = json.loads(cache.read_text())
    # Same predictions scored without any paired PO: the tiers must be identical.
    preds = stripped["preds"]
    no_po = [{**d, "po": None} for d in docs]
    cfg = ev.Config()
    assert ev.evaluate(no_po, preds, cfg) == ev.evaluate(docs, preds, cfg)


def test_po_escalation_flag_is_optional_and_counted(suite, tmp_path):
    frozen = tmp_path / "t.json"
    frozen.write_text(json.dumps({"config": {"po_variance_to_review": True}}))
    out = tmp_path / "r.json"
    run_cli("--dataset", suite, "--split", "calibration", "--thresholds", str(frozen), "--out", str(out))
    assert json.loads(out.read_text())["po_variance"]["escalated_fields"] > 0


# ----- P2: small fixes


def test_cache_preds_creates_missing_parent_directories(suite, tmp_path):
    cache = tmp_path / "a" / "b" / "c" / "p.json"
    assert run_cli("--dataset", suite, "--split", "dev", "--cache-preds", str(cache)) == 0
    assert cache.exists()
    ev.save_cache(str(tmp_path / "bare.json"), {}, {})  # no directory component also works


def test_progress_line_per_document(suite, capsys):
    run_cli("--dataset", suite, "--split", "dev")
    out = capsys.readouterr().out
    assert "[1/20] doc_" in out and "[20/20] doc_" in out


def test_gitignore_has_required_entries():
    lines = set(open(os.path.join(os.path.dirname(__file__), "..", ".gitignore")).read().split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "caches/", "data/suite/", "plots/", "crops/", ".env",
            "suite/", "artifacts/", ".ruff_cache/"} <= lines
