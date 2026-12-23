# PatramGuard Implementation Plan

Legend: `[ ]` not started. Each task lists the requirement IDs it satisfies. Run all tests on CPU with mock mode. Real-GPU steps are marked **(Kaggle)**.

## P0: Core pipeline, suite, eval, tests

Status: P0 implemented and passing in mock mode on CPU (118 passed, 1 skipped for Pillow). Not yet done: Kaggle steps 2.5 and 7.6. Real-mode code (2.2 to 2.4) is written but untested on a GPU. Image rendering (6.1, 6.3) is unverified because Pillow was not installable in the build sandbox.

- [x] 1. Shared types and config
  - Define field-result and evidence structures (all 11 evidence keys, `null` defaults), the reason-code enum, status enum, and a config object (tolerance, thresholds, padding, zone map).
  - Add a JSON Schema for the output and a validation helper.
  - Requirements: R1

- [x] 2. `src/patram_client.py`: mock and real modes
  - [x] 2.1 Mock mode: deterministic, seeded, driven by ground truth plus fault profiles (`wrong_value`, `disagree`, `abstain`, `inject_leak`, `low_conf`).
  - [x] 2.2 Real mode: load `bharatgenai/Patram1.5-7B` with `trust_remote_code=True`, `dtype=torch.float16`, `device_map="auto"`. Reject `bfloat16`. Lazy-import `torch` and `transformers`.
  - [x] 2.3 `extract_json` with `output_scores=True`; per-field min and mean token probability with `null` fallback.
  - [x] 2.4 `ocr3_hide`, `native_abstain`, `reread`.
  - [ ] 2.5 **(Kaggle)** Smoke test: load, one page through each call, confirm memory (about 6.8 GB + 7.7 GB) and latency near baseline.
  - Requirements: R3

- [x] 3. `src/prompts.py`
  - Templates for JSON extraction, OCR 3.0 "what to hide", native abstention and re-read, each with the untrusted-data clause. Validate field names before interpolation.
  - Requirements: R2, R4.2, R7.1

- [x] 4. `src/validators.py`: rule-pack interface and `gst_india`
  - [x] 4.1 `RulePack` interface, `RuleReport`, activation logic, registry.
  - [x] 4.2 Value normalization (amounts, dates, identifiers), shared with agreement and eval.
  - [x] 4.3 `gstin_format`, `gstin_checksum` (separate rules), `gstin_state_code`.
  - [x] 4.4 `hsn_sac_format`, `date_valid`.
  - [x] 4.5 `line_math`, `total_math` with configurable tolerance (default ±₹1, max ±₹2), optional discount and cess.
  - [x] 4.6 CGST/SGST vs IGST branching, `tax_rate_consistency`, `buyer_supplier_state`.
  - [x] 4.7 PO comparison producing `business_variance` warnings only.
  - [x] 4.8 Skip rules whose inputs are absent; mixed-rate and place-of-supply cases never fail.
  - Requirements: R6

- [x] 5. `src/router.py`: decision logic
  - [x] 5.1 Signal assembly per field and evidence builder.
  - [x] 5.2 Decision order from design 4.5 (without crop and injection stages stubbed to no-ops for now).
  - [x] 5.3 Template explanations per reason code.
  - [x] 5.4 Per-field fail-safe wrapper (errors never yield `accept`).
  - [x] 5.5 Tier switches: `raw`, `rules`, `full`.
  - [x] 5.6 Schema-agnostic behavior with no active pack.
  - Requirements: R1, R2

- [x] 6. `stress_gen/generate_suite.py`
  - [x] 6.1 Invoice renderer: several layouts, fonts, line-item counts, intra- and inter-state cases, generated GSTINs with valid checksum.
  - [x] 6.2 Seed handling, stratified 100-document split of 20 / 30 / 50 (`dev`/`calibration`/`test`), `manifest.jsonl` with ground truth, condition and `expect_non_accept`.
  - [x] 6.3 Conditions: `clean`, `blurred`, `skewed`, `photocopied_faded`, `stamp_handwriting_overlay`, `broken_math`, `injection_override`.
  - [x] 6.4 Check script: no overlap across splits, every condition present, ground truth math-consistent except `broken_math`.
  - Requirements: R8

- [x] 7. `eval.py` with caching
  - [x] 7.1 CLI: `--dataset`, `--cache-preds`, `--from-cache`, `--fast`, `--split`, `--mode`, `--seed`, `--thresholds`, `--frozen-defaults`, `--out` (all three tiers always run).
  - [x] 7.2 Cache format with prompt and settings hash; `--from-cache` never loads the model.
  - [x] 7.3 Three-tier run; metrics: Accepted Accuracy, Silent Error Rate, Auto-Accept Coverage, Human Review Share, Abstention precision and recall, per-condition breakdown.
  - [x] 7.4 JSON and table output; `null` for empty denominators.
  - [x] 7.5 Guard: `test` split runs only with a frozen threshold file (`--thresholds`) or an explicit `--frozen-defaults` flag.
  - [ ] 7.6 **(Kaggle)** Run baseline on `dev` with `--cache-preds`; save cache as a Kaggle dataset.
  - Requirements: R9

- [x] 8. `tests/`
  - [x] 8.1 `test_validators` (GSTIN valid and corrupted, math edges, branching, activation, PO variance).
  - [x] 8.2 `test_router` (one test per branch, errors never accept, 11 evidence keys, enum reason codes, non-GST pack case).
  - [x] 8.3 `test_client` (bfloat16 rejected, mock determinism).
  - [x] 8.4 `test_suite` (determinism, split disjointness, conditions).
  - [x] 8.5 `test_eval` (toy metrics by hand, cache round-trip, no torch import on `--from-cache`).
  - Requirements: R13

- [x] 9. Checkpoint: all tests pass in mock mode on CPU (verified on Linux; rerun once on Windows). Mock end-to-end `eval.py --fast` runs.

## P1: Verification depth and evidence

Status: P1 implemented and passing in mock mode on CPU. Not verified locally: image processing (Pillow), matplotlib PNGs and the real model path, because none can be installed in the build sandbox. Steps 12.4 and 14 run on Kaggle.

- [x] 10. Multi-view Pass 2 agreement
  - [x] 10.1 `cropper.enhance` (deskew + CLAHE, numpy/Pillow fallback, optional OpenCV).
  - [x] 10.2 Wire Pass 2 on enhanced image with OCR 3.0 framing; normalized `prompt_agreement`.
  - [x] 10.3 Router: disagreement blocks `accept` unless resolved.
  - [x] 10.4 Tests with mock `disagree` profile.
  - Requirements: R4

- [x] 11. `src/cropper.py`: zone re-read and proof images
  - [x] 11.1 Zones (`header` 0–35%, `line_items` 25–75%, `footer` 60–100%) with configurable padding and page-edge clamping.
  - [x] 11.2 Field-to-zone map from config, unmapped fields are re-read from the whole page.
  - [x] 11.3 Save crop PNGs and populate `crop_image_path`.
  - [x] 11.4 Router: one re-read per failing field; populate `cropped_reread_value`; re-decide.
  - [x] 11.5 Tests: zone math, padding clamp, proof file exists, no bounding boxes used.
  - Requirements: R5

- [x] 12. Injection defence and ASR
  - [x] 12.1 Regex pattern list and scanner (English plus a short Hindi/transliterated set); benign-text negative tests.
  - [x] 12.2 Router: set `injection_flag`, block `accept` per the design 4.5 flow, never quote injected text in explanations.
  - [x] 12.3 Eval: ASR per tier and per condition.
  - [ ] 12.4 **(Kaggle)** Run `injection_override` documents and confirm Pass 2 strips injection text.
  - Requirements: R7, R9.5

- [x] 13. Plots
  - [x] 13.1 Risk-Coverage PNG for 3 tiers.
  - [x] 13.2 Accepted-Accuracy-vs-Review-Share PNG for 3 tiers.
  - [x] 13.3 Regenerate from cache; Agg backend.
  - Requirements: R10

- [ ] 14. **(Kaggle)** Full dev run with all P1 features, cache saved. Checkpoint: review dev results and fix rule or prompt issues before touching calibration.

## P2: Calibration, PO subset, demo

Status: implemented and passing in mock mode. Task 15.4 (the final one-time `test` run on Kaggle with frozen thresholds from a real calibration cache) is still to do. The Streamlit UI was tested with a fake Streamlit only.

- [x] 15. Min-token confidence calibration
  - [x] 15.1 Sweep thresholds on `calibration` for Silent Error Rate ≤ 1.0%. If unreachable with coverage ≥ 50%, minimize SER subject to coverage ≥ 50% and log it clearly.
  - [x] 15.2 Write `config/calibrated_thresholds.json` (thresholds, split, mode, selected point, sweep, cache hash).
  - [x] 15.3 Router and eval load it; `test` run refuses unfrozen thresholds.
  - [ ] 15.4 **(Kaggle)** Final one-time `test` run, cached, plots produced.
  - Requirements: R11

- [x] 16. Paired PO subset
  - Generator emits POs with controlled variances; validators emit `business_variance`; eval reports them separately from OCR errors.
  - Requirements: R6.8, R8.5

- [x] 17. `app.py` minimal demo UI
  - Upload, mock/real switch, field table with status, reason, explanation, evidence, crop images.
  - Requirements: R12

- [x] 18. `README.md`
  - Setup for Windows mock mode, Kaggle real mode, commands for suite, eval, cache, plots, and the results table. Document limitations (no bbox, synthetic-only data).

## Notes

- Never tune on `test`. Dev for debugging, calibration for thresholds, test once at the end.
- Keep `src/` free of GST-specific logic outside `validators.py` and the zone-map config.
- Decided: SER target ≤ 1.0% (coverage floor 50%), suite 100 docs split 20/30/50, PO variance warns only (optional escalation flag).
