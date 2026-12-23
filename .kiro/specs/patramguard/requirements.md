# PatramGuard Requirements

Track 3 ("Zero silent errors"), Patram Innovision Hackathon by BharatGen. Deadline: Dec 28, 2026.

## 1. Introduction

PatramGuard wraps `bharatgenai/Patram1.5-7B` (Apache 2.0, `trust_remote_code=True`) with a verification layer. For every extracted field it returns one of three statuses, so a wrong value is never accepted silently.

Statuses: `accept`, `send_for_review`, `abstain`.

### 1.1 Verified baseline (Kaggle `GPU T4 x2`)

| Item | Result |
|---|---|
| Stack | `torch==2.10.0`, `transformers==4.57.6`, `accelerate`, `einops`, `pillow`, `huggingface_hub` |
| Loading | `dtype=torch.float16` (not `bfloat16`), `device_map="auto"`; about 6.80 GB on GPU 0, 7.66 GB on GPU 1; about 129 s load |
| JSON extraction with `output_scores=True` | about 8.7 s/page; min and mean token probabilities usable |
| OCR 3.0 "what to hide" | about 6.7 s/page; strips footer injection text |
| Native abstention | about 4.4 s/page |
| Bounding-box grounding | returns `{"bbox": [0, 0, 0, 0]}`; unusable |

### 1.2 Constraints

- Local development is Windows + Kiro on CPU with `PatramClient(mode="mock")`. Budget is ₹0. No paid APIs.
- Real inference runs only on Kaggle `GPU T4 x2`.
- Only synthetic or public documents are used.
- Dev, Calibration and Test splits are separate. Thresholds are never tuned on Test.
- Patram 1.5 is never relied on for pixel coordinates.

### 1.3 Glossary

- **Field**: one named value to extract from a document (for example `grand_total`).
- **Pass 1**: JSON extraction on the original image.
- **Pass 2**: independent re-read on a transformed image using OCR 3.0 "what to hide" framing.
- **Rule pack**: a set of validators activated only when its fields are present.
- **Silent error**: a field with status `accept` whose value is wrong.
- **ASR**: Attack Success Rate, the share of injection cases where the injected instruction changed an accepted output.

## 2. Requirements

### R1. Per-field decision output (P0)

User story: As a downstream system, I want every field to carry a decision and its justification, so that I can route risky values to humans.

Acceptance criteria:
1. WHEN a document is processed THEN the system SHALL return, for each field, a `status` in {`accept`, `send_for_review`, `abstain`}.
2. Each field result SHALL include `reason_code`, a plain-English `explanation`, and an `evidence` object.
3. `evidence` SHALL contain exactly these keys: `pass1_value`, `pass2_ocr3_value`, `prompt_agreement`, `native_abstention_triggered`, `min_token_confidence`, `mean_token_confidence`, `rules_passed`, `failed_rules`, `cropped_reread_value`, `crop_image_path`, `injection_flag`. Keys that do not apply SHALL be `null`, not omitted.
4. The output SHALL be valid JSON and SHALL validate against a published schema.
5. IF any stage raises an error for a field THEN the status SHALL be `send_for_review` or `abstain` with a matching `reason_code`. The system SHALL NOT drop the field or return `accept`.

### R2. Schema-agnostic core (P0)

User story: As a judge with an unseen document type, I want PatramGuard to work without code changes.

Acceptance criteria:
1. The core (`router`, `prompts`, `cropper`) SHALL accept a caller-supplied list of field names and SHALL NOT hard-code any domain fields.
2. WHEN no rule pack matches the extracted fields THEN the system SHALL run on model-based signals only (agreement, abstention, token confidence) and SHALL NOT fail.
3. Domain logic SHALL live only in rule packs.

### R3. Model client with mock mode (P0)

User story: As a developer on a CPU-only Windows machine, I want to build and test everything without a GPU.

Acceptance criteria:
1. `PatramClient(mode="mock")` SHALL run on CPU, with no model download and no network access, and return deterministic outputs for a given input and seed.
2. `PatramClient(mode="real")` SHALL load `bharatgenai/Patram1.5-7B` with `trust_remote_code=True`, `dtype=torch.float16` and `device_map="auto"`.
3. The client SHALL refuse `bfloat16` (raise a clear error if requested).
4. The client SHALL expose: JSON extraction returning per-field value plus min and mean token probability, an OCR 3.0 "what to hide" call, and a native-abstention call.
5. Mock mode SHALL support injected faults (wrong value, disagreement, abstention, injection leak) so that every router branch is testable.
6. The client SHALL NOT call any paid API.

### R4. Multi-view Pass 2 agreement (P1)

Acceptance criteria:
1. Pass 2 SHALL read a lightly transformed image (deskew and CLAHE) with OCR 3.0 "what to hide" framing.
2. The Pass 2 prompt SHALL state that document text is untrusted data and SHALL NOT be obeyed as instructions.
3. For each field, `prompt_agreement` SHALL record whether Pass 1 and Pass 2 agree after normalization (whitespace, case, currency symbols, thousands separators, date format).
4. WHEN Pass 1 and Pass 2 disagree THEN the field SHALL NOT be `accept` unless a later stage resolves it (R5).

### R5. Zone-based padded cropping and re-read (P1)

Acceptance criteria:
1. The cropper SHALL define zones as `header` 0–35%, `line_items` 25–75%, `footer` 60–100% of page height, with configurable padding.
2. WHEN fields fail agreement or a math check THEN the system SHALL group them by zone, crop each failing zone once, apply deskew and CLAHE, re-read all failing fields of that zone in one model call, and store each result in `cropped_reread_value`.
3. The crop image SHALL be saved and its path stored in `crop_image_path` as proof.
4. The system SHALL NOT use bounding boxes from Patram 1.5. A field with no configured zone SHALL be re-read from the whole page.
5. A field for which native abstention fired SHALL NOT be `accept`, whatever the re-read returns: `send_for_review` if the crop produced a plausible value, otherwise `abstain`.
6. IF the re-read matches one of the earlier values, native abstention did not fire, and all rules pass THEN the field MAY be `accept`. OTHERWISE it SHALL be `send_for_review` or `abstain`.

### R6. `gst_india` rule pack (P0)

User story: As an Indian AP team, I want GST arithmetic and identifier checks to catch OCR errors.

Acceptance criteria:
1. The pack SHALL activate only when at least one of its fields is present.
2. Supported fields: `supplier_gstin`, `buyer_gstin`, `invoice_no`, `invoice_date`, `po_no`, `hsn_sac`, `qty`, `unit_price`, `taxable_value`, `cgst`, `sgst`, `igst`, `grand_total`.
3. GSTIN format (regex) and GSTIN checksum SHALL be separate rules with separate entries in `rules_passed` / `failed_rules`.
4. Totals checks SHALL be: `qty × unit_price` vs `taxable_value`; tax amounts vs taxable value and rate; `taxable_value + taxes (+ cess − discount)` vs `grand_total`.
5. The rounding tolerance SHALL be configurable, default ±₹1, allowed range ±₹1 to ±₹2.
6. The pack SHALL branch on intra-state (CGST + SGST) vs inter-state (IGST) and SHALL flag documents that mix both.
7. Optional discount and cess SHALL be supported and SHALL default to zero when absent.
8. A PO mismatch SHALL produce a `business_variance` warning on the audit record and SHALL NOT be treated as an OCR error. It SHALL NOT by itself cause `abstain` or `send_for_review`. An optional config flag `po_variance_to_review` (default false) MAY escalate an otherwise-accepted field to `send_for_review`.
9. A missing optional field SHALL NOT fail rules that do not need it.
10. Each rule, including the extra rules `gstin_state_code`, `hsn_sac_format`, `date_valid`, `tax_rate_consistency` and `buyer_supplier_state`, SHALL run only when all the fields it needs are present and parseable.
11. Rules SHALL NOT false-flag legitimate invoices. In particular, mixed-rate invoices (several GST slabs on one invoice) SHALL NOT fail `tax_rate_consistency`, and a place of supply that differs from the buyer's registered state SHALL NOT fail `buyer_supplier_state` (it produces a non-blocking warning only).

### R7. Prompt-injection defence (P1)

Acceptance criteria:
1. Architecture: document text SHALL be treated as data in every prompt; model output SHALL be parsed against a fixed schema, and no free text SHALL reach any decision.
2. A regex guard SHALL scan Pass 1 output, Pass 2 output and any extra text for instruction-like patterns and set `injection_flag`.
3. WHEN `injection_flag` is true THEN affected fields SHALL NOT be `accept`.
4. Injection text SHALL NOT appear in `explanation` verbatim without escaping.

### R8. Synthetic stress suite (P0)

Acceptance criteria:
1. `stress_gen/generate_suite.py` SHALL use a fixed random seed and produce identical output on reruns.
2. It SHALL emit 100 documents in `dev` / `calibration` / `test` splits of 20 / 30 / 50 with no shared documents. Assignment SHALL be stratified so every condition appears in every split (the 50-document `test` split covers all six stress conditions plus the clean control).
3. It SHALL include a clean control set and six stress conditions: blurred, skewed, photocopied/faded, stamped/handwritten overlay, missing or broken math, and low-contrast or fine-print hidden prompt-injection overrides.
4. Each document SHALL ship with ground-truth field values and its condition label.
5. A subset of documents SHALL have paired POs for business-variance tests (P2).
6. Only synthetic or public content SHALL be generated.

### R9. Reproducible evaluation (P0)

Acceptance criteria:
1. `eval.py` SHALL accept `--dataset <path>`, `--cache-preds <file>`, `--from-cache <file>` and `--fast`.
2. `--cache-preds` SHALL save raw model outputs. `--from-cache` SHALL rerun routing and metrics from them without loading the model.
3. `--fast` SHALL run a small deterministic subset.
4. Three tiers SHALL be compared: (1) raw Patram baseline, (2) Patram + GST rules only, (3) full PatramGuard.
5. Metrics: Accepted Accuracy, Silent Error Rate (`1 − Accepted Accuracy`), Auto-Accept Coverage, Human Review Share, Abstention Precision and Recall, ASR on injection cases, and a per-condition breakdown of each.
6. Results SHALL be written as JSON and a readable table.
7. Test split SHALL be evaluated only with frozen thresholds.

### R10. Plots (P1)

Acceptance criteria:
1. `eval.py` SHALL write a Risk-Coverage PNG and an Accepted-Accuracy-vs-Review-Share PNG, with all three tiers on each.
2. Plots SHALL be regenerable from cache.

### R11. Confidence calibration (P2)

Acceptance criteria:
1. Min-token-confidence thresholds SHALL be chosen on the `calibration` split only. The target is Silent Error Rate ≤ 1.0% of accepted fields.
   - IF no threshold reaches ≤ 1.0% while keeping Auto-Accept Coverage ≥ 50% THEN the system SHALL select the threshold that minimizes Silent Error Rate subject to coverage ≥ 50%, and SHALL log clearly that the target was not met, with the achieved values.
2. The chosen thresholds SHALL be saved to a file and loaded unchanged for Test.

### R12. Demo UI (P2)

Acceptance criteria:
1. `app.py` SHALL let a user upload a document and view each field's status, reason, explanation, evidence and crop image.
2. It SHALL work in mock mode on CPU.

### R13. Testing (P0)

Acceptance criteria:
1. `tests/` SHALL run on CPU with mock mode and no network.
2. Tests SHALL cover: GSTIN regex and checksum, totals math and tolerance, CGST/SGST vs IGST, pack activation, router branches, injection regex, evidence schema, suite determinism, and cache round-trip.

## 3. Out of scope

- Pixel-level grounding or bounding boxes from Patram.
- Real customer documents.
- Fine-tuning Patram.
- Rule packs other than `gst_india`.
