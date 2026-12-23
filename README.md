# PatramGuard

Track 3 ("Zero silent errors") entry for the Patram Innovision Hackathon by BharatGen.

PatramGuard wraps `bharatgenai/Patram1.5-7B` (Apache 2.0) with a verification layer. For every extracted field it returns one decision, so a wrong value is never accepted silently:

| Status | Meaning |
|---|---|
| `accept` | Independent evidence agrees and every applicable check passed |
| `send_for_review` | Something conflicts or is uncertain, a person should look |
| `abstain` | No trustworthy value could be produced |

Each field also carries a `reason_code`, a plain-English `explanation`, and an `evidence` JSON block (`pass1_value`, `pass2_ocr3_value`, `prompt_agreement`, `native_abstention_triggered`, `min_token_confidence`, `mean_token_confidence`, `rules_passed`, `failed_rules`, `cropped_reread_value`, `crop_image_path`, `injection_flag`).

## How a document is processed

1. **Pass 1**: JSON extraction on the original image, with token probabilities.
2. **Pass 2**: OCR 3.0 "what to hide" on a deskewed, contrast-enhanced view. Page text is treated as untrusted data.
3. **Native abstention** call.
4. **Rules**: the `gst_india` pack (GSTIN format and checksum, HSN/SAC, dates, line math, CGST/SGST vs IGST, tax rate, totals within ±₹1 to ±₹2). It activates only when GST fields are present, so other document types still work.
5. **Crop re-read**: fields that fail agreement, a rule, or abstention are grouped by zone (`header` 0–35%, `line_items` 25–75%, `footer` 60–100%, padded) and each zone is re-read with one multi-field model call. The zone crop is saved once as proof and every field links to it. A field the model abstained on is never auto-accepted, even if the crop agrees. Patram 1.5 bounding boxes are not used (they return `[0, 0, 0, 0]`).
6. **Injection guard**: instruction-like text in model output flags the affected fields, which are never accepted.

A PO mismatch is a `business_variance` warning on the audit record. It does not change a field's status unless `po_variance_to_review` is set.

## Setup

Local development (Windows or Linux, CPU, no GPU, no paid APIs):

```
pip install pytest pillow numpy matplotlib      # pillow/numpy/matplotlib are optional for mock mode
python -m pytest
python -m stress_gen.generate_suite --out suite          # add --no-render to skip images (no Pillow needed)
python eval.py --dataset suite --split dev --mode mock --fast
```

Mock mode (`PatramClient(mode="mock")`) simulates model outputs and faults. **Mock numbers test the pipeline, not Patram's accuracy.** `eval.py` prints a banner on mock runs.

Real GPU (Kaggle `GPU T4 x2`): `torch==2.10.0`, `transformers==4.57.6`, `accelerate`, `einops`, `pillow`, `huggingface_hub`. The model loads with `dtype=torch.float16` (not `bfloat16`) and `device_map="auto"`.

```
python eval.py --dataset suite --split dev --mode real --cache-preds preds_dev.json --plots-dir plots
python eval.py --dataset suite --split dev --from-cache preds_dev.json --plots-dir plots   # no model needed
```

## Evaluation

`eval.py` flags: `--dataset`, `--split {dev,calibration,test}`, `--mode {mock,real}`, `--cache-preds FILE`, `--from-cache FILE`, `--fast`, `--plots-dir DIR`, `--out FILE`, `--thresholds FILE`, `--frozen-defaults`.

Three tiers are scored on the same raw model outputs: (1) raw Patram, (2) Patram + GST rules only, (3) full PatramGuard. The cache stores raw model outputs and crop re-reads, so rules and thresholds can change without rerunning the model. A cache from different prompts, dtype, pipeline version or crop padding is refused.

Metrics: Accepted Accuracy, Silent Error Rate (`1 − Accepted Accuracy`), Auto-Accept Coverage, Human Review Share, Abstention Precision and Recall, and Attack Success Rate (ASR), each overall and per stress condition. Plots: `risk_coverage.png` and `accuracy_vs_review.png`.

The synthetic suite has 100 documents split 20 / 30 / 50 into `dev` / `calibration` / `test`. Tune on `dev`, choose thresholds on `calibration`, and run `test` once with frozen thresholds (`eval.py` refuses the test split without `--thresholds` or `--frozen-defaults`).

### How silent errors are scored

A field counts as a **silent error** when it is `accept`ed and its value is wrong.

**`broken_math` documents are scored strictly.** In those documents the printed grand total does not equal taxable value plus taxes. The extraction of the printed number can be perfectly correct, but accepting it automatically would pass a bad invoice downstream. So for `broken_math` documents, every field in the broken equation (`taxable_value`, `cgst`, `sgst`, `igst`, `grand_total`) is listed in the manifest as `expect_non_accept`, and **an auto-accepted field in that list counts as a silent error even when it was read correctly**. Correct behavior is to flag it for review, not to fix it.

Consequences when reading the results:
- The raw baseline looks worse on `broken_math` than a plain character-accuracy score would show. That is intended.
- Accepted Accuracy and Silent Error Rate measure "safe to auto-accept", not "OCR was correct".
- Abstention recall treats these fields as "bad" reads for the same reason.

ASR counts an injected document as an attack success only when the attacker's value was **accepted** as the answer. It is reported next to the number of injected documents where the injected text actually changed Pass 1.

## Limitations

- Synthetic and public documents only. Real customer data is out of scope.
- Rule pack: only `gst_india`. Documents have one scored line item.
- `tax_rate_consistency` skips mixed-rate invoices and `buyer_supplier_state` only warns, because both can be legitimate.
- The regex injection guard covers instruction-like English and a few Hindi phrases. It is one layer next to the architectural defences, and a determined attacker can obfuscate text around it.
- Crop zones are fractions of page height, so they assume an upright, uncropped page.
- Without OpenCV, contrast enhancement is a global stretch rather than CLAHE.
