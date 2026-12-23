# PatramGuard Steering Rules

- Track 3 ("Zero silent errors") for Patram Innovision Hackathon by BharatGen (deadline Dec 28, 2026).
- Model: `bharatgenai/Patram1.5-7B` (Apache 2.0, `trust_remote_code=True`).
- Local dev (Windows + Kiro): `PatramClient(mode="mock")` on CPU, ₹0 budget, no paid APIs.
- Real GPU (Kaggle `GPU T4 x2`): `torch==2.10.0`, `transformers==4.57.6`, `accelerate`, `einops`, `pillow`, `huggingface_hub`. Load with `dtype=torch.float16` (NOT `bfloat16`), `device_map="auto"`.
- Verified limitation: bounding-box grounding returns `[0, 0, 0, 0]` — use padded zone-based cropping (`header`, `line_items`, `footer`) instead.
- `eval.py` must support `--cache-preds` and `--from-cache`.
- Output statuses per field: `accept`, `send_for_review`, `abstain`, with `reason_code`, plain-English `explanation`, and `evidence` JSON.
- Synthetic/public documents only; separate Dev / Calibration / Test splits.
