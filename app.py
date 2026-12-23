"""PatramGuard demo UI (Streamlit, single file).

    streamlit run app.py

Shows the invoice, one card per field (status badge, reason code, plain-English explanation,
expandable evidence JSON, saved zone proof crop), plus document-level warnings (prompt
injection, business variance against a paired PO).

Mock mode runs on CPU with no model and can analyze documents from the synthetic suite
(`python -m stress_gen.generate_suite --out suite`). Real mode needs a GPU and the model.
Nothing is persisted except proof crops and uploaded images under `artifacts/`.

The logic is in plain functions so it can be tested without Streamlit; `main()` only draws.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.patram_client import PatramClient, mock_fault_policy
from src.router import process_document
from src.schema import Config
from stress_gen.generate_suite import FIELDS, SPLITS, load_manifest

DEFAULT_DATASET = "suite"
DEFAULT_THRESHOLDS = os.path.join("config", "calibrated_thresholds.json")
UPLOAD_DIR = os.path.join("artifacts", "uploads")

# status -> (label, colour). Labels are static text, so the badge HTML never contains model output.
STATUS_STYLE = {
    "accept": ("ACCEPT", "#1b7f3b"),
    "send_for_review": ("SEND FOR REVIEW", "#b26a00"),
    "abstain": ("ABSTAIN", "#b3261e"),
}


def badge_html(status: str) -> str:
    label, colour = STATUS_STYLE.get(status, (status.upper(), "#555555"))
    return (
        f'<span style="background:{colour};color:white;padding:2px 10px;border-radius:10px;'
        f'font-weight:600;font-size:0.8rem">{label}</span>'
    )


def load_suite_docs(dataset: str) -> List[Dict[str, Any]]:
    """All documents of a generated suite, ordered by id. Empty if the suite is missing."""
    docs: List[Dict[str, Any]] = []
    for split in SPLITS:
        try:
            docs.extend(load_manifest(dataset, split))
        except OSError:
            continue
    return sorted(docs, key=lambda d: d["doc_id"])


def doc_label(doc: Dict[str, Any]) -> str:
    extra = " + PO variance" if doc.get("po_variance") else (" + PO match" if doc.get("po") else "")
    return f"{doc['doc_id']}  ·  {doc['condition']}  ·  {doc['split']}{extra}"


def load_config(path: Optional[str]) -> Config:
    """Frozen calibrated thresholds if the file exists, else the defaults."""
    if path and os.path.exists(path):
        return Config.from_file(path)
    return Config()


def build_mock_client(doc: Dict[str, Any], seed: int = 0) -> PatramClient:
    """A mock client that 'reads' this suite document, with faults chosen by its condition."""
    target = (doc.get("injection") or {}).get("target_field")
    faults = mock_fault_policy(doc["condition"], FIELDS, seed, doc["doc_id"], target)
    client = PatramClient(mode="mock", seed=seed)
    client.register(doc["doc_id"], doc["truth"], faults, doc.get("injection"))
    client.demo_faults = faults  # shown in the UI so the demo is honest about what is simulated
    return client


def analyze(
    client: Any,
    image: Any,
    doc_id: str,
    config: Config,
    po: Optional[Dict[str, str]] = None,
    fields: List[str] = FIELDS,
) -> Dict[str, Any]:
    """Run the full PatramGuard pipeline on one document."""
    return process_document(client, image, fields, doc_id, config, None, "full", po)


def summary_counts(result: Dict[str, Any]) -> Dict[str, int]:
    counts = {"accept": 0, "send_for_review": 0, "abstain": 0}
    for field in result["fields"].values():
        counts[field["status"]] += 1
    return counts


def proof_path(field_result: Dict[str, Any]) -> Optional[str]:
    """Saved zone crop for this field, if one was made and still exists on disk."""
    path = field_result["evidence"].get("crop_image_path")
    return path if path and os.path.exists(path) else None


def sort_fields(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fields needing attention first (abstain, then review), then accepted, stable by name."""
    order = {"abstain": 0, "send_for_review": 1, "accept": 2}
    return sorted(result["fields"].values(), key=lambda f: (order.get(f["status"], 3), f["field"]))


def save_upload(name: str, data: bytes, directory: str = UPLOAD_DIR) -> str:
    os.makedirs(directory, exist_ok=True)
    safe = "".join(c for c in os.path.basename(name) if c.isalnum() or c in "._-") or "upload.png"
    path = os.path.join(directory, safe)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


# ------------------------------------------------------------------ UI


def render_field(st: Any, field: Dict[str, Any]) -> None:
    with st.container():
        head, value = st.columns([1, 2])
        with head:
            st.markdown(badge_html(field["status"]) + f" &nbsp; **{field['field']}**", unsafe_allow_html=True)
        with value:
            st.text(field["value"] if field["value"] is not None else "(no value)")  # plain text: never HTML
        st.caption(f"reason_code: {field['reason_code']}")
        st.write(field["explanation"])  # templates only, model text is sanitized upstream
        with st.expander("Evidence"):
            st.json(field["evidence"])
        proof = proof_path(field)
        if proof:
            with st.expander("Zone proof crop"):
                st.image(proof, caption=proof)
        st.divider()


def render_result(st: Any, result: Dict[str, Any]) -> None:
    counts = summary_counts(result)
    st.markdown(
        " ".join(f"{badge_html(s)} **{counts[s]}**" for s in ("accept", "send_for_review", "abstain")),
        unsafe_allow_html=True,
    )
    injection = result.get("injection") or {}
    if injection.get("detected"):
        st.warning("Prompt injection suspected: instruction-like text was found. Affected fields are not accepted.")
    for warning in result["warnings"]:
        if warning.get("code") == "business_variance":
            st.info(f"Business variance (warning only): {warning['field']} differs from the PO "
                    f"(PO {warning['expected']}, invoice {warning['actual']}).")
        elif warning.get("code") == "place_of_supply_mismatch":
            st.info(warning["message"])
    for field in sort_fields(result):
        render_field(st, field)


def main(st: Any = None) -> None:
    if st is None:
        import streamlit as st  # lazy: tests and CLI tools never need Streamlit

    st.set_page_config(page_title="PatramGuard", layout="wide")
    st.title("PatramGuard")
    st.caption("Zero silent errors: every field is accepted, sent for review, or abstained, with evidence.")

    with st.sidebar:
        mode = st.radio("Model", ["mock", "real"], index=0)
        dataset = st.text_input("Suite directory", value=DEFAULT_DATASET)
        thresholds = st.text_input("Frozen thresholds (optional)", value=DEFAULT_THRESHOLDS)
        seed = int(st.number_input("Mock seed", value=0, step=1))
        use_po = st.checkbox("Compare against the paired PO (if the document has one)", value=True)

    config = load_config(thresholds)
    st.sidebar.caption(f"t_review = {config.t_review:.2f} ({'frozen file' if os.path.exists(thresholds) else 'default'})")
    if mode == "mock":
        st.warning("MOCK MODE: model outputs are simulated from the suite's ground truth. "
                   "This demonstrates the pipeline, not Patram's accuracy.")

    source = st.radio("Document", ["Suite document", "Upload image"], horizontal=True)
    doc: Optional[Dict[str, Any]] = None
    image_path: Optional[str] = None
    if source == "Suite document":
        docs = load_suite_docs(dataset)
        if not docs:
            st.error(f"No suite found in '{dataset}'. Run: python -m stress_gen.generate_suite --out {dataset}")
            return
        doc = st.selectbox("Select a document", docs, format_func=doc_label)
        image_path = os.path.join(dataset, doc["image"])
    else:
        upload = st.file_uploader("Invoice image", type=["png", "jpg", "jpeg"])
        if upload is not None:
            image_path = save_upload(upload.name, upload.getvalue())
        if mode == "mock":
            st.info("Mock mode cannot read an arbitrary image. Pick a suite document, or switch to real mode.")
            return

    key = (mode, seed, use_po, doc["doc_id"] if doc else image_path)
    if not st.button("Analyze", type="primary"):
        if st.session_state.get("key") != key:  # nothing analyzed yet for this selection
            st.caption("Press Analyze to run PatramGuard on this document.")
            return
    else:
        if image_path is None:
            st.error("Upload an image first.")
            return
        with st.spinner("Analyzing..."):
            if mode == "mock":
                client = build_mock_client(doc, seed)
                doc_id = doc["doc_id"]
            else:
                client = _real_client(st)
                doc_id = os.path.splitext(os.path.basename(image_path))[0]
            po = doc.get("po") if (doc and use_po) else None
            st.session_state["result"] = analyze(client, image_path, doc_id, config, po)
            st.session_state["key"] = key
            st.session_state["image"] = image_path
            st.session_state["faults"] = getattr(client, "demo_faults", None)

    result = st.session_state["result"]
    left, right = st.columns([1, 1.5])
    with left:
        shown = st.session_state.get("image")
        if shown and os.path.exists(shown):
            st.image(shown, caption=os.path.basename(shown))
        else:
            st.info("Image not available (suite generated with --no-render).")
        faults = st.session_state.get("faults")
        if faults:
            with st.expander("Simulated faults (mock only)"):
                st.json(faults)
    with right:
        render_result(st, result)
    with st.expander("Full result JSON"):
        st.json(result)


def _real_client(st: Any) -> PatramClient:
    @st.cache_resource(show_spinner="Loading Patram1.5-7B (about 2 minutes)...")
    def load() -> PatramClient:
        return PatramClient(mode="real")

    return load()


if __name__ == "__main__":
    main()
