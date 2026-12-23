"""Tests for the demo app's logic, plus a drawing smoke test against a fake Streamlit."""

import os

import pytest

import app
from src import cropper
from src.schema import Config
from stress_gen import generate_suite as G


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    path = tmp_path_factory.mktemp("appsuite")
    G.write_suite(str(path), seed=21, render=False)
    return str(path)


@pytest.fixture(autouse=True)
def identity_enhance(monkeypatch):
    monkeypatch.setattr(cropper, "enhance", lambda im: (im, "identity"))


def doc_of(suite, condition, with_variance=False):
    docs = app.load_suite_docs(suite)
    return next(d for d in docs if d["condition"] == condition and bool(d.get("po_variance")) == with_variance)


def test_badges_are_static_text_for_each_status():
    for status, label in (("accept", "ACCEPT"), ("send_for_review", "SEND FOR REVIEW"), ("abstain", "ABSTAIN")):
        html = app.badge_html(status)
        assert label in html and "<span" in html and "<script" not in html


def test_load_suite_docs_and_labels(suite):
    docs = app.load_suite_docs(suite)
    assert len(docs) == 100 and [d["doc_id"] for d in docs] == sorted(d["doc_id"] for d in docs)
    assert "PO variance" in app.doc_label(doc_of(suite, "clean", True))
    assert app.load_suite_docs("/no/such/suite") == []


def test_analyze_clean_document_accepts_everything(suite):
    doc = doc_of(suite, "clean")
    result = app.analyze(app.build_mock_client(doc), None, doc["doc_id"], Config(), doc["po"])
    counts = app.summary_counts(result)
    assert counts["accept"] >= 12 and sum(counts.values()) == 13


def test_po_variance_is_a_warning_and_never_changes_statuses(suite):
    doc = doc_of(suite, "clean", with_variance=True)
    client = app.build_mock_client(doc)
    with_po = app.analyze(client, None, doc["doc_id"], Config(), doc["po"])
    without = app.analyze(client, None, doc["doc_id"], Config(), None)
    variance = [w for w in with_po["warnings"] if w["code"] == "business_variance"]
    assert [w["field"] for w in variance] == doc["po_variance"]
    assert [f["status"] for f in with_po["fields"].values()] == [f["status"] for f in without["fields"].values()]
    assert not any(w["code"] == "business_variance" for w in without["warnings"])


def test_sort_fields_puts_problems_first(suite):
    doc = doc_of(suite, "broken_math")
    result = app.analyze(app.build_mock_client(doc), None, doc["doc_id"], Config())
    order = [f["status"] for f in app.sort_fields(result)]
    rank = {"abstain": 0, "send_for_review": 1, "accept": 2}
    assert [rank[s] for s in order] == sorted(rank[s] for s in order)
    assert order[0] != "accept"


def test_proof_path_only_when_file_exists(tmp_path):
    proof = tmp_path / "footer.png"
    proof.write_bytes(b"x")
    field = {"evidence": {"crop_image_path": str(proof)}}
    assert app.proof_path(field) == str(proof)
    assert app.proof_path({"evidence": {"crop_image_path": str(tmp_path / "gone.png")}}) is None
    assert app.proof_path({"evidence": {"crop_image_path": None}}) is None


def test_save_upload_sanitizes_the_file_name(tmp_path):
    path = app.save_upload("../../evil name?.png", b"abc", str(tmp_path))
    assert os.path.dirname(path) == str(tmp_path) and os.path.exists(path)
    assert ".." not in os.path.basename(path) and " " not in os.path.basename(path)


def test_load_config_uses_frozen_file_when_present(tmp_path):
    frozen = tmp_path / "t.json"
    frozen.write_text('{"config": {"t_review": 0.5}}')
    assert app.load_config(str(frozen)).t_review == 0.5
    assert app.load_config(str(tmp_path / "missing.json")).t_review == Config().t_review


# ----- drawing smoke test with a fake Streamlit


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeStreamlit:
    """Records what the app draws. Inputs return their defaults."""

    def __init__(self, click=True, source="Suite document", mode="mock", dataset="suite"):
        self.calls = []
        self.session_state = {}
        self.sidebar = self
        self._answers = {"Model": mode, "Document": source, "Suite directory": dataset}
        self._click = click

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return None

        return record

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _log(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def columns(self, spec):
        self._log("columns", spec)
        return [_Ctx() for _ in (spec if isinstance(spec, list) else range(spec))]

    def expander(self, label, **kw):
        self._log("expander", label)
        return _Ctx()

    def container(self):
        return _Ctx()

    def spinner(self, *a, **k):
        return _Ctx()

    def radio(self, label, options, **kw):
        return self._answers.get(label, options[0])

    def selectbox(self, label, options, **kw):
        self._log("selectbox", label)
        return options[0]

    def text_input(self, label, value="", **kw):
        return self._answers.get(label, value)

    def number_input(self, label, value=0, **kw):
        return value

    def checkbox(self, label, value=False, **kw):
        return value

    def button(self, label, **kw):
        return self._click

    def file_uploader(self, *a, **k):
        return None

    def cache_resource(self, *a, **k):
        return lambda fn: fn

    def names(self):
        return [c[0] for c in self.calls]


def test_main_draws_fields_evidence_and_badges(suite):
    st = FakeStreamlit(dataset=suite)
    app.main(st)
    names = st.names()
    assert names.count("json") >= 14                       # evidence per field + full result
    assert names.count("markdown") >= 14                   # one badge line per field + summary
    assert any(c[0] == "warning" and "MOCK MODE" in c[1][0] for c in st.calls)
    assert any(c[0] == "markdown" and "ACCEPT" in c[1][0] for c in st.calls)
    assert "result" in st.session_state


def test_main_saves_and_displays_zone_proof_crops(suite, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs = app.load_suite_docs(suite)
    target = next(d for d in docs if d["condition"] == "broken_math")
    st = FakeStreamlit(dataset=suite)
    # Use a broken_math document and a drawable image so zone proof crops can be saved.
    monkeypatch.setattr(app, "load_suite_docs", lambda d: [target])
    class Img:
        size = (800, 1000)

        def crop(self, box):
            return self

        def save(self, path):
            open(path, "wb").write(b"png")

    monkeypatch.setattr(cropper, "open_image", lambda im: Img())
    app.main(st)
    result = st.session_state["result"]
    proofs = [f["evidence"]["crop_image_path"] for f in result["fields"].values() if f["evidence"]["crop_image_path"]]
    assert proofs and all(os.path.exists(p) for p in proofs)
    assert any(c[0] == "image" and c[1][0] in proofs for c in st.calls)  # proof crop is displayed


def test_main_without_a_suite_shows_a_helpful_error(tmp_path):
    st = FakeStreamlit(dataset=str(tmp_path / "nope"))
    app.main(st)
    assert any(c[0] == "error" and "generate_suite" in c[1][0] for c in st.calls)


def test_main_mock_upload_explains_limitation(suite):
    st = FakeStreamlit(source="Upload image", dataset=suite)
    app.main(st)
    assert any(c[0] == "info" and "Mock mode cannot read" in c[1][0] for c in st.calls)


def test_main_waits_for_analyze_click(suite):
    st = FakeStreamlit(click=False, dataset=suite)
    app.main(st)
    assert "result" not in st.session_state and "json" not in st.names()
