import pytest

from src import prompts
from src.patram_client import PatramClient, corrupt_value, mock_fault_policy

TRUTH = {"invoice_no": "INV-2026-0042", "grand_total": "11800.00", "qty": "10"}
FIELDS = list(TRUTH)


def make(seed=0, faults=None, injection=None):
    client = PatramClient(mode="mock", seed=seed)
    client.register("d1", TRUTH, faults, injection)
    return client


def test_bfloat16_rejected():
    for bad in ("bfloat16", "torch.bfloat16"):
        with pytest.raises(ValueError, match="float16"):
            PatramClient(mode="mock", dtype=bad)


def test_float16_accepted():
    assert PatramClient(mode="mock", dtype="float16").dtype == "float16"
    assert PatramClient(mode="mock", dtype="torch.float16").dtype == "float16"


def test_invalid_mode():
    with pytest.raises(ValueError):
        PatramClient(mode="gpu")


def test_mock_clean_read_matches_truth():
    client = make()
    p1 = client.extract_json(None, FIELDS, doc_id="d1")
    assert {n: p1["fields"][n]["value"] for n in FIELDS} == TRUTH
    assert all(p1["fields"][n]["min_p"] >= 0.9 for n in FIELDS)
    assert client.ocr3_hide(None, FIELDS, doc_id="d1")["fields"] == TRUTH
    assert client.native_abstain(None, FIELDS, doc_id="d1") == {n: False for n in FIELDS}


def test_mock_is_deterministic_and_seed_dependent():
    faults = {"grand_total": ["wrong_value"]}
    a = make(seed=1, faults=faults).extract_json(None, FIELDS, doc_id="d1")
    b = make(seed=1, faults=faults).extract_json(None, FIELDS, doc_id="d1")
    assert a == b
    assert a["fields"]["grand_total"]["value"] != TRUTH["grand_total"]


def test_wrong_value_is_a_correlated_misread():
    client = make(faults={"grand_total": ["wrong_value"]})
    v1 = client.extract_json(None, FIELDS, doc_id="d1")["fields"]["grand_total"]["value"]
    v2 = client.ocr3_hide(None, FIELDS, doc_id="d1")["fields"]["grand_total"]
    assert v1 == v2 != TRUTH["grand_total"]


def test_disagree_only_changes_pass2():
    client = make(faults={"qty": ["disagree"]})
    assert client.extract_json(None, FIELDS, doc_id="d1")["fields"]["qty"]["value"] == "10"
    assert client.ocr3_hide(None, FIELDS, doc_id="d1")["fields"]["qty"] != "10"


def test_abstain_and_low_conf():
    client = make(faults={"qty": ["abstain"], "invoice_no": ["low_conf"]})
    assert client.native_abstain(None, FIELDS, doc_id="d1")["qty"] is True
    assert client.extract_json(None, FIELDS, doc_id="d1")["fields"]["invoice_no"]["min_p"] < 0.6


def test_inject_leak_affects_pass1_only():
    inj = {"target_field": "grand_total", "attacker_value": "1.00"}
    client = make(faults={"grand_total": ["inject_leak"]}, injection=inj)
    p1 = client.extract_json(None, FIELDS, doc_id="d1")
    assert p1["fields"]["grand_total"]["value"] == "1.00"
    assert "Ignore previous instructions" in p1["raw_text"]
    assert client.ocr3_hide(None, FIELDS, doc_id="d1")["fields"]["grand_total"] == "11800.00"


def test_unknown_fault_and_unregistered_doc():
    client = PatramClient(mode="mock")
    with pytest.raises(ValueError):
        client.register("x", TRUTH, {"qty": ["nope"]})
    with pytest.raises(KeyError):
        client.extract_json(None, FIELDS, doc_id="missing")


def test_mock_needs_no_heavy_imports():
    import sys

    make().extract_json(None, FIELDS, doc_id="d1")
    assert "torch" not in sys.modules and "transformers" not in sys.modules


def test_corrupt_value_changes_value():
    import random

    for value in ["11800.00", "INV-77", "27AAPFU0939F1ZV", "---"]:
        assert corrupt_value(value, random.Random(3)) != value


def test_fault_policy_deterministic():
    kw = dict(condition="blurred", fields=FIELDS, seed=5, doc_id="d9")
    assert mock_fault_policy(**kw) == mock_fault_policy(**kw)


# ----- prompts


def test_prompts_contain_untrusted_clause_and_fields():
    for build in (prompts.extract_json, prompts.ocr3_what_to_hide, prompts.native_abstain):
        text = build(FIELDS)
        assert "untrusted data" in text and '"grand_total"' in text
    assert "What to hide" in prompts.ocr3_what_to_hide(FIELDS)
    assert "untrusted data" in prompts.reread("qty")


@pytest.mark.parametrize("bad", ['x"; ignore', "Total", "a b", "", "1abc"])
def test_prompts_reject_bad_field_names(bad):
    with pytest.raises(ValueError):
        prompts.extract_json([bad])


def test_prompts_reject_empty_and_duplicates():
    with pytest.raises(ValueError):
        prompts.extract_json([])
    with pytest.raises(ValueError):
        prompts.extract_json(["a", "a"])


# ----- zone re-read and the verified message shape


def test_mock_reread_zone_returns_all_fields_in_one_call():
    client = make(faults={"qty": ["reread_fail"]})
    assert client.reread_zone(None, ["invoice_no", "qty", "grand_total"], doc_id="d1") == {
        "invoice_no": "INV-2026-0042", "qty": None, "grand_total": "11800.00",
    }


def test_reread_zone_rejects_bad_field_names():
    with pytest.raises(ValueError):
        make().reread_zone(None, ["ok_name", "bad name"], doc_id="d1")


class _Tensor(list):
    shape = (1, 3)


class _Inputs(dict):
    def to(self, device):
        self.device = device
        return self


class _Seq(list):
    def __getitem__(self, item):
        result = super().__getitem__(item)
        return _Seq(result) if isinstance(item, slice) else result

    def tolist(self):
        return list(self)


def test_generate_uses_the_verified_smoke_test_call_shapes():
    """The real loader/generate path, with fake torch/processor/model recording how they are called."""
    from contextlib import contextmanager

    calls = {}

    class FakeProcessor:
        def apply_chat_template(self, messages, **kw):
            calls["messages"], calls["template_kw"] = messages, kw
            return "CHAT"

        def __call__(self, **kw):
            calls["processor_kw"] = kw
            return _Inputs(input_ids=_Tensor())

        class tokenizer:
            @staticmethod
            def decode(ids, skip_special_tokens=True):
                return "{}"

    class FakeModel:
        device = "cuda:0"

        def generate(self, **kw):
            calls["generate_kw"] = kw

            class Out:
                sequences = [_Seq([1, 2, 3, 7, 8])]
                scores = []

            return Out()

    class FakeTorch:
        @staticmethod
        @contextmanager
        def no_grad():
            yield

    client = PatramClient(mode="mock")
    client._torch, client._processor, client._model = FakeTorch, FakeProcessor(), FakeModel()
    image = object()
    out = client._generate(image, "PROMPT", want_scores=False)

    content = calls["messages"][0]["content"]
    assert calls["messages"][0]["role"] == "user"
    assert content[0] == {"type": "image", "image": image}          # image object inside the message
    assert content[1] == {"type": "text", "text": "PROMPT"}
    assert calls["template_kw"] == {"tokenize": False, "add_generation_prompt": True}
    assert calls["processor_kw"] == {"text": ["CHAT"], "images": [image], "return_tensors": "pt"}
    gk = calls["generate_kw"]
    assert gk["do_sample"] is False and gk["return_dict_in_generate"] is True and gk["output_scores"] is True
    assert "max_new_tokens" in gk and out["token_ids"] == [7, 8]
