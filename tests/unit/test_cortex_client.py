"""A Gemini model served through Snowflake Cortex (SNOWFLAKE_MODELS): routing, request shape, structured output, usage,
errors and the retry policy.  Offline: an httpx MockTransport stands in for the Snowflake SQL API."""
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from research_analyst import llm
from research_analyst.config import settings
from research_analyst.llm import anthropic_client as AC
from research_analyst.llm import client as C
from research_analyst.llm import cortex_client as CX
from research_analyst.llm import gemini_client
from research_analyst.llm.schemas import ReaderOut

MODEL = "gemini-3.8-flash"


def _text_result(text="A report.", model=MODEL):
    detail = {"choices": [{"messages": text}], "model": model,
              "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}}
    return {"data": [[json.dumps(detail)]]}


def _json_result(obj, model=MODEL):
    detail = {"structured_output": [{"raw_message": obj, "type": "json"}], "model": model,
              "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}}
    return {"data": [[json.dumps(detail)]]}


@pytest.fixture
def cortex(monkeypatch):
    state = SimpleNamespace(requests=[], responses=[httpx.Response(200, json=_text_result())])

    def handler(request):
        state.requests.append(request)
        item = state.responses.pop(0) if len(state.responses) > 1 else state.responses[0]
        return item(request) if callable(item) else item

    monkeypatch.setattr(settings, "snowflake_pat", "pat-secret")
    monkeypatch.setattr(settings, "snowflake_account_url", "https://acme-xy123.snowflakecomputing.com")
    monkeypatch.setattr(settings, "snowflake_models", f" {MODEL} , other-model")
    monkeypatch.setattr(AC, "sql_client_factory", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(C.time, "sleep", lambda s: None)

    def no_gemini(*a, **k):
        raise AssertionError("the Gemini API must not be called for a Snowflake-served model")
    monkeypatch.setattr(gemini_client, "generate", no_gemini)
    C._breaker.reset()
    yield state
    C._breaker.reset()


def _body(req):
    return json.loads(req.content)


def test_model_set_needs_credentials(monkeypatch):
    monkeypatch.setattr(settings, "snowflake_models", MODEL)
    assert settings.snowflake_model_set == frozenset()          # no PAT / account: nothing is routed
    monkeypatch.setattr(settings, "snowflake_pat", "p")
    monkeypatch.setattr(settings, "snowflake_account_url", "https://a.snowflakecomputing.com")
    assert settings.snowflake_model_set == {MODEL}


def test_listed_model_goes_to_cortex_with_bound_prompt(cortex):
    text, usage = llm.generate("Write it.", system="Rules.", model=MODEL, return_usage=True, max_tokens=900,
                               temperature=0.3)
    assert text == "A report."
    body = _body(cortex.requests[0])
    assert body["statement"] == CX._SQL_TEXT
    assert body["bindings"]["1"]["value"] == MODEL
    assert body["bindings"]["2"]["value"] == "Rules.\n\nWrite it."
    assert json.loads(body["bindings"]["3"]["value"]) == {"max_tokens": 900, "temperature": 0.3}
    assert usage["provider"] == "gemini" and usage["endpoint"] == "snowflake-sql" and usage["model"] == MODEL
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (30, 5, 35)
    assert usage["key_id"] == "snowflake"


def test_unlisted_model_stays_on_gemini(cortex, monkeypatch):
    monkeypatch.setattr(gemini_client, "generate", lambda messages, **k: ("direct", {"total_tokens": 1}))
    assert llm.generate("q", model="gemini-3.5-flash-lite") == "direct"
    assert cortex.requests == []


def test_schema_is_sent_inlined_and_reply_returned_as_json(cortex):
    obj = {"facts": [{"passage_id": "P1", "quote": "q", "content": "c", "confidence": 0.9}]}
    cortex.responses = [httpx.Response(200, json=_json_result(obj))]
    text = llm.generate("extract", model=MODEL, schema=ReaderOut)
    assert ReaderOut.model_validate_json(text).facts[0].passage_id == "P1"
    body = _body(cortex.requests[0])
    assert body["statement"] == CX._SQL_JSON
    rf = json.loads(body["bindings"]["4"]["value"])
    assert rf["type"] == "json" and "$ref" not in json.dumps(rf) and "$defs" not in json.dumps(rf)
    assert rf["schema"]["properties"]["facts"]["items"]["properties"]["quote"]["type"] == "string"


def test_inline_schema_resolves_nested_refs():
    class Inner(BaseModel):
        x: int

    class Outer(BaseModel):
        items: list[Inner]
        one: Inner

    out = CX.inline_schema(Outer.model_json_schema())
    assert out["properties"]["one"] == {"properties": {"x": {"type": "integer"}}, "required": ["x"], "type": "object"}
    assert out["properties"]["items"]["items"] == out["properties"]["one"]


def test_json_mode_without_schema_asks_for_json_in_the_prompt(cortex):
    llm.generate("give json", model=MODEL, json_mode=True)
    assert _body(cortex.requests[0])["bindings"]["2"]["value"].endswith(CX._JSON_ONLY)


def test_on_text_gets_the_whole_answer_once(cortex):
    seen = []
    llm.generate("w", model=MODEL, on_text=seen.append)
    assert seen == ["A report."]


def test_gemini_free_tier_limits_do_not_apply(cortex, monkeypatch):
    monkeypatch.setattr(settings, "gemini_rate_limits", json.dumps({MODEL: {"rpm": 1, "tpm": 10, "rpd": 1}}))
    for _ in range(3):                                   # would exceed rpd=1 and tpm=10 on the Gemini API
        llm.generate("w", model=MODEL)
    assert len(cortex.requests) == 3


def test_5xx_is_retried_then_succeeds(cortex):
    cortex.responses = [httpx.Response(503, json={"message": "busy"}), httpx.Response(200, json=_text_result("ok"))]
    assert llm.generate("w", model=MODEL) == "ok"
    assert len(cortex.requests) == 2


def test_null_result_is_not_retried(cortex):
    cortex.responses = [httpx.Response(200, json={"data": [[None]]})]
    with pytest.raises(RuntimeError, match="returned NULL"):
        llm.generate("w", model=MODEL)
    assert len(cortex.requests) == 1


def test_unexpected_shape_is_a_clear_error(cortex):
    cortex.responses = [httpx.Response(200, json={"data": [[json.dumps({"nothing": 1})]]})]
    with pytest.raises(RuntimeError, match="unexpected AI_COMPLETE result"):
        llm.generate("w", model=MODEL)


def test_tool_turn_on_a_snowflake_model_is_refused(cortex):
    with pytest.raises(RuntimeError, match="no native tool calling"):
        llm.tool_turn("sys", [], [], model=MODEL)


# ── failover: a failed Gemini API call is retried once on the same model through Snowflake ──────────────────────────

class _Status(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


@pytest.fixture
def failing_gemini(cortex, monkeypatch):
    """Gemini API answers with ``state.code`` every time; the model is NOT in SNOWFLAKE_MODELS."""
    state = SimpleNamespace(code=503, calls=0)

    def gen(messages, **k):
        state.calls += 1
        raise _Status(state.code)
    monkeypatch.setattr(gemini_client, "generate", gen)
    monkeypatch.setattr(C, "_status_of", lambda e: getattr(e, "code", getattr(e, "status_code", None)))
    monkeypatch.setattr(settings, "snowflake_models", "")
    return state


def test_retryable_gemini_failure_fails_over_to_the_same_model_on_snowflake(failing_gemini, cortex):
    seen = []
    text, usage = llm.generate("w", model="gemini-3.5-flash-lite", return_usage=True, on_text=seen.append)
    assert text == "A report." and usage["failover"] == "snowflake" and usage["endpoint"] == "snowflake-sql"
    assert failing_gemini.calls == C._MAX_RETRIES
    assert _body(cortex.requests[0])["bindings"]["1"]["value"] == "gemini-3.5-flash-lite"   # same model
    assert seen[-1] == "A report."


def test_daily_quota_fails_over(cortex, monkeypatch):
    def gen(messages, **k):
        raise C.DailyQuotaExceeded("spent")
    monkeypatch.setattr(gemini_client, "generate", gen)
    monkeypatch.setattr(settings, "snowflake_models", "")
    assert llm.generate("w", model="gemini-3.5-flash-lite") == "A report."


def test_bad_request_is_not_failed_over(failing_gemini, cortex):
    failing_gemini.code = 400
    with pytest.raises(RuntimeError, match="after retries"):
        llm.generate("w", model="gemini-3.5-flash-lite")
    assert cortex.requests == []


def test_failover_can_be_turned_off(failing_gemini, cortex, monkeypatch):
    monkeypatch.setattr(settings, "snowflake_failover", False)
    with pytest.raises(RuntimeError):
        llm.generate("w", model="gemini-3.5-flash-lite")
    assert cortex.requests == []


def test_model_denied_on_snowflake_is_not_tried_again(failing_gemini, cortex):
    cortex.responses = [httpx.Response(422, json={"message": "Not authorized to access model"})]
    with pytest.raises(RuntimeError, match="Snowflake failover also failed"):
        llm.generate("w", model="gemini-3.5-flash-lite")
    assert len(cortex.requests) == 1                     # 422 is not retried
    C._breaker.reset()
    with pytest.raises(RuntimeError, match="after retries"):
        llm.generate("w", model="gemini-3.5-flash-lite")
    assert len(cortex.requests) == 1                     # remembered: no second Snowflake attempt
