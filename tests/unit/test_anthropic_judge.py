"""Claude as the optional judge: provider selection, Snowflake/Anthropic endpoints, request shape, usage and cost, and the
shared retry / circuit-breaker policy.  Offline: a fake client stands in for the anthropic SDK."""
import asyncio
import json
from types import SimpleNamespace

import anthropic
import pytest

from research_analyst import llm
from research_analyst.config import settings
from research_analyst.llm import anthropic_client as AC
from research_analyst.llm import client as C
from research_analyst.observability.usage import estimate_cost
from tests.helpers import FakeLLM


class StatusError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.status_code = code


def _response(text='{"ok": true}', stop="end_turn", thinking=30, inp=100, out=50):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop, stop_details=SimpleNamespace(category="cyber") if stop == "refusal" else None,
        usage=SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=0,
                              output_tokens_details=SimpleNamespace(thinking_tokens=thinking)))


class FakeClaude:
    """Stands in for anthropic.Anthropic: ``script`` items are responses, exceptions, or callables(kwargs)."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls: list[dict] = []
        self.built: list[tuple[str, str]] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item(kwargs) if callable(item) else item


@pytest.fixture
def claude(monkeypatch):
    """Judge on Claude via Snowflake Cortex, with a fake client; retries do not sleep."""
    fake = FakeClaude(_response())

    def factory(ep, secret):
        fake.built.append((ep, secret))
        return fake

    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "judge_model", "claude-sonnet-5-5")
    monkeypatch.setattr(settings, "snowflake_pat", "pat-secret")
    monkeypatch.setattr(settings, "snowflake_account_url", "https://acme-xy123.snowflakecomputing.com/")
    monkeypatch.setattr(settings, "snowflake_claude_route", "messages")
    monkeypatch.setattr(AC, "client_factory", factory)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    AC.reset_clients()
    C._breaker.reset()
    yield fake
    AC.reset_clients()
    C._breaker.reset()


# ── which judge ──────────────────────────────────────────────────────────────

def test_judge_target_rules(monkeypatch):
    monkeypatch.setattr(settings, "judge_provider", "gemini")
    monkeypatch.setattr(settings, "judge_model", "claude-haiku-5-5")           # the default: ignored on Gemini
    assert llm.judge_target() == ("gemini", settings.gemini_fast_model)
    monkeypatch.setattr(settings, "judge_model", "gemini-x-pro")
    assert llm.judge_target() == ("gemini", "gemini-x-pro")
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "judge_model", "")
    assert llm.judge_target() == ("anthropic", "claude-haiku-5-5")
    assert llm.judge_target("anthropic", "claude-opus-5-5") == ("anthropic", "claude-opus-5-5")
    assert llm.judge_target("gemini") == ("gemini", settings.gemini_fast_model)
    with pytest.raises(ValueError, match="unknown judge provider"):
        llm.judge_target("openai")


def test_default_settings_keep_judging_on_gemini():
    from research_analyst.config import Settings
    f = Settings.model_fields
    assert f["judge_provider"].default == "gemini" and f["judge_model"].default == "claude-haiku-5-5"


def test_endpoint_prefers_snowflake_then_anthropic_key(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-x")
    assert AC.endpoint() == "anthropic" and AC.credentials() == [("anthropic", "sk-x")]
    monkeypatch.setattr(settings, "snowflake_pat", "pat")
    monkeypatch.setattr(settings, "snowflake_account_url", "https://a.snowflakecomputing.com")
    assert AC.endpoint() == "snowflake-sql" and AC.credentials() == [("snowflake-sql", "pat")]   # SQL route by default
    monkeypatch.setattr(settings, "snowflake_claude_route", "messages")
    assert AC.endpoint() == "snowflake" and AC.credentials() == [("snowflake", "pat")]


def test_missing_claude_credentials_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    with pytest.raises(RuntimeError, match="SNOWFLAKE_PAT"):
        llm.judge_generate("x")


def test_snowflake_client_targets_cortex_with_the_pat_as_bearer_token(monkeypatch):
    monkeypatch.setattr(settings, "snowflake_account_url", "https://acme-xy123.snowflakecomputing.com/")
    c = AC._make_client("snowflake", "pat-secret")
    assert str(c.base_url).rstrip("/") == "https://acme-xy123.snowflakecomputing.com/api/v2/cortex"
    assert c.default_headers["Authorization"] == "Bearer pat-secret" and c.max_retries == 0
    direct = AC._make_client("anthropic", "sk-ant-x")
    assert direct.api_key == "sk-ant-x" and "snowflake" not in str(direct.base_url)


# ── request and usage ────────────────────────────────────────────────────────

def test_request_shape_text_and_usage(claude, monkeypatch):
    monkeypatch.setattr(settings, "judge_effort", "low")
    text, usage = llm.judge_generate([{"role": "system", "content": "judge rules"}, {"role": "user", "content": "claims"}],
                                     return_usage=True, json_mode=True, max_tokens=1200, temperature=0.2)
    kw = claude.calls[0]
    assert kw["model"] == "claude-sonnet-5-5" and kw["system"] == "judge rules"
    assert kw["messages"] == [{"role": "user", "content": "claims"}]
    assert "temperature" not in kw and "thinking" not in kw                 # Claude 5.5: no sampling params
    assert kw["max_tokens"] == settings.claude_min_max_tokens               # room for adaptive thinking
    assert kw["output_config"] == {"effort": "low"}
    assert text == '{"ok": true}'
    assert usage | {"latency_s": 0} == {
        "provider": "anthropic", "endpoint": "snowflake", "model": "claude-sonnet-5-5", "prompt_tokens": 100,
        "completion_tokens": 20, "thinking_tokens": 30, "total_tokens": 150, "latency_s": 0, "finish_reason": "end_turn",
        "key_id": "snowflake"}
    assert claude.built == [("snowflake", "pat-secret")]


def test_claude_cost_uses_list_prices_and_bills_thinking_as_output():
    usage = {"model": "claude-sonnet-5-5", "prompt_tokens": 1_000_000, "completion_tokens": 200_000, "thinking_tokens": 800_000}
    assert estimate_cost(usage) == pytest.approx(2.0 + 10.0)
    assert estimate_cost({**usage, "model": "claude-haiku-5-5"}) == pytest.approx(0.10 + 0.50)
    assert estimate_cost({**usage, "model": "claude-opus-5-5"}) == pytest.approx(4.0 + 20.0)


def test_configured_prices_override_the_claude_defaults(monkeypatch):
    monkeypatch.setattr(settings, "llm_price_per_1m_tokens", json.dumps({"claude-sonnet-5-5": [1.0, 1.0]}))
    assert estimate_cost({"model": "claude-sonnet-5-5", "prompt_tokens": 1_000_000, "completion_tokens": 0}) == 1.0


def test_max_tokens_stop_is_reported_as_length(claude):
    claude.script = [_response(stop="max_tokens")]
    _, usage = llm.judge_generate("x", return_usage=True)
    assert usage["finish_reason"] == "length"


# ── shared retry / circuit breaker ───────────────────────────────────────────

def test_overloaded_is_retried_then_succeeds(claude):
    claude.script = [StatusError(529), StatusError(503), _response(text="fine")]
    assert llm.judge_generate("x") == "fine" and len(claude.calls) == 3


def test_connection_errors_are_retryable():
    err = anthropic.APIConnectionError.__new__(anthropic.APIConnectionError)
    assert C._retryable(err) and not C._retryable(StatusError(400))


def test_bad_request_is_not_retried(claude):
    claude.script = [StatusError(400)]
    with pytest.raises(RuntimeError, match="claude-sonnet-5-5"):
        llm.judge_generate("x")
    assert len(claude.calls) == 1


def test_refusal_raises_without_retrying(claude):
    claude.script = [_response(stop="refusal")]
    with pytest.raises(RuntimeError, match="declined"):
        llm.judge_generate("x")
    assert len(claude.calls) == 1


def test_circuit_breaker_opens_for_the_claude_judge(claude, monkeypatch):
    monkeypatch.setattr(settings, "llm_breaker_threshold", 1)
    claude.script = [StatusError(503)]
    with pytest.raises(RuntimeError):
        llm.judge_generate("x")
    n = len(claude.calls)
    with pytest.raises(RuntimeError, match="circuit open"):
        llm.judge_generate("x")
    assert len(claude.calls) == n                                              # failed fast: no new request


# ── only the judges may use Claude ───────────────────────────────────────────

def test_grounding_judge_runs_on_claude_and_generation_stays_on_gemini(claude, monkeypatch):
    from tests.unit.test_grounding_judge import run_agent, verdict_json
    claude.script = [_response(text=verdict_json((1, "supported", [1]), (2, "partial", [2]), (3, "unsupported", [])))]
    fake = FakeLLM()
    cv = run_agent(fake, monkeypatch)
    assert fake.total == 0 and len(claude.calls) == 1                        # the judge never touched llm.generate
    assert {k: v["verdict"] for k, v in cv["verdicts"].items()} == {"1": "supported", "2": "partial", "3": "unsupported"}
    assert cv["judge"] | {"error": ""} == {"model": "claude-sonnet-5-5", "provider": "anthropic", "endpoint": "snowflake",
                                           "status": "ok", "error": ""}


def test_generation_agents_never_route_to_claude(claude, monkeypatch):
    from research_analyst.agents.planner import PlannerAgent
    from tests.helpers import initial_state
    fake = FakeLLM()
    monkeypatch.setattr("research_analyst.llm.generate", fake)
    agent = PlannerAgent()
    assert agent.is_judge is False
    asyncio.run(agent(initial_state()))
    assert fake.calls.get("planner") == 1 and claude.calls == []


def test_gemini_judge_goes_through_llm_generate(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr("research_analyst.llm.generate", fake)
    llm.judge_generate([{"role": "system", "content": "strict fact-checking judge"}, {"role": "user", "content": "x"}])
    assert fake.calls == {"judge": 1} and fake.kwargs[0][1]["model"] == settings.gemini_fast_model


def test_preflight_checks_only_gemini_models(monkeypatch):
    from research_analyst.llm.preflight import configured_models
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "judge_model", "claude-opus-5-5")
    assert not any(m.startswith("claude") for m in configured_models())
    monkeypatch.setattr(settings, "judge_provider", "gemini")
    monkeypatch.setattr(settings, "judge_model", "gemini-judge")
    assert "gemini-judge" in configured_models()


def test_bare_snowflake_host_gets_https():
    assert AC.cortex_base_url("acme-xy123.snowflakecomputing.com") == "https://acme-xy123.snowflakecomputing.com/api/v2/cortex"
    assert AC.cortex_base_url("https://acme-xy123.snowflakecomputing.com/") == "https://acme-xy123.snowflakecomputing.com/api/v2/cortex"



# ── Snowflake SQL route (AI_COMPLETE through the SQL API) ────────────────────

def _ai_complete_result(text='{"ok": true}', model="claude-sonnet-5-5"):
    detail = {"choices": [{"messages": text}], "model": model,
              "usage": {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}}
    return {"data": [[json.dumps(detail, indent=2)]]}


@pytest.fixture
def sql(monkeypatch):
    """Judge on Claude via Snowflake's SQL API; ``sql.handler`` decides each HTTP response; requests are recorded."""
    import httpx
    state = SimpleNamespace(requests=[], responses=[])

    def handler(request):
        state.requests.append(request)
        item = state.responses.pop(0) if len(state.responses) > 1 else state.responses[0]
        return item(request) if callable(item) else item

    state.responses = [httpx.Response(200, json=_ai_complete_result())]
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "judge_model", "claude-sonnet-5-5")
    monkeypatch.setattr(settings, "snowflake_pat", "pat-secret")
    monkeypatch.setattr(settings, "snowflake_account_url", "acme-xy123.snowflakecomputing.com")      # bare host
    monkeypatch.setattr(settings, "snowflake_claude_route", "sql")
    monkeypatch.setattr(AC, "sql_client_factory", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    monkeypatch.setattr(AC.time, "sleep", lambda s: None)
    C._breaker.reset()
    yield state
    C._breaker.reset()


def test_sql_route_binds_the_prompt_and_parses_text_and_usage(sql, monkeypatch):
    monkeypatch.setattr(settings, "snowflake_warehouse", "COMPUTE_WH")
    hostile = "x'); DROP TABLE t; --"
    text, usage = llm.judge_generate([{"role": "system", "content": "judge rules"}, {"role": "user", "content": hostile}],
                                     return_usage=True, max_tokens=1200)
    req = sql.requests[0]
    body = json.loads(req.content)
    assert str(req.url) == "https://acme-xy123.snowflakecomputing.com/api/v2/statements"
    assert req.headers["Authorization"] == "Bearer pat-secret"
    assert req.headers["X-Snowflake-Authorization-Token-Type"] == "PROGRAMMATIC_ACCESS_TOKEN"
    assert body["statement"] == AC._AI_COMPLETE_SQL and hostile not in body["statement"]   # data only in bindings
    assert body["bindings"]["1"]["value"] == "claude-sonnet-5-5"
    assert body["bindings"]["2"]["value"] == f"judge rules\n\n{hostile}"
    assert json.loads(body["bindings"]["3"]["value"]) == {"max_tokens": settings.claude_min_max_tokens}
    assert body["warehouse"] == "COMPUTE_WH" and "role" not in body
    assert text == '{"ok": true}'
    assert (usage["provider"], usage["endpoint"], usage["model"]) == ("anthropic", "snowflake-sql", "claude-sonnet-5-5")
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (40, 9, 49)
    assert usage["key_id"] == "snowflake-sql" and llm.judge_info()["judge_endpoint"] == "snowflake-sql"


def test_sql_route_polls_a_running_statement(sql):
    import httpx
    sql.responses = [httpx.Response(202, json={"statementHandle": "h-1"}),
                     httpx.Response(202, json={"statementHandle": "h-1"}),
                     httpx.Response(200, json=_ai_complete_result("done"))]
    assert llm.judge_generate("x") == "done"
    assert [r.method for r in sql.requests] == ["POST", "GET", "GET"] and sql.requests[1].url.path.endswith("/h-1")


def test_sql_errors_follow_the_shared_retry_policy(sql):
    import httpx
    sql.responses = [httpx.Response(503, json={"message": "busy"}), httpx.Response(200, json=_ai_complete_result("ok"))]
    assert llm.judge_generate("x") == "ok" and len(sql.requests) == 2              # 5xx retried
    sql.requests.clear()
    sql.responses = [httpx.Response(422, json={"message": "Unknown model"})]
    with pytest.raises(RuntimeError, match="Unknown model"):
        llm.judge_generate("x")
    assert len(sql.requests) == 1                                                  # SQL errors are not retried


def test_sql_route_rejects_an_unexpected_result(sql):
    import httpx
    sql.responses = [httpx.Response(200, json={"data": [["not json"]]})]
    with pytest.raises(RuntimeError, match="unexpected AI_COMPLETE result"):
        llm.judge_generate("x")


def test_render_prompt_keeps_a_retry_conversation_readable():
    single = AC.render_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert single == "S\n\nU"
    retry = AC.render_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                              {"role": "assistant", "content": "bad"}, {"role": "user", "content": "fix it"}])
    assert retry == "S\n\n[USER]\nU\n\n[YOUR PREVIOUS ANSWER]\nbad\n\n[USER]\nfix it"


def test_sql_null_result_is_a_refusal_and_not_retried(sql):
    import httpx
    sql.responses = [httpx.Response(200, json={"data": [[None]]})]
    with pytest.raises(RuntimeError, match="ClaudeRefusal.*returned NULL"):
        llm.judge_generate("x")
    assert len(sql.requests) == 1
