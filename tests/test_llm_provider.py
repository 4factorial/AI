"""Provider contract tests. All upstream calls go to MockTransport."""

import asyncio
import json
import logging
from datetime import date
from email.utils import formatdate
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.generation.ollama import Ollama
from app.generation.openrouter import URL, OpenRouter, retry_after
from app.generation.provider import GenerationError, Request, Unavailable
from app.generation.service import generate
from app.main import create_app
from app.reasoning.engine import ReasonRequest, ReasonResult
from app.retrieval.store import Evidence

ASK = Request("한국어 안내", "비공개 질문", None)
TODAY = date(2028, 4, 1)
REQ = ReasonRequest(question="별빛 연수 장소가 어디야?", today=TODAY, board="academic")
CONTENT = '{"answer":"본관입니다.","refs":[1]}'


def config(**kwargs):
    return Settings(
        _env_file=None,
        **(
            {
                "llm_provider": "openrouter",
                "answer_mode": "hybrid",
                "openrouter_api_key": "fake-external",
                "ai_api_key": "fake-internal",
            }
            | kwargs
        ),
    )


def reply(content=CONTENT, **overrides):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    } | overrides


def evidence(**changes):
    hit = Evidence(
        analysis_id=82,
        notice_id="abc",
        title="별빛 연수",
        board="academic",
        notice_url="https://example.org/notice",
        source_url="https://example.org/file",
        chunk_id="private-id",
        locator="1",
        origin="notice",
        body="실습 장소는 본관입니다.",
        similarity=None,
        score=1,
        bm25=1,
    )
    return ReasonResult(
        **(
            {
                "status": "unsupported",
                "operation": "unsupported",
                "scope": "retrieved",
                "evidence": [hit],
            }
            | changes
        )
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"llm_provider": "invalid"},
        {"openrouter_api_key": None},
        {"openrouter_api_key": " "},
        {"openrouter_api_key": "fake-internal"},
        {"openrouter_api_key": "a\nb"},
        {"openrouter_api_key": "한글"},
        {"openrouter_model": "https://example.com"},
        {"openrouter_max_retries": 3},
        {"openrouter_max_retries": -1},
        {"openrouter_concurrency": 0},
        {"openrouter_input_usd_per_million": 0.1},
        {"openrouter_output_usd_per_million": -1},
        {"openrouter_input_usd_per_million": float("nan")},
    ],
)
def test_invalid_settings(bad):
    with pytest.raises(ValidationError) as exc:
        config(**bad)
    assert "fake-external" not in str(exc.value)
    assert "fake-internal" not in str(exc.value)


def test_opt_in_from_environment(monkeypatch):
    for name in ("LLM_PROVIDER", "ANSWER_MODE", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "ollama" and settings.answer_mode == "off"
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    assert Settings(_env_file=None).answer_mode == "off"
    monkeypatch.setenv("ANSWER_MODE", "hybrid")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only-external")
    monkeypatch.setenv("OPENROUTER_MODEL", "org/test-model")
    settings = Settings(_env_file=None)
    assert (
        settings.llm_provider == "openrouter"
        and settings.openrouter_model == "org/test-model"
    )
    assert "test-only-external" not in repr(settings)


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["basic", "few_shot", "structured", "hybrid"])
async def test_openrouter_payload_and_id_mapping(mode):
    question = "연수 문의 010-0000-0000 user@example.org 학번 2029000012"

    def respond(request):
        assert request.url == URL and request.method == "POST"
        assert request.headers["Authorization"] == "Bearer fake-external"
        body = json.loads(request.content)
        assert body["model"] == "google/gemma-4-26b-a4b-it"
        assert not body["stream"] and body["max_tokens"] == 256
        assert body["provider"] == {
            "require_parameters": True,
            "data_collection": "deny",
        }
        prompt = body["messages"][1]["content"]
        assert "별빛 연수" in prompt and "본관" in prompt
        assert all(
            x not in prompt
            for x in (
                "010-0000",
                "user@example.org",
                "2029000012",
                "private-id",
                "example.org/file",
                "fake-internal",
            )
        )
        if mode in ("basic", "few_shot"):
            assert "response_format" not in body
        else:
            fmt = body["response_format"]
            assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
            assert fmt["json_schema"]["schema"]["properties"]["refs"]["items"][
                "enum"
            ] == [1]
        return httpx.Response(200, json=reply())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        result = await generate(
            REQ.model_copy(update={"question": question}),
            evidence(),
            mode,
            OpenRouter(c, config()),
        )
    assert result.result.model_dump() == {"answer": "본관입니다.", "notice_ids": [82]}
    assert (result.input_tokens, result.output_tokens) == (100, 20)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        {},
        reply(choices=[]),
        reply(choices=reply()["choices"] * 2),
        reply(choices=[{"finish_reason": "length", "message": {"content": CONTENT}}]),
        reply(
            choices=[
                {
                    "finish_reason": "stop",
                    "message": {"content": CONTENT, "refusal": "blocked"},
                }
            ]
        ),
        reply(
            choices=[
                {
                    "finish_reason": "stop",
                    "message": {"content": CONTENT},
                    "error": {"message": "hidden"},
                }
            ]
        ),
        reply(content=None),
        reply(usage=None),
        reply(usage={"prompt_tokens": True, "completion_tokens": 1}),
        reply(usage={"prompt_tokens": -1, "completion_tokens": 0}),
        reply(usage={"prompt_tokens": 12, "completion_tokens": 3, "cost": -1}),
        reply(content='{"answer":"본관","refs":[82]}'),
        reply(content="unexpected"),
    ],
)
async def test_reject_bad_responses(body):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as c:
        with pytest.raises(GenerationError):
            await generate(REQ, evidence(), "hybrid", OpenRouter(c, config()))


@pytest.mark.anyio
@pytest.mark.parametrize("status", [200, 301, 400, 401, 402, 403, 404, 500])
async def test_do_not_retry_or_leak_errors(status, caplog):
    called = []

    def respond(request):
        called.append(str(request.url))
        return httpx.Response(
            status,
            json={"error": {"message": "sensitive content"}},
            headers={"Location": "https://example.org/leak"},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=True
    ) as c:
        with pytest.raises(Unavailable) as exc:
            await OpenRouter(c, config()).generate(ASK)
    assert called == [URL]
    assert "sensitive content" not in str(exc.value) + caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("status", [429, 502, 503, 504])
async def test_transient_error_retried_once(status):
    responses = iter(
        [
            httpx.Response(status, headers={"Retry-After": "0"}),
            httpx.Response(200, json=reply()),
        ]
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: next(responses))
    ) as c:
        result = await OpenRouter(c, config()).generate(ASK)
    assert result.message.content == CONTENT


@pytest.mark.anyio
async def test_rate_limit_exceeds_budget_and_applies_to_next_call():
    calls = 0

    def respond(_):
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "60"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenRouter(client, config())
        for _ in range(2):
            with pytest.raises(Unavailable):
                await model.generate(ASK)
        assert calls == 1


def test_retry_after_date_and_invalid_values(monkeypatch):
    monkeypatch.setattr("app.generation.openrouter.time.time", lambda: 1000)
    assert retry_after(formatdate(1003, usegmt=True), 0.25) == 3
    assert retry_after("bad", 0.25) == 0.25


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error,count",
    [
        (httpx.ConnectError, 2),
        (httpx.ConnectTimeout, 2),
        (httpx.ReadTimeout, 1),
        (httpx.WriteTimeout, 1),
    ],
)
async def test_transport_failures(error, count):
    calls = 0

    def respond(_):
        nonlocal calls
        calls += 1
        raise error("sensitive content")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        with pytest.raises(Unavailable) as exc:
            await OpenRouter(c, config()).generate(ASK)
    assert "sensitive content" not in str(exc.value)
    assert calls == count


@pytest.mark.anyio
async def test_slot_timeout_and_cancellation():
    entered = asyncio.Event()

    async def blocked(_):
        entered.set()
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(blocked)) as c:
        model = OpenRouter(
            c, config(openrouter_concurrency=1, answer_timeout_seconds=0.05)
        )
        async with model.slot:
            with pytest.raises(TimeoutError):
                await model.generate(ASK)
        assert not entered.is_set()
        task = asyncio.create_task(model.generate(ASK))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not model.slot.locked()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cost,rates,expected",
    [
        (0.005, True, "cost_usd=0.0050000000 cost_source=reported"),
        (0, True, "cost_usd=0.0000000000 cost_source=reported"),
        (None, True, "cost_usd=0.0000160000 cost_source=estimated"),
        (None, False, "cost_usd=unknown cost_source=unknown"),
    ],
)
async def test_usage_does_not_leak_inputs(cost, rates, expected, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    data = reply()
    if cost is not None:
        data["usage"]["cost"] = cost
    prices = (
        {
            "openrouter_input_usd_per_million": 0.1,
            "openrouter_output_usd_per_million": 0.3,
        }
        if rates
        else {}
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=data))
    ) as c:
        await OpenRouter(c, config(**prices)).generate(ASK)
    assert (
        "input_tokens=100 output_tokens=20" in caplog.text and expected in caplog.text
    )
    assert all(
        x not in caplog.text
        for x in (ASK.prompt, "본관", "fake-external", "fake-internal")
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name,expected", [("ollama", Ollama), ("openrouter", OpenRouter)]
)
async def test_lifespan_and_be_contract(name, expected):
    settings = config(llm_provider=name, database_url="postgresql://127.0.0.1:1/unused")
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer fake-internal"},
        ) as client,
    ):
        svc = app.state.answers
        assert isinstance(svc.model, expected)
        svc.gather = AsyncMock(return_value=evidence())
        calls = []

        def respond(request):
            calls.append(request.url.host)
            if len(calls) == 2:
                return httpx.Response(200, text="invalid")
            if len(calls) == 3:
                return httpx.Response(401, text="private")
            if name == "ollama":
                assert "authorization" not in request.headers
                return httpx.Response(
                    200,
                    json={
                        "message": {"content": CONTENT},
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 20,
                        "eval_count": 5,
                    },
                )
            return httpx.Response(200, json=reply())

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as backend:
            svc.model.client = backend
            payload = {
                "question": REQ.question,
                "today": str(TODAY),
                "board": "academic",
            }
            r = await client.post("/v1/answer", json=payload)
            assert r.json() == {"answer": "본관입니다.", "notice_ids": [82]}
            assert svc.gather.await_args.args[0].board == "academic"
            assert (await client.post("/v1/answer", json=payload)).status_code == 502
            error = await client.post("/v1/answer", json=payload)
            assert error.status_code == 503 and error.json() == {
                "detail": "backend_unavailable"
            }
            svc.gather.return_value = evidence(status="insufficient")
            assert (await client.post("/v1/answer", json=payload)).json()[
                "notice_ids"
            ] == []
            assert calls == ["127.0.0.1" if name == "ollama" else "openrouter.ai"] * 3


@pytest.mark.anyio
async def test_retry_disabled():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(503, headers={"Retry-After": "0"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        with pytest.raises(Unavailable):
            await OpenRouter(c, config(openrouter_max_retries=0)).generate(ASK)
    assert len(requests) == 1


@pytest.mark.anyio
async def test_hybrid_direct_answers_never_reach_openrouter():
    def forbidden(_):
        pytest.fail("Unexpected network request")

    async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden)) as c:
        provider = OpenRouter(c, config())
        countdown = REQ.model_copy(update={"question": "신청 마감까지 며칠 남았어?"})
        r = await generate(
            countdown,
            evidence(
                operation="date",
                status="computed",
                value=2,
                unit="일",
                selected_ids=[82],
            ),
            "hybrid",
            provider,
        )
        assert r.path == "direct" and r.result.notice_ids == [82]
        wrong = REQ.model_copy(update={"board": "general"})
        assert (await generate(wrong, evidence(), "hybrid", provider)).path == "abstain"


@pytest.mark.anyio
async def test_concurrent_requests_share_the_same_limit():
    active = peak = 0

    async def respond(_):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return httpx.Response(200, json=reply())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        model = OpenRouter(c, config(openrouter_concurrency=2))
        await asyncio.gather(*(model.generate(ASK) for _ in range(6)))
    assert peak == 2


@pytest.mark.anyio
async def test_mask_before_prompt_limits_and_before_post():
    # Both identifiers straddle the field cutoffs. Matching after truncation
    # alone would leak a prefix.
    result = evidence()
    result.evidence[0].title = "가" * 132 + " 2029-000012"
    result.evidence[0].body = "나" * 842 + " +82 10-0000-0000"
    question = "「별빛」 담당자 +82 10-0000-0000, 학번 2029-000012"

    def respond(request):
        prompt = json.loads(request.content)["messages"][1]["content"]
        assert "2029-" not in prompt and "+82" not in prompt
        assert prompt.count("[비공개]") == 4
        return httpx.Response(
            200, json=reply(content='{"answer":"학번 2029-000012","refs":[1]}')
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        response = await generate(
            REQ.model_copy(update={"question": question}),
            result,
            "hybrid",
            OpenRouter(client, config()),
        )
    assert response.result.answer == "학번 [비공개]"
    assert response.result.notice_ids == [82]
