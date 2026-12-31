import asyncio
import json
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import psycopg
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.generation.ollama import (
    Completion,
    GenerationError,
    Ollama,
    Request,
    Unavailable,
)
from app.generation.prompt import build
from app.generation.service import AnswerService, generate, parse
from app.main import create_app
from app.reasoning.engine import ReasonRequest, ReasonResult, RecoverySource
from app.retrieval.store import Evidence

TODAY = date(2028, 4, 1)
QUERY = ReasonRequest(question="별빛 연수 신청 마감까지 며칠 남았어?", today=TODAY)
ASK = Request("한국어", "질문", None)


def notice(n=71, title="별빛 연수", board="general"):
    return Evidence(
        analysis_id=n,
        notice_id=str(10000 + n),
        title=title,
        notice_url="https://example.org/c",
        source_url="https://example.org/file",
        chunk_id="c",
        locator="1",
        origin="attachment",
        board=board,
        body="신청 마감: 2028-04-03",
        similarity=None,
        score=1,
        bm25=1,
    )


def result(**fields):
    values = {
        "operation": "date",
        "scope": "targets",
        "status": "computed",
        "value": 2,
        "unit": "일",
        "selected_ids": [71],
        "evidence": [notice()],
    }
    return ReasonResult(**(values | fields))


def completion(content='{"answer":"2일 남았습니다.","refs":[1]}', **extra):
    return {
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 120,
        "eval_count": 12,
        "message": {"content": content},
    } | extra


def config(**kw):
    return Settings(_env_file=None, **kw)


@pytest.mark.parametrize(
    "invalid",
    [
        {"answer_mode": "other"},
        {"ollama_model": "a b"},
        {"ollama_url": "https://example.org"},
        {"ollama_url": "http://localhost:11434/path"},
        {"ollama_url": "http://user@localhost"},
        {"answer_timeout_seconds": 0},
        {"answer_timeout_seconds": float("inf")},
    ],
)
def test_config_rejects_invalid_generation_settings(invalid):
    with pytest.raises(ValidationError):
        config(**invalid)


@pytest.mark.parametrize("refs", [[True], [0], [3], [-1], [1.5], ["1"], None, "1"])
def test_invalid_refs_are_not_be_ids(refs):
    with pytest.raises(GenerationError):
        parse(json.dumps({"answer": "안내", "refs": refs}), [71, 82])


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"answer":" ","refs":[1]}',
        '{"answer":"a","refs":[1],"notice_ids":[900]}',
    ],
)
def test_invalid_json_fails_closed(text):
    with pytest.raises(GenerationError):
        parse(text, [71])


def test_refs_preserve_order_deduplicate_and_require_evidence():
    assert parse('{"answer":"응답","refs":[2,1,2]}', [71, 82]).notice_ids == [82, 71]
    assert parse('{"answer":"확인 불가","refs":[1]}', [71]).notice_ids == []
    assert "근거없음" not in parse('{"answer":"근거없음","refs":[]}', [71]).answer


@pytest.mark.parametrize(
    "mode",
    [
        "basic",
        "few_shot",
        "structured",
        "evidence",
        "calculation",
        "adaptive",
        "hybrid",
    ],
)
def test_prompts_are_scoped_and_bounded(mode):
    r = result()
    r.recovery = [
        RecoverySource(
            chunk_id=None,
            inferred_dates=[],
            analysis_id=71,
            method="parent",
            origin="notice",
            source_url="https://example.org",
            locator="body",
            excerpt="정정 기한",
        ),
        RecoverySource(
            chunk_id=None,
            inferred_dates=[],
            analysis_id=94,
            method="chunk",
            origin="notice",
            source_url="https://example.org",
            locator="body",
            excerpt="범위 밖",
        ),
    ]
    r.evidence[0].body = "fake@example.org" + "긴 본문" * 5000
    c = build(QUERY, r, mode)
    assert "정정 기한" in c.request.prompt and "범위 밖" not in c.request.prompt
    assert "fake@example.org" not in c.request.prompt
    assert "10071" not in c.request.prompt
    assert len((c.request.system + c.request.prompt).encode()) <= 7500
    if mode in ("basic", "few_shot"):
        assert c.request.schema is None
    else:
        assert c.request.schema["properties"]["refs"]["items"]["enum"] == [1]
    assert ("확정된 계산" in c.request.prompt) == (
        mode in ("calculation", "adaptive", "hybrid")
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "fields",
    [
        {"missing": ["다른 공지"]},
        {"status": "partial"},
        {"status": "insufficient"},
        {"evidence": []},
        {"evidence": [notice(board="academic")]},
    ],
)
async def test_no_generation_when_missing_or_out_of_scope(fields):
    model = AsyncMock()
    req = QUERY.model_copy(update={"board": "general"})
    out = await generate(req, result(**fields), "adaptive", model)
    assert out.result.notice_ids == [] and out.path == "abstain"
    model.generate.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "v,unit,text",
    [
        (2, "일", "2일 남"),
        (-3, "일", "3일 지"),
        ("open", None, "신청 기간"),
        ("2028-04-03T14:00:00+09:00", None, "14시"),
        (True, None, "맞습니다"),
    ],
)
async def test_hybrid_uses_verified_value(v, unit, text):
    model = AsyncMock()
    out = await generate(QUERY, result(value=v, unit=unit), "hybrid", model)
    assert text in out.result.answer and out.result.notice_ids == [71]
    assert out.path == "direct" and out.input_tokens == out.output_tokens == 0
    model.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_comparisons_cite_both_but_lists_only_selected():
    hits = [notice(), notice(82, "달빛 행사")]
    r = result(
        operation="compare",
        value=None,
        unit="명",
        operands={71: 10, 82: 5},
        evidence=hits,
    )
    out = await generate(QUERY, r, "hybrid", AsyncMock())
    assert out.result.notice_ids == [71, 82] and "5명" in out.result.answer
    r = result(operation="list", value=None, unit=None, evidence=hits)
    out = await generate(QUERY, r, "hybrid", AsyncMock())
    assert out.result.notice_ids == [71] and "달빛" not in out.result.answer
    assert "달빛" not in build(QUERY, r, "adaptive").request.prompt
    out = await generate(
        QUERY, result(operation="list", selected_ids=[]), "hybrid", AsyncMock()
    )
    assert out.path == "empty" and not out.result.notice_ids


@pytest.mark.anyio
async def test_ollama_shape_and_concurrency():
    running = 0

    async def respond(request):
        nonlocal running
        assert (
            request.url.path == "/api/chat" and "authorization" not in request.headers
        )
        data = json.loads(request.content)
        assert (
            data["model"] == "gemma4:26b" and not data["stream"] and not data["think"]
        )
        assert data["options"]["temperature"] == 0
        assert data["format"]["properties"]["refs"]["items"]["enum"] == [1]
        running += 1
        await asyncio.sleep(0.01)
        assert running == 1
        running -= 1
        return httpx.Response(200, json=completion())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        model = Ollama(c, config())
        answers = await asyncio.gather(
            *(generate(QUERY, result(), "structured", model) for _ in range(3))
        )
    assert all(
        (r.input_tokens, r.output_tokens, r.result.notice_ids) == (120, 12, [71])
        for r in answers
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad",
    [
        {"done": False},
        {"done_reason": "length"},
        {"prompt_eval_count": -1},
        {"message": {}},
    ],
)
async def test_incomplete_ollama_response(bad):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json=completion(**bad))
        )
    ) as c:
        with pytest.raises(GenerationError):
            await Ollama(c, config()).generate(ASK)


@pytest.mark.anyio
async def test_unavailable_model_does_not_leak_body():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(503, text="private"))
    ) as c:
        with pytest.raises(Unavailable) as exc:
            await Ollama(c, config()).generate(ASK)
        assert "private" not in str(exc.value)


@pytest.mark.anyio
async def test_timeout_includes_retrieval():
    svc = AnswerService(
        Mock(), config(answer_mode="hybrid", answer_timeout_seconds=0.01), AsyncMock()
    )

    async def wait(req):
        await asyncio.sleep(1)

    svc.gather = wait
    with pytest.raises(TimeoutError):
        await svc.answer("질문", TODAY)


@pytest.mark.integration
@pytest.mark.anyio
async def test_answer_endpoint_with_real_retrieval_and_board(
    settings, test_url, monkeypatch
):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())
        db.execute("UPDATE crawl.notices SET title='별빛 연수'")
        db.execute("UPDATE crawl.notices SET category='academic' WHERE notice_id='b'")
        db.execute("""UPDATE crawl.chunks SET body='별빛 연수 신청 마감: ' ||
            CASE WHEN notice_id='a' THEN '2028-04-03' ELSE '2028-04-04' END""")
    app = create_app(settings.model_copy(update={"answer_mode": "hybrid"}))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        route = "/v1/answer"
        req = {
            "question": "「별빛 연수」 신청 마감까지 며칠?",
            "today": TODAY.isoformat(),
            "board": "academic",
        }
        assert (await client.post(route, json=req)).status_code == 401
        client.headers["Authorization"] = "Bearer test-only"
        model = AsyncMock(
            return_value=Completion.model_validate(
                completion('{"answer":"행사입니다.","refs":[1]}')
            )
        )
        monkeypatch.setattr(app.state.answers.model, "generate", model)
        r = (await client.post(route, json=req)).raise_for_status().json()
        assert r["notice_ids"] == [82] and "3일" in r["answer"]
        model.assert_not_awaited()
        req["question"] = "「별빛 연수」에 관해 설명해줘."
        r = (await client.post(route, json=req)).raise_for_status().json()
        assert r == {"answer": "행사입니다.", "notice_ids": [82]}
        model.side_effect = GenerationError()
        assert (await client.post(route, json=req)).status_code == 502
        model.side_effect = Unavailable()
        assert (await client.post(route, json=req)).status_code == 503
        req["board"] = "all"
        assert (await client.post(route, json=req)).status_code == 422


@pytest.mark.parametrize(
    "answer",
    [
        "주차비에 대한 정보는 확인 불가합니다.",
        "제공된 자료에서 확인할 수 없습니다.",
        "현재 접수 일정에 대한 정보가 없습니다.",
        "기숙사 배정 기준이 명시되어 있지 않습니다.",
    ],
)
def test_refusal_does_not_cite_a_notice(answer):
    r = parse(json.dumps({"answer": answer, "refs": [1]}), [71])
    assert r.notice_ids == [] and r == parse('{"answer":"확인 불가","refs":[]}', [71])


def test_keep_verified_partial_fact_and_negative_eligibility():
    for answer in (
        "실습실은 201호이며, 개방 시간은 확인할 수 없습니다.",
        "졸업생은 지원할 수 없습니다.",
    ):
        assert parse(json.dumps({"answer": answer, "refs": [1]}), [71]).notice_ids == [
            71
        ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "grade,expected",
    [(True, "조건이 일치합니다"), (False, "조건이 일치하지 않습니다"), (None, "확인")],
)
async def test_eligibility_is_limited_to_checked_dimensions(grade, expected):
    hit = notice().model_copy(
        update={
            "body": "신청 대상: 3학년 재학생",
            "condition_checks": {"grades": grade, "enrollment": True},
        }
    )
    req = ReasonRequest(
        question="「별빛 연수」 재학생 지원 조건을 알려줘.", today=TODAY
    )
    r = result(
        operation="unsupported",
        status="unsupported",
        value=None,
        unit=None,
        selected_ids=[],
        evidence=[hit],
    )
    model = AsyncMock()
    out = await generate(req, r, "hybrid", model)
    assert expected in out.result.answer
    assert out.result.notice_ids == ([] if grade is None else [71])
    assert "지원 가능합니다" not in out.result.answer
    model.generate.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "question",
    [
        "재학생 지원 방법을 알려줘.",
        "재학생 평점 3.0도 받을 수 있어?",
        "2월 20일에 지원해도 돼?",
    ],
)
async def test_grade_does_not_decide_other_requirements(question):
    hit = notice().model_copy(
        update={"body": "신청 대상: 3학년 재학생", "condition_checks": {"grades": True}}
    )
    r = result(
        operation="unsupported",
        status="unsupported",
        value=None,
        unit=None,
        selected_ids=[],
        evidence=[hit],
    )
    model = AsyncMock()
    model.generate.return_value = Completion.model_validate(
        completion('{"answer":"확인 불가","refs":[]}')
    )
    out = await generate(
        ReasonRequest(question=question, today=TODAY), r, "hybrid", model
    )
    assert out.result.notice_ids == [] and out.path == "model"


def test_be_can_store_answer_and_source_ids():
    from app.schemas import RagResult

    answer = parse(json.dumps({"answer": "신청\x00 안내", "refs": [1]}), [2**63 - 1])
    assert answer.answer == "신청 안내"
    with pytest.raises(GenerationError):
        parse(json.dumps({"answer": "\x00", "refs": [1]}), [71])
    with pytest.raises(ValidationError):
        RagResult(answer="공지", notice_ids=[2**63])
