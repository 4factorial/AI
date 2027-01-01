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


def eligibility_notice(body="신청 대상: 2학년 재학생", **fields):
    return notice().model_copy(
        update={
            "body": body,
            "condition_checks": {"grades": True, "enrollment": True},
            **fields,
        }
    )


def pending_eligibility(hit):
    return result(
        operation="unsupported",
        status="unsupported",
        value=None,
        unit=None,
        selected_ids=[],
        evidence=[hit],
    )


def fake_model():
    model = AsyncMock()
    model.generate.return_value = Completion.model_validate(completion())
    return model


@pytest.mark.anyio
@pytest.mark.parametrize(
    "part",
    [
        "신청 방법",
        "신청 절차",
        "접수 경로",
        "신청 링크",
        "제출 서류",
        "문의처",
        "참가비",
        "면접 장소",
        "자격 조건",
    ],
)
async def test_deadline_alone_does_not_complete_multiple_requests(part):
    req = ReasonRequest(
        question=f"「별빛 연수」 신청 마감은 언제고 {part}은 뭐야?", today=TODAY
    )
    hit = notice().model_copy(update={"body": "마감: 2028-04-03\n신청 방법: 학교 포털"})
    r = result(value="2028-04-03", unit=None, evidence=[hit])
    model = fake_model()
    out = await generate(req, r, "hybrid", model)
    assert out.path == "model"
    prompt = model.generate.await_args.args[0].prompt
    assert "2028-04-03" in prompt and "학교 포털" in prompt and "확정된 계산" in prompt
    assert part in prompt


@pytest.mark.anyio
@pytest.mark.parametrize(
    "question",
    [
        "재학생 자격이랑 절차 알려줘",
        "재학생 신청 링크 알려줘",
        "2학년 재학생인데 면접 필수야?",
        "2학년 재학생 토익 500점으로 지원할 수 있나요?",
        "2학년 재학생 GPA 2.5로 지원 가능?",
        "2학년 재학생이고 한국사 3급이야. 지원 가능해?",
        "재학생 해외 체류 경험도 조건이야?",
        "2학년 재학생 신청할 수 있어? 봉사 시간도 필요해?",
    ],
)
async def test_partial_checks_reach_model_with_conditions(question):
    req = ReasonRequest(question="「별빛 연수」 " + question, today=TODAY)
    model = fake_model()
    out = await generate(
        req, pending_eligibility(eligibility_notice()), "hybrid", model
    )
    assert out.path == "model"
    prompt = model.generate.await_args.args[0].prompt
    assert "부분 판정" in prompt and "학년" in prompt and "재학 상태" in prompt


@pytest.mark.anyio
@pytest.mark.parametrize(
    "requirement",
    [
        "토익 750점 이상",
        "평점 3.0 이상",
        "봉사 시간 40시간 이상",
        "면접 필수",
        "소득 5분위 이하",
    ],
)
async def test_other_notice_criteria_prevent_positive_shortcut(requirement):
    req = ReasonRequest(
        question="「별빛 연수」 2학년 재학생도 지원 가능해?", today=TODAY
    )
    r = pending_eligibility(
        eligibility_notice("신청 대상: 2학년 재학생\n" + requirement)
    )
    model = fake_model()
    out = await generate(req, r, "hybrid", model)
    assert out.path == "model"
    assert requirement in model.generate.await_args.args[0].prompt


@pytest.mark.anyio
@pytest.mark.parametrize("title", ["별빛 연수", "숙명여자대학교 겨울 연수"])
async def test_eligibility_retries_missing_title_and_rechecks_question(title):
    req = ReasonRequest(
        question=f"「{title}」 3학년 재학생도 지원 가능해?",
        today=TODAY,
        board="academic",
        origin="attachment",
    )
    first = notice(10, "다른 겨울 공지", "academic")
    match = eligibility_notice(title=title, board="academic")
    svc = Mock(
        search=AsyncMock(side_effect=[Mock(hits=[first]), Mock(hits=[match, match])])
    )
    provider = AnswerService(
        svc, config(answer_mode="hybrid", evidence_recovery="adaptive"), fake_model()
    )
    r = await provider.gather(req)
    assert svc.search.await_count == 2
    query = svc.search.await_args.args[0]
    assert query.question == ("별빛 연수" if title == "별빛 연수" else "숙대 동계 연수")
    assert (query.board, query.origin, query.limit) == ("academic", "attachment", 10)
    assert svc.search.await_args.kwargs["today"] == TODAY
    assert r.candidate_ids == [10, 71] and r.added_ids == [71]
    assert r.evidence[0].condition_checks["grades"] is False
    assert match.condition_checks["grades"] is True
    out = await generate(req, r, "hybrid", provider.model)
    assert out.result.notice_ids == [71]
    assert "일치하지 않습니다" in out.result.answer


@pytest.mark.anyio
async def test_retry_does_not_escape_inferred_board_or_origin():
    req = ReasonRequest(
        question="학사공지에서 「별빛 연수」 재학생 자격 알려줘",
        today=TODAY,
        origin="notice",
    )
    wrong_board = eligibility_notice(origin="notice")
    wrong_origin = eligibility_notice(board="academic", analysis_id=128)
    svc = Mock(
        search=AsyncMock(
            side_effect=[Mock(hits=[]), Mock(hits=[wrong_board, wrong_origin])]
        )
    )
    model = fake_model()
    r = await AnswerService(svc, config(answer_mode="hybrid"), model).gather(req)
    assert not r.evidence and not r.added_ids
    assert svc.search.await_args.args[0].board == "academic"
    assert (await generate(req, r, "hybrid", model)).path == "abstain"
    model.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_eligibility_does_not_retry_a_resolved_notice():
    req = ReasonRequest(question="「별빛 연수」 재학생 자격 알려줘", today=TODAY)
    svc = Mock(search=AsyncMock(return_value=Mock(hits=[eligibility_notice()])))
    r = await AnswerService(svc, config(answer_mode="hybrid"), fake_model()).gather(req)
    svc.search.assert_awaited_once()
    assert not r.added_ids and len(r.evidence) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("value,txt", [(-1, "1일 지났습니다."), (3, "3일 남았습니다.")])
async def test_total_countdown_preserves_direction(value, txt):
    req = ReasonRequest(
        question="「별빛 연수」 신청 마감까지 총 며칠 남았어?", today=TODAY
    )
    out = await generate(req, result(value=value), "hybrid", fake_model())
    assert out.path == "direct" and out.result.answer == txt


@pytest.mark.anyio
async def test_total_course_days_are_a_duration():
    req = ReasonRequest(question="수업 시작부터 종료까지 총 며칠이야?", today=TODAY)
    out = await generate(req, result(value=5), "hybrid", fake_model())
    assert out.result.answer == "5일입니다."


@pytest.mark.anyio
@pytest.mark.parametrize(
    "time,rendered",
    [
        ("23:59:59", "23시 59분 59초"),
        ("00:00:01", "00시 00분 01초"),
        ("09:00:30", "09시 00분 30초"),
        ("08:30:00", "08시 30분"),
    ],
)
async def test_second_precision_deadline(time, rendered):
    q = ReasonRequest(question="신청 마감 시각을 알려줘", today=TODAY)
    r = result(value=f"2028-02-29T{time}+09:00", unit=None)
    out = await generate(q, r, "hybrid", fake_model())
    assert out.result.answer == f"2028년 02월 29일 {rendered}입니다."


@pytest.mark.anyio
async def test_comparison_preserves_nonzero_seconds():
    r = result(
        operation="compare",
        value=None,
        unit=None,
        operands={71: "2028-02-29T23:59:59+09:00", 82: "2028-03-01T00:00:01+09:00"},
        evidence=[notice(), notice(82, "푸른 연수")],
    )
    out = await generate(QUERY, r, "hybrid", fake_model())
    assert "59초" in out.result.answer and "01초" in out.result.answer
    assert out.result.notice_ids == [71, 82]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "question",
    [
        "「별빛 연수」 마감일은 언제야? 그리고 신청 방법은 뭐야?",
        "「별빛 연수」 마감일과 접수 절차 알려줘",
        "「별빛 연수」 마감일 알려줘, 접수 절차도 알려줘",
        "「별빛 연수」 마감일까지 며칠 남았고 2학년도 신청 가능해?",
    ],
)
async def test_same_notice_follow_up_uses_verified_date_and_source(question):
    hit = notice().model_copy(
        update={"body": "신청 마감: 2028-04-03\n신청 방법: 학교 포털\n신청 대상: 2학년"}
    )
    svc = Mock(search=AsyncMock(return_value=Mock(hits=[hit])))
    model = fake_model()
    service = AnswerService(
        svc, config(answer_mode="hybrid", entity_linking="adaptive"), model
    )
    await service.answer(question, TODAY)
    model.generate.assert_awaited_once()
    prompt = model.generate.await_args.args[0].prompt
    assert question in prompt and "확정된 계산" in prompt and "학교 포털" in prompt


@pytest.mark.anyio
async def test_missing_condition_dimension_uses_model():
    hit = eligibility_notice(condition_checks={"grades": True})
    req = ReasonRequest(
        question="「별빛 연수」 2학년 휴학생도 지원할 수 있어?", today=TODAY
    )
    out = await generate(req, pending_eligibility(hit), "hybrid", fake_model())
    assert out.path == "model"


@pytest.mark.anyio
@pytest.mark.parametrize("refs,expected", [([1], True), ([], False)])
async def test_procedure_keeps_only_cited_target(refs, expected):
    req = ReasonRequest(
        question="「별빛 연수」 2학년 재학생인데 면접 필수야?", today=TODAY
    )
    hit = eligibility_notice("신청 대상: 2학년 재학생\n면접 필수")
    model = fake_model()
    model.generate.return_value = Completion.model_validate(
        completion(json.dumps({"answer": "면접이 필수입니다.", "refs": refs}))
    )
    out = await generate(req, pending_eligibility(hit), "hybrid", model)
    assert ("2학년 재학생" in out.result.answer) is expected
    assert bool(out.result.notice_ids) is expected


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_title_retry_uses_original_grade(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())
        db.execute("UPDATE crawl.notices SET title='별빛 연수' WHERE notice_id='a'")
        db.execute(
            "UPDATE crawl.chunks SET body='별빛 연수\n신청 대상: 2학년 재학생' WHERE notice_id='a'"
        )
        db.execute(
            "UPDATE crawl.chunks SET body='3학년 재학생 지원 조건을 알려줘' WHERE notice_id='b'"
        )
    app = create_app(
        settings.model_copy(
            update={"answer_mode": "hybrid", "query_mode": "conditions"}
        )
    )
    req = ReasonRequest(
        question="「별빛 연수」 3학년 재학생 지원 조건을 알려줘",
        today=TODAY,
        limit=1,
        board="general",
        origin="attachment",
    )
    async with app.router.lifespan_context(app):
        outcome = await app.state.answers.gather(req)
    assert outcome.candidate_ids == [82, 71] and outcome.added_ids == [71]
    assert outcome.evidence[0].condition_checks == {"grades": False, "enrollment": True}


@pytest.mark.anyio
async def test_today_to_deadline_is_a_countdown_not_a_course_duration():
    req = ReasonRequest(question="오늘부터 마감까지 총 며칠이야?", today=TODAY)
    out = await generate(req, result(value=6), "hybrid", fake_model())
    assert out.result.answer == "6일 남았습니다."


@pytest.mark.anyio
@pytest.mark.parametrize("separator", ["~", "∼", "～", "부터"])
async def test_course_range_is_not_remaining_time(separator):
    hit = notice().model_copy(update={"body": "수업 기간: 2028-05-01 ~ 2028-05-06"})
    service = AnswerService(
        Mock(search=AsyncMock(return_value=Mock(hits=[hit]))),
        config(answer_mode="hybrid"),
        fake_model(),
    )
    r = await service.answer(
        f"「별빛 연수」 수업 시작{separator}종료까지 총 며칠이야?", TODAY
    )
    assert r.answer == "6일입니다." and r.notice_ids == [71]


@pytest.mark.anyio
@pytest.mark.parametrize("separator", ["~", "∼", "부터"])
async def test_today_range_is_still_a_countdown(separator):
    svc = AnswerService(
        Mock(search=AsyncMock(return_value=Mock(hits=[notice()]))),
        config(answer_mode="hybrid"),
        fake_model(),
    )
    r = await svc.answer(
        f"「별빛 연수」 오늘{separator}신청 마감까지 총 며칠이야?", TODAY
    )
    assert r.answer == "2일 남았습니다."


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("2028-02-28 15:30 기준 신청 시작부터 마감까지 며칠?", "3일입니다."),
        ("2028-02-29 12:00 기준 접수 시작일과 마감일 사이 며칠?", "1일입니다."),
        ("2028-02-29 12:00 기준 신청 시작~마감까지 양끝 포함 며칠?", "3일입니다."),
        ("2028-02-29 12:00 기준 신청 시작부터 마감까지 몇 분?", "3,270분입니다."),
        (
            "2028-02-29 12:00 기준 신청 시작부터 마감까지 몇 시간 몇 분?",
            "54시간 30분입니다.",
        ),
        ("2028-02-29 12:00 기준 마감까지 몇 시간 몇 분?", "27시간 30분 남았습니다."),
        ("2028-03-01 15:50 기준 마감까지 몇 시간 몇 분?", "0시간 20분 지났습니다."),
        ("2028-02-28 15:30부터 마감까지 몇 시간?", "48시간 남았습니다."),
        ("2028-02-28 15:30부터 마감까지 양끝 포함 며칠?", "3일입니다."),
        ("2028-02-28 15:30부터 마감까지 양끝 제외 며칠?", "1일입니다."),
    ],
)
async def test_reference_and_period_have_separate_roles(question, expected):
    hit = notice().model_copy(
        update={"body": "신청 기간: 2028-02-28 09:00 ~ 2028-03-01 15:30"}
    )
    svc = AnswerService(
        Mock(search=AsyncMock(return_value=Mock(hits=[hit]))),
        config(answer_mode="hybrid"),
        fake_model(),
    )
    out = await svc.answer(f"「별빛 연수」 {question}", TODAY)
    assert out.answer == expected and out.notice_ids == [71]


@pytest.mark.anyio
async def test_uncertain_extension_cannot_be_used_for_countdown():
    hit = notice().model_copy(
        update={
            "body": "신청 기간: 2028-02-28 ~ 2028-03-01 (연장: 2028-03-03) 또는 2028-03-04"
        }
    )
    svc = AnswerService(
        Mock(search=AsyncMock(return_value=Mock(hits=[hit]))),
        config(answer_mode="hybrid"),
        fake_model(),
    )
    out = await svc.answer("「별빛 연수」 신청 마감까지 며칠?", TODAY)
    assert not out.notice_ids and "확인" in out.answer
