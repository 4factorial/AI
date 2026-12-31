from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.reasoning.engine import ReasonRequest
from app.reasoning.service import reason
from app.schemas import NoticeAnalysis, RagResult

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


KEY = "synthetic-test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUESTION = {"question": "  신청 기간은?  ", "today": "2026-12-30"}
NOTICE = {
    "title": "모집",
    "body": "",
    "posted_date": "2026-12-29",
    "attachment_text": "첨부",
}
EMBED = {"model": MODEL, "input": ["첫째", "둘째"]}


class FakeRag:
    async def answer(self, question, today):
        assert question == "신청 기간은?"
        assert today == date(2026, 12, 30)
        return RagResult(answer="내일까지", notice_ids=[17])

    async def analyze(self, notice):
        assert notice.attachment_text == "첨부"
        return NoticeAnalysis(
            category="행사",
            application_start_at=None,
            application_start_has_time=False,
            application_end_at="2026-12-31T13:00:00+09:00",
            application_end_has_time=True,
            target="재학생",
            application_method=None,
        )


class FakeEncoder:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts):
        assert texts == EMBED["input"]
        return self.vectors


@pytest.fixture
async def client():
    from contextlib import AsyncExitStack

    async with AsyncExitStack() as resources:

        async def connect(key=KEY, **providers):
            config = Settings(
                _env_file=None,
                ai_api_key=key,
                local_embeddings=False,
                embedding_model=MODEL,
            )
            transport = ASGITransport(app=create_app(config, **providers))
            return await resources.enter_async_context(
                AsyncClient(transport=transport, base_url="http://test", headers=AUTH)
            )

        yield connect


async def test_health_and_missing_config(client):
    api = await client(key=None)
    assert (await api.get("/health")).json() == {"status": "ok"}
    assert (await api.post("/v1/answer", json=QUESTION)).status_code == 503


@pytest.mark.parametrize(
    ("path", "payload"),
    [("answer", QUESTION), ("embeddings", EMBED)],
)
async def test_no_fake_success(client, path, payload):
    api = await client()
    route = f"/v1/{path}"
    assert (await api.post(route, json=payload)).status_code == 503
    assert (
        await api.post(route, json=payload, headers={"Authorization": "Bearer wrong"})
    ).status_code == 401
    api.headers.pop("Authorization")
    assert (await api.post(route, json=payload)).status_code == 401


@pytest.mark.parametrize("scope", [{}, {"board": None}])
async def test_rag_contract(client, scope):
    api = await client(rag=FakeRag())
    assert (await api.post("/v1/answer", json=QUESTION | scope)).json() == {
        "answer": "내일까지",
        "notice_ids": [17],
    }
    result = await api.post("/v1/analyze", json=NOTICE)
    assert result.status_code == 200
    assert result.json() == {
        "category": "행사",
        "application_start_at": None,
        "application_start_has_time": False,
        "application_end_at": "2026-12-31T13:00:00+09:00",
        "application_end_has_time": True,
        "target": "재학생",
        "application_method": None,
    }


@pytest.mark.parametrize("board", ["general", "academic"])
async def test_answer_passes_selected_board(client, board):
    rag = AsyncMock()
    rag.answer.return_value = RagResult(answer="내일까지", notice_ids=[17])
    api = await client(rag=rag)
    payload = QUESTION | {"board": board}
    result = await api.post("/v1/answer", json=payload)
    assert result.status_code == 200
    assert result.json() == {"answer": "내일까지", "notice_ids": [17]}
    rag.answer.assert_awaited_once_with("신청 기간은?", date(2026, 12, 30), board=board)

    unconfigured = await client()
    response = await unconfigured.post("/v1/answer", json=payload)
    assert response.status_code == 503
    assert response.json() == {"detail": "rag_not_configured"}


@pytest.mark.parametrize("board", ["all", "", "GENERAL", "academic ", 1, False, []])
async def test_invalid_board_does_not_reach_provider(client, board):
    rag = AsyncMock()
    api = await client(rag=rag)
    response = await api.post("/v1/answer", json=QUESTION | {"board": board})
    assert response.status_code == 422
    rag.answer.assert_not_awaited()


@pytest.mark.integration
async def test_answer_board_isolates_same_title_deadlines(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())
        db.execute("UPDATE crawl.notices SET category='academic' WHERE notice_id='b'")
        db.execute("""UPDATE crawl.chunks SET body='가상 공지 신청 마감: ' ||
            CASE WHEN notice_id='a' THEN '2026-12-31' ELSE '2027-01-02' END""")

    class ReasoningRag(FakeRag):
        async def answer(self, question, today, board=None):
            req = ReasonRequest(question=question, today=today, board=board)
            result = await reason(app.state.retriever, req)
            return RagResult(
                answer=f"{result.value}일" if result.status == "computed" else "보류",
                notice_ids=result.selected_ids,
            )

    app = create_app(settings, rag=ReasoningRag())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer test-only"},
        ) as api,
    ):
        for board, expected, ids in [
            ("academic", "3일", [82]),
            ("general", "1일", [71]),
            (None, "보류", []),
        ]:
            payload = {
                "question": "「가상 공지」 신청 마감까지 며칠?",
                "today": "2026-12-30",
                "board": board,
            }
            response = await api.post("/v1/answer", json=payload)
            assert response.status_code == 200
            assert response.json() == {"answer": expected, "notice_ids": ids}


@pytest.mark.parametrize("question", ["  ", "가" * 1001])
async def test_invalid_question(client, question):
    api = await client()
    assert (
        await api.post("/v1/answer", json={**QUESTION, "question": question})
    ).status_code == 422


async def test_openai_embedding_contract(client):
    vectors = [[1.0] + [0.0] * 1023, [0.0] * 1023 + [1.0]]
    api = await client(encoder=FakeEncoder(vectors))
    result = await api.post("/v1/embeddings", json=EMBED)
    assert result.status_code == 200
    data = result.json()["data"]
    assert [item["index"] for item in data] == [0, 1]
    assert [item["embedding"] for item in data] == vectors
    assert (
        await api.post("/v1/embeddings", json={**EMBED, "model": "other"})
    ).status_code == 400


@pytest.mark.parametrize(
    "vectors", [[], [[1.0] * 512] * 2, [[0.0] * 1024] * 2, [[float("nan")] * 1024] * 2]
)
async def test_invalid_backend_vectors(client, vectors):
    api = await client(encoder=FakeEncoder(vectors))
    response = await api.post("/v1/embeddings", json=EMBED)
    assert response.status_code == 502


async def test_sensitive_input_is_not_echoed(client, caplog):
    class Broken:
        def encode(self, texts):
            raise RuntimeError(texts[0])

    api = await client(encoder=Broken())
    for status, inputs in [(422, ["private-text", " "]), (503, ["private-text"])]:
        result = await api.post("/v1/embeddings", json={**EMBED, "input": inputs})
        assert result.status_code == status
        assert "private-text" not in result.text + caplog.text
        assert KEY not in result.text + caplog.text


async def test_default_notice_analysis_contract(client):
    api = await client()
    data = {
        **NOTICE,
        "title": "가상 장학금 모집",
        "body": "12월 31일 13시 마감",
        "attachment_text": "신청대상: 재학생\n접수 방법: 온라인 신청",
    }
    response = await api.post("/v1/analyze", json=data)
    assert response.status_code == 200
    assert response.json() == {
        "category": "장학",
        "application_start_at": None,
        "application_start_has_time": False,
        "application_end_at": "2026-12-31T13:00:00+09:00",
        "application_end_has_time": True,
        "target": "재학생",
        "application_method": "온라인 신청",
    }
    assert (
        await api.post("/v1/analyze", json={**data, "posted_date": "invalid"})
    ).status_code == 422
    api.headers.pop("Authorization")
    assert (await api.post("/v1/analyze", json=data)).status_code == 401
