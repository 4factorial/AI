from contextlib import nullcontext
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from psycopg.types.json import Jsonb

from app.db.pool import Database
from app.main import create_app
from app.reasoning.context import Context, Passage, adjacent, read_context
from app.reasoning.engine import ReasonRequest
from app.reasoning.recovery import canonical
from app.reasoning.recovery_dates import infer_year, normalize
from app.reasoning.service import reason, resolve, targets
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence


def seed(body="첫 번째 부분", **fields):
    values = {
        "analysis_id": 71,
        "notice_id": "a",
        "title": "가상 강좌",
        "board": "general",
        "notice_url": "https://example.org/notice",
        "source_url": "https://example.org/notice",
        "chunk_id": "part",
        "locator": "body",
        "body": body,
        "origin": "notice",
        "similarity": None,
        "bm25": 1,
        "score": 1,
    }
    return Evidence(**(values | fields))


def request(question="신청 마감까지 며칠?", **kw):
    return ReasonRequest(
        question=question, today=date(2027, 1, 3), targets=["가상 강좌"], **kw
    )


@pytest.mark.parametrize(
    "raw,posted,title,year",
    [
        ("1/6(수)", "2026-12-28", "2027학년도 1학기", 2027),
        ("12/30", "2027-01-02", "2026학년도 동계", 2026),
        ("1/6(월)", "2026-12-28", "2027학년도 1학기", None),
        ("1/6", None, "2027학년도", None),
        ("1/6", "2027-01-02", "2021학년도", None),
        ("2/29", "2027-01-02", "", None),
        ("2/29", "2028-01-02", "", 2028),
        ("8/20", "2027-01-02", "", None),
        ("1/6", "bad-date", "", None),
        ("1/6", "2027-01-02", "2026학년도와 2027학년도", None),
        ("2025-01-06", "2027-01-02", "", None),
    ],
)
def test_inference_uses_posted_date_not_current_year(raw, posted, title, year):
    assert infer_year(raw, posted, title) == year


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("신청 기한: 1/6 15:00", "신청 기한: 2027.1/6 15:00"),
        ("지원기한: 1월 6일(수) 오후 15시", "지원기한: 2027년1월 6일(수) 15시"),
        ("수강신청기간: 1/6 15:00", "수강신청기간: 1/6 15:00"),
        ("신청 기간: 2027.1.3 ~ 6(수)", "신청 기간: 2027.1.3 ~ 6일(수)"),
        ("신청기한: 1/6(월)", "신청기한: 1/6(월)"),
    ],
)
def test_date_normalization(raw, expected):
    body, _ = normalize(raw, "가상", "2026-12-28", years=True, flexible=True)
    assert body == expected


@pytest.mark.parametrize(
    "formal,short",
    [
        ("숙명여자대학교", "숙대"),
        ("서울과학기술대학교", "서울과기대"),
        ("성신여자대학교", "성신여대"),
    ],
)
def test_alias_and_semester(formal, short):
    assert canonical(formal) == short
    req = ReasonRequest(
        question=f"{formal} 2027학년도 겨울 학점교류 마감일", today="2027-01-01"
    )
    (name,) = targets(req, aliases=True)
    winter = seed(title=f"2027학년도 동계 수강안내({short})")
    summer = seed(title=f"2027학년도 하계 수강안내({short})")
    assert resolve(name, [summer, winter], True) == winter
    assert (
        resolve(name, [winter, winter.model_copy(update={"analysis_id": 80})], True)
        is None
    )


def test_adjacent_in_source_order_not_by_hash():
    hit = seed("중간", chunk_id="bbb")
    parts = [
        Passage(key, "notice", hit.source_url, "body", body)
        for key, body in [("aaa", "마지막"), ("zzz", "시작"), ("bbb", "중간")]
    ]
    ctx = Context(None, "시작 중간 마지막", parts)
    assert [p.chunk_id for p in adjacent(hit, ctx)] == ["zzz", "bbb", "aaa"]


def test_adjacent_never_crosses_attachment_urls():
    hit = seed(origin="attachment", locator="3")
    parts = [
        Passage(k, "attachment", url, loc, "본문")
        for k, url, loc in [
            ("part", hit.source_url, "3"),
            ("other", "other", "2"),
            ("next", hit.source_url, "4"),
            ("far", hit.source_url, "7"),
        ]
    ]
    assert [x.chunk_id for x in adjacent(hit, Context(None, "", parts))] == [
        "part",
        "next",
    ]


@pytest.mark.anyio
async def test_success_skips_expansion():
    svc = Mock()
    r = await reason(
        svc, request(), initial=[seed("신청 마감: 2027-01-06")], recovery="adaptive"
    )
    assert r.value == 3 and "recovery" not in r.model_dump()
    svc.database.repository.assert_not_called()


@pytest.fixture
def database(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())
        db.execute(
            "UPDATE crawl.notices SET title='가상 강좌', source_url=%s, published_at='2026-12-28',payload=%s WHERE notice_id='a'",
            (
                seed().notice_url,
                Jsonb({"content": "첫 번째 부분 신청 기한: 1/6(수) 오후 15시까지"}),
            ),
        )
        db.execute(
            "UPDATE crawl.chunks SET body=%s,source_url=%s,origin='notice',locator='body' WHERE notice_id='a'",
            (seed().body, seed().source_url),
        )
        db.execute("""INSERT INTO crawl.chunks VALUES
        ('kau-main','a','zz','notice','https://example.org/notice','body','신청 기한: 1/6(수) 오후 15시까지','h1'),
        ('kau-main','a','file','attachment','https://example.org/forms','9','추천 마감: 2027-01-09 17:00','h2')""")
    return Database(settings)


@pytest.mark.integration
@pytest.mark.anyio
async def test_parent_recovery_and_trace(database):
    async with database.pool:
        svc = Retriever(database, None)
        hit = seed()
        baseline = await reason(svc, request(), initial=[hit])
        assert baseline.status == "insufficient" and not baseline.recovery
        r = await reason(svc, request(), initial=[hit], recovery="adaptive")
        assert (r.value, r.status) == (3, "computed")
        assert r.evidence == [hit] and r.candidate_ids == [71]
        assert (
            r.recovery[-1].inferred_dates and "2027" in r.recovery[-1].inferred_dates[0]
        )
        assert r.recovery[-1].source_url == hit.notice_url


@pytest.mark.integration
@pytest.mark.anyio
async def test_recommendation_is_not_student_deadline(database):
    async with database.pool:
        svc = Retriever(database, None)
        q = request("소속 대학 추천 마감까지 며칠?")
        result = await reason(svc, q, initial=[seed()], recovery="adaptive")
        assert result.value == 6
        assert [(s.chunk_id, s.locator, s.origin) for s in result.recovery] == [
            ("file", "9", "attachment")
        ]
        r = await reason(
            svc,
            q.model_copy(update={"origin": "notice"}),
            initial=[seed()],
            recovery="adaptive",
        )
        assert r.status == "insufficient" and not r.recovery


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        "UPDATE crawl.notices SET status='privacy_review'",
        "UPDATE crawl.chunks SET body='changed'",
        "UPDATE crawl.notices SET category='academic'",
        "DELETE FROM public.notice_analyses",
    ],
)
async def test_live_anchor_revalidation(database, test_url, change):
    with psycopg.connect(test_url) as db:
        db.execute(change)
    async with database.pool, database.repository() as repo:
        assert await read_context(repo, seed(), None) is None


@pytest.mark.integration
@pytest.mark.anyio
async def test_cross_origin_and_ambiguous_files(database, test_url):
    with psycopg.connect(test_url) as db:
        db.execute("""INSERT INTO crawl.chunks VALUES
        ('kau-main','a','file2','attachment','https://example.org/other','1','추천 마감: 2027-01-10','h3')""")
    async with database.pool:
        async with database.repository() as repo:
            assert await read_context(repo, seed(), "attachment") is None
            ctx = await read_context(repo, seed(), "notice")
            assert all(p.origin == "notice" for p in ctx.chunks)
        r = await reason(
            Retriever(database, None),
            request("추천 마감까지 며칠?"),
            initial=[seed()],
            recovery="adaptive",
        )
        assert r.status == "insufficient"


@pytest.mark.integration
@pytest.mark.anyio
async def test_endpoint_recovery_settings(database, settings):
    app = create_app(settings.model_copy(update={"evidence_recovery": "adaptive"}))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        payload = request("첫 번째 부분 추천 마감까지 며칠?").model_dump(mode="json")
        assert (await client.post("/v1/reason", json=payload)).status_code == 401
        r = (
            (
                await client.post(
                    "/v1/reason",
                    json=payload,
                    headers={"Authorization": "Bearer test-only"},
                )
            )
            .raise_for_status()
            .json()
        )
        assert r["value"] == 6 and r["recovery"][0]["locator"] == "9"


@pytest.mark.integration
@pytest.mark.anyio
async def test_amount_requires_both_body_and_attachment(database, test_url):
    anchor = seed("월 지원금: 3만원")
    with psycopg.connect(test_url) as db:
        db.execute(
            "UPDATE crawl.notices SET payload=%s WHERE notice_id='a'",
            (Jsonb({"content": anchor.body}),),
        )
        db.execute(
            "UPDATE crawl.chunks SET body=%s WHERE notice_id='a' AND chunk_id='part'",
            (anchor.body,),
        )
        db.execute(
            "UPDATE crawl.chunks SET body='지급 기간: 4개월' WHERE notice_id='a' AND chunk_id='file'"
        )
    async with database.pool:
        svc = Retriever(database, None)
        q = request("지원금 총액은?")
        r = await reason(svc, q, initial=[anchor], recovery="adaptive")
        assert (r.value, r.unit) == (120000, "원")
        assert [x.origin for x in r.recovery] == ["notice", "attachment"]
        assert r.recovery[-1].source_url == "https://example.org/forms"
        restricted = await reason(
            svc,
            q.model_copy(update={"origin": "notice"}),
            initial=[anchor],
            recovery="adaptive",
        )
        assert restricted.status == "insufficient"


@pytest.mark.integration
@pytest.mark.anyio
async def test_attachment_anchor_prefers_host_deadline(database, test_url):
    with psycopg.connect(test_url) as db:
        db.execute(
            "UPDATE crawl.chunks SET body='신청기한: 1/9(토)' WHERE notice_id='a' AND chunk_id='file'"
        )
    anchor = seed(
        "신청기한: 1/9(토)",
        chunk_id="file",
        origin="attachment",
        locator="9",
        source_url="https://example.org/forms",
    )
    async with database.pool:
        svc = Retriever(database, None)
        r = await reason(svc, request(), initial=[anchor], recovery="adaptive")
        assert r.value == 3 and r.recovery[0].method == "parent"
        only_file = await reason(
            svc, request(origin="attachment"), initial=[anchor], recovery="adaptive"
        )
        assert only_file.value == 6 and only_file.recovery[0].origin == "attachment"


@pytest.mark.anyio
async def test_semester_word_boundary():
    q = ReasonRequest(
        question="2027학년도 1학기 한국해양대학교 학점교류 수업 전체 기간은 총 며칠?",
        today=date(2027, 1, 3),
    )
    hit = seed(
        "신청기한: 2027-01-09\n수업 기간: 2027-03-02 ~ 2027-03-05",
        title="2027학년도 1학기 학점교류 수강안내(한국해양대)",
    )
    r = await reason(Mock(), q, initial=[hit], recovery="adaptive")
    assert r.value == 4 and r.unit == "일"


@pytest.mark.parametrize(
    ("query_term", "title_term"),
    [
        ("겨울", "겨울"),
        ("동계", "겨울"),
        ("동계", "겨울 계절학기"),
        ("여름", "여름"),
        ("여름학기", "하계"),
        ("하계", "여름학기"),
    ],
)
def test_season_aliases_work_in_both_directions(query_term, title_term):
    q = ReasonRequest(
        question=f"2027학년도 {query_term} 숙명여자대학교 학점교류 마감일",
        today="2027-01-01",
    )
    (name,) = targets(q, aliases=True)
    expected = seed(title=f"2027학년도 {title_term} 학점교류(숙대)")
    other = seed(title=f"2026학년도 {title_term} 학점교류(숙대)", analysis_id=9)
    assert resolve(name, [other, expected], True) == expected


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("oversize", ["file", "count", "parent"])
async def test_limits_cannot_hide_conflicting_recommendations(
    database, test_url, oversize
):
    with psycopg.connect(test_url) as db:
        if oversize == "parent":
            db.execute(
                "UPDATE crawl.notices SET payload=%s WHERE notice_id='a'",
                (Jsonb({"content": "추천 마감: 2027-01-05" + "x" * 32000}),),
            )
        else:
            for i in range(46 if oversize == "count" else 1):
                db.execute(
                    """INSERT INTO crawl.chunks VALUES
                ('kau-main','a',%s,'attachment','https://example.org/other','1',%s,'h3')""",
                    (
                        f"extra{i}",
                        "추천 마감: 2027-01-05"
                        + ("x" * 4096 if oversize == "file" else ""),
                    ),
                )
    async with database.pool:
        async with database.repository() as repo:
            assert await read_context(repo, seed(), None) is None
        result = await reason(
            Retriever(database, None),
            request("대학 추천 마감일까지 며칠?"),
            initial=[seed()],
            recovery="adaptive",
        )
        assert result.status == "insufficient" and not result.recovery


@pytest.mark.integration
@pytest.mark.anyio
async def test_exact_chunk_limit_and_explicit_origin(database, test_url):
    with psycopg.connect(test_url) as db:
        db.execute(
            """UPDATE crawl.chunks SET body=rpad(body,4096,' ') WHERE chunk_id='file'"""
        )
        db.execute("""INSERT INTO crawl.chunks SELECT 'kau-main','a','p'||i,'notice',
            'https://example.org/notice','body','abc','hx' FROM generate_series(1,45) i""")
    async with database.pool, database.repository() as repo:
        ctx = await read_context(repo, seed(), None)
        assert len(ctx.chunks) == 48
        assert max(len(p.body) for p in ctx.chunks) == 4096
        with psycopg.connect(test_url) as db:
            db.execute(
                "UPDATE crawl.chunks SET body=repeat('x',4097) WHERE chunk_id='file'"
            )
        assert await read_context(repo, seed(), None) is None
        assert await read_context(repo, seed(), "notice") is not None


def pair():
    a = seed("신청 마감: 2027-01-04")
    b = seed("신청 마감: 2027-01-06", title="겨울 연수", analysis_id=82, notice_id="b")
    return a, b


def contexts(a, b):
    def ctx(h, raw):
        anchor = Passage(h.chunk_id, h.origin, h.source_url, h.locator, h.body)
        return Context(
            None,
            h.body,
            [
                anchor,
                Passage("pdf", "attachment", "https://example.org/handout", "2", raw),
            ],
        )

    return {71: ctx(a, "추천 마감: 2027-01-10"), 82: ctx(b, "추천 마감: 2027-01-04")}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("question", "selected"),
    [
        ("두 학교 중 대학 추천 마감이 빠른 곳은? 비교해줘", [82]),
        ("두 학교 중 추천 기한이 더 늦은 곳은?", [71]),
        ("두 학교 중 학생 신청 마감이 더 빠른 곳은?", [71]),
        ("내일 추천 마감인 곳만 목록", [82]),
        ("내일 신청 마감인 곳만 목록", [71]),
    ],
)
async def test_deadline_roles_do_not_mix(monkeypatch, question, selected):
    a, b = pair()
    data = contexts(a, b)

    async def read(repo, hit, origin):
        return data[hit.analysis_id]

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    q = ReasonRequest(question=question, today="2027-01-03", targets=[a.title, b.title])
    r = await reason(Retriever(db, None), q, initial=[a, b], recovery="adaptive")
    assert r.status == "computed" and r.selected_ids == selected
    assert r.evidence == [a, b]
    if "추천" in question:
        assert {x.analysis_id for x in r.recovery} == {71, 82}
        assert all(x.origin == "attachment" for x in r.recovery)


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["off", "aliases", "adaptive", "flexible"])
async def test_no_student_fallback_for_missing_recommendations(monkeypatch, mode):
    a, b = pair()
    data = contexts(a, b)
    data[82] = Context(None, b.body, [])

    async def read(repo, hit, origin):
        return data[hit.analysis_id]

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    q = ReasonRequest(
        question="두 학교 중 추천 마감이 더 빠른 곳은?",
        today="2027-01-03",
        targets=[a.title, b.title],
    )
    r = await reason(Retriever(db, None), q, initial=[a, b], recovery=mode)
    assert r.status == "insufficient" and not r.selected_ids and 82 in r.unresolved_ids


@pytest.mark.anyio
@pytest.mark.parametrize("reverse", [True, False])
async def test_comparison_keeps_parent_during_attachment_recovery(monkeypatch, reverse):
    a, b = pair()
    a = a.model_copy(update={"body": "안내 A"})
    b = b.model_copy(update={"body": "안내 B"})
    data = {
        71: Context(None, "안내 A 신청 기한: 2027-01-08", []),
        82: Context(
            None,
            "안내 B",
            [
                Passage(
                    "file",
                    "attachment",
                    "https://example.org/guide",
                    "4",
                    "신청 기한: 2027-01-06",
                )
            ],
        ),
    }

    async def read(repo, hit, origin):
        return data[hit.analysis_id]

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    hits = [b, a] if reverse else [a, b]
    q = ReasonRequest(
        question="신청 마감이 더 빠른 곳은?",
        today="2027-01-03",
        targets=[h.title for h in hits],
    )
    r = await reason(Retriever(db, None), q, initial=hits, recovery="adaptive")
    assert r.status == "computed" and r.selected_ids == [82]
    assert r.operands == {71: "2027-01-08", 82: "2027-01-06"}
    assert {(t.analysis_id, t.method) for t in r.recovery} == {
        (71, "parent"),
        (82, "attachment"),
    }
    assert r.evidence == hits and not r.unresolved_ids


@pytest.mark.anyio
@pytest.mark.parametrize(
    "deadline,expected",
    [
        ("2027-01-10", 7),
        ("2027-01-11", None),
        ("2027-01-10 14:00", None),
        ("미정", None),
    ],
)
async def test_recommendation_requires_agreement_across_sources(
    monkeypatch, deadline, expected
):
    a, b = pair()
    ctx = contexts(a, b)[71]

    async def read(repo, hit, origin):
        body = f"{a.body}\n대학 추천 기한: {deadline}\n추천기한 이후 변경 불가"
        return Context(None, body, ctx.chunks)

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    r = await reason(
        Retriever(db, None),
        request("추천 마감까지 며칠?"),
        initial=[a],
        recovery="adaptive",
    )
    assert r.value == expected
    if expected is None:
        assert r.status == "insufficient" and not r.selected_ids
    else:
        assert r.status == "computed"
        assert {s.origin for s in r.recovery} == {"notice", "attachment"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "period,expected",
    [
        ("2027-01-05∼2027-01-07", 4),
        ("2027-01-05부터 7일까지", 4),
        ("2027-01-05 ~ 1/7 16:00", 4),
        ("2027-01-07 ~ 2027-01-05", None),
        ("2027-01-05 ~ 미정", None),
        ("2027-01-05 또는 2027-01-07", None),
        ("2027-01-05 ~ 2027-01-07 또는 2027-01-09", None),
        ("2027-01-05∼1/7 혹은 9일", None),
        ("2027-01-05 ~ 1/7 16:00 또는 17:00", None),
        ("2027-01-05 ~ 1/7까지 (또는 1월 9일)", None),
        ("2027-01-05 ~ 1/7 ~ 미정", None),
        ("2027-01-05 ~ 1/7 연장: 1/9", 6),
        ("2027-01-05 ~ 1/7 선발 발표: 1/9", 4),
        ("2027-01-05 ~ 2027-01-07(3일간)", 4),
        ("2027-01-05 ~ 1/7 [총 3일간]", 4),
        ("2027-01-05 ~ 1/7(3일간) 또는 1/9", None),
        ("2027-01-05 ~ 1/7(3일간) (9일)", None),
        ("2027-01-05 ~ 1/7(9일)", None),
        ("2027-01-05 ~ 1/7(3일간) 연장: 1/9", 6),
        ("2027-01-05 ~ 1/7까지 [총 3일간] 기한 연장: 9일", 6),
        ("2027-01-05 ~ 1/7(3일간) 연장: 미정", None),
        ("2027-01-05 ~ 1/7(3일간) 연장: 1/6", None),
        ("2027-01-05 ~ 1/7(3일간) 연장: 1/9 또는 10일", None),
        ("2027-01-05 ~ 1/7(3일간) → 1/9", None),
        ("2027-01-05 ~ 1/7 연장: 1/9(5일간) 연장: 11일", None),
    ],
)
async def test_recommendation_uses_range_end(monkeypatch, period, expected):
    a = seed("추천 마감: " + period)

    async def read(repo, hit, origin):
        return Context(None, hit.body, [])

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    r = await reason(
        Retriever(db, None),
        request("추천 마감까지 며칠?"),
        initial=[a],
        recovery="adaptive",
    )
    assert r.value == expected
    assert r.status == ("computed" if expected is not None else "insufficient")


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["adaptive", "off"])
async def test_recommendation_keeps_people_filter(monkeypatch, mode):
    a, b = pair()
    body = "신청 마감: 2027-01-06\n추천 마감: 2027-01-04\n모집 인원: "
    a = a.model_copy(update={"body": body + "20명"})
    b = b.model_copy(update={"body": body + "19명"})

    async def read(repo, hit, origin):
        return Context(None, hit.body, [])

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    q = ReasonRequest(
        question="내일 추천 마감인 곳 중 모집 인원 20명 이상 목록",
        today="2027-01-03",
        targets=[a.title, b.title],
    )
    r = await reason(Retriever(db, None), q, initial=[a, b], recovery=mode)
    assert r.status == "computed" and r.selected_ids == [71]
    assert r.evidence == [a, b]


@pytest.mark.anyio
async def test_corrected_parent_survives_pending_comparison(monkeypatch):
    a, b = pair()
    a = a.model_copy(update={"origin": "attachment", "body": "신청 마감: 2027-01-10"})
    b = b.model_copy(update={"body": "안내"})
    data = {
        71: Context(None, "신청 마감: 2027-01-04", []),
        82: Context(
            None,
            "안내",
            [
                Passage(
                    "pdf",
                    "attachment",
                    "https://example.org/guide",
                    "2",
                    "신청 마감: 2027-01-06",
                )
            ],
        ),
    }

    async def read(repo, hit, origin):
        return data[hit.analysis_id]

    monkeypatch.setattr("app.reasoning.recovery.read_context", read)
    db = Mock()
    db.repository.return_value = nullcontext()
    q = ReasonRequest(
        question="신청 마감이 더 빠른 곳은?",
        today="2027-01-03",
        targets=[a.title, b.title],
    )
    r = await reason(Retriever(db, None), q, initial=[a, b], recovery="adaptive")
    assert r.status == "computed" and r.selected_ids == [71]
    assert r.evidence == [a, b]
    assert (71, "parent") in [(t.analysis_id, t.method) for t in r.recovery]
    assert (82, "attachment") in [(t.analysis_id, t.method) for t in r.recovery]
