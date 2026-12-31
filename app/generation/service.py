"""Generate grounded Korean answers without exposing model-side citation indices."""

import asyncio
import re
from dataclasses import dataclass
from datetime import date, datetime

from pydantic import Field, StrictInt, ValidationError

from app.analysis.notice import CONTACT, analyze_notice, fields
from app.config import AnswerMode, Settings
from app.generation.ollama import GenerationError, Ollama, Unavailable
from app.generation.prompt import build
from app.reasoning.engine import QUOTED, ReasonRequest, ReasonResult
from app.reasoning.scope import scoped
from app.reasoning.service import reason, resolve, targets
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.service import Retriever
from app.schemas import Board, Contract, NoticeAnalysis, NoticeText, RagResult, Text


class Draft(Contract):
    answer: Text = Field(max_length=1600)
    refs: list[StrictInt] = Field(max_length=20)


@dataclass(frozen=True)
class Outcome:
    result: RagResult
    path: str
    input_tokens: int = 0
    output_tokens: int = 0


def abstain() -> RagResult:
    return RagResult(
        answer="현재 확인한 공지로는 답변을 확정하기 어렵습니다. 공지 제목이나 학기, 모집 차수를 알려주세요.",
        notice_ids=[],
    )


def display(value: str | int, unit: str | None) -> str:
    if isinstance(value, int):
        return f"{value:,}{unit or ''}"
    if "T" in value:
        return datetime.fromisoformat(value).strftime("%Y년 %m월 %d일 %H시 %M분")
    return date.fromisoformat(value).strftime("%Y년 %m월 %d일")


ELIGIBILITY = {"grades": "학년", "departments": "학과", "enrollment": "재학 상태"}


def eligibility(req: ReasonRequest, result: ReasonResult) -> RagResult | None:
    """Report only checks established for a single notice, not overall eligibility."""
    if result.status != "unsupported" or len(result.evidence) != 1:
        return None
    question = QUOTED.sub("", req.question)
    if re.search(
        r"평점|성적|학점|기간|시각|시한|마감|접수일|방법|장소|서류|비용|금액|"
        r"얼마|언제|어디|몇\s*(?:명|분|시)|오늘|지금|현재|\d+\s*(?:월|일|시|원)|목록|비교",
        question,
    ):
        return None
    hit = result.evidence[0]
    checks = hit.condition_checks or {}
    slots = {k: v for k, v in checks.items() if k in ELIGIBILITY}
    if not slots:
        return None
    if any(v is not True for k, v in checks.items() if k not in ELIGIBILITY):
        return None
    if None in slots.values():
        return abstain()
    target = fields(hit.body).get("target")
    if not target:
        return None
    failed = [ELIGIBILITY[k] for k, v in slots.items() if not v]
    subjects = failed or [ELIGIBILITY[k] for k in slots]
    status = "일치하지 않습니다" if failed else "일치합니다"
    text = (
        f"{', '.join(subjects)} 조건이 {status}. 공지에 명시된 대상은 ‘{target}’입니다."
    )
    return RagResult(answer=text, notice_ids=[hit.analysis_id])


def render(req: ReasonRequest, result: ReasonResult) -> RagResult | None:
    if result.status != "computed":
        return None
    ids = result.selected_ids
    titles = {h.analysis_id: CONTACT.sub("[비공개]", h.title) for h in result.evidence}
    if not ids or not set(ids) <= titles.keys():
        return None
    value, unit = result.value, result.unit
    if result.operation == "list":
        text = "확인한 공지 중 조건에 맞는 항목입니다.\n" + "\n".join(
            "- " + titles[n] for n in ids
        )
    elif result.operation == "compare":
        if (
            not result.operands
            or not set(ids) <= result.operands.keys() <= titles.keys()
        ):
            return None
        text = (
            f"차이는 {display(value, unit)}입니다."
            if value is not None
            else "조건에 해당하는 공지는 "
            + ", ".join(titles[n] for n in ids)
            + "입니다."
        )
        text += "\n" + "\n".join(
            f"- {titles[n]} · {display(v, unit)}" for n, v in result.operands.items()
        )
        ids = list(result.operands)
    elif type(value) is bool:
        text = "네, 맞습니다." if value else "아니요, 해당하지 않습니다."
    elif value in ("open", "closed", "upcoming"):
        text = {
            "open": "신청 기간입니다.",
            "closed": "신청이 마감됐습니다.",
            "upcoming": "신청 시작 전입니다.",
        }[value]
    elif (
        isinstance(value, int)
        and result.operation == "date"
        and re.search("까지|남았|남은|시한|지각", req.question)
        and not re.search("부터|총|기간|일수|사이", req.question)
    ):
        text = f"{display(abs(value), unit)} " + (
            "지났습니다." if value < 0 else "남았습니다."
        )
    elif value is not None:
        text = f"{display(value, unit)}입니다."
    else:
        return None
    return RagResult(answer=text, notice_ids=list(dict.fromkeys(ids)))


# A model may cite a document even when its only statement is that the
# requested information is missing. Keep explicit partial answers intact.
NO_INFORMATION = re.compile(
    r"(?:확인\s*불가(?:합니다|입니다)?|(?:확인할|알)\s*수\s*없습니다|"
    r"정보(?:가|는)?\s*없습니다|명시(?:되어|돼)\s*있지\s*않습니다|"
    r"제공되지\s*않았습니다)[.!?。]*$"
)


def finalize(result: RagResult) -> RagResult:
    if result.notice_ids and (match := NO_INFORMATION.search(result.answer)):
        prefix = result.answer[: match.start()]
        if not re.search(r"[,.!;。\n]|(?:이며|지만|이고|으며|이고요)\s", prefix):
            return abstain()
    return result


def parse(content: str, ids: list[int]) -> RagResult:
    raw = content.strip()
    if raw.startswith("```json") and raw.endswith("```"):
        raw = raw[7:-3].strip()
    try:
        draft = Draft.model_validate_json(raw)
    except ValidationError:
        raise GenerationError from None
    if not draft.answer.replace("\x00", "").strip():
        raise GenerationError
    if any(not 1 <= ref <= len(ids) for ref in draft.refs):
        raise GenerationError
    if not draft.refs or draft.answer.startswith("확인 불가"):
        return abstain()
    return finalize(
        RagResult(
            answer=CONTACT.sub("[비공개]", draft.answer),
            notice_ids=list(dict.fromkeys(ids[n - 1] for n in draft.refs)),
        )
    )


async def generate(
    req: ReasonRequest, result: ReasonResult, mode: AnswerMode, model: Ollama
) -> Outcome:
    if mode == "off":
        raise Unavailable
    board = plan_for(req).board
    if (
        result.missing
        or result.status in ("insufficient", "partial")
        or not result.evidence
    ):
        return Outcome(abstain(), "abstain")
    if any(
        (board and board != h.board) or (req.origin and req.origin != h.origin)
        for h in result.evidence
    ):
        return Outcome(abstain(), "abstain")
    if (
        result.operation == "list"
        and result.status == "computed"
        and not result.selected_ids
    ):
        return Outcome(
            RagResult(
                answer="검색한 공지 중 조건에 맞는 항목을 찾지 못했습니다.",
                notice_ids=[],
            ),
            "empty",
        )
    if mode == "hybrid":
        decision = eligibility(req, result)
        if decision is not None:
            return Outcome(decision, "direct" if decision.notice_ids else "abstain")
        direct = render(req, result)
        if direct is not None:
            return Outcome(direct, "direct")
    context = build(req, result, mode)
    if context is None:
        return Outcome(abstain(), "abstain")
    completion = await model.generate(context.request)
    answer = parse(completion.message.content, [h.analysis_id for h in context.notices])
    return Outcome(answer, "model", completion.prompt_eval_count, completion.eval_count)


class AnswerService:
    def __init__(self, retriever: Retriever, settings: Settings, model: Ollama):
        self.retriever = retriever
        self.settings = settings
        self.model = model

    async def analyze(self, notice: NoticeText) -> NoticeAnalysis:
        return await asyncio.to_thread(analyze_notice, notice)

    async def gather(self, req: ReasonRequest) -> ReasonResult:
        # "지원할 수 있어?" can ask for a grade restriction, not an open date.
        # Only select the named notice; never widen an ambiguous calculation.
        names = targets(req)
        if (
            len(names) == 1
            and re.search("학년(?!도)|재학생|휴학생|자격", req.question)
            and not re.search(
                "언제|마감|지금|오늘|기간|현재|기한|시각|며칠|몇|금액|얼마",
                req.question,
            )
        ):
            query = SearchRequest(
                question=req.question, board=req.board, origin=req.origin
            )
            hits = (await self.retriever.search(query, today=req.today)).hits
            hit = resolve(names[0], scoped(req.question, hits))
            return ReasonResult(
                operation="unsupported",
                scope="targets",
                status="unsupported",
                candidate_ids=[h.analysis_id for h in hits],
                evidence=[hit] if hit else [],
            )
        return await reason(
            self.retriever,
            req,
            recovery=self.settings.evidence_recovery,
            linking=self.settings.entity_linking,
        )

    async def answer(
        self, question: str, today: date, board: Board | None = None
    ) -> RagResult:
        req = ReasonRequest(question=question, today=today, board=board)
        async with asyncio.timeout(self.settings.answer_timeout_seconds):
            result = await self.gather(req)
            outcome = await generate(req, result, self.settings.answer_mode, self.model)
            return outcome.result
