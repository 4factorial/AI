"""Decide when a single deterministic reply would omit a requested fact."""

import re

from app.reasoning.engine import QUOTED, ReasonRequest, ReasonResult
from app.reasoning.facts import compact
from app.retrieval.eligibility import MENTION

CHECKS = {"grades": "학년", "departments": "학과", "enrollment": "재학 상태"}
DETAIL = re.compile(
    r"방법|어떻게|절차|경로|링크|주소|사이트|홈페이지|URL|장소|어디|면접|서류|준비물|문의|연락처|"
    r"이메일|전화|방식|준비|제출처|접수처|수수료|참가비|비용|유의사항|안내사항|TOEIC|토익|"
    r"평점|어학|성적|자격증|봉사시간|영어점수|소득|학점평균|장학금액|제출물",
    re.IGNORECASE,
)
# Only a narrow set of eligibility-only questions can be answered from slots.
# An unrecognized condition must be evaluated against the notice, not ignored.
QUALIFIER = re.compile(
    r"신청|지원|참여|참가|입학|접수|선발|해당|대상|여부|학년|학과|자격|조건|요건|맞는지|맞아|"
    r"가능한지|가능할까|가능해|가능한가|가능|할수있|할수없|대해|되는지|되나요|돼|될까|"
    r"알려주세요|알려줘|궁금해|인가요|있나요|있어|나요|어|인가|야|요|인데|으로|도|은|는|이|가|"
    r"제외하고|제외한|제외|불가|아닌|경우|학생|교류|강좌|교내|대회|공지|모집|희망자|프로그램|"
    r"알림|안내|갈수있나|문의|비교과|전공|장학금|행사|특강|빼고|찾아줘|또는|까지|"
    r"에서|에|와|과|만|랑|을|를|의|인|및|중|[?？.,!·]"
)
EXTRA_REQUIREMENT = re.compile(
    r"평점|학점|성적|소득|어학|면접|자격증|TOEIC|토익|이수|봉사시간|스펙|필수요건|추가조건|"
    r"\d+(?:\.\d+)?(?:점|시간|급|분위|개월|학기이상)",
    re.IGNORECASE,
)


def slots_cover(question: str, result: ReasonResult) -> bool:
    if len(result.evidence) != 1:
        return False
    hit = result.evidence[0]
    text = QUOTED.sub("", question).replace(hit.title, "")
    if EXTRA_REQUIREMENT.search(compact(hit.body)):
        return False
    mentions = list(MENTION.finditer(text))
    if not mentions:
        return False
    required = {
        "enrollment" if m["status"] else "departments" if m["dept"] else "grades"
        for m in mentions
    }
    if not required.issubset(hit.condition_checks or {}):
        return False
    return not QUALIFIER.sub("", compact(MENTION.sub("", text)))


def needs_explanation(req: ReasonRequest, result: ReasonResult) -> bool:
    q = compact(QUOTED.sub("", req.question))
    if result.operation == "unsupported":
        # The partial-eligibility prompt is only relevant to eligibility.
        # Do not add empty checks to generic location or attachment replies.
        asks_eligibility = bool(
            MENTION.search(QUOTED.sub("", req.question))
            or re.search("자격|대상|요건", q)
        )
        return (
            len(result.evidence) == 1
            and asks_eligibility
            and not slots_cover(req.question, result)
        )
    if result.operation == "date":
        # Academic year markers are not student grades.
        q = re.sub(r"20\d\d학년도", "", q)
    if result.operation == "number" and result.unit == "원":
        q = re.sub("비용|금액|수수료|참가비", "", q)
    if result.operation == "compare":
        q = re.sub("대학은어디|학교는어디", "", q)
    if DETAIL.search(q):
        return True
    if result.operation == "date":
        return bool(
            re.search(
                r"몇명|인원|정원|금액|얼마|자격(?!증|과정)|조건|대상|[1-6]학년|재학생|휴학생|"
                r"마감.{0,8}(?:언제|날짜|시각).{0,10}(?:며칠|몇시간|몇분)",
                q,
            )
        )
    if result.operation == "number":
        return bool(re.search("마감|언제|기한|신청기간|자격|대상", q))
    return False
