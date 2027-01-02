"""Stable identities for restrictions in compact Korean application schedules."""

import re
from enum import StrEnum, auto


class RestrictionKind(StrEnum):
    APPLICATION_BAN = auto()
    APPLICATION_SUSPENSION = auto()
    LUNCH_BREAK = auto()
    REST_BREAK = auto()
    CLOSURE = auto()
    OPERATION_BAN = auto()
    OPERATION_SUSPENSION = auto()
    USAGE_BAN = auto()
    USAGE_SUSPENSION = auto()


# Share the parser's vocabulary. Only classify matched time restrictions,
# never rewrite the notice text or erase a negation before it is checked.
PARTICLE = r"(?:은|는|이|가|을|를)?"
ACTION = rf"(?:(?:신청|접수|운영|이용){PARTICLE})?"
REFUSAL = r"(?:받지않|가능하지않|할수없)"
DENIAL = (
    rf"(?:{ACTION}(?:불가(?:능)?|금지|중단|미운영|미접수|제외|휴무|휴관|하지않|안함|안됨|안됩니다)"
    rf"|(?:접수|신청){PARTICLE}{REFUSAL})"
)
BREAK_LABEL = r"(?:(?:점심|휴게|휴식)(?:시간)?|중식시간)"
BREAK = re.compile(BREAK_LABEL)
_BAN = re.compile(DENIAL)


# A prefix or suffix can qualify the connected group. Do not propagate
# markers over a sentence boundary or an unrelated kind of restriction.
ADDITION_MARKER = r"[(\[【]?추가(?:로|된)?[)\]】]?[:：]?"
REPLACEMENT_MARKER = r"[(\[【]?(?:변경|교체)(?:된)?[)\]】]?[:：]?"
REPLACEMENT = re.compile(REPLACEMENT_MARKER + "$")
ADDITION = re.compile(ADDITION_MARKER + "$")
ADDITION_AFTER = re.compile(
    r"^(?:합니다|됩니다|입니다|습니다|함|음)?[)\]】]?[:：]?[(\[【]?추가"
)


def restriction_kind(clause: str) -> RestrictionKind:
    """Prefer an explicit break over its trailing '제외' or '접수 불가'."""
    if label := BREAK.search(clause):
        if label[0].startswith(("점심", "중식")):
            return RestrictionKind.LUNCH_BREAK
        return RestrictionKind.REST_BREAK

    match = _BAN.search(clause)
    if not match:
        raise ValueError("unrecognized application restriction")
    predicate = match[0]
    if predicate.endswith(("휴무", "휴관", "미운영")):
        return RestrictionKind.CLOSURE
    suspended = predicate.endswith("중단")
    if predicate.startswith("운영"):
        return (
            RestrictionKind.OPERATION_SUSPENSION
            if suspended
            else RestrictionKind.OPERATION_BAN
        )
    if predicate.startswith("이용"):
        return (
            RestrictionKind.USAGE_SUSPENSION if suspended else RestrictionKind.USAGE_BAN
        )
    return (
        RestrictionKind.APPLICATION_SUSPENSION
        if suspended
        else RestrictionKind.APPLICATION_BAN
    )
