"""Explicit eligibility constraints for ranking. No inference from absent facts."""

import re
import unicodedata
from dataclasses import dataclass, field

# The grade domain is the same 1..6 supported by the search API.
MENTION = re.compile(
    r"(?<!\d)(?P<short>(?:[1-6]\s*[,·/ㆍ]\s*)+[1-6]\s*학년)"
    r"|(?<!\d)(?:(?P<first>[1-6])\s*(?:학년\s*)?(?:부터|에서|[-~∼–—])\s*)?"
    r"(?P<last>[1-6])\s*학년(?:\s*(?P<bound>이상|이하|미만|초과|부터|까지))?"
    r"|(?<![가-힣])(?P<dept>[가-힣]{2,16}(?:학과|학부))(?!목)"
    r"|(?P<status>재학생|휴학생|졸업생|신입생)"
)
CONNECTOR = re.compile(r"과|와|및|또는|혹은|이나|나|[·/ㆍ]")
NEGATIVE = re.compile(
    r"^(?:은|는|이|가|을|를|도|의|만|에게는)?(?:학생|경우)?(?:은|는)?"
    r"(?:신청|지원|참여|참가|접수|등록|수강)?(?:대상|자격|가능|해당)?"
    r"(?:자)?(?:이|가|에|에서|은|는|을|를)?"
    r"(?:제외|금지|불가|불허|이외|빼고|빼줘|말고|아닌|아님|아닙|아니|없는|없음|없다|없습니다|"
    r"할수없|할수는없|하지못|할수있지않|안됨|안돼|안되|되지않|하지않|하지마)"
)
UNCLEAR = re.compile(
    r"예외|제외(?:대상)?(?:이|가|는)?아|제외하지않|불가(?:능)?(?:이|가)?아|"
    r"금지가?아|(?:이상|이하|초과|미만)(?:또는|혹은)|경우에한|단서|없나요|안되나요|불가인가"
)
RESTRICTION = re.compile(
    r"제외|금지|불가|불허|이외|빼고|말고|아닌|아님|아닙|할수없|하지못|되지않|해당없|제한"
)


@dataclass
class Selection[T]:
    included: set[T] = field(default_factory=set)
    excluded: set[T] = field(default_factory=set)
    unknown: bool = False

    def compare(self, target: "Selection[T]") -> bool | None:
        if self.unknown or target.unknown:
            return None
        if target.included:
            choices = target.included - target.excluded - self.excluded
            if self.included:
                choices &= self.included
            return bool(choices)
        # A ban on X is evidence against X, not proof that everyone else qualifies.
        if self.included and self.included <= target.excluded:
            return False
        return None


@dataclass
class Eligibility:
    grades: Selection[int] = field(default_factory=Selection)
    departments: Selection[str] = field(default_factory=Selection)
    enrollment: Selection[str] = field(default_factory=Selection)


def _grades(m: re.Match[str]) -> set[int]:
    if m["short"]:
        return {int(x) for x in re.findall(r"\d", m[0])}
    n, bound = int(m["last"]), m["bound"]
    if m["first"]:
        if bound not in (None, "까지"):
            return set()
        return set(range(int(m["first"]), n + 1))
    if bound in ("이상", "초과", "부터"):
        return set(range(n + (bound == "초과"), 7))
    if bound in ("이하", "미만", "까지"):
        return set(range(1, n + (bound != "미만")))
    return {n}


def _group(m: re.Match[str], result: Eligibility):
    if m["dept"]:
        return result.departments, {m[0]}
    if m["status"]:
        return result.enrollment, {m[0]}
    return result.grades, _grades(m)


def parse(text: str) -> Eligibility:
    text = unicodedata.normalize("NFKC", text)
    result = Eligibility()
    mentions = list(MENTION.finditer(text))
    if not mentions:
        return result
    ambiguous = bool(UNCLEAR.search(re.sub(r"\s+", "", text)))
    pending = []
    for i, m in enumerate(mentions):
        slot, values = _group(m, result)
        if not values:
            slot.unknown = True
        prev = mentions[i - 1] if i else None
        following = mentions[i + 1] if i + 1 < len(mentions) else None
        prefix = re.sub(r"\s+", "", text[prev.end() if prev else 0 : m.start()])
        suffix = re.sub(
            r"\s+", "", text[m.end() : following.start() if following else None]
        )
        if slot is result.grades and re.search(
            r"\d(?:학년)?(?:[~∼–—-]|부터|에서)$", prefix
        ):
            slot.unknown = True
        pending.append((slot, values))
        # A shared suffix governs a coordinated list, e.g. "휴학생 및 졸업생 제외".
        if following and CONNECTOR.fullmatch(suffix) and not m["bound"]:
            continue
        negative = NEGATIVE.match(suffix.lstrip("([:"))
        if negative and prev and not prefix and not prev["bound"]:
            # "2학년 휴학생 불가" can refer to just their intersection.
            ambiguous = True
        if (not negative and RESTRICTION.search(suffix)) or (
            not prev and RESTRICTION.search(prefix)
        ):
            slot.unknown = True
        if suffix.startswith("외") or (
            negative and prefix == "," and prev and _group(prev, result)[0] is slot
        ):
            slot.unknown = True
        if negative and any(other is not slot for other, _ in pending):
            ambiguous = True
        for selection, group in pending:
            if negative:
                selection.excluded.update(group)
            elif (
                selection is result.grades
                and selection.included
                and m["bound"]
                and len(pending) == 1
            ):
                selection.included.intersection_update(group)
                if not selection.included:
                    selection.unknown = True
            else:
                selection.included.update(group)
        pending = []
    for selection in vars(result).values():
        if selection.included or selection.excluded:
            if ambiguous or (
                selection.included and selection.included <= selection.excluded
            ):
                selection.unknown = True
            selection.included.difference_update(selection.excluded)
    return result
