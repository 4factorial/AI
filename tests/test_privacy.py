"""Synthetic inputs only. Do not send test content to an external provider."""

import json

import pytest

from app.generation.openrouter import payload
from app.generation.provider import Request
from app.privacy import MASK, mask_text, mask_texts


@pytest.mark.parametrize(
    "value",
    [
        "+82 10-0000-0000",
        "+821000000000",
        "0082 10 0000 0000",
        "+82 (0) 10 0000 0000",
        "(+82) 10-0000-0000",
        "82-10-0000-0000",
        "+82 010 0000 0000",
        "+82 (10) 0000 0000",
        "＋８２ １０－００００－００００",
        "010 - 0000 - 0000",
        "(010) 0000-0000",
        "011.000.0000",
        "2029-000012",
        "2029 000012",
        "2029 - 000012",
        "2029–000012",
        "2029\u00a0000012",
        "２０２９００００１２",
        "2029 00 0012",
        "2029-000-012",
        "2029000012",
        "ab+cd@example.invalid",
        "000000-1000000",
    ],
)
def test_mask_one_value(value):
    assert mask_text(f"입력 {value}입니다.") == f"입력 {MASK}입니다."


@pytest.mark.parametrize(
    "value",
    [
        "2027-01-10 23:59",
        "2027. 1. 10.",
        "2027011018시",
        "2026123109:00",
        "예산 2000000000원",
        "금액 2026000000 원",
        "공지 번호 2026000012",
        "공지 ID: 2026-000016",
        "https://example.org/?seq=2026000012",
        "3학점 · 2026학년도 · 10:30~14:30",
        "４월 １０일, 2회",
        "123456789012345",
    ],
)
def test_keep_public_values_in_text_and_in_json(value):
    assert mask_text(value) == value
    serialized = json.dumps([value], ensure_ascii=False)
    assert mask_text(serialized) == serialized


@pytest.mark.parametrize("suffix", [" 원합니다", " 시작", " 원본", " 원서", " 시간"])
def test_word_after_identifier_is_not_a_unit(suffix):
    assert mask_text("2029-000012" + suffix) == MASK + suffix


def test_explicit_label_wins_and_batches_keep_their_shape():
    values = [
        "학번 2026123109시",
        "2026123109시",
        "",
        "+82 10-0000-0000",
        "학번 2026123109시",
    ]
    masked = mask_texts(values)
    assert masked == [f"학번 {MASK}시", "2026123109시", "", MASK, f"학번 {MASK}시"]
    assert mask_texts(masked) == masked
    assert values[0] == "학번 2026123109시"


def test_provider_masks_both_messages_without_changing_the_schema():
    schema = {"type": "object", "properties": {"refs": {"type": "array"}}}
    req = Request("번호 +82 10-0000-0000", "학번 2029-000012, 접수 2027-01-10", schema)
    data = payload("org/model", req)
    assert [m["content"] for m in data["messages"]] == [
        "번호 [비공개]",
        "학번 [비공개], 접수 2027-01-10",
    ]
    assert data["response_format"]["json_schema"]["schema"] == schema
