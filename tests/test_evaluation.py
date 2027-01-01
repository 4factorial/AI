import csv
import json
from pathlib import Path

import httpx
import pytest

from evaluation.audit import blind, sample
from evaluation.compare import citation, evaluate
from evaluation.models import JUDGE, ask, judge_input, judge_key, vector_key
from evaluation.records import Item, Response, dump, load
from evaluation.report import agreement, read_csv, report
from evaluation.rules import facts, normal


def item(**fields):
    return Item(
        **(
            {
                "case": "unit-1",
                "question": "접수 기간이 며칠이야?",
                "kind": "value",
                "reference": "5일",
                "value": 5,
                "unit": "일",
                "required_ids": [71],
            }
            | fields
        )
    )


def response(**fields):
    return Response(
        **(
            {
                "case": "unit-1",
                "arm": "A",
                "answer": "5일입니다.",
                "ids": [71],
                "valid": True,
                "baseline": True,
                "baseline_text": True,
            }
            | fields
        )
    )


@pytest.mark.parametrize(
    "a,b",
    [
        ("2029.05.04.(금) 오후 2시", "2029-05-04 14:00"),
        ("2030-01-01T00:00:08", "2030년 1월 1일 0시 0분 8초"),
        ("오전 12시", "00:00"),
        ("오후 12시", "12:00"),
        ("6월 20일 12~14시", "6월 20일 화요일 12:00-14:00"),
        ("3만 원", "30,000원"),
        ("1.5만원", "15000원"),
    ],
)
def test_normalizes_equivalent_notations(a, b):
    assert normal(a) == normal(b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("오후 3시", "03:00"),
        ("15:00:31", "15:00:30"),
        ("3.5점", "3월 5일"),
        ("1시간", "1시"),
        ("3일", "13일"),
    ],
)
def test_preserves_fact_differences(a, b):
    assert normal(a) != normal(b)


@pytest.mark.parametrize("text", ["15일", "-5일", "0.5일", "5명", "1월 5일", "50일"])
def test_semantics_and_judge_cannot_override_wrong_value(text):
    assert not evaluate(item(), response(answer=text), 0.99, True)[-1].passed


@pytest.mark.parametrize(
    "v,answer,ok",
    [
        (-2, "2일 지났습니다.", True),
        (-2, "2일 남았습니다.", False),
        (2, "2일 지났습니다.", False),
        (2, "2일 남았습니다.", True),
    ],
)
def test_sign_and_direction(v, answer, ok):
    assert (
        facts(item(value=v, reference="2일 지남" if v < 0 else "2일 남음"), answer)
        == ok
    )


def test_structured_list_and_forbidden_choices():
    q = item(
        kind="list", value=None, unit=None, terms=["동쪽", "서쪽"], exclude=["남쪽"]
    )
    assert facts(q, "동쪽 / 서쪽") and not facts(q, "동쪽, 서쪽, 남쪽")
    assert not facts(q, "동쪽")


def test_qualification_polarity():
    q = item(kind="condition", value=None, flag=True, unit=None)
    assert facts(q, "지원할 수 있습니다.")
    assert not facts(q, "지원할 수 없습니다.")
    assert not facts(q, "지원이 가능하지 않습니다.")


@pytest.mark.parametrize(
    "ids,role,allowed",
    [
        ([71], "exact", True),
        ([71, 82], "support", True),
        ([82], "wrong", False),
        ([71, 82, 94], "over", False),
        ([], "missing", False),
    ],
)
def test_support_only_for_explicitly_listed_comparisons(ids, role, allowed):
    q = item(
        kind="old_text",
        value=None,
        unit=None,
        reference="동관",
        terms=["동관"],
        support={82: "서관"},
    )
    r = response(answer="동관입니다.\n서관은 다음 날입니다.", ids=ids)
    assert citation(q, r) == role
    assert evaluate(q, r, 0.9, True)[-1].passed is allowed
    assert evaluate(q, r, 0.9, True)[5].passed is (role == "exact")


def test_unmentioned_optional_or_partial_citations():
    assert citation(item(support={82: "서관"}), response(ids=[71, 82])) == "over"
    assert citation(item(required_ids=[71, 82]), response()) == "partial"
    assert citation(item(required_ids=[]), response()) == "unexpected"


def test_no_extra_points_from_invalid_answers():
    assert not any(d.passed for d in evaluate(item(), response(valid=False), 1.0, True))
    with pytest.raises(ValueError):
        evaluate(item(), response(), float("nan"), True)
    with pytest.raises(ValueError):
        evaluate(item(), response(case="other"), 1, True)


def test_preserves_old_judgment_for_replay_only():
    r = response(baseline=False, baseline_text=False)
    results = evaluate(item(), r, 0.7, False)
    assert not results[0].passed and results[-1].passed
    assert len(results) == 7


def test_cache_is_blind_to_generator_and_sensitive_to_reference():
    text = judge_input(item(), "5일")
    assert "baseline" not in text and "arm" not in text and "unit-1" not in text
    assert judge_key(JUDGE, item(), "5일") != judge_key(
        JUDGE, item(reference="6일"), "5일"
    )
    assert vector_key(item(), "5일") != vector_key(item(), "6일")


@pytest.mark.parametrize("vote", ["2", "1,0", "응답 불가", ""])
def test_invalid_judge_replies_are_rejected(vote):
    def handler(request):
        assert json.loads(request.content)["model"] == JUDGE
        return httpx.Response(
            200,
            json={"message": {"content": vote}, "done": True, "done_reason": "stop"},
        )

    with (
        httpx.Client(
            base_url="http://test", transport=httpx.MockTransport(handler)
        ) as client,
        pytest.raises(ValueError),
    ):
        ask(client, "prompt")


def fixture(folder: Path, items, answers):
    for name, records in [("items", items), ("responses", answers)]:
        (folder / (name + ".jsonl")).write_text(
            "".join(x.model_dump_json() + "\n" for x in records)
        )


@pytest.mark.parametrize(
    "q,r",
    [
        ([item(), item()], [response()]),
        ([item()], [response(), response()]),
        ([item()], [response(case="unknown")]),
        ([item(), item(case="b")], [response(), response(arm="B"), response(case="b")]),
        ([item()], [response(baseline=False)]),
        ([item(support={71: "동관"})], [response()]),
        ([item(value=None)], [response()]),
    ],
)
def test_bad_alignment(tmp_path, q, r):
    fixture(tmp_path, q, r)
    with pytest.raises(ValueError):
        load(tmp_path)


def test_confusion_counts():
    stat = agreement([True, True, False, True], [True, False, True, True])
    assert (stat["tp"], stat["tn"], stat["fp"], stat["fn"]) == (2, 0, 1, 1)
    assert stat["low95"] < 0.5 < stat["high95"]
    assert agreement([False], [False])["precision"] is None
    with pytest.raises(ValueError):
        agreement([True], [])


def test_blind_sample_and_report(tmp_path):
    qs = [item(), item(case="b")]
    answers = [response(case=q.case, arm=arm) for q in qs for arm in ("A", "G")]
    fixture(tmp_path, qs, answers)
    items, rs = load(tmp_path)
    assert len({r.case for r in sample(rs, 1, 1)}) == 2
    blind(tmp_path, items, rs, 1)
    ballots = read_csv(tmp_path / "review.csv")
    assert all(
        row["correct"] == "" and "arm" not in row and "baseline" not in row
        for row in ballots
    )
    with (tmp_path / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ballots[0]))
        w.writeheader()
        w.writerows([{**b, "correct": "1"} for b in ballots])
    (tmp_path / "judge.jsonl").write_text(
        dump({"model": JUDGE, "key": judge_key(JUDGE, qs[0], rs[0].answer), "vote": 1})
    )
    (tmp_path / "similarity.jsonl").write_text(
        dump({"key": vector_key(qs[0], rs[0].answer), "similarity": 1.0})
    )
    report(tmp_path, items, rs, tmp_path / "labels.csv")
    assert len(read_csv(tmp_path / "decisions.csv")) == 4
    assert len(read_csv(tmp_path / "comparison.csv")) == 21
    assert len(read_csv(tmp_path / "agreement.csv")) == 7
    with pytest.raises(ValueError):
        report(tmp_path, items, rs, tmp_path / "review.csv")


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("5일 남았습니다.", True),
        ("5일 지났습니다.", False),
        ("6일", False),
        ("5시간", False),
        ("5일이 아닌 6일입니다.", None),
    ],
)
def test_numeric_control_is_separate_from_model_votes(answer, expected):
    from evaluation.diagnostics import numeric_control

    assert numeric_control(item(), response(answer=answer)) is expected


def test_numeric_control_unit_scale_and_source():
    from evaluation.diagnostics import numeric_control

    q = item(value=50000, unit="원")
    assert numeric_control(q, response(answer="5만 원")) is True
    assert numeric_control(q, response(answer="5만 원", ids=[])) is None


def test_explicit_dates_preserve_decimal_scores():
    assert normal("평점 3.5점 이상") == "평점3.5점이상"
    assert normal("14:03:02") != normal("14:03:00")


@pytest.mark.parametrize(
    "answer",
    [
        "서관이 가장 먼저 시작합니다.\n동관은 다음 날입니다.",
        "서관이 먼저입니다.",
        "동관보다 서관이 먼저입니다.",
        "비교 결과\n동관보다 서관이 먼저입니다.",
    ],
)
def test_secondary_evidence_does_not_make_wrong_winner_correct(answer):
    q = item(
        kind="old_text",
        value=None,
        unit=None,
        reference="동관",
        terms=["동관"],
        support={82: "서관"},
    )
    r = response(answer=answer, ids=[71, 82])
    assert not evaluate(q, r, 0.98, True)[-1].passed


def test_wrong_month_or_time_blocks_free_text_vote():
    q = item(
        kind="old_text",
        value=None,
        unit=None,
        reference="6월 20일 오후 2시",
        terms=["6월 20일 오후 2시"],
    )
    for text in ["6월 20일 오전 2시", "7월 20일 14시"]:
        assert not evaluate(q, response(answer=text), 0.95, True)[-1].passed
    assert evaluate(q, response(answer="2028년 6월 20일 14:00입니다."), 0.9, True)[
        -1
    ].passed


def test_tampered_review_rejected(tmp_path):
    from evaluation.report import reference

    blind(tmp_path, {"unit-1": item()}, [response()], 1)
    rows = read_csv(tmp_path / "review.csv")
    with (tmp_path / "edited.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerow({**rows[0], "correct": "1", "answer": "수정된 답변"})
    with pytest.raises(ValueError, match="no longer match"):
        reference(
            tmp_path,
            tmp_path / "edited.csv",
            {"unit-1": item()},
            {("unit-1", "A"): response()},
        )


def test_clock_and_month_of_separate_facts_are_not_concatenated():
    q = item(
        kind="old_text",
        value=None,
        unit=None,
        reference="4월 26일 10~12시 / 7월 12일 14시",
        terms=["4월 26일 10~12시", "7월 12일 14시"],
    )
    r = response(answer="4월 26일 10:00-12:00, 이어서 7월 12일 오후 2시입니다.")
    assert evaluate(q, r, 0.6, False)[-1].passed


def test_negative_requirement_is_not_a_positive_interview():
    q = item(
        kind="process",
        value=None,
        unit=None,
        reference="재학생 / 면접 필수",
        terms=["재학생", "면접"],
    )
    r = response(answer="재학생은 면접이 필수가 아닙니다.")
    assert not evaluate(q, r, 0.95, True)[-1].passed


@pytest.mark.parametrize(
    "text, correct",
    [
        ("5일이 아니라 6일입니다.", False),
        ("5일은 아닙니다.", False),
        ("5일이 아닌 6일", False),
        ("6일이 아닌 5일입니다.", True),
        ("정정합니다. 5일입니다.", True),
        ("5일 말고 7일입니다.", False),
        ("차이는 4일입니다.\n- 동관 · 5일\n- 서관 · 9일", False),
        ("동관은 5일, 서관은 9일로 차이는 4일입니다.", False),
        ("동관은 4일, 서관은 9일로 차이는 5일입니다.", True),
        ("차이는 5일이 아니라 6일입니다.", False),
        ("5일과 6일입니다.", False),
        ("5일 남은 게 아니라 5일 지났습니다.", False),
        ("5일이 지났습니다.", False),
    ],
)
def test_conclusion_over_operands(text, correct):
    decisions = evaluate(item(), response(answer=text), 0.95, not correct)
    assert decisions[4].passed is decisions[6].passed is correct


@pytest.mark.parametrize("unit", [None, "", "  "])
def test_integer_without_unit_is_rejected(tmp_path, unit):
    q = item(unit=unit)
    fixture(tmp_path, [q], [response()])
    with pytest.raises(ValueError, match="unit"):
        load(tmp_path)
    for ans in ("5명", "50일"):
        assert not facts(q, ans)


@pytest.mark.parametrize("op", ["이상", "이하", "미만", "초과"])
def test_inclusive_and_exclusive_bounds(op):
    q = item(
        kind="threshold",
        value=None,
        unit=None,
        flag=True,
        reference=f"3.5점 {op}",
        terms=[f"3.5점 {op}"],
    )
    for actual in ("이상", "이하", "미만", "초과", ""):
        result = evaluate(
            q, response(answer=f"평점 3.5점 {actual}이면 지원 가능합니다."), 0.99, True
        )
        assert result[4].passed is result[-1].passed is (op == actual)
    assert not facts(q, f"13.5점 {op}이면 지원 가능합니다.")
    assert not facts(q, f"3.5점 {op}이 아닙니다. 지원 가능합니다.")


@pytest.mark.parametrize(
    "answer,correct",
    [
        ("동관보다 서관이 먼저입니다.", False),
        ("서관보다 동관이 먼저입니다.", True),
        ("서관이 동관보다 먼저입니다.", False),
        ("동관이 서관보다 늦습니다.", False),
        ("서관이 동관보다 늦습니다.", True),
        ("개방 순서 비교 결과\n동관입니다.", True),
        ("동관, 서관", False),
        ("서관이 아니라 동관입니다.", True),
        ("동관입니다.\n- 서관 · 6월 2일", True),
        ("동관(2030-02-01)이 서관(2030-02-02)보다 빠릅니다.", True),
        ("서관입니다.\n- 동관 · 6월 2일", False),
    ],
)
def test_selected_name_distinct_from_comparison_and_evidence(answer, correct):
    q = item(
        kind="old_text",
        question="더 빠른 곳은?",
        value=None,
        unit=None,
        terms=["동관"],
        reference="동관",
        support={82: "서관"},
    )
    result = evaluate(q, response(answer=answer), 0.99, not correct)
    assert result[4].passed is result[-1].passed is correct


def test_tie_requires_all_and_only_the_selected_names():
    q = item(
        kind="winner",
        value=None,
        unit=None,
        terms=["가관", "나관"],
        reference="가관 / 나관",
        exclude=["다관"],
    )
    assert facts(q, "결과\n가관과 나관입니다.")
    assert not facts(q, "가관입니다.")
    assert not facts(q, "가관, 나관, 다관")


def test_full_text_embedding_and_explicit_limit():
    from evaluation.models import EMBEDDING, encode_full, key

    class Encoder:
        max_seq_length = 600

        @staticmethod
        def tokenizer(texts, *, truncation, padding):
            assert not truncation and not padding
            return {"input_ids": [list(text) for text in texts]}

        def encode(self, texts, **kwargs):
            return [text[: self.max_seq_length][-1] for text in texts]

    common = "가" * 599
    assert encode_full(Encoder(), [common + "갑", common + "을"]) == ["갑", "을"]
    with pytest.raises(ValueError, match="601"):
        encode_full(Encoder(), [common + "끝."])
    assert vector_key(item(), common) != key(EMBEDDING, item().reference, common)


@pytest.mark.parametrize("valid,answer", [(False, "형식 오류"), (True, "  ")])
def test_no_model_inputs_need_no_cache_and_clear_stale_reports(tmp_path, valid, answer):
    from evaluation.models import embed, judge

    q = item()
    r = response(answer=answer, valid=valid, baseline=False, baseline_text=False)
    fixture(tmp_path, [q], [r])
    items, rs = load(tmp_path)
    stale = ["numeric-check.csv", "agreement.csv", "review-results.csv"]
    for filename in stale:
        (tmp_path / filename).write_text("old")
    (tmp_path / "review.csv").write_text("keep")
    embed(tmp_path, items, rs, "cpu")
    judge(tmp_path, items, rs, 1)
    report(tmp_path, items, rs, None)
    assert all(not (tmp_path / name).exists() for name in stale)
    assert (tmp_path / "review.csv").read_text() == "keep"
    rows = read_csv(tmp_path / "comparison.csv")
    assert len(rows) == 14 and all(x["passed"] == "0" for x in rows)
    assert not (tmp_path / "judge.jsonl").exists()
    (tmp_path / "judge.jsonl").touch()
    (tmp_path / "similarity.jsonl").touch()
    report(tmp_path, items, rs, None)
    with pytest.raises(ValueError, match="judge version"):
        report(tmp_path, items, [response()], None)


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("접수는 지났지만 행사까지 남은 기간은 5일입니다.", 5),
        ("접수는 지났지만 행사는 5일 남았습니다.", 5),
        ("접수 마감 후 2일이 지났지만 행사까지 남은 기간은 5일입니다.", 5),
        ("접수가 끝나고 경과한 기간은 5일입니다.", -5),
        ("접수는 지났습니다. 행사 기간은 5일입니다.", 5),
        ("지각입니다. 마감 시각 기준과의 차이는 5일입니다.", -5),
        ("마감 이후 5일입니다.", -5),
        ("제출은 늦었지만 지금부터 5일이 남았습니다.", 5),
    ],
)
def test_elapsed_direction_is_local_to_the_claim(answer, expected):
    for v in (5, -5):
        q = item(reference="5일 남음" if v > 0 else "5일 지남", value=v)
        results = evaluate(q, response(answer=answer), 0.99, True)
        assert results[4].passed is results[-1].passed is (v == expected)


def test_comparison_heading_is_not_a_vote_for_every_named_option():
    q = item(
        kind="old_text",
        value=None,
        unit=None,
        reference="동관",
        terms=["동관"],
        support={82: "서관"},
    )
    r = response(
        answer="동관과 서관 비교 결과\n서관보다 동관이 먼저입니다.", ids=[71, 82]
    )
    assert evaluate(q, r, 0.0, False)[-1].passed


@pytest.mark.parametrize(
    "text",
    [
        "마감 후 경과된 시간은 5분입니다.",
        "마감 후 경과한 시간은 5분입니다.",
        "신청 시한을 초과한 시간은 약 5분입니다.",
        "기준 시각이 지난 지 5분입니다.",
        "마감 이후 5분 경과했습니다.",
        "마감이 지났고 경과 시간은 5분입니다.",
    ],
)
def test_elapsed_time_never_credited_as_remaining(text):
    for v in (-5, 5):
        q = item(unit="분", value=v, reference="5분 지남" if v < 0 else "5분 남음")
        result = evaluate(q, response(answer=text), 0.99, True)
        assert result[4].passed is result[-1].passed is (v < 0)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("동관의 남은 기간은 5일, 서관의 남은 기간은 9일로 차이는 4일입니다.", 4),
        ("차이는 4일입니다. 동관은 5일 남았고 서관은 9일 남았습니다.", 4),
        ("남은 기간은 5일과 9일입니다. 합계는 14일입니다.", 14),
        ("마감 후 경과된 기간은 5일과 9일입니다. 두 기간은 4일 차이입니다.", 4),
        ("각각 5일 남았고 9일 남았습니다. 총합은 14일입니다.", 14),
    ],
)
def test_remaining_operands_do_not_override_arithmetic(text, expected):
    for v in (5, 9, expected):
        q = item(value=v, reference=f"{v}일")
        result = evaluate(q, response(answer=text), 0.99, True)
        assert result[4].passed is result[-1].passed is (v == expected)


@pytest.mark.parametrize(
    "answer,correct",
    [
        ("차이는 4일입니다. 즉 5일입니다.", False),
        ("4일 차이입니다. 즉 5일입니다.", False),
        ("남은 기간은 4일입니다. 즉 5일입니다.", False),
        ("차이는 4일입니다. 즉 4일입니다.", True),
        ("차이는 4일입니다.\n즉, 5일입니다.", False),
        ("합계는 4일입니다. 다시 말해 5일입니다.", False),
        ("차이는 5일입니다. 즉 4일입니다.", False),
    ],
)
def test_restatements_must_agree_with_the_result(answer, correct):
    q = item(value=4, reference="4일")
    result = evaluate(q, response(answer=answer), 0.99, True)
    assert result[4].passed is result[-1].passed is correct


@pytest.mark.parametrize(
    "text",
    [
        "동관은 1주일, 즉 7일이고 서관은 10일이므로 차이는 3일입니다.",
        "차이는 3일입니다. 동관은 1주일, 즉 7일이고 서관은 10일입니다.",
        "동관은 7일, 다시 말해 7일입니다. 서관은 10일입니다. 차이는 3일입니다.",
        "차이는 3일입니다. 즉 3일입니다.\n동관은 7일이고 서관은 10일입니다.",
    ],
)
def test_explaining_an_operand_does_not_change_the_difference(text):
    for v in (3, 7, 10):
        q = item(value=v, reference=f"{v}일", question="두 기간의 차이는 며칠입니까?")
        result = evaluate(q, response(answer=text), 0.99, True)
        assert result[4].passed is result[-1].passed is (v == 3)


@pytest.mark.parametrize(
    "text,correct",
    [
        ("동관은 5일, 서관은 9일입니다. 즉 4일입니다.", True),
        ("동관은 5일, 서관은 9일입니다. 즉 5일입니다.", False),
        ("동관은 5일, 서관은 9일입니다.\n즉 4일입니다.", True),
        ("동관은 5일, 서관은 9일입니다. 즉 4일입니다. 즉 5일입니다.", False),
        ("동관은 5일 남았습니다. 서관은 9일 남았습니다. 다시 말해 4일입니다.", True),
        ("동관은 5일, 서관은 9일입니다. 차이는 4일입니다. 즉 5일입니다.", False),
        ("동관은 5일이고 서관은 1주일, 즉 7일입니다. 차이는 2일입니다.", False),
    ],
)
def test_summary_after_operands_and_explicit_restatements(text, correct):
    q = item(question="두 기간의 차이는?", value=4, reference="4일")
    result = evaluate(q, response(answer=text), 0.99, not correct)
    assert result[4].passed is result[-1].passed is correct
