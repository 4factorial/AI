import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.reranker import LocalReranker
from app.retrieval.service import Retriever


@pytest.mark.parametrize(
    "options",
    [
        {"reranker_mode": "unknown"},
        {"reranker_candidates": 0},
        {"reranker_candidates": 51},
    ],
)
def test_invalid_reranker_config(options):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **options)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("장학금", 3),
        ("PDF 양식", 5),
        ("2026 등록금", 3),
        ("모든 공모전 목록", 30),
        ("신청 기간 비교", 20),
    ],
)
def test_adaptive_candidate_pool(question, expected):
    plan = plan_for(SearchRequest(question=question))
    assert Retriever(Mock(), None, mode="adaptive").candidate_limit(plan) == expected
    assert Retriever(Mock(), None).candidate_limit(plan) == plan.limit


def test_explicit_limit_not_reduced_by_candidate_count():
    plan = plan_for(SearchRequest(question="신청", limit=20))
    assert (
        Retriever(Mock(), None, mode="fixed", candidates=10).candidate_limit(plan) == 20
    )


def test_local_cross_encoder_batches_and_reuses_model(monkeypatch):
    tokenizer = Mock()
    tokenizer.return_value.to.return_value = {}
    model = Mock()
    model.to.return_value.eval.return_value = model
    model.return_value.logits.squeeze.return_value.float.return_value.tolist.side_effect = [
        list(range(10)),
        [-2.0],
        [0.1],
    ]
    factory = Mock()
    factory.from_pretrained.return_value = model
    tokenizer_factory = Mock()
    tokenizer_factory.from_pretrained.return_value = tokenizer
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(inference_mode=nullcontext, float32="fp32", float16="fp16"),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForSequenceClassification=factory, AutoTokenizer=tokenizer_factory
        ),
    )
    provider = LocalReranker("cpu")
    assert provider.score("q", []) == []
    factory.from_pretrained.assert_not_called()
    docs = [str(i) for i in range(11)]
    assert provider.score("q", docs) == [*range(10), -2.0]
    assert provider.score("other", ["last"]) == [0.1]
    factory.from_pretrained.assert_called_once_with(
        "BAAI/bge-reranker-v2-m3",
        local_files_only=True,
        use_safetensors=True,
        dtype="fp32",
    )
    assert tokenizer.call_args_list[0].args == (["q"] * 10, docs[:10])
    assert tokenizer.call_args_list[1].args == (["q"], docs[10:])
    assert tokenizer.call_args_list[0].kwargs["max_length"] == 256
