import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from app.config import Settings
from app.providers import LocalEncoder


@pytest.mark.parametrize(
    ("device", "expected_device"),
    [("auto", None), ("cpu", "cpu"), ("mps", "mps"), ("cuda", "cuda")],
)
def test_local_encoder_loads_once_and_reuses_model(
    monkeypatch, device, expected_device
):
    # Replace only the optional dependency. Exercise the actual LocalEncoder.
    factory = Mock()
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=factory),
    )
    model = factory.return_value
    first = [[1.0, 0.0], [0.0, 1.0]]
    second = [[0.6, 0.8]]
    model.encode.side_effect = [
        SimpleNamespace(tolist=lambda: first),
        SimpleNamespace(tolist=lambda: second),
    ]
    settings = Settings(
        _env_file=None,
        embedding_model="test/encoder",
        embedding_device=device,
        local_embeddings=True,
    )
    encoder = LocalEncoder(settings)
    factory.assert_not_called()

    assert encoder.encode(["공지", "첨부"]) == first
    assert model.max_seq_length == 512
    assert encoder.encode(["질문"]) == second

    factory.assert_called_once_with(
        "test/encoder", device=expected_device, local_files_only=True
    )
    options = {
        "batch_size": 8,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }
    assert model.encode.call_args_list == [
        call(["공지", "첨부"], **options),
        call(["질문"], **options),
    ]
