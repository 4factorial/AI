from unittest.mock import Mock

import pytest

from app import main
from app.config import Settings

pytestmark = pytest.mark.anyio


@pytest.fixture
def models(monkeypatch):
    encoder, reranker = Mock(), Mock()
    monkeypatch.setattr(main, "LocalEncoder", lambda settings: encoder)
    monkeypatch.setattr(main, "LocalReranker", lambda device: reranker)
    return encoder, reranker


def app(**options):
    return main.create_app(Settings(_env_file=None, **options))


async def test_enabled_models_run_once_before_serving(models):
    encoder, reranker = models
    api = app(local_embeddings=True, reranker_mode="adaptive")
    encoder.encode.assert_not_called()

    async with api.router.lifespan_context(api):
        encoder.encode.assert_called_once()
        reranker.score.assert_called_once()
        assert reranker.score.call_args.args[1], "empty documents skip loading"


async def test_disabled_models_are_not_loaded(models):
    encoder, reranker = models
    api = app()

    async with api.router.lifespan_context(api):
        encoder.encode.assert_not_called()
        reranker.score.assert_not_called()


async def test_server_does_not_start_without_embedding_model(models):
    encoder, _ = models
    encoder.encode.side_effect = OSError("missing model")
    api = app(local_embeddings=True)

    with pytest.raises(OSError, match="missing model"):
        async with api.router.lifespan_context(api):
            pass


async def test_server_starts_without_reranker(models, caplog):
    _, reranker = models
    reranker.score.side_effect = OSError("missing model")
    api = app(reranker_mode="fixed")

    async with api.router.lifespan_context(api):
        pass
    assert "Reranker preload failed type=OSError" in caplog.text
