import pytest

from app.config import Settings


def test_vercel_defaults_to_tfidf_without_model_download(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)

    settings = Settings()

    assert settings.embedding_provider == "tfidf"


def test_local_development_keeps_local_embeddings_by_default(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)

    settings = Settings()

    assert settings.embedding_provider == "local"


@pytest.mark.parametrize("provider", ["local", "openai", "tfidf"])
def test_explicit_embedding_provider_overrides_environment_default(monkeypatch, provider):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("EMBEDDING_PROVIDER", provider)

    settings = Settings()

    assert settings.embedding_provider == provider
