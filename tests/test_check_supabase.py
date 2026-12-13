"""The Supabase setup checker (tools/check_supabase.py), against the fake project."""
import pytest

from app.config import settings
from tests.fake_supabase import SECRET, URL, FakeSupabase
from tools.check_supabase import main


@pytest.fixture()
def configured(monkeypatch):
    monkeypatch.setattr(settings, "supabase_url", URL)
    monkeypatch.setattr(settings, "supabase_secret_key", SECRET)
    monkeypatch.setattr(settings, "supabase_publishable_key", "")
    monkeypatch.setattr(settings, "supabase_bucket", "documents")


def run(fake, capsys):
    code = main([], transport=fake.transport())
    return code, capsys.readouterr().out


def test_healthy_project_passes_and_cleans_up(configured, capsys):
    fake = FakeSupabase()
    code, out = run(fake, capsys)
    assert code == 0, out
    for line in ("Table public.documents exists", "insert, versioned update and delete work",
                 "exists and is private", "may upload to Storage (CORS)", "Browser-style upload works without any key",
                 "Server can download", "not downloadable without the secret key", "Test file deleted"):
        assert line in out, line
    assert fake.rows == {} and fake.objects == {}  # nothing left behind
    assert SECRET not in out


def test_public_bucket_fails(configured, capsys):
    fake = FakeSupabase()
    fake.public = True
    code, out = run(fake, capsys)
    assert code == 1 and "is PUBLIC" in out


def test_public_key_in_place_of_secret_is_caught(configured, monkeypatch, capsys):
    monkeypatch.setattr(settings, "supabase_secret_key", "sb_publishable_abc")
    code, out = run(FakeSupabase(), capsys)
    assert code == 1 and "is a public (publishable/anon) key" in out and "sb_publishable_abc" not in out


def test_missing_configuration(monkeypatch, capsys):
    monkeypatch.setattr(settings, "supabase_url", "")
    assert main([]) == 1
    assert "must be set" in capsys.readouterr().out


def test_unreachable_project(configured, capsys):
    fake = FakeSupabase()
    fake.fail = True
    code, out = run(fake, capsys)
    assert code == 1 and "not reachable" in out
