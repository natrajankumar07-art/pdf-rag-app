"""Deployment checks for Vercel (configuration files, limits, routing, secrets)."""
import fnmatch
import json
import re
from pathlib import Path

from app.config import VERCEL_MAX_UPLOAD_MB, Settings
from app.main import app

ROOT = Path(__file__).resolve().parent.parent
VERCEL_JSON = json.loads((ROOT / "vercel.json").read_text())
HOBBY_MAX_DURATION = 300  # seconds, Fluid compute
VERCEL_BODY_LIMIT_MB = 4.5


def _expand_braces(pattern: str) -> list[str]:
    m = re.fullmatch(r"\{(.*)\}", pattern)
    return m.group(1).split(",") if m else [pattern]


def _excluded(path: str) -> bool:
    pats = _expand_braces(VERCEL_JSON["functions"]["app/main.py"]["excludeFiles"])
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(path, p.replace("**/", "")) for p in pats)


def test_vercel_json_targets_the_fastapi_entrypoint():
    funcs = VERCEL_JSON["functions"]
    assert list(funcs) == ["app/main.py"]
    source = (ROOT / "app/main.py").read_text()
    assert re.search(r"^app = FastAPI\(", source, re.M), "Vercel looks for a top-level `app`"
    assert 1 <= funcs["app/main.py"]["maxDuration"] <= HOBBY_MAX_DURATION
    assert "memory" not in funcs["app/main.py"]  # not allowed in vercel.json with Fluid compute


def test_bundle_excludes_tests_but_keeps_the_app():
    for path in ["tests/test_scenarios.py", "tests/fixtures/large.pdf", "sample/northwind-solar-handbook.pdf",
                 ".venv/lib/x.py", "app/__pycache__/main.cpython-312.pyc", "requirements-dev.txt",
                 "tools/check_supabase.py"]:
        assert _excluded(path), path
    for path in ["app/main.py", "app/lexical.py", "static/index.html", "static/app.js",
                 "static/styles.css", "requirements.txt"]:
        assert not _excluded(path), path


def test_vercelignore_keeps_secrets_out_of_cli_deploys():
    lines = {ln.strip() for ln in (ROOT / ".vercelignore").read_text().splitlines()}
    assert {".env", ".env.*", ".venv/"} <= lines
    assert ".env" in (ROOT / ".gitignore").read_text().split()


def test_python_version_is_supported_by_vercel():
    assert (ROOT / ".python-version").read_text().strip() in {"3.12", "3.13", "3.14"}


def test_requirements_have_no_dev_only_packages():
    reqs = (ROOT / "requirements.txt").read_text().lower()
    for dev in ("pytest", "playwright", "reportlab"):
        assert dev not in reqs


# ---------- upload limit ----------
def test_upload_limit_defaults_below_vercel_body_limit(monkeypatch):
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    assert Settings().max_upload_mb == VERCEL_MAX_UPLOAD_MB < VERCEL_BODY_LIMIT_MB
    monkeypatch.delenv("VERCEL")
    assert Settings().max_upload_mb == 50  # local default unchanged


def test_explicit_upload_limit_wins(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("MAX_UPLOAD_MB", "3")
    assert Settings().max_upload_mb == 3


def test_config_reports_the_limit_the_ui_enforces(client, monkeypatch):
    from app.main import settings

    monkeypatch.setattr(settings, "max_upload_mb", VERCEL_MAX_UPLOAD_MB)
    assert client.get("/api/config").json()["max_upload_mb"] == VERCEL_MAX_UPLOAD_MB
    big = b"%PDF-1.4\n" + b"0" * (VERCEL_MAX_UPLOAD_MB * 1024 * 1024 + 1)
    r = client.post("/api/documents", files={"file": ("big.pdf", big, "application/pdf")})
    assert r.status_code == 413 and "4 MB" in r.json()["detail"]


# ---------- routing and secrets ----------
def test_api_routes_are_declared_before_the_static_mount():
    """On Vercel a route declared after a mount loses to the CDN copy of the file."""
    paths = [getattr(r, "path", "") for r in app.routes]
    assert paths[-1] in ("", "/")  # StaticFiles mount at "/" comes last
    assert "/api/config" in paths[:-1] and "/api/documents/{doc_id}/ask" in paths[:-1]


def test_frontend_and_api_are_served(client):
    assert "<title>" in client.get("/").text
    assert client.get("/app.js").status_code == 200
    assert client.get("/api/config").headers["content-type"].startswith("application/json")


def test_api_never_exposes_keys(client, monkeypatch):
    from app.llm import AnthropicLLM

    secret = "sk-ant-test-SECRET-123"
    s = Settings()
    s.anthropic_api_key = secret
    app.state.llm = AnthropicLLM(s)
    body = client.get("/api/config").text
    assert secret not in body and "sk-ant" not in body
    assert '"provider":"anthropic"' in body.replace(" ", "")
    key_like = re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}")
    for f in (ROOT / "static").iterdir():
        text = f.read_text()
        assert not key_like.search(text) and "API_KEY" not in text, f.name

# The browser check for a platform 413 is in tests/test_ask_flow.py (shared server fixture).


def test_empty_upload_limit_uses_the_default(monkeypatch):
    """run.sh copies .env.example, where MAX_UPLOAD_MB is left empty."""
    monkeypatch.setenv("MAX_UPLOAD_MB", "")
    monkeypatch.delenv("VERCEL", raising=False)
    assert Settings().max_upload_mb == 50
    monkeypatch.setenv("VERCEL", "1")
    assert Settings().max_upload_mb == VERCEL_MAX_UPLOAD_MB


def test_daily_cleanup_cron_targets_a_protected_route(client, monkeypatch):
    (cron,) = VERCEL_JSON["crons"]
    assert cron["path"] == "/api/maintenance/cleanup"
    assert len(cron["schedule"].split()) == 5 and cron["schedule"].split()[2:] == ["*", "*", "*"]  # daily
    paths = [getattr(r, "path", "") for r in app.routes]
    assert cron["path"] in paths[:-1]  # declared before the static mount
    from app.main import settings

    monkeypatch.setattr(settings, "cron_secret", "x" * 32)
    assert client.get(cron["path"]).status_code == 401


def test_schema_locks_down_table_and_bucket():
    sql = (ROOT / "supabase/schema.sql").read_text().lower()
    assert "enable row level security" in sql and "create policy" not in sql
    assert "'documents', 'documents', false" in sql and "application/pdf" in sql
    assert "add column if not exists owner_hash" in sql  # re-running upgrades older tables
