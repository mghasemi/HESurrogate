"""Identity: accounts, sessions, API keys, and the middleware's enforcement.

The middleware is exercised by flipping ``settings.require_auth`` on a live app object —
``Settings.auth_enforced`` is a property, so the middleware observes the change without a
re-import. That is the same switch a deployment throws with
``HESURROGATE_REQUIRE_AUTH=1``.
"""

from __future__ import annotations

import uuid

import pytest
from starlette.testclient import TestClient

from api import auth
from api.config import settings
from api.main import create_app

PASSWORD = "correct-horse-battery"


def _unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


@pytest.fixture()
def user():
    """An administrator account with a known password."""
    username = _unique("admin")
    created = auth.store().create_user(username, PASSWORD, is_admin=True)
    return {"username": username, "password": PASSWORD, "user": created}


@pytest.fixture()
def enforced(monkeypatch):
    """Turn authentication enforcement on for one test."""
    monkeypatch.setattr(settings, "require_auth", True)
    yield


def test_login_sets_an_httponly_session_and_me_resolves_it(client, user, enforced):
    # The app was built before enforcement was switched on, so startup did not demand a
    # credential; the middleware reads ``settings.auth_enforced`` on every request.
    response = client.post(
        "/api/auth/login",
        json={"username": user["username"], "password": user["password"]},
    )
    assert response.status_code == 200, response.text
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie.replace("samesite", "SameSite")
    me = client.get("/api/auth/me").json()
    assert me["username"] == user["username"]
    assert me["is_admin"] is True


def test_bad_password_is_401_in_the_envelope(client, user):
    response = client.post(
        "/api/auth/login",
        json={"username": user["username"], "password": "not-the-password"},
    )
    assert response.status_code == 401
    body = response.json()
    assert body["error"] == "unauthenticated"
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_api_key_secret_is_shown_once_and_resolves_to_its_owner(client, user, enforced):
    login = client.post(
        "/api/auth/login",
        json={"username": user["username"], "password": user["password"]},
    )
    assert login.status_code == 200
    created = client.post(
        "/api/auth/keys", json={"name": "ci"}, headers={"Origin": "http://testserver"}
    ).json()
    secret = created["key"]
    record = created["record"]
    assert secret.startswith(auth.API_KEY_PREFIX)
    # The listing keeps the prefix only: a database dump cannot be replayed.
    listed = client.get("/api/auth/keys").json()["keys"]
    assert [item["prefix"] for item in listed] == [record["prefix"]]
    assert secret not in str(listed)
    resolved = auth.store().resolve_api_key(secret)
    assert resolved["user_id"] == user["user"]["user_id"]


def test_enforcement_rejects_an_anonymous_api_call(enforced):
    app = create_app(mount_runtime=False)
    response = TestClient(app).get("/api/jobs")
    assert response.status_code == 401
    assert response.json()["error"] == "unauthenticated"
    assert "ApiKey" in response.headers["WWW-Authenticate"]
    assert response.headers["X-Request-ID"]


def test_enforcement_accepts_a_per_user_key(enforced):
    username = _unique("operator")
    created = auth.store().create_user(username, PASSWORD)
    secret, _ = auth.store().create_api_key(created["user_id"], "ci")
    app = create_app(mount_runtime=False)
    client = TestClient(app)
    assert client.get("/api/jobs").status_code == 401
    response = client.get("/api/jobs", headers={"X-API-Key": secret})
    assert response.status_code == 200
    # /api/health stays reachable without credentials even when enforced.
    assert client.get("/api/health").status_code == 200


def test_cookie_session_mutation_requires_a_same_origin_header(enforced):
    username = _unique("browser")
    auth.store().create_user(username, PASSWORD)
    client = TestClient(create_app(mount_runtime=False))
    assert (
        client.post(
            "/api/auth/login", json={"username": username, "password": PASSWORD}
        ).status_code
        == 200
    )
    # A cookie-authenticated POST without Origin is refused: browsers always send it, so
    # its absence is either a non-browser client (which should use a key) or a CSRF try.
    assert client.post("/api/auth/keys", json={"name": "x"}).status_code == 403
    allowed = client.post(
        "/api/auth/keys", json={"name": "x"}, headers={"Origin": "http://testserver"}
    )
    assert allowed.status_code == 200
