"""Static UI serving: built SPA (webui/dist), legacy dashboard fallback, API routes intact.

Fast-tier only — no circuit is compiled and no key is generated; the fixtures are tiny
temporary directories standing in for the Vite build output.
"""

from __future__ import annotations

from starlette.testclient import TestClient

from api.main import create_app


def _dist(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>spa-index</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok')", encoding="utf-8")
    return dist


def test_built_spa_is_served_with_client_side_fallback(tmp_path):
    app = create_app(mount_runtime=False, webui_dist=_dist(tmp_path))
    assert app.state.webui_mode == "spa"
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert "spa-index" in root.text

    # A client-side route deep-links to index.html so refresh works.
    deep = client.get("/datasets")
    assert deep.status_code == 200
    assert "spa-index" in deep.text

    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "console.log('ok')" in asset.text


def test_spa_catch_all_never_shadows_api_routes(tmp_path):
    app = create_app(mount_runtime=False, webui_dist=_dist(tmp_path))
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Unknown API paths stay JSON 404s in the standard envelope — not index.html.
    missing = client.get("/api/there-is-no-such-route")
    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"
    assert missing.json()["status"] == 404


def test_spa_rejects_path_traversal(tmp_path):
    dist = _dist(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("not for the browser", encoding="utf-8")
    client = TestClient(create_app(mount_runtime=False, webui_dist=dist))

    # Anything that resolves outside dist falls back to index.html instead of leaking.
    response = client.get("/../secret.txt")
    assert response.status_code == 200
    assert "not for the browser" not in response.text
    assert "spa-index" in response.text


def test_legacy_dashboard_is_the_fallback_when_no_build_exists(tmp_path):
    app = create_app(mount_runtime=False, webui_dist=tmp_path / "absent-dist")
    assert app.state.webui_mode == "legacy"
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "HESurrogate control plane" in response.text
