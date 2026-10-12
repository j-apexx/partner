"""Serving the built dashboard from the API process.

Four properties, and each one is a mistake that would otherwise reach a browser: a refresh on a
client-side route must not 404, a mistyped API path must not come back as a page of HTML with a
200 on it, `index.html` must not be cached, and `{path:path}` must not be able to read a file
outside the bundle.
"""

from __future__ import annotations

import pytest
from conftest import FakePersistence, FakeTranscriber
from fastapi.testclient import TestClient

from app import create_app
from config import LlmSettings, Settings

TEST_SETTINGS = {
    "caption_engine": "off",
    "answer_provider": "off",
    "answer_quick_provider": "off",
}


def make_client(directory: str = "") -> TestClient:
    app = create_app(
        Settings(_env_file=None, dashboard_dir=directory, **TEST_SETTINGS),
        llm_config=LlmSettings(answer_provider="off", answer_quick_provider="off"),
        transcriber=FakeTranscriber(),
        persistence=FakePersistence(),
    )
    return TestClient(app)


@pytest.fixture
def dist(tmp_path):
    """A plausible `npm run build` output: an index and one hashed asset."""
    (tmp_path / "index.html").write_text("<!doctype html><title>dashboard</title>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)")
    (tmp_path / "favicon.svg").write_text("<svg/>")
    return tmp_path


def test_the_root_serves_the_app(dist):
    with make_client(str(dist)) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "dashboard" in response.text


@pytest.mark.parametrize("path", ["/users", "/sessions", "/sessions/some-uuid", "/settings"])
def test_a_client_side_route_survives_a_refresh(path, dist):
    """The whole reason this is a catch-all rather than a static mount."""
    with make_client(str(dist)) as client:
        response = client.get(path)
    assert response.status_code == 200
    assert "dashboard" in response.text


def test_the_html_is_never_cached_but_the_hashed_assets_are(dist):
    with make_client(str(dist)) as client:
        index = client.get("/")
        asset = client.get("/assets/index-abc123.js")
    # A browser holding yesterday's HTML would ask for a bundle that no longer exists.
    assert index.headers["cache-control"] == "no-store"
    assert "immutable" in asset.headers["cache-control"]
    assert asset.text == "console.log(1)"


def test_a_root_level_file_is_served_as_itself(dist):
    with make_client(str(dist)) as client:
        response = client.get("/favicon.svg")
    assert response.status_code == 200
    assert response.text == "<svg/>"


@pytest.mark.parametrize(
    "path",
    ["/v1/nope", "/v1/config/llm/extra/parts", "/healthz/nope", "/openapi.json/nope"],
)
def test_an_api_path_stays_an_api_error(path, dist):
    """Returning the dashboard for these would turn a typo into a 200 with HTML in it, which
    is the one failure mode a client cannot diagnose."""
    with make_client(str(dist)) as client:
        response = client.get(path)
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "not_found"


def test_the_api_still_answers_with_the_dashboard_mounted(dist):
    with make_client(str(dist)) as client:
        assert client.get("/healthz").json()["model"] == "fake"
        # 503 `no_database`, because this app has no control plane -- the point being that it
        # is the config route answering with the project's error shape and not the SPA.
        response = client.get("/v1/config/llm", headers={"authorization": "Bearer x"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "no_database"


def test_a_path_cannot_escape_the_bundle(dist, tmp_path):
    """`{path:path}` captures `../` quite happily, and this mount is unauthenticated."""
    secret = tmp_path.parent / "secret.txt"
    secret.write_text("nothing to see")
    with make_client(str(dist)) as client:
        response = client.get("/../secret.txt")
        raw = client.get("/%2e%2e/secret.txt")
    # Either refused outright or answered with the app, but never with the file.
    assert "nothing to see" not in response.text
    assert "nothing to see" not in raw.text


def test_an_unbuilt_directory_mounts_nothing_and_leaves_the_api_alone(tmp_path, caplog):
    with make_client(str(tmp_path / "dist")) as client:
        assert client.get("/").status_code == 404
        assert client.get("/healthz").json()["model"] == "fake"
    assert "MS_DASHBOARD_DIR" in caplog.text


def test_unset_is_the_default_and_mounts_nothing():
    with make_client() as client:
        assert client.get("/").status_code == 404
        # 503 rather than HTML: the route is still there and still answering for itself (no
        # control plane in this app, so there is nothing to log in to).
        assert client.get("/v1/auth/me").status_code == 503
