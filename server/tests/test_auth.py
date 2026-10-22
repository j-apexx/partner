"""Logging in, signing up, tokens, and the guards on the admin routes.

Against the in-memory control store from `conftest`, so no Postgres. The argon2 hashing is
real, because the two properties worth asserting -- that it happens off the event loop, and
that an unknown email costs the same as a wrong password -- are properties of the real thing.
"""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from conftest import FAKE_PASSWORD, FakeControlStore, FakePersistence, FakeTranscriber
from fastapi.testclient import TestClient

import auth
import routes.fields
from app import create_app
from auth import LoginThrottle, hash_token
from config import LlmSettings, Settings
from store.control import NEEDS_MIGRATION, NULL_CONTROL, Account, NullControlStore

TEST_SETTINGS = {
    "caption_engine": "off",
    "answer_provider": "off",
    "answer_quick_provider": "off",
}


def make_client(control=None, **overrides) -> TestClient:
    merged = {**TEST_SETTINGS, **overrides}
    llm = {k: v for k, v in merged.items() if k in LlmSettings.model_fields}
    env = {k: v for k, v in merged.items() if k not in LlmSettings.model_fields}
    app = create_app(
        Settings(_env_file=None, **env),
        llm_config=LlmSettings(**llm),
        transcriber=FakeTranscriber(),
        persistence=FakePersistence(control=control if control is not None else NULL_CONTROL),
    )
    return TestClient(app)


def login(client: TestClient, email="admin@example.com", password=FAKE_PASSWORD):
    return client.post("/v1/auth/login", json={"email": email, "password": password})


def bearer(client: TestClient, **kwargs) -> dict[str, str]:
    response = login(client, **kwargs)
    assert response.status_code == 200, response.text
    return {"authorization": f"Bearer {response.json()['token']}"}


# ---------------------------------------------------------------- logging in


def test_login_returns_a_token_and_the_account():
    with make_client(FakeControlStore()) as client:
        body = login(client).json()
        assert body["token_type"] == "bearer"
        assert len(body["token"]) >= 32
        assert body["user"]["email"] == "admin@example.com"
        assert body["user"]["role"] == "admin"
        # The password is not echoed anywhere, and neither is any hash.
        assert FAKE_PASSWORD not in str(body)
        assert "hash" not in str(body)


def test_the_email_is_not_case_sensitive():
    with make_client(FakeControlStore()) as client:
        assert login(client, email="  Admin@Example.COM ").status_code == 200


def test_a_wrong_password_and_an_unknown_email_are_indistinguishable():
    """Any difference here -- body, status, or time taken -- is a user-enumeration oracle."""
    with make_client(FakeControlStore()) as client:
        wrong = login(client, password="not-the-password")
        unknown = login(client, email="nobody@example.com")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert wrong.json()["detail"]["code"] == "bad_credentials"


def test_an_unknown_email_still_verifies_against_something(monkeypatch):
    """The timing half of the property above: the unknown-email path must do the same work.

    Asserted by watching `verify_password` rather than by timing, which would be flaky.
    """
    calls: list[str | None] = []
    real = auth.verify_password

    def spy(password_hash, password):
        calls.append(password_hash)
        return real(password_hash, password)

    monkeypatch.setattr(auth, "verify_password", spy)
    with make_client(FakeControlStore()) as client:
        assert login(client, email="nobody@example.com").status_code == 401
    assert len(calls) == 1 and calls[0] is not None


def test_hashing_happens_off_the_event_loop(monkeypatch):
    """argon2 is 50-100ms of CPU by design, on a process that is also transcribing audio in
    real time. This is the assertion `passwords.py` asked for."""
    threads: list[str] = []
    real = auth.verify_password

    def spy(password_hash, password):
        threads.append(threading.current_thread().name)
        return real(password_hash, password)

    monkeypatch.setattr(auth, "verify_password", spy)
    with make_client(FakeControlStore()) as client:
        assert login(client).status_code == 200
    assert threads and all(name != "MainThread" for name in threads)


def test_a_stale_hash_is_upgraded_on_a_successful_login(monkeypatch):
    """argon2's cost parameters are expected to rise, and a login is the only moment a stored
    hash can be re-made -- it is the only time the password itself is in hand."""
    control = FakeControlStore()
    admin = control.accounts["admin@example.com"]
    monkeypatch.setattr(auth, "needs_rehash", lambda password_hash: True)
    with make_client(control) as client:
        assert login(client).status_code == 200
    assert admin.account.id in control.rehashed
    assert control.rehashed[admin.account.id] != admin.password_hash


# ---------------------------------------------------------------- the throttle


def test_repeated_failures_are_throttled():
    """The endpoint is unauthenticated and each attempt burns a core, so a loop against it is a
    denial of service against transcription rather than against an account."""
    with make_client(FakeControlStore()) as client:
        for _ in range(5):
            assert login(client, password="wrong").status_code == 401
        blocked = login(client, password="wrong")
    assert blocked.status_code == 429
    assert blocked.json()["detail"]["code"] == "rate_limited"
    assert int(blocked.headers["retry-after"]) >= 1


def test_a_success_forgives_the_failures_before_it():
    """A fat-fingered password must not lock somebody out of their own server for a minute."""
    with make_client(FakeControlStore()) as client:
        for _ in range(4):
            login(client, password="wrong")
        assert login(client).status_code == 200
        for _ in range(4):
            assert login(client, password="wrong").status_code == 401


def test_the_throttle_window_expires():
    now = {"t": 0.0}
    throttle = LoginThrottle(limit=2, window_s=60.0, clock=lambda: now["t"])
    key = ("a@example.com", "127.0.0.1")
    throttle.record_failure(key)
    throttle.record_failure(key)
    assert throttle.retry_after(key) is not None
    now["t"] = 120.0
    assert throttle.retry_after(key) is None


# ---------------------------------------------------------------- tokens


def test_me_needs_a_token():
    with make_client(FakeControlStore()) as client:
        anonymous = client.get("/v1/auth/me")
        assert anonymous.status_code == 401
        assert anonymous.json()["detail"]["code"] == "not_authenticated"
        assert client.get("/v1/auth/me", headers=bearer(client)).json()["role"] == "admin"


@pytest.mark.parametrize("header", ["", "Bearer", "Bearer ", "Basic abc", "abc", "Bearer nope"])
def test_a_missing_or_bogus_token_is_a_401(header):
    with make_client(FakeControlStore()) as client:
        response = client.get("/v1/auth/me", headers={"authorization": header})
        assert response.status_code == 401


def test_only_the_hash_of_a_token_is_ever_stored():
    control = FakeControlStore()
    with make_client(control) as client:
        token = login(client).json()["token"]
    assert token not in control.tokens
    assert hash_token(token) in control.tokens


def test_an_expired_token_stops_working():
    control = FakeControlStore()
    with make_client(control, auth_token_ttl_s=1) as client:
        headers = bearer(client)
        assert client.get("/v1/auth/me", headers=headers).status_code == 200
        # Expire it where the clock cannot be waited on.
        for token_hash, (user_id, _) in list(control.tokens.items()):
            control.tokens[token_hash] = (user_id, datetime.now(UTC) - timedelta(seconds=1))
        assert client.get("/v1/auth/me", headers=headers).status_code == 401


def test_logging_out_revokes_that_token_only():
    with make_client(FakeControlStore()) as client:
        first = bearer(client)
        second = bearer(client)
        assert client.post("/v1/auth/logout", headers=first).status_code == 204
        assert client.get("/v1/auth/me", headers=first).status_code == 401
        # The other window stays logged in, which is what a logout button means.
        assert client.get("/v1/auth/me", headers=second).status_code == 200
        # Idempotent.
        assert client.post("/v1/auth/logout", headers=first).status_code == 401


def test_the_token_ttl_comes_from_the_settings():
    with make_client(FakeControlStore(), auth_token_ttl_s=3600) as client:
        expires_at = datetime.fromisoformat(login(client).json()["expires_at"])
    assert timedelta(minutes=50) < expires_at - datetime.now(UTC) < timedelta(minutes=70)


# ---------------------------------------------------------------- signing up

NEW_ACCOUNT = {"email": "candidate@example.com", "name": "Candidate", "password": "a-long-enough-1"}


def signup(client: TestClient, **changes):
    return client.post("/v1/auth/signup", json={**NEW_ACCOUNT, **changes})


def test_signup_without_approval_creates_a_user_and_signs_it_in():
    """With approval off: one round trip, because being asked to log in with the password you
    just typed is the first thing a new account could get wrong."""
    control = FakeControlStore()
    with make_client(control, signup_requires_approval=False) as client:
        body = signup(client).json()
        assert body["user"]["role"] == "user"
        assert body["user"]["email"] == "candidate@example.com"
        # The token works, which is the part that makes it a sign-in rather than a 201.
        me = client.get("/v1/auth/me", headers={"authorization": f"Bearer {body['token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == "candidate@example.com"
    # And the password really was stored, so the next launch can log in with it.
    with make_client(control, signup_requires_approval=False) as client:
        again = login(client, email="candidate@example.com", password=NEW_ACCOUNT["password"])
    assert again.status_code == 200


def test_signup_cannot_mint_an_admin():
    """`extra="forbid"`, so asking for a role is a 422 rather than a field quietly dropped by a
    reader who assumed it was honoured."""
    control = FakeControlStore()
    with make_client(control) as client:
        assert signup(client, role="admin").status_code == 422
        assert signup(client).json()["user"]["role"] == "user"
    assert [user.role for user in control.users.values()].count("admin") == 1


def test_signup_normalises_the_email_like_the_users_api():
    with make_client(FakeControlStore()) as client:
        body = signup(client, email="  Candidate@Example.COM ").json()
    # Lowercased to match the `email = lower(email)` CHECK, so one address cannot become two
    # accounts -- the rule `routes/fields.py` exists to keep in one place.
    assert body["user"]["email"] == "candidate@example.com"


def test_signup_refuses_an_address_that_already_has_an_account():
    with make_client(FakeControlStore()) as client:
        response = signup(client, email="admin@example.com")
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "duplicate_email"


def test_signup_enforces_the_one_password_rule_there_is():
    with make_client(FakeControlStore()) as client:
        assert signup(client, password="short").status_code == 422


def test_signup_can_be_turned_off():
    control = FakeControlStore()
    with make_client(control, signup_enabled=False) as client:
        response = signup(client)
        # And /healthz says so unauthenticated, which is how the client knows not to offer the
        # tab rather than finding out when somebody submits it.
        assert client.get("/healthz").json()["signup"] is False
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "signup_disabled"
    assert "POST /v1/users" in response.json()["detail"]["message"]
    assert "candidate@example.com" not in control.accounts


def test_signup_hashing_happens_off_the_event_loop(monkeypatch):
    """Unauthenticated and it burns a core, exactly like the login above."""
    threads: list[str] = []
    real = routes.fields.hash_password

    def spy(password: str) -> str:
        threads.append(threading.current_thread().name)
        return real(password)

    monkeypatch.setattr(routes.fields, "hash_password", spy)
    with make_client(FakeControlStore()) as client:
        assert signup(client).status_code == 201
    assert threads and all(name != "MainThread" for name in threads)


# ---------------------------------------------------------------- no store


def test_without_a_database_there_is_no_login_at_all():
    """Which is the whole availability story: the config API is reachable only through a login,
    and a login needs the users table."""
    with make_client(NULL_CONTROL) as client:
        response = login(client)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "no_database"
        # And the message names the three commands that fix it.
        message = response.json()["detail"]["message"]
        assert "MS_DATABASE_URL" in message and "alembic" in message and "adduser" in message


def test_an_unmigrated_database_says_so_rather_than_401ing():
    with make_client(NullControlStore(NEEDS_MIGRATION)) as client:
        response = client.get("/v1/auth/me", headers={"authorization": "Bearer x"})
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "needs_migration"
        assert "alembic" in response.json()["detail"]["message"]


# ---------------------------------------------------------------- your own account


def test_you_can_change_your_own_name():
    with make_client(FakeControlStore()) as client:
        headers = bearer(client)
        response = client.patch("/v1/auth/me", headers=headers, json={"name": "  New Name "})
        assert response.status_code == 200, response.text
        assert response.json()["name"] == "New Name"
        assert client.get("/v1/auth/me", headers=headers).json()["name"] == "New Name"


@pytest.mark.parametrize("body", [{"name": ""}, {"name": "   "}, {"role": "admin"}, {}])
def test_your_own_name_is_all_you_can_change_there(body):
    with make_client(FakeControlStore()) as client:
        response = client.patch("/v1/auth/me", headers=bearer(client), json=body)
    assert response.status_code == 422


def test_changing_your_password_needs_the_current_one():
    with make_client(FakeControlStore()) as client:
        headers = bearer(client)
        response = client.post(
            "/v1/auth/password",
            headers=headers,
            json={"current_password": "not-it", "new_password": "a-brand-new-password"},
        )
        # Not 401: the token is fine, and the client signs out on any 401.
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "wrong_password"
        assert client.get("/v1/auth/me", headers=headers).status_code == 200
        assert login(client).status_code == 200


def test_changing_your_password_signs_out_everywhere_else_and_keeps_you_signed_in():
    with make_client(FakeControlStore()) as client:
        mine = bearer(client)
        elsewhere = bearer(client)
        response = client.post(
            "/v1/auth/password",
            headers=mine,
            json={"current_password": FAKE_PASSWORD, "new_password": "a-brand-new-password"},
        )
        assert response.status_code == 200, response.text
        fresh = {"authorization": f"Bearer {response.json()['token']}"}
        assert client.get("/v1/auth/me", headers=elsewhere).status_code == 401
        assert client.get("/v1/auth/me", headers=mine).status_code == 401
        assert client.get("/v1/auth/me", headers=fresh).status_code == 200
        assert login(client).status_code == 401
        assert login(client, password="a-brand-new-password").status_code == 200


def test_a_new_password_follows_the_one_rule():
    with make_client(FakeControlStore()) as client:
        response = client.post(
            "/v1/auth/password",
            headers=bearer(client),
            json={"current_password": FAKE_PASSWORD, "new_password": "short"},
        )
    assert response.status_code == 422


def test_guessing_the_current_password_is_throttled_like_a_login():
    with make_client(FakeControlStore()) as client:
        headers = bearer(client)
        codes = [
            client.post(
                "/v1/auth/password",
                headers=headers,
                json={"current_password": f"guess-{n}", "new_password": "a-brand-new-password"},
            ).status_code
            for n in range(12)
        ]
    assert codes[0] == 403
    assert 429 in codes


# ---------------------------------------------------------------- approval


def test_a_signup_waits_for_approval_and_gets_no_token():
    control = FakeControlStore()
    with make_client(control) as client:
        response = signup(client)
        assert response.status_code == 201
        body = response.json()
        assert body["approval_required"] is True
        assert "token" not in body
        assert body["user"]["email"] == "candidate@example.com"
        assert client.get("/healthz").json()["signup_approval"] is True


def test_a_pending_account_cannot_log_in_and_is_told_why_only_with_the_right_password():
    control = FakeControlStore()
    with make_client(control) as client:
        signup(client)
        right = login(client, email="candidate@example.com", password=NEW_ACCOUNT["password"])
        assert right.status_code == 403
        assert right.json()["detail"]["code"] == "pending_approval"
        # A wrong password still reads exactly like an unknown email.
        wrong = login(client, email="candidate@example.com", password="not-the-password")
        assert wrong.status_code == 401
        assert wrong.json()["detail"]["code"] == "bad_credentials"
    assert control.tokens == {}


def test_an_approved_signup_can_log_in():
    control = FakeControlStore()
    with make_client(control) as client:
        user_id = signup(client).json()["user"]["id"]
        admin = bearer(client)
        approved = client.patch(f"/v1/users/{user_id}", headers=admin, json={"approved": True})
        assert approved.status_code == 200, approved.text
        assert approved.json()["approved"] is True
        assert approved.json()["approved_at"] is not None
        again = login(client, email="candidate@example.com", password=NEW_ACCOUNT["password"])
        assert again.status_code == 200


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("Ann Lee", "Ann Lee"),
        ("  Ann  ", "Ann"),
        ("ann@example.com", "ann"),
        ("ANN@example.com", "ann"),
        ("", "ann"),
    ],
)
def test_a_session_shows_a_name_and_never_an_email(name: str, shown: str) -> None:
    account = Account(id=uuid.uuid4(), email="ann@example.com", name=name, role="user")
    assert account.display_name == shown
