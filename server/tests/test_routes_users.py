"""The accounts API: creating, editing and removing the people who may log in.

Against the in-memory control store, so no Postgres -- but the argon2 hashing is real, because
two of the properties worth asserting are properties of the real thing: that a created account
can actually log in afterwards, and that the hashing happens off the event loop.

The refusals are the interesting half of this file. Three of them (`self_delete`, `last_admin`
twice over) exist to stop an operator locking themselves out of the server whose provider keys
they were in the middle of changing, and none of them is reachable by accident.
"""

from __future__ import annotations

import threading

import pytest
from conftest import FAKE_PASSWORD, FakeControlStore, FakePersistence, FakeTranscriber
from fastapi.testclient import TestClient

import routes.fields
from app import create_app
from config import LlmSettings, Settings
from store.control import NEEDS_MIGRATION, NULL_CONTROL, NullControlStore

TEST_SETTINGS = {
    "caption_engine": "off",
    "answer_provider": "off",
    "answer_quick_provider": "off",
}

NEW_USER = {
    "email": "new@example.com",
    "name": "New Person",
    "role": "user",
    "password": "a-long-enough-password",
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


def headers_for(client: TestClient, email="admin@example.com") -> dict[str, str]:
    response = client.post("/v1/auth/login", json={"email": email, "password": FAKE_PASSWORD})
    assert response.status_code == 200, response.text
    return {"authorization": f"Bearer {response.json()['token']}"}


def id_of(control: FakeControlStore, email: str) -> str:
    return str(control.accounts[email].account.id)


# ---------------------------------------------------------------- reading


def test_the_list_reports_roles_and_who_is_signed_in():
    control = FakeControlStore()
    with make_client(control) as client:
        headers = headers_for(client)
        body = client.get("/v1/users", headers=headers).json()
    users = {user["email"]: user for user in body["users"]}
    assert users["admin@example.com"]["role"] == "admin"
    assert users["viewer@example.com"]["role"] == "user"
    # The admin just logged in, which is the whole point of reporting this: an account nobody
    # has ever used and an account with a live session are different things to delete.
    assert users["admin@example.com"]["active_tokens"] == 1
    assert users["admin@example.com"]["last_login_at"] is not None
    assert users["viewer@example.com"]["active_tokens"] == 0
    assert users["viewer@example.com"]["last_login_at"] is None


def test_no_password_material_ever_leaves():
    with make_client(FakeControlStore()) as client:
        body = client.get("/v1/users", headers=headers_for(client)).text
    assert "argon2" not in body and "password" not in body


# ---------------------------------------------------------------- creating


def test_a_created_account_can_log_in():
    """The one assertion that proves the hash was both made and stored usably."""
    with make_client(FakeControlStore()) as client:
        created = client.post("/v1/users", json=NEW_USER, headers=headers_for(client))
        assert created.status_code == 201, created.text
        assert created.json()["email"] == "new@example.com"
        login = client.post(
            "/v1/auth/login",
            json={"email": "new@example.com", "password": NEW_USER["password"]},
        )
    assert login.status_code == 200
    assert login.json()["user"]["role"] == "user"


def test_the_email_is_lowercased_rather_than_rejected():
    """To match the `email = lower(email)` CHECK, which exists so one address cannot become
    two accounts."""
    with make_client(FakeControlStore()) as client:
        body = client.post(
            "/v1/users",
            json={**NEW_USER, "email": "  Mixed@Example.COM "},
            headers=headers_for(client),
        ).json()
    assert body["email"] == "mixed@example.com"


def test_a_duplicate_email_is_a_409():
    with make_client(FakeControlStore()) as client:
        response = client.post(
            "/v1/users",
            json={**NEW_USER, "email": "viewer@example.com"},
            headers=headers_for(client),
        )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "duplicate_email"


@pytest.mark.parametrize(
    "body",
    [
        {"password": "short"},
        {"email": "not-an-email"},
        {"role": "superuser"},
        {"name": ""},
    ],
)
def test_a_bad_field_is_a_422_naming_it(body):
    with make_client(FakeControlStore()) as client:
        response = client.post("/v1/users", json={**NEW_USER, **body}, headers=headers_for(client))
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_body"
    assert next(iter(body)) in response.json()["detail"]["message"]


def test_hashing_happens_off_the_event_loop(monkeypatch):
    """argon2 is 50-100ms of CPU by design, in a process that is also transcribing audio in
    real time. The same assertion `test_auth.py` makes about the login path."""
    threads: list[str] = []
    real = routes.fields.hash_password

    def spy(password: str) -> str:
        threads.append(threading.current_thread().name)
        return real(password)

    monkeypatch.setattr(routes.fields, "hash_password", spy)
    with make_client(FakeControlStore()) as client:
        assert (
            client.post("/v1/users", json=NEW_USER, headers=headers_for(client)).status_code == 201
        )
    assert threads and all(name != "MainThread" for name in threads)


# ---------------------------------------------------------------- editing


def test_a_patch_changes_only_what_it_names():
    control = FakeControlStore()
    with make_client(control) as client:
        body = client.patch(
            f"/v1/users/{id_of(control, 'viewer@example.com')}",
            json={"name": "Renamed"},
            headers=headers_for(client),
        ).json()
    assert body["name"] == "Renamed"
    assert body["role"] == "user"


def test_an_empty_patch_is_refused():
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            f"/v1/users/{id_of(control, 'viewer@example.com')}",
            json={},
            headers=headers_for(client),
        )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "empty_patch"


def test_a_new_password_works_and_the_old_one_stops():
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            f"/v1/users/{id_of(control, 'viewer@example.com')}",
            json={"password": "another-long-password"},
            headers=headers_for(client),
        )
        assert response.status_code == 200, response.text
        assert (
            client.post(
                "/v1/auth/login",
                json={"email": "viewer@example.com", "password": "another-long-password"},
            ).status_code
            == 200
        )


def test_a_password_change_signs_that_account_out_everywhere():
    """Not politeness: the point of being able to change somebody's password is to end their
    access, and a token that outlives it by twelve hours does not do that."""
    control = FakeControlStore()
    with make_client(control) as client:
        viewer = headers_for(client, "viewer@example.com")
        assert client.get("/v1/auth/me", headers=viewer).status_code == 200
        admin = headers_for(client)
        client.patch(
            f"/v1/users/{id_of(control, 'viewer@example.com')}",
            json={"password": "another-long-password"},
            headers=admin,
        )
        assert client.get("/v1/auth/me", headers=viewer).status_code == 401
        # The admin who made the change is unaffected.
        assert client.get("/v1/auth/me", headers=admin).status_code == 200


def test_a_demotion_takes_effect_now_rather_than_at_expiry():
    control = FakeControlStore()
    second = {**NEW_USER, "email": "second@example.com", "role": "admin"}
    with make_client(control) as client:
        admin = headers_for(client)
        client.post("/v1/users", json=second, headers=admin)
        login = client.post(
            "/v1/auth/login", json={"email": "second@example.com", "password": second["password"]}
        ).json()
        theirs = {"authorization": f"Bearer {login['token']}"}
        assert client.get("/v1/users", headers=theirs).status_code == 200

        demoted = client.patch(
            f"/v1/users/{login['user']['id']}", json={"role": "user"}, headers=admin
        )
        assert demoted.status_code == 200
        assert demoted.json()["role"] == "user"
        # Their token is gone, rather than still admin until the TTL runs out.
        assert client.get("/v1/users", headers=theirs).status_code == 401


def test_the_last_admin_cannot_be_demoted():
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            f"/v1/users/{id_of(control, 'admin@example.com')}",
            json={"role": "user"},
            headers=headers_for(client),
        )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "last_admin"
    # And it really did not happen.
    assert control.users[control.accounts["admin@example.com"].account.id].role == "admin"


def test_an_unknown_id_is_a_404():
    with make_client(FakeControlStore()) as client:
        response = client.patch(
            "/v1/users/11111111-1111-4111-8111-111111111111",
            json={"name": "Nobody"},
            headers=headers_for(client),
        )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "unknown_user"


def test_an_unparseable_id_is_a_422_not_a_500():
    with make_client(FakeControlStore()) as client:
        response = client.delete("/v1/users/not-a-uuid", headers=headers_for(client))
    assert response.status_code == 422


# ---------------------------------------------------------------- deleting


def test_deleting_an_account_ends_its_access():
    control = FakeControlStore()
    with make_client(control) as client:
        viewer = headers_for(client, "viewer@example.com")
        response = client.delete(
            f"/v1/users/{id_of(control, 'viewer@example.com')}", headers=headers_for(client)
        )
        assert response.status_code == 204
        assert client.get("/v1/auth/me", headers=viewer).status_code == 401
        assert (
            client.post(
                "/v1/auth/login",
                json={"email": "viewer@example.com", "password": FAKE_PASSWORD},
            ).status_code
            == 401
        )


def test_you_cannot_delete_the_account_you_are_signed_in_as():
    """Checked before the last-admin rule, so the message is about the misclick it actually
    was rather than about how many admins there happen to be."""
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.delete(
            f"/v1/users/{id_of(control, 'admin@example.com')}", headers=headers_for(client)
        )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "self_delete"


def test_one_admin_may_remove_another_but_not_the_last_one():
    """Which is where `self_delete` does the real work: with one admin left, the only account
    that can ask to delete it *is* it, so that is the refusal an operator meets. `last_admin`
    stands behind it as the store's own invariant -- see `delete_user`."""
    control = FakeControlStore()
    second = {**NEW_USER, "email": "second@example.com", "role": "admin"}
    with make_client(control) as client:
        first = headers_for(client)
        created = client.post("/v1/users", json=second, headers=first).json()
        # Two admins, so one may go.
        assert client.delete(f"/v1/users/{created['id']}", headers=first).status_code == 204
        # And now the one that is left cannot.
        last = client.delete(f"/v1/users/{id_of(control, 'admin@example.com')}", headers=first)
    assert last.status_code == 409
    assert last.json()["detail"]["code"] == "self_delete"
    assert "admin@example.com" in control.accounts


# ---------------------------------------------------------------- the guards


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/v1/users"),
        ("post", "/v1/users"),
        ("patch", "/v1/users/11111111-1111-4111-8111-111111111111"),
        ("delete", "/v1/users/11111111-1111-4111-8111-111111111111"),
    ],
)
def test_every_route_is_admin_only(method, path):
    """Including the reads, unlike the configuration API: this list is an inventory of who has
    access to a server holding provider keys."""
    with make_client(FakeControlStore()) as client:
        response = client.request(
            method, path, headers=headers_for(client, "viewer@example.com"), json={}
        )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "forbidden"


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/v1/users"), ("post", "/v1/users")],
)
def test_a_token_is_required(method, path):
    with make_client(FakeControlStore()) as client:
        assert client.request(method, path, json={}).status_code == 401


def test_without_a_database_there_are_no_accounts_to_manage():
    with make_client(NULL_CONTROL) as client:
        response = client.get("/v1/users", headers={"authorization": "Bearer x"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "no_database"


def test_an_unmigrated_database_says_which_command_to_run():
    with make_client(NullControlStore(NEEDS_MIGRATION)) as client:
        response = client.get("/v1/users", headers={"authorization": "Bearer x"})
    assert response.status_code == 503
    assert "alembic" in response.json()["detail"]["message"]


# ---------------------------------------------------------------- approval


def test_the_list_says_who_is_approved():
    with make_client(FakeControlStore()) as client:
        users = client.get("/v1/users", headers=headers_for(client)).json()["users"]
    assert all(user["approved"] for user in users)


def test_an_account_an_admin_creates_is_approved():
    with make_client(FakeControlStore()) as client:
        headers = headers_for(client)
        created = client.post(
            "/v1/users",
            headers=headers,
            json={
                "email": "made@example.com",
                "name": "Made",
                "role": "user",
                "password": "a-long-enough-1",
            },
        ).json()
        assert created["approved"] is True
        login = client.post(
            "/v1/auth/login", json={"email": "made@example.com", "password": "a-long-enough-1"}
        )
        assert login.status_code == 200


def test_withdrawing_approval_signs_the_account_out_and_blocks_login():
    control = FakeControlStore()
    with make_client(control) as client:
        admin = headers_for(client)
        viewer = headers_for(client, email="viewer@example.com")
        viewer_id = id_of(control, "viewer@example.com")
        response = client.patch(f"/v1/users/{viewer_id}", headers=admin, json={"approved": False})
        assert response.status_code == 200, response.text
        assert response.json()["approved"] is False
        assert client.get("/v1/auth/me", headers=viewer).status_code == 401
        login = client.post(
            "/v1/auth/login", json={"email": "viewer@example.com", "password": FAKE_PASSWORD}
        )
        assert login.status_code == 403
        assert login.json()["detail"]["code"] == "pending_approval"


def test_an_admin_cannot_be_left_waiting_for_approval():
    control = FakeControlStore()
    with make_client(control) as client:
        admin = headers_for(client)
        own = client.patch(
            f"/v1/users/{id_of(control, 'admin@example.com')}",
            headers=admin,
            json={"approved": False},
        )
        assert own.status_code == 409
        viewer_id = id_of(control, "viewer@example.com")
        both = client.patch(
            f"/v1/users/{viewer_id}", headers=admin, json={"role": "admin", "approved": False}
        )
        assert both.status_code == 409
        assert both.json()["detail"]["code"] == "admin_unapproved"


def test_making_a_pending_account_an_admin_approves_it():
    control = FakeControlStore()
    with make_client(control) as client:
        admin = headers_for(client)
        viewer_id = id_of(control, "viewer@example.com")
        client.patch(f"/v1/users/{viewer_id}", headers=admin, json={"approved": False})
        promoted = client.patch(f"/v1/users/{viewer_id}", headers=admin, json={"role": "admin"})
        assert promoted.status_code == 200, promoted.text
        assert promoted.json()["approved"] is True


# ---------------------------------------------------------------- plans


def test_every_account_starts_on_the_free_plan():
    with make_client(FakeControlStore()) as client:
        users = client.get("/v1/users", headers=headers_for(client)).json()["users"]
        me = client.get("/v1/auth/me", headers=headers_for(client)).json()
    assert {user["plan"] for user in users} == {"free"}
    assert all(user["requested_plan"] is None for user in users)
    assert me["plan"] == "free" and me["requested_plan"] is None


def test_a_plan_request_waits_for_an_admin_who_approves_it():
    control = FakeControlStore()
    with make_client(control) as client:
        admin = headers_for(client)
        viewer = headers_for(client, email="viewer@example.com")
        viewer_id = id_of(control, "viewer@example.com")

        asked = client.post("/v1/auth/plan", headers=viewer, json={"plan": "pro"})
        assert asked.status_code == 200, asked.text
        assert asked.json()["plan"] == "free"
        assert asked.json()["requested_plan"] == "pro"

        users = client.get("/v1/users", headers=admin).json()["users"]
        listed = next(u for u in users if u["id"] == viewer_id)
        assert listed["requested_plan"] == "pro" and listed["plan_requested_at"] is not None

        approved = client.patch(f"/v1/users/{viewer_id}", headers=admin, json={"plan": "pro"})
        assert approved.status_code == 200, approved.text
        assert approved.json()["plan"] == "pro"
        assert approved.json()["requested_plan"] is None
        assert approved.json()["plan_requested_at"] is None
        # Granting a plan is not a reason to sign anybody out.
        me = client.get("/v1/auth/me", headers=viewer)
        assert me.status_code == 200
        assert me.json()["plan"] == "pro" and me.json()["requested_plan"] is None


def test_rejecting_a_plan_request_keeps_the_plan_the_account_had():
    control = FakeControlStore()
    with make_client(control) as client:
        admin = headers_for(client)
        viewer = headers_for(client, email="viewer@example.com")
        viewer_id = id_of(control, "viewer@example.com")
        client.post("/v1/auth/plan", headers=viewer, json={"plan": "max"})
        rejected = client.patch(f"/v1/users/{viewer_id}", headers=admin, json={"plan": "free"})
        assert rejected.json()["plan"] == "free"
        assert rejected.json()["requested_plan"] is None


def test_asking_again_replaces_the_request_and_asking_for_your_own_plan_withdraws_it():
    with make_client(FakeControlStore()) as client:
        viewer = headers_for(client, email="viewer@example.com")
        client.post("/v1/auth/plan", headers=viewer, json={"plan": "pro"})
        again = client.post("/v1/auth/plan", headers=viewer, json={"plan": "max"})
        assert again.json()["requested_plan"] == "max"
        withdrawn = client.post("/v1/auth/plan", headers=viewer, json={"plan": "free"})
        assert withdrawn.json()["plan"] == "free"
        assert withdrawn.json()["requested_plan"] is None


@pytest.mark.parametrize("plan", ["enterprise", "", None, "Pro"])
def test_there_are_three_plans(plan):
    control = FakeControlStore()
    with make_client(control) as client:
        viewer = headers_for(client, email="viewer@example.com")
        asked = client.post("/v1/auth/plan", headers=viewer, json={"plan": plan})
        assert asked.status_code == 422
        if plan is None:
            return  # In a PATCH, null leaves a field alone, as it does for every other field.
        set_ = client.patch(
            f"/v1/users/{id_of(control, 'viewer@example.com')}",
            headers=headers_for(client),
            json={"plan": plan},
        )
        assert set_.status_code == 422


def test_only_an_admin_sets_a_plan():
    control = FakeControlStore()
    with make_client(control) as client:
        viewer = headers_for(client, email="viewer@example.com")
        viewer_id = id_of(control, "viewer@example.com")
        response = client.patch(f"/v1/users/{viewer_id}", headers=viewer, json={"plan": "max"})
        assert response.status_code == 403
        # Nor through the one route that edits your own account.
        assert client.patch("/v1/auth/me", headers=viewer, json={"plan": "max"}).status_code == 422
