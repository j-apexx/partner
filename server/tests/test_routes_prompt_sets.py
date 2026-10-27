"""The prompt-sets API: a Pro or Max user's own output contracts.

Against the in-memory control store. What matters: only a Pro or Max plan may use it, an
account sees and changes only its own sets, input is trimmed and bounded, and a new set can
start from the server's contracts.
"""

from __future__ import annotations

import asyncio

import pytest
from conftest import FakeControlStore, FakePersistence
from test_routes_sessions import headers_for, make_client

from contracts import OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT
from store.models import PROMPT_SET_CONTRACT_MAX, PROMPT_SET_TAG_MAX

VIEWER = "viewer@example.com"
A_SET = {"tag": "Terse", "answer_contract": "One line.", "quick_contract": "Three words."}


def client_on(plan: str = "pro", email: str = VIEWER):
    control = FakeControlStore()
    account = control.accounts[email].account
    asyncio.run(control.update_user(account.id, plan=plan))
    return make_client(persistence=FakePersistence(control=control)), control


def test_create_list_update_delete():
    client, _ = client_on("pro")
    with client:
        headers = headers_for(client, VIEWER)
        created = client.post(
            "/v1/prompt-sets",
            json={"tag": "  Terse ", "answer_contract": "One line.\n", "quick_contract": " Hi."},
            headers=headers,
        )
        assert created.status_code == 201, created.text
        row = created.json()
        assert (row["tag"], row["answer_contract"], row["quick_contract"]) == (
            "Terse",
            "One line.",
            "Hi.",
        )

        listed = client.get("/v1/prompt-sets", headers=headers).json()["prompt_sets"]
        assert [each["id"] for each in listed] == [row["id"]]

        patched = client.patch(
            f"/v1/prompt-sets/{row['id']}", json={"quick_contract": "Two words."}, headers=headers
        )
        assert patched.status_code == 200
        # Only what was named changes.
        assert (patched.json()["tag"], patched.json()["quick_contract"]) == ("Terse", "Two words.")

        assert client.delete(f"/v1/prompt-sets/{row['id']}", headers=headers).status_code == 204
        assert client.get("/v1/prompt-sets", headers=headers).json()["prompt_sets"] == []


def test_a_user_keeps_several_sets_newest_edit_first():
    client, _ = client_on("max")
    with client:
        headers = headers_for(client, VIEWER)
        first = client.post("/v1/prompt-sets", json={**A_SET, "tag": "a"}, headers=headers)
        client.post("/v1/prompt-sets", json={**A_SET, "tag": "b"}, headers=headers)
        client.patch(f"/v1/prompt-sets/{first.json()['id']}", json={"tag": "a2"}, headers=headers)
        rows = client.get("/v1/prompt-sets", headers=headers).json()["prompt_sets"]
    assert [row["tag"] for row in rows] == ["a2", "b"]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/v1/prompt-sets", None),
        ("get", "/v1/prompt-sets/defaults", None),
        ("post", "/v1/prompt-sets", A_SET),
        ("patch", "/v1/prompt-sets/11111111-1111-4111-8111-111111111111", {"tag": "x"}),
        ("delete", "/v1/prompt-sets/11111111-1111-4111-8111-111111111111", None),
    ],
)
def test_the_free_plan_has_no_prompt_sets(method, path, body):
    client, _ = client_on("free")
    with client:
        kwargs = {"headers": headers_for(client, VIEWER)}
        if body is not None:
            kwargs["json"] = body
        response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "plan_required"


def test_an_admin_is_held_to_its_plan_too():
    client, _ = client_on("free", email="admin@example.com")
    with client:
        response = client.get("/v1/prompt-sets", headers=headers_for(client))
    assert response.status_code == 403


def test_a_downgraded_account_keeps_its_sets_for_when_it_upgrades():
    client, control = client_on("pro")
    account = control.accounts[VIEWER].account
    with client:
        headers = headers_for(client, VIEWER)
        client.post("/v1/prompt-sets", json=A_SET, headers=headers)
        asyncio.run(control.update_user(account.id, plan="free"))
        assert client.get("/v1/prompt-sets", headers=headers).status_code == 403
        asyncio.run(control.update_user(account.id, plan="pro"))
        rows = client.get("/v1/prompt-sets", headers=headers).json()["prompt_sets"]
    assert [row["tag"] for row in rows] == ["Terse"]


def test_sets_are_private_even_from_an_admin():
    client, control = client_on("pro")
    asyncio.run(control.update_user(control.accounts["admin@example.com"].account.id, plan="max"))
    with client:
        mine = headers_for(client, VIEWER)
        admin = headers_for(client)
        row = client.post("/v1/prompt-sets", json=A_SET, headers=mine).json()
        assert client.get("/v1/prompt-sets", headers=admin).json()["prompt_sets"] == []
        url = f"/v1/prompt-sets/{row['id']}"
        assert client.patch(url, json={"tag": "x"}, headers=admin).status_code == 404
        assert client.delete(url, headers=admin).status_code == 404
        assert (
            client.get("/v1/prompt-sets", headers=mine).json()["prompt_sets"][0]["tag"] == "Terse"
        )


def test_a_new_set_starts_from_the_server_contracts():
    client, _ = client_on("pro")
    with client:
        defaults = client.get("/v1/prompt-sets/defaults", headers=headers_for(client, VIEWER))
    assert defaults.json() == {
        "answer_contract": OUTPUT_CONTRACT,
        "quick_contract": QUICK_OUTPUT_CONTRACT,
    }


@pytest.mark.parametrize(
    "body",
    [
        {**A_SET, "tag": "   "},
        {**A_SET, "tag": "x" * (PROMPT_SET_TAG_MAX + 1)},
        {**A_SET, "answer_contract": "\n  "},
        {**A_SET, "quick_contract": "x" * (PROMPT_SET_CONTRACT_MAX + 1)},
        {"tag": "Missing a prompt", "answer_contract": "One line."},
        {**A_SET, "owner": "someone"},
    ],
)
def test_bad_input_is_a_422(body):
    client, _ = client_on("pro")
    with client:
        response = client.post("/v1/prompt-sets", json=body, headers=headers_for(client, VIEWER))
    assert response.status_code == 422


# ---------------------------------------------------------------- an admin reads them


def test_an_admin_reads_a_users_sets_whatever_the_plan():
    client, control = client_on("pro")
    viewer = control.accounts[VIEWER].account
    with client:
        row = client.post("/v1/prompt-sets", json=A_SET, headers=headers_for(client, VIEWER)).json()
        # Downgraded: the sets are still listed for the admin.
        asyncio.run(control.update_user(viewer.id, plan="free"))
        response = client.get(f"/v1/users/{viewer.id}/prompt-sets", headers=headers_for(client))
    assert response.status_code == 200, response.text
    listed = response.json()["prompt_sets"]
    assert [(each["id"], each["answer_contract"]) for each in listed] == [(row["id"], "One line.")]


def test_only_an_admin_reads_someone_elses_sets():
    client, control = client_on("pro")
    admin = control.accounts["admin@example.com"].account
    with client:
        response = client.get(
            f"/v1/users/{admin.id}/prompt-sets", headers=headers_for(client, VIEWER)
        )
        missing = client.get(
            "/v1/users/11111111-1111-4111-8111-111111111111/prompt-sets",
            headers=headers_for(client),
        )
    assert response.status_code == 403
    assert missing.status_code == 404


def test_every_change_is_a_version_and_any_version_can_be_restored():
    client, _ = client_on("max")
    with client:
        headers = headers_for(client, VIEWER)
        row = client.post("/v1/prompt-sets", json=A_SET, headers=headers).json()
        base = f"/v1/prompt-sets/{row['id']}"
        assert client.get(f"{base}/versions", headers=headers).json() == {"versions": []}

        client.patch(base, json={"answer_contract": "Two lines."}, headers=headers)
        client.patch(base, json={"answer_contract": "Three lines."}, headers=headers)
        versions = client.get(f"{base}/versions", headers=headers).json()["versions"]
        # The text before the first change is kept, then one version per change, newest first.
        assert [(v["version_no"], v["source"], v["answer_contract"]) for v in versions] == [
            (3, "manual", "Three lines."),
            (2, "manual", "Two lines."),
            (1, "initial", "One line."),
        ]

        restored = client.post(f"{base}/versions/{versions[-1]['id']}/restore", headers=headers)
        assert restored.status_code == 200, restored.text
        assert restored.json()["answer_contract"] == "One line."
        latest = client.get(f"{base}/versions", headers=headers).json()["versions"][0]
        assert (latest["version_no"], latest["source"]) == (4, "restore")


def test_versions_are_the_owners_only():
    client, control = client_on("max")
    with client:
        headers = headers_for(client, VIEWER)
        row = client.post("/v1/prompt-sets", json=A_SET, headers=headers).json()
        client.patch(f"/v1/prompt-sets/{row['id']}", json={"tag": "Renamed"}, headers=headers)
        version_id = control.versions[0][1].id
        other = next(email for email in control.accounts if email != VIEWER)
        asyncio.run(control.update_user(control.accounts[other].account.id, plan="max"))
        theirs = headers_for(client, other)
        assert (
            client.get(f"/v1/prompt-sets/{row['id']}/versions", headers=theirs).status_code == 404
        )
        restore = f"/v1/prompt-sets/{row['id']}/versions/{version_id}/restore"
        assert client.post(restore, headers=theirs).status_code == 404
