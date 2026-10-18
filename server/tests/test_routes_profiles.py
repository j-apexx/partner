"""The profiles API: a user's saved role prompts.

Against the in-memory control store. What matters is the contract: an account sees and changes
only its own profiles (admins included), input is trimmed and bounded, and a session's detail
carries the profile it was started with.
"""

from __future__ import annotations

from dataclasses import replace

from conftest import FakeControlStore, FakePersistence, fake_meeting
from test_routes_sessions import UNKNOWN, headers_for, make_client

from store.control import MeetingDetail
from store.models import PROFILE_CONTENT_MAX, PROFILE_TITLE_MAX


def client_with_store():
    control = FakeControlStore()
    return make_client(persistence=FakePersistence(control=control)), control


def test_create_list_update_delete():
    client, _ = client_with_store()
    with client:
        headers = headers_for(client, "viewer@example.com")
        created = client.post(
            "/v1/profiles",
            json={"title": "  Backend role ", "content": "I am a backend dev.\n"},
            headers=headers,
        )
        assert created.status_code == 201, created.text
        profile = created.json()
        # Trimmed on the way in.
        assert (profile["title"], profile["content"]) == ("Backend role", "I am a backend dev.")

        listed = client.get("/v1/profiles", headers=headers).json()["profiles"]
        assert [row["id"] for row in listed] == [profile["id"]]

        patched = client.patch(
            f"/v1/profiles/{profile['id']}", json={"content": "Senior now."}, headers=headers
        )
        assert patched.status_code == 200
        # Only what was named changes.
        assert (patched.json()["title"], patched.json()["content"]) == (
            "Backend role",
            "Senior now.",
        )

        assert client.delete(f"/v1/profiles/{profile['id']}", headers=headers).status_code == 204
        assert client.get("/v1/profiles", headers=headers).json()["profiles"] == []


def test_the_newest_edit_lists_first():
    client, _ = client_with_store()
    with client:
        headers = headers_for(client, "viewer@example.com")
        first = client.post("/v1/profiles", json={"title": "a", "content": "a"}, headers=headers)
        client.post("/v1/profiles", json={"title": "b", "content": "b"}, headers=headers)
        client.patch(f"/v1/profiles/{first.json()['id']}", json={"title": "a2"}, headers=headers)
        titles = [
            row["title"] for row in client.get("/v1/profiles", headers=headers).json()["profiles"]
        ]
    assert titles == ["a2", "b"]


def test_profiles_are_private_even_from_an_admin():
    client, _ = client_with_store()
    with client:
        mine = headers_for(client, "viewer@example.com")
        admin = headers_for(client, "admin@example.com")
        profile = client.post(
            "/v1/profiles", json={"title": "Mine", "content": "secret"}, headers=mine
        ).json()
        assert client.get("/v1/profiles", headers=admin).json()["profiles"] == []
        url = f"/v1/profiles/{profile['id']}"
        assert client.patch(url, json={"title": "x"}, headers=admin).status_code == 404
        assert client.delete(url, headers=admin).status_code == 404
        # Still there, unchanged.
        assert client.get("/v1/profiles", headers=mine).json()["profiles"][0]["title"] == "Mine"


def test_unknown_profile_is_a_404():
    client, _ = client_with_store()
    with client:
        headers = headers_for(client, "viewer@example.com")
        assert (
            client.patch(
                f"/v1/profiles/{UNKNOWN}", json={"title": "x"}, headers=headers
            ).status_code
            == 404
        )
        assert client.delete(f"/v1/profiles/{UNKNOWN}", headers=headers).status_code == 404


def test_bad_input_is_a_422():
    client, _ = client_with_store()
    with client:
        headers = headers_for(client, "viewer@example.com")
        for body in (
            {"title": "   ", "content": "x"},
            {"title": "x", "content": " \n "},
            {"title": "x" * (PROFILE_TITLE_MAX + 1), "content": "x"},
            {"title": "x", "content": "x" * (PROFILE_CONTENT_MAX + 1)},
            {"title": "x"},
            {"title": "x", "content": "x", "extra": 1},
        ):
            assert client.post("/v1/profiles", json=body, headers=headers).status_code == 422, body


def test_profiles_need_a_sign_in():
    client, _ = client_with_store()
    with client:
        assert client.get("/v1/profiles").status_code == 401


def test_a_session_carries_the_profile_it_was_started_with():
    client, control = client_with_store()
    with client:
        viewer = control.accounts["viewer@example.com"].account
        detail = fake_meeting(owner=viewer)
        meeting = replace(
            detail.meeting,
            profile_id=None,  # since deleted: the copy survives it
            profile_title="Backend role",
            profile_content="I am a backend dev.",
        )
        control.meetings[meeting.id] = MeetingDetail(
            meeting=meeting, connections=detail.connections, asks=detail.asks
        )
        headers = headers_for(client, "viewer@example.com")
        row = client.get("/v1/sessions", headers=headers).json()["sessions"][0]
        # The list carries the title only.
        assert row["profile"] == {"id": None, "title": "Backend role"}
        one = client.get(f"/v1/sessions/{meeting.id}", headers=headers).json()["session"]
        assert one["profile"] == {
            "id": None,
            "title": "Backend role",
            "content": "I am a backend dev.",
        }


def test_a_session_without_a_profile_says_so():
    client, control = client_with_store()
    with client:
        viewer = control.accounts["viewer@example.com"].account
        detail = fake_meeting(owner=viewer)
        control.meetings[detail.meeting.id] = detail
        headers = headers_for(client, "viewer@example.com")
        assert client.get("/v1/sessions", headers=headers).json()["sessions"][0]["profile"] is None
