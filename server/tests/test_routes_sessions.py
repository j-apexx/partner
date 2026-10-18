"""The meeting record API: listing, reading and deleting what the pipeline wrote.

Against the in-memory control store, so no Postgres -- which is why the assertions here are
about the contract rather than the SQL: the ordering, the keyset cursor, that a transcript comes
back in `turn_no` order, that a delete takes the live Redis copy with it, and that an account
sees its own meetings and nobody else's.
"""

from __future__ import annotations

import uuid

import pytest
from conftest import (
    FAKE_PASSWORD,
    FakeControlStore,
    FakePersistence,
    FakeTranscriber,
    fake_meeting,
    fake_turns,
)
from fastapi.testclient import TestClient

from app import create_app
from config import LlmSettings, Settings
from store.control import NEEDS_MIGRATION, NULL_CONTROL, Account, NullControlStore

TEST_SETTINGS = {
    "caption_engine": "off",
    "answer_provider": "off",
    "answer_quick_provider": "off",
}

UNKNOWN = "11111111-1111-4111-8111-111111111111"


def make_client(control=None, persistence=None, **overrides) -> TestClient:
    merged = {**TEST_SETTINGS, **overrides}
    llm = {k: v for k, v in merged.items() if k in LlmSettings.model_fields}
    env = {k: v for k, v in merged.items() if k not in LlmSettings.model_fields}
    app = create_app(
        Settings(_env_file=None, **env),
        llm_config=LlmSettings(**llm),
        transcriber=FakeTranscriber(),
        persistence=persistence
        or FakePersistence(control=control if control is not None else NULL_CONTROL),
    )
    return TestClient(app)


def headers_for(client: TestClient, email="admin@example.com") -> dict[str, str]:
    response = client.post("/v1/auth/login", json={"email": email, "password": FAKE_PASSWORD})
    assert response.status_code == 200, response.text
    return {"authorization": f"Bearer {response.json()['token']}"}


def with_meetings(*details, turns=None) -> tuple[FakeControlStore, FakePersistence]:
    control = FakeControlStore(meetings=details)
    if turns:
        control.turns.update(turns)
    return control, FakePersistence(control=control)


# ---------------------------------------------------------------- the list


def test_sessions_come_back_newest_first():
    oldest, middle, newest = (fake_meeting(minutes=n) for n in (0, 10, 20))
    control, persistence = with_meetings(middle, oldest, newest)
    with make_client(persistence=persistence) as client:
        body = client.get("/v1/sessions", headers=headers_for(client)).json()
    assert [row["client_session_id"] for row in body["sessions"]] == [
        "session-20",
        "session-10",
        "session-0",
    ]
    # A page shorter than the limit is the end of the list, so there is nothing to page to.
    assert body["next_cursor"] is None


def test_a_row_carries_the_counts_the_table_shows():
    control, persistence = with_meetings(fake_meeting(minutes=0, turn_count=7, asks=2))
    with make_client(persistence=persistence) as client:
        row = client.get("/v1/sessions", headers=headers_for(client)).json()["sessions"][0]
    assert (row["turn_count"], row["connections"], row["asks"]) == (7, 1, 2)
    assert row["live"] is False
    assert row["user"] is None


def test_a_meeting_with_no_closed_connection_reads_as_live():
    control, persistence = with_meetings(fake_meeting(minutes=0, ended=False))
    with make_client(persistence=persistence) as client:
        row = client.get("/v1/sessions", headers=headers_for(client)).json()["sessions"][0]
    assert row["live"] is True
    assert row["ended_at"] is None


def test_the_cursor_pages_without_repeating_or_skipping_a_row():
    details = [fake_meeting(minutes=n) for n in range(5)]
    control, persistence = with_meetings(*details)
    with make_client(persistence=persistence) as client:
        headers = headers_for(client)
        first = client.get("/v1/sessions?limit=2", headers=headers).json()
        assert first["next_cursor"] is not None
        second = client.get(
            f"/v1/sessions?limit=2&cursor={first['next_cursor']}", headers=headers
        ).json()
        third = client.get(
            f"/v1/sessions?limit=2&cursor={second['next_cursor']}", headers=headers
        ).json()
    seen = [row["id"] for page in (first, second, third) for row in page["sessions"]]
    assert len(seen) == len(set(seen)) == 5
    # Five rows in pages of two: the last page is short, and so has no cursor.
    assert third["next_cursor"] is None


def test_a_mangled_cursor_is_a_422_rather_than_an_empty_list():
    """An empty page would read as "no more sessions", which is the one answer that cannot be
    told from a bug."""
    control, persistence = with_meetings(fake_meeting(minutes=0))
    with make_client(persistence=persistence) as client:
        response = client.get("/v1/sessions?cursor=nonsense", headers=headers_for(client))
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "bad_cursor"


def test_the_page_size_is_bounded():
    control, persistence = with_meetings(fake_meeting(minutes=0))
    with make_client(persistence=persistence) as client:
        assert client.get("/v1/sessions?limit=9999", headers=headers_for(client)).status_code == 422


# ---------------------------------------------------------------- one session


def test_the_detail_carries_the_connections_and_both_answer_stages():
    detail = fake_meeting(minutes=0)
    control, persistence = with_meetings(detail)
    with make_client(persistence=persistence) as client:
        body = client.get(f"/v1/sessions/{detail.meeting.id}", headers=headers_for(client)).json()
    assert body["session"]["client_session_id"] == "session-0"
    assert body["connections"][0]["whisper_model"] == "small"
    assert body["connections"][0]["sources"] == [0, 1]
    ask = body["asks"][0]
    # Quick first, which is the order they appeared on the candidate's screen.
    assert [stage["stage"] for stage in ask["stages"]] == ["quick", "primary"]
    assert ask["stages"][0]["verdict"] is False
    assert ask["transcript_source"] == "server"


def test_the_detail_does_not_carry_the_prompts():
    """They are identical across every ask of a meeting and would be most of the payload."""
    detail = fake_meeting(minutes=0)
    control, persistence = with_meetings(detail)
    with make_client(persistence=persistence) as client:
        body = client.get(f"/v1/sessions/{detail.meeting.id}", headers=headers_for(client)).json()
    assert "role_prompt" not in body["asks"][0]
    assert "system_prompt" not in body["asks"][0]["stages"][0]


def test_only_the_key_fingerprint_is_reported():
    detail = fake_meeting(minutes=0)
    control, persistence = with_meetings(detail)
    with make_client(persistence=persistence) as client:
        body = client.get(f"/v1/sessions/{detail.meeting.id}", headers=headers_for(client)).json()
    assert body["asks"][0]["stages"][0]["key_fingerprint"] == "ab12cd34"


def test_an_unknown_session_is_a_404():
    with make_client(FakeControlStore()) as client:
        response = client.get(f"/v1/sessions/{UNKNOWN}", headers=headers_for(client))
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "unknown_session"


# ---------------------------------------------------------------- the transcript


def test_the_transcript_is_ordered_by_turn_no_and_labelled():
    detail = fake_meeting(minutes=0)
    control, persistence = with_meetings(detail, turns={detail.meeting.id: fake_turns(4)})
    with make_client(persistence=persistence) as client:
        body = client.get(
            f"/v1/sessions/{detail.meeting.id}/transcript", headers=headers_for(client)
        ).json()
    assert [turn["turn_no"] for turn in body["turns"]] == [1, 2, 3, 4]
    # From the protocol's own table, so the dashboard cannot get the two speakers backwards.
    assert [turn["speaker"] for turn in body["turns"]] == ["They", "You", "They", "You"]
    assert body["next_after_turn_no"] is None


def test_the_transcript_pages_from_the_last_turn_it_returned():
    detail = fake_meeting(minutes=0)
    control, persistence = with_meetings(detail, turns={detail.meeting.id: fake_turns(5)})
    with make_client(persistence=persistence) as client:
        headers = headers_for(client)
        first = client.get(
            f"/v1/sessions/{detail.meeting.id}/transcript?limit=2", headers=headers
        ).json()
        assert first["next_after_turn_no"] == 2
        second = client.get(
            f"/v1/sessions/{detail.meeting.id}/transcript?limit=2&after_turn_no=2",
            headers=headers,
        ).json()
    assert [turn["turn_no"] for turn in second["turns"]] == [3, 4]


# ---------------------------------------------------------------- deleting


def test_deleting_a_session_also_purges_the_live_copy():
    """The durable row first, the Redis keys after: a purge with a failed delete behind it
    would leave a meeting whose transcript resumes from nothing."""
    detail = fake_meeting(minutes=0)
    control, persistence = with_meetings(detail, turns={detail.meeting.id: fake_turns(2)})
    with make_client(persistence=persistence) as client:
        headers = headers_for(client)
        assert (
            client.delete(f"/v1/sessions/{detail.meeting.id}", headers=headers).status_code == 204
        )
        assert persistence.purged == [detail.meeting.id]
        # And it is really gone, rather than hidden from the list.
        assert client.get(f"/v1/sessions/{detail.meeting.id}", headers=headers).status_code == 404
        assert client.get("/v1/sessions", headers=headers).json()["sessions"] == []


def test_deleting_an_unknown_session_is_a_404_and_purges_nothing():
    control, persistence = with_meetings()
    with make_client(persistence=persistence) as client:
        response = client.delete(f"/v1/sessions/{UNKNOWN}", headers=headers_for(client))
    assert response.status_code == 404
    assert persistence.purged == []


# ---------------------------------------------------------------- the guards


def account(control: FakeControlStore, email: str):
    return control.accounts[email].account


def test_a_user_sees_only_their_own_sessions():
    """The whole point of the ownership column: the desktop client lists *your* interviews."""
    control = FakeControlStore()
    viewer = account(control, "viewer@example.com")
    control.meetings.update(
        {
            detail.meeting.id: detail
            for detail in (
                fake_meeting(minutes=0, owner=viewer),
                fake_meeting(minutes=10, owner=account(control, "admin@example.com")),
                # Unowned: recorded by a client that sent no token, so visible to an admin only.
                fake_meeting(minutes=20),
            )
        }
    )
    with make_client(persistence=FakePersistence(control=control)) as client:
        mine = client.get("/v1/sessions", headers=headers_for(client, viewer.email)).json()
        everything = client.get("/v1/sessions", headers=headers_for(client)).json()
    assert [row["client_session_id"] for row in mine["sessions"]] == ["session-0"]
    assert len(everything["sessions"]) == 3


def test_a_user_cannot_ask_for_another_accounts_sessions():
    """Answered rather than silently rewritten to their own page: a client that asked the wrong
    question must not be handed a confident answer to a different one."""
    control = FakeControlStore()
    with make_client(FakeControlStore()) as client:
        response = client.get(
            f"/v1/sessions?user_id={account(control, 'admin@example.com').id}",
            headers=headers_for(client, "viewer@example.com"),
        )
    assert response.status_code == 403


@pytest.mark.parametrize("method", ["get", "delete"])
def test_somebody_elses_session_does_not_exist(method):
    """A 404, not a 403: the id is a uuid5 of a client-minted session id, and confirming that
    one exists is already more than a stranger should learn."""
    control = FakeControlStore()
    theirs = fake_meeting(owner=account(control, "admin@example.com"))
    control.meetings[theirs.meeting.id] = theirs
    control.turns[theirs.meeting.id] = fake_turns(3)
    persistence = FakePersistence(control=control)
    with make_client(persistence=persistence) as client:
        headers = headers_for(client, "viewer@example.com")
        response = client.request(method, f"/v1/sessions/{theirs.meeting.id}", headers=headers)
        transcript = client.get(f"/v1/sessions/{theirs.meeting.id}/transcript", headers=headers)
    assert response.status_code == 404
    # The transcript route answers an empty page rather than a 404 -- there is nothing to tell
    # a meeting that is not yours from one whose turns were all evicted.
    assert transcript.status_code == 200
    assert transcript.json()["turns"] == []
    # And the refused delete left the meeting, and its live copy, alone.
    assert theirs.meeting.id in control.meetings
    assert persistence.purged == []


def test_a_user_can_read_their_own_session():
    control = FakeControlStore()
    viewer = account(control, "viewer@example.com")
    mine = fake_meeting(owner=viewer)
    control.meetings[mine.meeting.id] = mine
    control.turns[mine.meeting.id] = fake_turns(3)
    with make_client(persistence=FakePersistence(control=control)) as client:
        headers = headers_for(client, viewer.email)
        detail = client.get(f"/v1/sessions/{mine.meeting.id}", headers=headers)
        turns = client.get(f"/v1/sessions/{mine.meeting.id}/transcript", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["session"]["user"]["email"] == viewer.email
    assert detail.json()["session"]["hidden_at"] is None
    assert [turn["turn_no"] for turn in turns.json()["turns"]] == [1, 2, 3]


def test_a_users_delete_hides_the_session_from_them_but_not_from_an_admin():
    """The owner's delete is a hide: gone from every read they can make, still there for an
    admin, with the transcript and the live copy untouched."""
    control = FakeControlStore()
    viewer = account(control, "viewer@example.com")
    mine = fake_meeting(owner=viewer)
    control.meetings[mine.meeting.id] = mine
    control.turns[mine.meeting.id] = fake_turns(3)
    persistence = FakePersistence(control=control)
    url = f"/v1/sessions/{mine.meeting.id}"
    with make_client(persistence=persistence) as client:
        headers = headers_for(client, viewer.email)
        assert client.delete(url, headers=headers).status_code == 204
        # Gone for the owner, everywhere.
        assert client.get("/v1/sessions", headers=headers).json()["sessions"] == []
        assert client.get(url, headers=headers).status_code == 404
        assert client.get(f"{url}/transcript", headers=headers).json()["turns"] == []
        # A second delete finds nothing, as for any session that is not theirs to see.
        assert client.delete(url, headers=headers).status_code == 404
        # Still there for an admin, marked hidden.
        admin = headers_for(client)
        listed = client.get("/v1/sessions", headers=admin).json()["sessions"]
        detail = client.get(url, headers=admin).json()["session"]
        turns = client.get(f"{url}/transcript", headers=admin).json()["turns"]
    assert [row["id"] for row in listed] == [str(mine.meeting.id)]
    assert listed[0]["hidden_at"] is not None
    assert detail["hidden_at"] is not None
    assert len(turns) == 3
    assert persistence.purged == []


def test_an_admin_can_delete_a_hidden_session_for_good():
    control = FakeControlStore()
    viewer = account(control, "viewer@example.com")
    mine = fake_meeting(owner=viewer)
    control.meetings[mine.meeting.id] = mine
    persistence = FakePersistence(control=control)
    url = f"/v1/sessions/{mine.meeting.id}"
    with make_client(persistence=persistence) as client:
        assert client.delete(url, headers=headers_for(client, viewer.email)).status_code == 204
        assert client.delete(url, headers=headers_for(client)).status_code == 204
    assert mine.meeting.id not in control.meetings
    assert persistence.purged == [mine.meeting.id]


@pytest.mark.parametrize("path", ["/v1/sessions", f"/v1/sessions/{UNKNOWN}"])
def test_a_token_is_required(path):
    with make_client(FakeControlStore()) as client:
        assert client.get(path).status_code == 401


def test_without_a_database_there_is_no_record_to_read():
    with make_client(NULL_CONTROL) as client:
        response = client.get("/v1/sessions", headers={"authorization": "Bearer x"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "no_database"


def test_an_unmigrated_database_says_which_command_to_run():
    with make_client(NullControlStore(NEEDS_MIGRATION)) as client:
        response = client.get("/v1/sessions", headers={"authorization": "Bearer x"})
    assert response.status_code == 503
    assert "alembic" in response.json()["detail"]["message"]


def test_an_admin_can_filter_by_user():
    owner = Account(id=uuid.uuid4(), email="owner@example.com", name="Owner", role="user")
    unowned = fake_meeting(minutes=5)
    theirs = fake_meeting(minutes=0, owner=owner)
    control, persistence = with_meetings(theirs, unowned)
    with make_client(persistence=persistence) as client:
        body = client.get(f"/v1/sessions?user_id={owner.id}", headers=headers_for(client)).json()
    assert [row["user"]["email"] for row in body["sessions"]] == ["owner@example.com"]
