"""The meeting record API: listing, reading and deleting what the pipeline wrote.

Against the in-memory control store, so no Postgres -- which is why the assertions here are
about the contract rather than the SQL: the ordering, the keyset cursor, that a transcript comes
back in `turn_no` order, and that a delete takes the live Redis copy with it.
"""

from __future__ import annotations

import uuid
from dataclasses import replace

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
from store.control import NEEDS_MIGRATION, NULL_CONTROL, NullControlStore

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


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/v1/sessions"),
        ("get", f"/v1/sessions/{UNKNOWN}"),
        ("get", f"/v1/sessions/{UNKNOWN}/transcript"),
        ("delete", f"/v1/sessions/{UNKNOWN}"),
    ],
)
def test_every_route_is_admin_only(method, path):
    """A transcript is the most sensitive thing this server holds: both sides of somebody's
    interview, verbatim. Reading it is not a thing a non-admin account may do."""
    with make_client(FakeControlStore()) as client:
        response = client.request(method, path, headers=headers_for(client, "viewer@example.com"))
    assert response.status_code == 403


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


def test_a_filter_by_user_only_returns_their_meetings():
    owner = uuid.uuid4()
    unowned = fake_meeting(minutes=5)
    theirs = fake_meeting(minutes=0)
    theirs = replace(
        theirs,
        meeting=replace(theirs.meeting, user_id=owner, user_email="owner@example.com"),
    )
    control, persistence = with_meetings(theirs, unowned)
    with make_client(persistence=persistence) as client:
        body = client.get(f"/v1/sessions?user_id={owner}", headers=headers_for(client)).json()
    assert [row["user"]["email"] for row in body["sessions"]] == ["owner@example.com"]
