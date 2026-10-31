"""A session's overview: asked for when it ends, written in the background, read back after.

On a scripted coach model (the same factory a coach run uses) and the in-memory store.
"""

from __future__ import annotations

import asyncio
import time
import uuid

from test_coach_run import TRANSCRIPT, VIEWER, login, make, recorded

from coach.llm import CoachModelError, Usage
from coach.schemas import Overview

OVERVIEW = {
    "role": "Backend",
    "interview_type": "technical",
    "interviewer_style": "friendly",
    "topics": ["ledgers"],
    "went_well": ["clear"],
    "went_badly": ["short"],
    "outcome_signals": "positive",
    "summary": "Went fine.",
    "overall": 6.0,
}


class OverviewModel:
    """Answers the overview call, or fails it with ``error``."""

    description = "scripted"

    def __init__(self, error: CoachModelError | None = None) -> None:
        self.usage = Usage()
        self.error = error
        self.prompts: list[tuple[str, str]] = []

    async def aclose(self) -> None:
        return None

    async def json(self, schema, *, system, user, label, on_text=None):
        assert schema is Overview
        self.prompts.append((system, user))
        if self.error is not None:
            raise self.error
        return Overview(**OVERVIEW)


def wait_overview(client, headers, meeting_id, timeout=5.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        body = client.get(f"/v1/sessions/{meeting_id}/overview", headers=headers).json()
        if body["status"] != "running":
            return body
        assert time.monotonic() < deadline, "the overview never finished"
        time.sleep(0.02)


def test_an_ended_session_is_overviewed_on_any_plan():
    model = OverviewModel()
    client, control, _, _ = make(plan="free", model=model)
    with client:
        headers = login(client)
        meeting = recorded(control, owner=control.accounts[VIEWER].account)
        path = f"/v1/sessions/{meeting.id}/overview"
        assert client.get(path, headers=headers).json()["status"] == "none"
        response = client.post(path, headers=headers)
        assert response.status_code == 202, response.text
        assert response.json()["status"] in ("running", "done")
        body = wait_overview(client, headers, meeting.id)
        assert body["status"] == "done"
        assert body["overview"] == OVERVIEW
        # Stored, not just returned.
        assert control.overviews[meeting.id].overview == OVERVIEW
        # Read on the session's own transcript and the profile it was started with.
        [(system, user)] = model.prompts
        assert "overview" in system
        assert "Ten years of payments." in user
        assert "We sharded by merchant id" in user
        assert TRANSCRIPT.splitlines()[0].split(": ", 1)[1] in user


def test_asking_again_keeps_a_finished_overview_unless_told_to_rewrite_it():
    model = OverviewModel()
    client, control, _, _ = make(plan="free", model=model)
    with client:
        headers = login(client)
        meeting = recorded(control, owner=control.accounts[VIEWER].account)
        path = f"/v1/sessions/{meeting.id}/overview"
        client.post(path, headers=headers)
        wait_overview(client, headers, meeting.id)
        again = client.post(path, headers=headers)
        assert again.json()["status"] == "done"
        assert len(model.prompts) == 1
        client.post(f"{path}?again=true", headers=headers)
        assert wait_overview(client, headers, meeting.id)["status"] == "done"
        assert len(model.prompts) == 2


def test_a_failed_overview_says_why_and_can_be_asked_for_again():
    model = OverviewModel(error=CoachModelError("answer_auth", "the key was refused"))
    client, control, _, _ = make(plan="free", model=model)
    with client:
        headers = login(client)
        meeting = recorded(control, owner=control.accounts[VIEWER].account)
        path = f"/v1/sessions/{meeting.id}/overview"
        client.post(path, headers=headers)
        body = wait_overview(client, headers, meeting.id)
        assert body["status"] == "failed"
        assert "the key was refused" in body["error"]
        model.error = None
        client.post(path, headers=headers)
        assert wait_overview(client, headers, meeting.id)["status"] == "done"


def test_one_left_running_by_a_stopped_server_reads_as_interrupted():
    client, control, _, _ = make(plan="free", model=OverviewModel())
    with client:
        headers = login(client)
        meeting = recorded(control, owner=control.accounts[VIEWER].account)
        asyncio.run(control.put_meeting_overview(meeting.id, status="running"))
        body = client.get(f"/v1/sessions/{meeting.id}/overview", headers=headers).json()
        assert body["status"] == "interrupted"


def test_a_session_that_is_not_yours_live_hidden_or_empty_is_refused():
    client, control, _, _ = make(plan="free", model=OverviewModel())
    with client:
        headers = login(client)
        mine = control.accounts[VIEWER].account
        empty = recorded(control, owner=mine)
        control.turns[empty.id] = []
        cases = [
            (recorded(control, owner=uuid.uuid4()), 404, "unknown_session"),
            (recorded(control, owner=mine, hidden=True), 404, "unknown_session"),
            (recorded(control, owner=mine, ended=False), 409, "session_live"),
            (empty, 422, "empty_session"),
        ]
        for meeting, status, code in cases:
            response = client.post(f"/v1/sessions/{meeting.id}/overview", headers=headers)
            assert (response.status_code, response.json()["detail"]["code"]) == (status, code)
        other = cases[0][0]
        response = client.get(f"/v1/sessions/{other.id}/overview", headers=headers)
        assert response.status_code == 404


def test_no_coach_model_is_a_503_and_a_failed_overview():
    client, control, _, _ = make(plan="free")
    client.app.state.coach.model_factory = lambda run: None
    with client:
        headers = login(client)
        meeting = recorded(control, owner=control.accounts[VIEWER].account)
        response = client.post(f"/v1/sessions/{meeting.id}/overview", headers=headers)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "overview_unavailable"
        body = client.get(f"/v1/sessions/{meeting.id}/overview", headers=headers).json()
        assert body["status"] == "failed"
