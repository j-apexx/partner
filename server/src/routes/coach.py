"""The Interview Coach API, for Max accounts: start a run, watch it live, steer it, apply it.

``POST /v1/coach/runs`` starts a run on a profile, a They/You transcript and one of the
account's prompt sets (see ``coach/`` for what a run does). Naming one of the account's finished
sessions as ``session_id`` takes the transcript, and the profile it was started with, from that
session's record, and the run remembers where it came from. The run works in the background;
the desktop client watches it over ``WS /v1/coach/stream``, which replays the run's stored
events after the last one the client saw and then forwards new ones as they happen -- so a
client that drops off and comes back misses nothing. Commands (confirm the questions, override
a grade, add a note, pause, approve...) go over the same socket, or ``POST .../commands`` for a
client that would rather not.

Every route needs a Max plan (``403 plan_required``) and filters on the account in SQL: someone
else's run is the same 404 a missing one is.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field

from auth import CoachDep, ControlDep, error
from coach.registry import CoachRegistry, CoachUnavailable
from coach.runner import day_ago
from coach.transcript import TranscriptError, from_turns, parse
from routes.stream import BadToken, account_for
from store.control import COACH_ACTIVE_STATUSES, CoachRunRow, CoachRunSummary
from store.models import PROFILE_CONTENT_MAX, PROFILE_TITLE_MAX

logger = logging.getLogger(__name__)

#: Turns read per page when a run starts from a recorded session.
TURN_PAGE = 2000

router = APIRouter(prefix="/v1/coach", tags=["coach"])

HELLO_TIMEOUT = 10.0
#: What a stopped run can be resumed from.
RESUMABLE = frozenset({"interrupted", "failed"})


class InlineProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=PROFILE_TITLE_MAX)
    content: str = Field(min_length=1, max_length=PROFILE_CONTENT_MAX)


class CreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_set_id: uuid.UUID
    #: Required unless ``session_id`` is given, whose recorded transcript it then defaults to.
    transcript: str | None = None
    #: One of the account's saved profiles, or one given here (an imported file, say). With
    #: neither, a ``session_id``'s profile as it was when that session started.
    profile_id: uuid.UUID | None = None
    profile: InlineProfile | None = None
    #: One of the account's finished sessions: the interview this run is about.
    session_id: uuid.UUID | None = None
    #: Skip the question and grade checkpoints, and start the first round on every question.
    #: The run still stops after that round, for the user to approve it or go again.
    auto_run: bool = False


class CommandBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str


def registry_of(request: Request | WebSocket) -> CoachRegistry:
    return request.app.state.coach


def summary_json(row: CoachRunSummary, *, active: bool) -> dict:
    return {
        "id": str(row.id),
        "prompt_set_id": None if row.prompt_set_id is None else str(row.prompt_set_id),
        "prompt_set_tag": row.prompt_set_tag,
        "status": _shown_status(row.status, active),
        "phase": row.phase,
        "profile_title": row.profile_title,
        "session_id": None if row.session_id is None else str(row.session_id),
        "summary": row.summary,
        "error": row.error,
        "applied_version_id": None
        if row.applied_version_id is None
        else str(row.applied_version_id),
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "finished_at": row.finished_at,
    }


def run_json(row: CoachRunRow, *, active: bool) -> dict:
    return {
        "id": str(row.id),
        "prompt_set_id": None if row.prompt_set_id is None else str(row.prompt_set_id),
        "prompt_set_tag": row.prompt_set_tag,
        "status": _shown_status(row.status, active),
        "phase": row.phase,
        "profile_title": row.profile_title,
        "profile_content": row.profile_content,
        "session_id": row.options.get("session_id"),
        "transcript": row.transcript,
        "baseline": {
            "answer_contract": row.baseline_answer_contract,
            "quick_contract": row.baseline_quick_contract,
        },
        "options": row.options,
        "state": row.state,
        "usage": row.usage,
        "error": row.error,
        "applied_version_id": None
        if row.applied_version_id is None
        else str(row.applied_version_id),
        "active": active,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "finished_at": row.finished_at,
    }


def _shown_status(status: str, active: bool) -> str:
    # A run the store says is going but no task is running was cut off -- by a restart the
    # startup sweep has not reached, or a crash. Say so rather than show it as live.
    if status in COACH_ACTIVE_STATUSES and not active:
        return "interrupted"
    return status


@router.post("/runs", status_code=201)
async def create_run(
    body: CreateBody, request: Request, control: ControlDep, account: CoachDep
) -> dict:
    registry = registry_of(request)
    if registry.active_for(account.id) is not None:
        raise error(409, "run_active", "you already have a coach run going; finish or cancel it")
    settings = request.app.state.llm.current().settings
    if settings.coach_daily_runs and (
        await control.count_coach_runs_since(account.id, day_ago()) >= settings.coach_daily_runs
    ):
        raise error(
            429,
            "daily_limit",
            f"you can start {settings.coach_daily_runs} coach runs a day; try again tomorrow",
        )
    if registry.model_factory(request.app.state.llm.current()) is None:
        raise error(
            503,
            "coach_unavailable",
            "the Interview Coach is not set up on this server: an administrator needs to add a "
            "key for its provider",
        )
    prompt_set = await control.get_prompt_set(body.prompt_set_id, owner_id=account.id)
    if prompt_set is None:
        raise error(404, "unknown_prompt_set", "no prompt set with that id")
    meeting = None
    raw = body.transcript
    if body.session_id is not None:
        detail = await control.get_meeting(body.session_id)
        if (
            detail is None
            or detail.meeting.user_id != account.id
            or detail.meeting.hidden_at is not None
        ):
            raise error(404, "unknown_session", "no session with that id")
        meeting = detail.meeting
        if meeting.live:
            raise error(409, "session_live", "that session is still going; coach it once it ends")
        if raw is None:
            raw = await _session_transcript(control, meeting.id, account.id)
            if not raw:
                raise error(422, "empty_session", "that session has no transcript to coach")
    if raw is None:
        raise error(422, "transcript_required", "give a transcript or a session_id")
    if body.profile_id is not None:
        profile = await control.get_profile(body.profile_id, owner_id=account.id)
        if profile is None:
            raise error(404, "unknown_profile", "no profile with that id")
        title, content = profile.title, profile.content
    elif body.profile is not None:
        title, content = body.profile.title.strip(), body.profile.content.strip()
    elif meeting is not None and meeting.profile_content:
        title = (meeting.profile_title or "Profile").strip()[:PROFILE_TITLE_MAX]
        content = meeting.profile_content.strip()[:PROFILE_CONTENT_MAX]
    else:
        raise error(422, "profile_required", "give a profile_id or a profile")
    try:
        transcript = parse(raw)
    except TranscriptError as exc:
        raise error(422, "bad_transcript", str(exc)) from exc
    row = await control.create_coach_run(
        account.id,
        prompt_set_id=prompt_set.id,
        prompt_set_tag=prompt_set.tag,
        profile_title=title,
        profile_content=content,
        transcript=transcript.text,
        baseline_answer_contract=prompt_set.answer_contract,
        baseline_quick_contract=prompt_set.quick_contract,
        options={
            "auto_run": body.auto_run,
            **({"session_id": str(meeting.id)} if meeting is not None else {}),
        },
    )
    try:
        registry.start(row)
    except CoachUnavailable as exc:
        await control.update_coach_run(row.id, status="failed", error=str(exc), finished=True)
        raise error(503, "coach_unavailable", str(exc)) from exc
    return run_json(row, active=True)


async def _session_transcript(control, meeting_id: uuid.UUID, owner_id: uuid.UUID) -> str:
    """The session's stored finals, every page of them, as a They/You transcript."""
    turns: list[tuple[int, str]] = []
    after: int | None = None
    while True:
        page = await control.list_turns(
            meeting_id, limit=TURN_PAGE, after_turn_no=after, owner_id=owner_id
        )
        turns.extend((turn.source, turn.text) for turn in page)
        if len(page) < TURN_PAGE:
            return from_turns(turns)
        after = page[-1].turn_no


@router.get("/runs")
async def list_runs(request: Request, control: ControlDep, account: CoachDep) -> dict:
    registry = registry_of(request)
    rows = await control.list_coach_runs(account.id)
    return {"runs": [summary_json(row, active=registry.is_active(row.id)) for row in rows]}


@router.get("/runs/{run_id}")
async def get_run(
    run_id: uuid.UUID, request: Request, control: ControlDep, account: CoachDep
) -> dict:
    row = await _owned(control, run_id, account.id)
    return run_json(row, active=registry_of(request).is_active(run_id))


@router.get("/runs/{run_id}/events")
async def list_events(
    run_id: uuid.UUID, control: ControlDep, account: CoachDep, after: int = 0
) -> dict:
    await _owned(control, run_id, account.id)
    events = await control.list_coach_events(run_id, after_seq=after)
    return {"events": [_event_json(e.seq, e.type, e.payload, e.at) for e in events]}


@router.post("/runs/{run_id}/resume")
async def resume_run(
    run_id: uuid.UUID, request: Request, control: ControlDep, account: CoachDep
) -> dict:
    registry = registry_of(request)
    row = await _owned(control, run_id, account.id)
    if registry.is_active(run_id):
        return run_json(row, active=True)
    if _shown_status(row.status, False) not in RESUMABLE:
        raise error(409, "not_resumable", f"a {row.status} run cannot be resumed")
    other = registry.active_for(account.id)
    if other is not None:
        raise error(409, "run_active", "you already have a coach run going; finish or cancel it")
    try:
        registry.start(row)
    except CoachUnavailable as exc:
        raise error(503, "coach_unavailable", str(exc)) from exc
    return run_json(row, active=True)


@router.post("/runs/{run_id}/commands", status_code=204, response_class=Response)
async def send_command(
    run_id: uuid.UUID, body: CommandBody, request: Request, control: ControlDep, account: CoachDep
) -> Response:
    await _owned(control, run_id, account.id)
    try:
        await registry_of(request).command(run_id, body.model_dump())
    except LookupError as exc:
        raise error(409, "not_running", str(exc)) from exc
    except ValueError as exc:
        raise error(409, "bad_command", str(exc)) from exc
    return Response(status_code=204)


@router.delete("/runs/{run_id}", status_code=204, response_class=Response)
async def delete_run(
    run_id: uuid.UUID, request: Request, control: ControlDep, account: CoachDep
) -> Response:
    """Delete a run's record. A version it wrote to a prompt set stays in the set's history."""
    if registry_of(request).is_active(run_id):
        raise error(409, "run_active", "cancel the run before deleting it")
    if not await control.delete_coach_run(run_id, owner_id=account.id):
        raise error(404, "unknown_run", "no coach run with that id")
    return Response(status_code=204)


async def _owned(control, run_id: uuid.UUID, owner_id: uuid.UUID) -> CoachRunRow:
    row = await control.get_coach_run(run_id, owner_id=owner_id)
    if row is None:
        raise error(404, "unknown_run", "no coach run with that id")
    return row


def _event_json(seq, kind, payload, at) -> dict:
    return {
        "seq": seq,
        "kind": kind,
        "payload": payload,
        "at": at.isoformat() if hasattr(at, "isoformat") else at,
    }


# ------------------------------------------------------------------ the live view


@router.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    """``{"type": "hello", "token", "run_id", "after_seq"}``, then events one way and commands
    the other. Every frame to the client is ``{"type": "event", "seq", "kind", "payload", "at"}``
    (``seq`` is null for a live-only event such as streaming text), ``ready`` once, or
    ``problem`` when a command could not be taken."""
    await ws.accept()
    try:
        hello = await asyncio.wait_for(ws.receive_json(), timeout=HELLO_TIMEOUT)
    except (TimeoutError, WebSocketDisconnect):
        await _close(ws, "hello_timeout")
        return
    except Exception:
        await _close(ws, "bad_hello")
        return
    if not isinstance(hello, dict) or hello.get("type") != "hello":
        await _close(ws, "bad_hello")
        return
    try:
        account = await account_for(ws.app.state, hello.get("token"))
    except BadToken:
        await _close(ws, "not_authenticated")
        return
    if account is None or not account.has_coach:
        await _close(ws, "plan_required")
        return
    try:
        run_id = uuid.UUID(str(hello.get("run_id")))
    except ValueError:
        await _close(ws, "unknown_run")
        return
    control = ws.app.state.control
    registry = registry_of(ws)
    row = await control.get_coach_run(run_id, owner_id=account.id)
    if row is None:
        await _close(ws, "unknown_run")
        return
    after = hello.get("after_seq")
    after = after if isinstance(after, int) and after >= 0 else 0

    # Subscribe first, then read what is stored, then drop live events already read: in the
    # other order an event emitted in between would be lost.
    queue = registry.subscribe(run_id)
    try:
        stored = await control.list_coach_events(run_id, after_seq=after)
        last = stored[-1].seq if stored else after
        await ws.send_json(
            {
                "type": "ready",
                "run_id": str(run_id),
                "active": registry.is_active(run_id),
                "status": _shown_status(row.status, registry.is_active(run_id)),
            }
        )
        for event in stored:
            await ws.send_json(
                {"type": "event", **_event_json(event.seq, event.type, event.payload, event.at)}
            )

        async def forward() -> None:
            while True:
                event = await queue.get()
                if event is None:
                    return
                if event["seq"] is not None and event["seq"] <= last:
                    continue
                await ws.send_json({"type": "event", **event})

        async def receive() -> None:
            while True:
                msg: Any = await ws.receive_json()
                if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
                    await ws.send_json({"type": "problem", "message": "commands are JSON objects"})
                    continue
                try:
                    await registry.command(run_id, msg)
                except (LookupError, ValueError) as exc:
                    await ws.send_json(
                        {"type": "problem", "command": msg["type"], "message": str(exc)}
                    )

        tasks = [asyncio.create_task(forward()), asyncio.create_task(receive())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        for task in done:
            with contextlib.suppress(WebSocketDisconnect, Exception):
                task.result()
    except WebSocketDisconnect:
        pass
    finally:
        registry.unsubscribe(run_id, queue)
    with contextlib.suppress(Exception):
        await ws.close()


async def _close(ws: WebSocket, code: str) -> None:
    with contextlib.suppress(Exception):
        await ws.send_json({"type": "error", "code": code})
        await ws.close(code=1008)
