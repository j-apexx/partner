"""The meeting record, for reading and for deleting.

What the dashboard calls a *session* is a :class:`~store.models.Meeting`: one interview across
however many WebSockets it took. That distinction is the whole reason this API is not a thin
wrapper over one table -- a reconnect is a new ``Connection`` with its per-source ``seq``
restarting at 0, and the thing a human means by "the session" spans all of them.

**Your own meetings, or anybody's if you are an admin.** A transcript is the most sensitive thing
this server holds -- a verbatim recording of both sides of somebody's interview, with an `Ask`
carrying the text that was suggested to them mid-conversation -- and that is now the argument for
letting a `user` account read it rather than against: it is *their* interview, the desktop client
exists to show it back to them, and the one thing they must not reach is somebody else's.

So every route here takes the account and scopes to it. The scoping is a filter in SQL, not a
check after the fact (``list_turns``/``delete_meeting`` take an ``owner_id``), because a predicate
in the query cannot be forgotten at one call site out of four, and because "whose is this" and
"give me it" as two statements is a window where the answer can change. A meeting belonging to
someone else is a 404 and not a 403: the id is a uuid5 of a client-minted session id, and
confirming one exists is itself more than a stranger should learn.

Attribution comes from the token in the stream hello (``routes/stream.py``). A meeting recorded
without one -- every ``client_cli`` session -- belongs to nobody and is visible only to an admin.

Three reads and one delete. Nothing writes a meeting here: meetings are written by the audio
path, and an API that could edit a transcript would make the record worth less than no record at
all. A delete is offered to the owner as well as to an admin, but they do different things: an
owner's delete *hides* the meeting (``hidden_at``) -- it leaves their list and every read they can
make, while an admin still sees it in the dashboard, marked as hidden. Only an admin's delete
removes the row.

**Ordering is ``turn_no``.** Not a timestamp -- see ``store/models.py``: the two sources have
independent sample timelines, both restart at 0 when a device is reopened, and ``source_restart``
resets them again, so sorting a transcript by ``start_s`` silently interleaves one part of the
conversation into another. The list of *meetings* is ordered by ``started_at``, which is a real
wall clock and a different thing entirely.

**An admin's delete is final and takes the transcript with it.** Postgres CASCADE removes the
connections, turns, discards, asks and answer stages; the live Redis copy is purged after,
best-effort, because the durable record is already gone by then and a dead Redis must not turn a
completed delete into a 500. Deleting a meeting whose client is still connected is allowed and
not special-cased: the recorder keeps appending to Redis under a meeting id that no longer has a
row, those writes fail harmlessly against the foreign key, and the next reconnect opens a fresh
meeting. Refusing instead would mean an operator cannot delete the one thing they most urgently
might want to -- something recorded by accident, while it is still being recorded.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from auth import Account, AccountDep, ControlDep, error
from coach.overviews import OverviewUnavailable
from coach.transcript import TranscriptError, parse, session_transcript
from meeting_protocol import SOURCE_LABELS
from store.control import AskRow, ConnectionRow, MeetingOverviewRow, MeetingRow, StageRow, TurnRow

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])

#: Page sizes. A meeting is a handful of rows and a transcript is thousands, so they are not the
#: same number: the transcript page is the one sized to be rendered while the next one loads.
SESSION_PAGE = 50
SESSION_PAGE_MAX = 200
TURN_PAGE = 500
TURN_PAGE_MAX = 2000


def _scope(account: Account) -> uuid.UUID | None:
    """The owner filter for this account: itself, or ``None`` for an admin, which means no filter.

    One function so the four routes below cannot disagree about who sees what -- and so the
    answer to "what does an admin see" is written down once: everything, including the meetings
    that belong to nobody because the client that recorded them did not sign in.
    """
    return None if account.is_admin else account.id


@router.get("")
async def list_sessions(
    control: ControlDep,
    account: AccountDep,
    limit: Annotated[int, Query(ge=1, le=SESSION_PAGE_MAX)] = SESSION_PAGE,
    #: Opaque to the caller: hand back whatever `next_cursor` said. Keyset rather than an
    #: offset, so a meeting starting mid-page cannot shift the rows and hide one.
    cursor: str | None = None,
    user_id: uuid.UUID | None = None,
) -> dict:
    """Meetings newest first, one page at a time.

    Yours, unless you are an admin -- in which case ``user_id`` filters to one account's, which
    is what the dashboard's per-user view uses. A non-admin asking for somebody else's gets a
    403 rather than their own page back: silently answering a different question than the one
    asked is how a client ends up displaying the wrong thing confidently.
    """
    scope = _scope(account)
    if scope is not None and user_id not in (None, scope):
        raise error(403, "forbidden", "only an admin can list another account's sessions")
    rows = await control.list_meetings(
        limit=limit,
        before=_parse_cursor(cursor) if cursor else None,
        user_id=scope or user_id,
        # An owner's own deletes are hidden from them; an admin sees everything.
        include_hidden=scope is None,
    )
    return {
        "sessions": [session_json(row) for row in rows],
        # Only on a full page. A short page is the end, and offering a cursor for it would have
        # the dashboard fetch one more time to find out.
        "next_cursor": _cursor(rows[-1]) if len(rows) == limit else None,
    }


@router.get("/{meeting_id}")
async def get_session(meeting_id: uuid.UUID, control: ControlDep, account: AccountDep) -> dict:
    """One meeting with its connections and its asks, but not its transcript.

    The transcript is a separate, paged read below: a long meeting is thousands of turns and
    this response is what the page renders its header from.

    Scoped after the read rather than in it, unlike the two below: the row already carries
    ``user_id``, so a second query to learn whose it is would be a round trip to answer a
    question we have the answer to.
    """
    detail = await control.get_meeting(meeting_id)
    scope = _scope(account)
    if detail is None or (
        scope is not None
        and (detail.meeting.user_id != scope or detail.meeting.hidden_at is not None)
    ):
        raise error(404, "unknown_session", "no session with that id")
    session = session_json(detail.meeting)
    if session["profile"] is not None:
        session["profile"]["content"] = detail.meeting.profile_content
    return {
        "session": session,
        "connections": [connection_json(row) for row in detail.connections],
        "asks": [ask_json(row) for row in detail.asks],
    }


@router.get("/{meeting_id}/transcript")
async def get_transcript(
    meeting_id: uuid.UUID,
    control: ControlDep,
    account: AccountDep,
    limit: Annotated[int, Query(ge=1, le=TURN_PAGE_MAX)] = TURN_PAGE,
    after_turn_no: int | None = None,
) -> dict:
    """Stored finals in ``turn_no`` order.

    Only finals are stored, so this is the transcript as the record has it and not quite what
    was on screen: whatever was still being spoken existed only as a caption. The one caption
    that mattered -- the question an ask was answered from -- is kept verbatim in that ask's
    ``transcript`` instead.

    An unknown meeting is an empty page rather than a 404. There is nothing to distinguish it
    from a meeting whose turns were all evicted before a flush, and the detail route above is
    where a page that cares has already asked. Somebody else's meeting is the same empty page,
    for the same reason it is a 404 above: it tells a stranger nothing.
    """
    turns = await control.list_turns(
        meeting_id, limit=limit, after_turn_no=after_turn_no, owner_id=_scope(account)
    )
    return {
        "turns": [turn_json(turn) for turn in turns],
        "next_after_turn_no": turns[-1].turn_no if len(turns) == limit else None,
    }


@router.delete("/{meeting_id}", status_code=204, response_class=Response)
async def delete_session(
    meeting_id: uuid.UUID, request: Request, control: ControlDep, account: AccountDep
) -> Response:
    """Delete a meeting -- for a user, by hiding it; for an admin, for good.

    A user's delete hides their own meeting: it is gone from everything they can read, and the
    transcript stays for an admin. Somebody else's, or one already hidden, is the 404 a missing
    one gets -- the update itself is the ownership check, in one statement.

    An admin's delete removes the meeting, its transcript, and every ask answered from it,
    whoever owns it and whether or not its owner hid it.
    """
    scope = _scope(account)
    if scope is not None:
        if not await control.hide_meeting(meeting_id, owner_id=scope):
            raise error(404, "unknown_session", "no session with that id")
        logger.info("hid session %s for %s", meeting_id, account.email)
        return Response(status_code=204)
    if not await control.delete_meeting(meeting_id):
        raise error(404, "unknown_session", "no session with that id")
    # After the durable delete, and never before: a purged Redis stream with a failed Postgres
    # delete behind it would leave a meeting whose transcript resumes from nothing.
    await request.app.state.persistence.purge_meeting(meeting_id)
    logger.info("deleted session %s by %s", meeting_id, account.email)
    return Response(status_code=204)


# ------------------------------------------------------------------ the overview
#
# The coach's read of the whole interview, written once the session has ended -- see
# `coach/overviews.py`. Every plan gets it: it is one model call per session.


async def _readable_meeting(control, meeting_id: uuid.UUID, account: Account) -> MeetingRow:
    """The meeting, if this account may read it; the same 404 as `get_session` otherwise."""
    detail = await control.get_meeting(meeting_id)
    scope = _scope(account)
    if detail is None or (
        scope is not None
        and (detail.meeting.user_id != scope or detail.meeting.hidden_at is not None)
    ):
        raise error(404, "unknown_session", "no session with that id")
    return detail.meeting


def overview_json(row: MeetingOverviewRow | None, *, active: bool) -> dict:
    if row is None:
        return {"status": "none", "overview": None, "error": None, "updated_at": None}
    status = row.status
    # Left `running` by a process that stopped: nothing is writing it any more.
    if status == "running" and not active:
        status = "interrupted"
    return {
        "status": status,
        "overview": row.overview,
        "error": row.error,
        "updated_at": row.updated_at,
    }


@router.get("/{meeting_id}/overview")
async def get_overview(
    meeting_id: uuid.UUID, request: Request, control: ControlDep, account: AccountDep
) -> dict:
    """The session's overview: ``status`` is ``none`` (never asked for), ``running``, ``done``,
    ``failed`` or ``interrupted``."""
    await _readable_meeting(control, meeting_id, account)
    row = await control.get_meeting_overview(meeting_id)
    return overview_json(row, active=request.app.state.overviews.is_active(meeting_id))


@router.post("/{meeting_id}/overview", status_code=202)
async def start_overview(
    meeting_id: uuid.UUID,
    request: Request,
    control: ControlDep,
    account: AccountDep,
    #: Write it again even though there is one.
    again: bool = False,
) -> dict:
    """Write the session's overview in the background, unless it is written or being written.

    The client calls this when a session ends; asking twice is harmless. ``again=true`` writes
    a new one over a finished one.
    """
    jobs = request.app.state.overviews
    meeting = await _readable_meeting(control, meeting_id, account)
    existing = await control.get_meeting_overview(meeting_id)
    if jobs.is_active(meeting_id) or (
        existing is not None and existing.status == "done" and not again
    ):
        return overview_json(existing, active=jobs.is_active(meeting_id))
    if meeting.live:
        raise error(409, "session_live", "that session is still going; it can be read once it ends")
    raw = await session_transcript(control, meeting_id, _scope(account))
    if not raw:
        raise error(422, "empty_session", "nothing was said in that session")
    try:
        transcript = parse(raw)
    except TranscriptError as exc:
        raise error(422, "bad_transcript", str(exc)) from exc
    await control.put_meeting_overview(meeting_id, status="running")
    try:
        jobs.start(meeting_id, transcript, meeting.profile_content or "")
    except OverviewUnavailable as exc:
        await control.put_meeting_overview(meeting_id, status="failed", error=str(exc))
        raise error(503, "overview_unavailable", str(exc)) from exc
    return overview_json(await control.get_meeting_overview(meeting_id), active=True)


# ------------------------------------------------------------------ the cursor
#
# `<epoch microseconds>.<uuid>`, which is the `(started_at, id)` the keyset predicate compares
# on. Microseconds because that is Postgres' own `timestamptz` resolution, so the round trip is
# exact; URL-safe as it stands, so there is nothing to encode or decode.


def _cursor(row: MeetingRow) -> str:
    return f"{int(row.started_at.timestamp() * 1_000_000)}.{row.id}"


def _parse_cursor(value: str) -> tuple[datetime, uuid.UUID]:
    micros, _, raw_id = value.partition(".")
    try:
        started_at = datetime.fromtimestamp(int(micros) / 1_000_000, UTC)
        return started_at, uuid.UUID(raw_id)
    except ValueError:
        raise error(422, "bad_cursor", "that is not a cursor from a previous page") from None


# ------------------------------------------------------------------ JSON


def session_json(row: MeetingRow) -> dict:
    return {
        "id": str(row.id),
        "client_session_id": row.client_session_id,
        "user": (
            {"id": str(row.user_id), "email": row.user_email} if row.user_id is not None else None
        ),
        "started_at": row.started_at,
        "ended_at": row.ended_at,
        # Derived rather than stored, and honest about what it means: `ended_at` moves forward
        # on every reconnect, so "no connection has closed yet" is as much as the column says.
        "live": row.live,
        "turn_count": row.turn_count,
        "connections": row.connections,
        "asks": row.asks,
        # The profile the session was started with, as it was then. Title only in the list;
        # the detail route below adds the content.
        "profile": (
            {"id": str(row.profile_id) if row.profile_id else None, "title": row.profile_title}
            if row.profile_title is not None
            else None
        ),
        # When the owner deleted it from the desktop client. Only an admin ever sees a value.
        "hidden_at": row.hidden_at,
    }


def connection_json(row: ConnectionRow) -> dict:
    return {
        "id": str(row.id),
        "seq": row.seq,
        "started_at": row.started_at,
        "ended_at": row.ended_at,
        "client": row.client,
        "language": row.language,
        "sources": list(row.sources),
        "whisper_model": row.whisper_model,
        "whisper_device": row.whisper_device,
        "whisper_compute_type": row.whisper_compute_type,
        "close_reason": row.close_reason,
        "audio": row.audio,
    }


def ask_json(row: AskRow) -> dict:
    return {
        "id": str(row.id),
        "client_ask_id": row.client_ask_id,
        "question": row.question,
        "transcript": row.transcript,
        "transcript_source": row.transcript_source,
        "transcript_turns": row.transcript_turns,
        "transcript_omitted": row.transcript_omitted,
        "partials": list(row.partials),
        "started_at": row.started_at,
        "ended_at": row.ended_at,
        "end_reason": row.end_reason,
        "quick_only": row.quick_only,
        "stages": [stage_json(stage) for stage in row.stages],
    }


def stage_json(row: StageRow) -> dict:
    return {
        "stage": row.stage,
        "provider": row.provider,
        "model": row.model,
        # The key that answered, as its fingerprint. Never key material, even for an admin:
        # there is no use for the key itself here, and `keypool.fingerprint` is what the
        # configuration API shows for the same key.
        "key_fingerprint": row.key_fingerprint,
        "text": row.text,
        "produced_chars": row.produced_chars,
        "received_chars": row.received_chars,
        "finish_reason": row.finish_reason,
        "reason": row.reason,
        "verdict": row.verdict,
        "clean": row.clean,
        "shown": row.shown,
        "started_at": row.started_at,
        "first_token_at": row.first_token_at,
        "ended_at": row.ended_at,
        "error_code": row.error_code,
        "error_message": row.error_message,
        "fallback_why": row.fallback_why,
    }


def turn_json(row: TurnRow) -> dict:
    return {
        "turn_no": row.turn_no,
        "source": row.source,
        # Labelled here, from the protocol's own table, so the dashboard does not re-decide
        # which source is "You" -- getting that backwards would misattribute every line.
        "speaker": SOURCE_LABELS.get(row.source, str(row.source)),
        "text": row.text,
        "start_s": row.start_s,
        "end_s": row.end_s,
        "reason": row.reason,
        "at": row.at,
    }
