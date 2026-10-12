"""The meeting record, for reading and for deleting.

What the dashboard calls a *session* is a :class:`~store.models.Meeting`: one interview across
however many WebSockets it took. That distinction is the whole reason this API is not a thin
wrapper over one table -- a reconnect is a new ``Connection`` with its per-source ``seq``
restarting at 0, and the thing a human means by "the session" spans all of them.

Admin only, including the reads, and for a stronger reason than the users API: a transcript is
the most sensitive thing this server holds. It is a verbatim recording of both sides of somebody's
interview, and an `Ask` carries the text that was suggested to them mid-conversation.

Three reads and one delete. Nothing writes a meeting here: meetings are written by the audio
path, and an admin API that could edit a transcript would make the record worth less than no
record at all.

**Ordering is ``turn_no``.** Not a timestamp -- see ``store/models.py``: the two sources have
independent sample timelines, both restart at 0 when a device is reopened, and ``source_restart``
resets them again, so sorting a transcript by ``start_s`` silently interleaves one part of the
conversation into another. The list of *meetings* is ordered by ``started_at``, which is a real
wall clock and a different thing entirely.

**A delete is final and takes the transcript with it.** Postgres CASCADE removes the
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

from auth import AdminDep, ControlDep, error
from meeting_protocol import SOURCE_LABELS
from store.control import AskRow, ConnectionRow, MeetingRow, StageRow, TurnRow

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])

#: Page sizes. A meeting is a handful of rows and a transcript is thousands, so they are not the
#: same number: the transcript page is the one sized to be rendered while the next one loads.
SESSION_PAGE = 50
SESSION_PAGE_MAX = 200
TURN_PAGE = 500
TURN_PAGE_MAX = 2000


@router.get("")
async def list_sessions(
    control: ControlDep,
    admin: AdminDep,
    limit: Annotated[int, Query(ge=1, le=SESSION_PAGE_MAX)] = SESSION_PAGE,
    #: Opaque to the caller: hand back whatever `next_cursor` said. Keyset rather than an
    #: offset, so a meeting starting mid-page cannot shift the rows and hide one.
    cursor: str | None = None,
    user_id: uuid.UUID | None = None,
) -> dict:
    """Meetings newest first, one page at a time."""
    rows = await control.list_meetings(
        limit=limit, before=_parse_cursor(cursor) if cursor else None, user_id=user_id
    )
    return {
        "sessions": [session_json(row) for row in rows],
        # Only on a full page. A short page is the end, and offering a cursor for it would have
        # the dashboard fetch one more time to find out.
        "next_cursor": _cursor(rows[-1]) if len(rows) == limit else None,
    }


@router.get("/{meeting_id}")
async def get_session(meeting_id: uuid.UUID, control: ControlDep, admin: AdminDep) -> dict:
    """One meeting with its connections and its asks, but not its transcript.

    The transcript is a separate, paged read below: a long meeting is thousands of turns and
    this response is what the page renders its header from.
    """
    detail = await control.get_meeting(meeting_id)
    if detail is None:
        raise error(404, "unknown_session", "no session with that id")
    return {
        "session": session_json(detail.meeting),
        "connections": [connection_json(row) for row in detail.connections],
        "asks": [ask_json(row) for row in detail.asks],
    }


@router.get("/{meeting_id}/transcript")
async def get_transcript(
    meeting_id: uuid.UUID,
    control: ControlDep,
    admin: AdminDep,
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
    where a page that cares has already asked.
    """
    turns = await control.list_turns(meeting_id, limit=limit, after_turn_no=after_turn_no)
    return {
        "turns": [turn_json(turn) for turn in turns],
        "next_after_turn_no": turns[-1].turn_no if len(turns) == limit else None,
    }


@router.delete("/{meeting_id}", status_code=204, response_class=Response)
async def delete_session(
    meeting_id: uuid.UUID, request: Request, control: ControlDep, admin: AdminDep
) -> Response:
    """Delete a meeting, its transcript, and every ask that was answered from it."""
    if not await control.delete_meeting(meeting_id):
        raise error(404, "unknown_session", "no session with that id")
    # After the durable delete, and never before: a purged Redis stream with a failed Postgres
    # delete behind it would leave a meeting whose transcript resumes from nothing.
    await request.app.state.persistence.purge_meeting(meeting_id)
    logger.info("deleted session %s by %s", meeting_id, admin.email)
    return Response(status_code=204)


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
    }


def ask_json(row: AskRow) -> dict:
    return {
        "id": str(row.id),
        "client_ask_id": row.client_ask_id,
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
