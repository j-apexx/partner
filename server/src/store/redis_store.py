"""The live transcript: Redis.

This is where a meeting's transcript actually lives while it is happening. Postgres holds the
snapshot behind it, but the authority across a reconnect is here, which is what makes the
server rather than the client the owner of the interview.

**Why a stream and not a list.** Four operations are needed: append, read the tail, read from a
cursor (for the incremental snapshot), and count. A Redis stream has all four natively --
``XADD``, ``XREVRANGE ... COUNT``, ``XRANGE key (cursor +``, ``XLEN``. A list has no cursor, so
the flusher would need a separate index that silently breaks the day anyone adds an ``LTRIM``.
A sorted set invites scoring by timestamp, which is the one thing this design must never do.

**Why explicit stream ids.** Redis's auto ids are ``{ms}-{n}``, which do not sort
lexicographically (``-9`` before ``-10``) and would have to be decomposed into two Postgres
columns. Allocating the id from an ``INCR`` counter instead collapses three things into one
concept -- the ordering, the flush cursor, and the Postgres ordering column are all ``turn_no``.
Redis accepts an explicit id as long as it strictly increases, which ``INCR`` guarantees.

**The TTL trap, which is a data-loss bug rather than a nuisance.** The counter and the stream
expire together, but if the counter is ever lost while Postgres still holds rows for the
meeting -- an eviction, a flushed database, a TTL that elapsed between two connections --
``turn_no`` would restart from 1 and the snapshot's ``ON CONFLICT DO NOTHING`` would silently
discard every new turn as a duplicate of an old one. So the counter is seeded from
``meetings.turn_count`` when a connection opens: a fresh counter always resumes above
everything already persisted. That is what ``seed_counter`` is for, and why ``turn_count`` is a
column.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from config import Settings
from store.records import TurnRecord

logger = logging.getLogger(__name__)

#: Eviction policies that can silently delete a live transcript. We set TTLs on every key, so
#: the `volatile-*` policies are in scope too -- they evict precisely the keys that have one.
_EVICTING_POLICIES = frozenset(
    {
        "allkeys-lru",
        "allkeys-lfu",
        "allkeys-random",
        "volatile-lru",
        "volatile-lfu",
        "volatile-random",
        "volatile-ttl",
    }
)


def _epoch_ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


class TranscriptStore:
    """Append-and-read for one Redis connection, shared by every meeting on this server.

    Every method here may raise -- a network is a network. Swallowing happens one layer up, in
    the recorder, so that the policy ("a store failure must not break a live interview") lives
    in one place rather than being re-decided in each method.
    """

    def __init__(self, client, settings: Settings) -> None:
        self._redis = client
        self._prefix = settings.redis_prefix
        self._ttl = settings.transcript_ttl_s

    # ------------------------------------------------------------------ keys

    def turns_key(self, meeting_id) -> str:
        return f"{self._prefix}:m:{meeting_id}:turns"

    def _seq_key(self, meeting_id) -> str:
        return f"{self._prefix}:m:{meeting_id}:turnseq"

    def _flushed_key(self, meeting_id) -> str:
        return f"{self._prefix}:m:{meeting_id}:flushed"

    # ------------------------------------------------------------------ writing

    async def delete_meeting(self, meeting_id) -> int:
        """Drop every live key for one meeting, returning how many existed.

        For the dashboard's delete. All three keys, not just the stream: leaving the counter
        behind would make a client that reconnects on the same ``session_id`` resume numbering
        above a transcript that no longer exists, and leaving the flush cursor behind would
        skip the first turns of its replacement.
        """
        return int(
            await self._redis.delete(
                self.turns_key(meeting_id),
                self._seq_key(meeting_id),
                self._flushed_key(meeting_id),
            )
        )

    async def seed_counter(self, meeting_id, *, turn_count: int) -> None:
        """Make sure the counter resumes above everything already in Postgres.

        See the module docstring: without this, a lost counter renumbers from 1 and the
        snapshot silently drops new turns as conflicting duplicates.

        Read-then-write rather than a Lua script because the server is single-process by
        design (``--workers`` is deliberately not exposed, since each worker would load its own
        whisper model), and this runs once per connection before any append for it. Two
        connections racing here would both compute the same maximum anyway.
        """
        if turn_count <= 0:
            return
        key = self._seq_key(meeting_id)
        current = await self._redis.get(key)
        if current is None or int(current) < turn_count:
            await self._redis.set(key, turn_count, ex=self._ttl)

    async def append(
        self,
        meeting_id,
        *,
        connection_id,
        source: int,
        text: str,
        start: float,
        end: float,
        seq: int,
        reason: str,
        at: datetime | None = None,
    ) -> TurnRecord:
        """Append one final and return it with the ``turn_no`` it was given.

        Two round trips, because the ``XADD`` depends on the ``INCR``. That is ~0.3ms on
        localhost, on a worker task that has just spent several seconds inside whisper, and it
        happens *after* the final has been handed to the outbound queue -- so it delays the
        record, never the line reaching the candidate's screen.
        """
        at = at or datetime.now(UTC)
        turn_no = int(await self._redis.incr(self._seq_key(meeting_id)))
        # Every value must be a string: a float or a None would either raise or round-trip
        # into something the reader has to guess at.
        fields = {
            "turn_no": str(turn_no),
            "conn": str(connection_id or ""),
            "source": str(source),
            "text": text,
            "start": repr(float(start)),
            "end": repr(float(end)),
            "seq": str(seq),
            "reason": reason or "",
            "at": str(_epoch_ms(at)),
        }
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.xadd(self.turns_key(meeting_id), fields, id=f"{turn_no}-0")
            # Refreshed together and in the same round trip, so the stream and its counter
            # cannot outlive each other by much. `flushed` too: a cursor that survived its
            # stream would be read as "already snapshotted" for turns that no longer exist.
            pipe.expire(self.turns_key(meeting_id), self._ttl)
            pipe.expire(self._seq_key(meeting_id), self._ttl)
            pipe.expire(self._flushed_key(meeting_id), self._ttl)
            await pipe.execute()
        return TurnRecord(
            turn_no=turn_no,
            source=source,
            text=text,
            start=start,
            end=end,
            seq=seq,
            reason=reason,
            at=at,
        )

    # ------------------------------------------------------------------ reading

    async def read_tail(self, meeting_id, *, count: int) -> tuple[list[TurnRecord], bool]:
        """The newest ``count`` turns, oldest first, and whether older ones were left out.

        Bounded by turns rather than by meeting length on purpose: this is on the ask path, and
        a three-hour meeting is thousands of turns that ``recent_transcript`` would then
        discard most of. Reading them all to throw them away is work done while somebody waits
        to speak.
        """
        entries = await self._redis.xrevrange(
            self.turns_key(meeting_id), max="+", min="-", count=count
        )
        turns = [self._parse(fields) for _, fields in reversed(entries)]
        # A full page means there may well be more behind it. Not certain -- the meeting may be
        # exactly `count` turns long -- but the omission marker is cheap and a prompt that
        # claims nothing was dropped when something was is the more expensive mistake.
        return [t for t in turns if t is not None], len(entries) >= count

    async def read_after(self, meeting_id, *, after_turn_no: int) -> list[TurnRecord]:
        """Turns newer than ``after_turn_no``, oldest first. The snapshot's cursor read."""
        # `n-1` is the first id after `n-0`. Not the exclusive `(n-0` form: that needs Redis 6.2,
        # and Ubuntu 22.04 ships 6.0, where it fails every snapshot after the first.
        start = f"{after_turn_no}-1" if after_turn_no > 0 else "-"
        entries = await self._redis.xrange(self.turns_key(meeting_id), min=start, max="+")
        return [t for t in (self._parse(f) for _, f in entries) if t is not None]

    def _parse(self, fields: dict) -> TurnRecord | None:
        """One stream entry back into a record, or ``None`` if it is unreadable.

        Tolerant by design: a malformed entry is one line of one transcript, and dropping it
        beats failing the ask that happened to read it. The field names are this module's own,
        so this only fires for an entry written by a different version.
        """
        try:
            return TurnRecord(
                turn_no=int(fields["turn_no"]),
                source=int(fields["source"]),
                text=fields["text"],
                start=float(fields.get("start") or 0.0),
                end=float(fields.get("end") or 0.0),
                seq=int(fields.get("seq") or 0),
                reason=fields.get("reason") or "",
                at=datetime.fromtimestamp(int(fields["at"]) / 1000, tz=UTC),
            )
        except (KeyError, TypeError, ValueError):
            logger.warning("skipping an unreadable transcript entry: %r", fields)
            return None

    # ------------------------------------------------------------------ the snapshot cursor

    async def flushed_through(self, meeting_id) -> int:
        value = await self._redis.get(self._flushed_key(meeting_id))
        return int(value) if value else 0

    async def mark_flushed(self, meeting_id, turn_no: int) -> None:
        """Advance the cursor. Called only *after* Postgres has committed.

        So a crash between the two re-reads a handful of turns into an idempotent upsert, which
        is the cheap direction to be wrong in.
        """
        await self._redis.set(self._flushed_key(meeting_id), turn_no, ex=self._ttl)

    async def pending_count(self, meeting_id) -> int:
        """How many turns the stream holds. Drives the flush trigger."""
        return int(await self._redis.xlen(self.turns_key(meeting_id)))

    # ------------------------------------------------------------------ health

    async def ping(self) -> bool:
        return bool(await self._redis.ping())

    async def warn_about_eviction(self) -> None:
        """Log if this Redis is configured to throw the live transcript away.

        Worth a startup check rather than a README line: under an evicting policy the failure
        is a *silently shortened prompt* mid-interview, with no error anywhere. A three-hour
        meeting is roughly half a megabyte, so `noeviction` costs nothing to choose.
        """
        try:
            config = await self._redis.config_get("maxmemory-policy")
        except Exception:
            # Managed Redis often disables CONFIG GET. Not knowing is not a reason to fail.
            logger.debug("could not read maxmemory-policy", exc_info=True)
            return
        policy = (config or {}).get("maxmemory-policy", "")
        if policy in _EVICTING_POLICIES:
            logger.warning(
                "Redis maxmemory-policy is %r, which can evict a live transcript mid-meeting "
                "and leave the model reading a silently truncated one. Use `noeviction`: a "
                "3-hour meeting is well under a megabyte.",
                policy,
            )

    async def close(self) -> None:
        await self._redis.aclose()
