"""Persistence: the durable record in Postgres, and the live transcript in Redis.

Grouped as a package for the same reason `routes/` is: several modules that only make sense
together, none of which the rest of the server should reach into directly.

The boundary is deliberate and worth stating, because it is what keeps this optional. Nothing
outside this package imports SQLAlchemy or redis-py: `session.py` and `routes/stream.py` talk
to a `SessionRecorder`, and the values that cross that line are the plain frozen dataclasses in
`records.py`. So a server with neither store configured carries a `NullRecorder` whose every
method is a no-op, and the audio path cannot tell the difference.

**This module deliberately imports nothing.** `store.persistence` and `store.records` are
dependency-free and safe to import at startup; `store.models`, `store.db` and
`store.redis_store` pull in SQLAlchemy and redis-py, and are imported lazily by
`app._build_persistence` only when a URL is actually configured. Re-exporting them from here
would make that laziness a lie.

| module          | responsibility                                                       |
| --------------- | -------------------------------------------------------------------- |
| `records.py`    | the frozen dataclasses that cross the boundary. No dependencies       |
| `persistence.py`| the two protocols, the null backend, the bounded write queue          |
| `models.py`     | the declarative schema; the single source of truth for Alembic        |
| `db.py`         | the async engine, the writers, the revision check                     |
| `redis_store.py`| the live transcript: append, read back, TTLs                          |
| `backend.py`    | wires the above into a `Persistence`                                  |
"""
