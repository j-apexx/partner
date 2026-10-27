"""The account fields, shared by the two routes that create an account.

An account can be created in two places now -- `POST /v1/users` by an admin, and
`POST /v1/auth/signup` by whoever is installing the desktop client -- and the two must not drift.
What would drift is exactly the part that is load-bearing: the email normalisation exists because
``users.email`` has an ``email = lower(email)`` CHECK on it, so an address that skipped it is a
500 rather than a second account, and the password minimum is the only password rule there is.

``hash_password_async`` is here for the same reason it was a private helper before: argon2id is
50-100 ms of deliberate CPU, in a process that is also transcribing audio in real time, so it
belongs on a thread. See ``passwords.py``.
"""

from __future__ import annotations

import asyncio
import re
from typing import Annotated, Literal

from pydantic import Field

from passwords import MIN_PASSWORD_CHARS, hash_password

#: Deliberately loose: one `@`, something either side, no whitespace. The alternative is
#: `pydantic[email]` and its dependency, to reject addresses that are legal and deliverable --
#: and the only thing this field is ever compared against is itself, since it is an identity
#: here rather than something the server posts mail to.
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

#: The password field, with the one rule there is. Shared so a create, a reset and a signup
#: cannot disagree about what is long enough.
Password = Annotated[str, Field(min_length=MIN_PASSWORD_CHARS)]
Name = Annotated[str, Field(min_length=1, max_length=200)]
#: An account's plan. The same three as ``store.control.PLANS`` and the ``users`` CHECKs.
Plan = Literal["free", "pro", "max"]


def normalise_email(value: str) -> str:
    email = value.strip().lower()
    if not EMAIL_RE.match(email):
        raise ValueError("is not an email address")
    return email


async def hash_password_async(password: str) -> str:
    """argon2id, off the event loop -- the rule ``passwords.py`` exists to state."""
    return await asyncio.to_thread(hash_password, password)
