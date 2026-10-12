"""Password hashing for the ``users`` table.

Used by the login flow in ``auth.py``, which guards the admin API, and by ``adduser.py``, which
creates the accounts it lets in. Nothing on the audio path touches this.

argon2id at the library's defaults. Its encoded hash is self-describing
(``$argon2id$v=19$m=...``), which is why there is no ``password_algo`` column: the parameters
travel with the hash, so raising them later leaves old hashes verifiable, and a bcrypt
(``$2b$``) hash would be recognised by its own prefix if one ever arrived from elsewhere.

**Neither of these may be called on the event loop.** Argon2id at default parameters is
50-100ms of deliberate CPU burn, and this is a single-process server with a real-time audio
path on the same loop: one login would stall transcription and the caption decoder for every
live session. ``auth.login`` wraps both in ``asyncio.to_thread`` -- the same reasoning that puts
whisper in a thread pool (see ``transcriber.py``) -- and bounds how many can run at once,
because an unauthenticated endpoint that burns a core per request is a denial of service
against transcription. ``adduser.py`` calls ``hash_password`` directly, which is fine: it is a
one-shot CLI with no loop to stall.
"""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error, InvalidHashError

#: One shared hasher. It is stateless and thread-safe, and holds only the cost parameters.
_HASHER = PasswordHasher()

#: The only rule about what a password may be, enforced wherever one is set -- ``adduser.py``
#: and the users API. Long rather than ornate: this guards an API that holds provider keys, and
#: the one thing a complexity rule reliably produces is a password on a sticky note.
MIN_PASSWORD_CHARS = 12


def hash_password(password: str) -> str:
    """The encoded argon2id hash of ``password``, for ``users.password_hash``."""
    return _HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Whether ``password`` matches ``password_hash``.

    Returns ``False`` rather than raising for every kind of failure, including a malformed or
    truncated hash. A caller deciding whether to let someone in has exactly two useful answers,
    and an exception type that distinguishes "wrong password" from "corrupt hash" is one an
    attacker can read off a response.
    """
    try:
        return _HASHER.verify(password_hash, password)
    except (Argon2Error, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    """Whether ``password_hash`` was made with weaker parameters than the current defaults.

    For the login flow to call after a successful verify: argon2's cost parameters are expected
    to rise over time, and this is how an existing user's stored hash gets upgraded.
    """
    try:
        return _HASHER.check_needs_rehash(password_hash)
    except (Argon2Error, InvalidHashError):
        return False
