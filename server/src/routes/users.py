"""The accounts API: who may log in, and what they may do.

Until now accounts existed only where ``adduser.py`` could be run, which means on the box, by
somebody with the database URL. That is the right way to make the *first* admin -- there is no
bootstrap account and no default password, on purpose -- and the wrong way to run a server
afterwards, since it makes revoking somebody's access an ssh session.

Admin only, every route, including the reads. The configuration API deliberately lets any
account read it (``routes/config.py``); this one does not, because the list is an inventory of
who has access to a server holding provider keys, and the only thing a non-admin could do with
it is pick a target.

Two rules here are refusals rather than validation, and both exist to stop the same accident:
an operator locking themselves out of the server whose settings they were in the middle of
changing. You may not delete your own account, and the last admin may be neither deleted nor
demoted -- the latter checked over locked rows inside the writing transaction, because two
admins removing each other at the same moment would otherwise both succeed. See
``store/control_db._refuse_to_strand_the_server``.

A password change or a demotion **revokes that account's tokens**. Anything else would leave a
demoted admin admin for up to ``MS_AUTH_TOKEN_TTL_S`` (twelve hours) after the row said
otherwise, which is not what anybody clicking "make this a user" means. It also means changing
your own password signs you out of your own session, which is the honest consequence and is
what the dashboard says it will do.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from auth import AdminDep, ControlDep, error
from passwords import MIN_PASSWORD_CHARS, hash_password
from store.control import Account, LastAdmin, UserRow

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/users", tags=["users"])

#: Deliberately loose: one `@`, something either side, no whitespace. The alternative is
#: `pydantic[email]` and its dependency, to reject addresses that are legal and deliverable --
#: and the only thing this field is ever compared against is itself, since it is an identity
#: here rather than something the server posts mail to.
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

#: The password field, with the one rule there is. Shared so a create and a reset cannot drift.
Password = Annotated[str, Field(min_length=MIN_PASSWORD_CHARS)]
Name = Annotated[str, Field(min_length=1, max_length=200)]


def _normalise_email(value: str) -> str:
    email = value.strip().lower()
    if not _EMAIL.match(email):
        raise ValueError("is not an email address")
    return email


class CreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    name: Name
    #: Explicit, with no default: creating an account is the one moment where "what may this
    #: person do" should be a decision rather than an omission.
    role: Literal["admin", "user"]
    password: Password

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        # Lowercased here rather than in SQL, to match the `email = lower(email)` CHECK that
        # exists so one address cannot become two accounts.
        return _normalise_email(value)


class UpdateBody(BaseModel):
    """Every field optional, and `exclude_unset` is what tells absent from empty.

    No `email`: it is the account's identity, it is what a login is keyed on, and the stored
    hash of a token says nothing about which address issued it. Changing one is deleting an
    account and creating another, which this API already does in two obvious steps.
    """

    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    role: Literal["admin", "user"] | None = None
    password: Password | None = None


def user_json(user: UserRow) -> dict:
    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "created_at": user.created_at,
        "updated_at": user.updated_at,
        "last_login_at": user.last_login_at,
        "active_tokens": user.active_tokens,
    }


@router.get("")
async def list_users(control: ControlDep, admin: AdminDep) -> dict:
    """Every account, oldest first, with whether anyone is signed in on it."""
    return {"users": [user_json(user) for user in await control.list_users()]}


@router.post("", status_code=201)
async def create_user(body: CreateBody, control: ControlDep, admin: AdminDep) -> dict:
    """Create an account. The password is set here and never returned."""
    password_hash = await _hash(body.password)
    user = await control.create_user(
        email=body.email, name=body.name, role=body.role, password_hash=password_hash
    )
    if user is None:
        raise error(409, "duplicate_email", f"{body.email} already has an account")
    logger.info("created account %s (%s) by %s", user.email, user.role, admin.email)
    return user_json(user)


@router.patch("/{user_id}")
async def update_user(
    user_id: uuid.UUID, body: UpdateBody, control: ControlDep, admin: AdminDep
) -> dict:
    """Change a name, a role, a password, or any combination. Anything unnamed is left alone."""
    values = body.model_dump(exclude_unset=True)
    if not values:
        raise error(422, "empty_patch", "send at least one field to change")

    # The field names, for the log line below -- taken before the password is removed from
    # them, since "somebody changed this account's password" is the entry worth having.
    changed = ", ".join(sorted(values))
    password = values.pop("password", None)
    password_hash = await _hash(password) if password is not None else None
    try:
        user = await control.update_user(
            user_id,
            name=values.get("name"),
            role=values.get("role"),
            password_hash=password_hash,
        )
    except LastAdmin:
        raise error(
            409,
            "last_admin",
            "this is the only admin account, so demoting it would leave nobody who can "
            "change this server's configuration. Make another account an admin first.",
        ) from None
    if user is None:
        raise error(404, "unknown_user", "no account with that id")

    # After the row, never before: a revoked token with a failed write behind it would log
    # somebody out and change nothing.
    if password_hash is not None or values.get("role") == "user":
        revoked = await control.revoke_tokens_for(user_id)
        logger.info(
            "revoked %d token(s) for %s after a %s by %s",
            revoked,
            user.email,
            "password change" if password_hash is not None else "demotion",
            admin.email,
        )
    logger.info("updated account %s (%s) by %s", user.email, changed, admin.email)
    return user_json(user)


@router.delete("/{user_id}", status_code=204, response_class=Response)
async def delete_user(user_id: uuid.UUID, control: ControlDep, admin: AdminDep) -> Response:
    """Delete an account and its tokens.

    Their meetings survive: ``meetings.user_id`` is ON DELETE SET NULL, because removing an
    operator must not destroy transcripts. So is the configuration they last wrote
    (``llm_config.updated_by``), which simply stops naming anybody.
    """
    _refuse_self(user_id, admin)
    try:
        deleted = await control.delete_user(user_id)
    except LastAdmin:
        # Not reachable through this route as it stands -- deleting the last admin can only be
        # asked for by that admin, which `_refuse_self` has already answered. Handled anyway,
        # because the store enforces the rule for everything that will ever call it, and a 500
        # is the wrong answer to a rule we wrote down on purpose.
        raise error(
            409,
            "last_admin",
            "this is the only admin account, so deleting it would leave nobody who can change "
            "this server's configuration -- and no way to make one without `adduser.py` on the "
            "server itself. Create another admin first.",
        ) from None
    if not deleted:
        raise error(404, "unknown_user", "no account with that id")
    logger.info("deleted account %s by %s", user_id, admin.email)
    return Response(status_code=204)


def _refuse_self(user_id: uuid.UUID, admin: Account) -> None:
    """Deleting the account you are signed in as is almost always a misclick.

    Separate from the last-admin rule, which would not catch it: with two admins, deleting
    yourself succeeds, every page then 401s, and the dashboard looks broken rather than
    deliberately used.
    """
    if user_id == admin.id:
        raise error(
            409,
            "self_delete",
            "that is the account you are signed in as. Another admin can delete it.",
        )


async def _hash(password: str) -> str:
    """argon2id, off the event loop -- the rule ``passwords.py`` exists to state.

    50-100 ms of deliberate CPU, in a process that is also transcribing audio in real time. The
    same ``asyncio.to_thread`` that ``auth.login`` uses, for the same reason.
    """
    return await asyncio.to_thread(hash_password, password)
