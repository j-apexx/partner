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

An admin can also **read** an account's prompt sets (``GET /{id}/prompt-sets``), whatever its
plan -- a downgraded account's sets are still listed. Read only: the sets are the user's to
change.

A password change or a demotion **revokes that account's tokens**. Anything else would leave a
demoted admin admin for up to ``MS_AUTH_TOKEN_TTL_S`` (twelve hours) after the row said
otherwise, which is not what anybody clicking "make this a user" means. It also means changing
your own password signs you out of your own session, which is the honest consequence and is
what the dashboard says it will do.
"""

from __future__ import annotations

import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict, field_validator

from auth import AdminDep, ControlDep, error
from routes.fields import Name, Password, Plan, hash_password_async, normalise_email
from routes.prompt_sets import prompt_set_json
from store.control import Account, LastAdmin, UserRow

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/users", tags=["users"])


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
        return normalise_email(value)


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
    #: Approve a sign-up that is waiting (``true``), or put an account back to waiting
    #: (``false``), which signs it out everywhere.
    approved: bool | None = None
    #: Set the plan. Only an admin can; it signs nobody out.
    plan: Plan | None = None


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
        "approved": user.approved_at is not None,
        "approved_at": user.approved_at,
        "plan": user.plan,
    }


@router.get("")
async def list_users(control: ControlDep, admin: AdminDep) -> dict:
    """Every account, oldest first, with whether anyone is signed in on it."""
    return {"users": [user_json(user) for user in await control.list_users()]}


@router.post("", status_code=201)
async def create_user(body: CreateBody, control: ControlDep, admin: AdminDep) -> dict:
    """Create an account. The password is set here and never returned."""
    password_hash = await hash_password_async(body.password)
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
    """Change a name, a role, a password, approval, a plan, or any combination. Anything unnamed is
    left alone. Making an account an admin approves it too: an admin that cannot log in is
    nobody's intention."""
    values = body.model_dump(exclude_unset=True)
    if not values:
        raise error(422, "empty_patch", "send at least one field to change")
    approved = values.get("approved")
    if values.get("role") == "admin":
        if approved is False:
            raise error(409, "admin_unapproved", "an admin account cannot be waiting for approval")
        approved = True
    if approved is False:
        if user_id == admin.id:
            raise error(409, "self_unapprove", "that is the account you are signed in as.")
        target = next((u for u in await control.list_users() if u.id == user_id), None)
        if target is not None and target.role == "admin" and values.get("role") != "user":
            raise error(
                409,
                "admin_unapproved",
                "an admin account cannot be waiting for approval. Make it a user first.",
            )

    # The field names, for the log line below -- taken before the password is removed from
    # them, since "somebody changed this account's password" is the entry worth having.
    changed = ", ".join(sorted(values))
    password = values.pop("password", None)
    password_hash = await hash_password_async(password) if password is not None else None
    try:
        user = await control.update_user(
            user_id,
            name=values.get("name"),
            role=values.get("role"),
            password_hash=password_hash,
            approved=approved,
            plan=values.get("plan"),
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
    if password_hash is not None or values.get("role") == "user" or approved is False:
        revoked = await control.revoke_tokens_for(user_id)
        logger.info(
            "revoked %d token(s) for %s after a %s by %s",
            revoked,
            user.email,
            "password change"
            if password_hash is not None
            else "demotion"
            if values.get("role") == "user"
            else "withdrawn approval",
            admin.email,
        )
    logger.info("updated account %s (%s) by %s", user.email, changed, admin.email)
    return user_json(user)


@router.get("/{user_id}/prompt-sets")
async def list_user_prompt_sets(user_id: uuid.UUID, control: ControlDep, admin: AdminDep) -> dict:
    """An account's prompt sets, most recently edited first. Read only."""
    if not any(user.id == user_id for user in await control.list_users()):
        raise error(404, "unknown_user", "no account with that id")
    rows = await control.list_prompt_sets(user_id)
    return {"prompt_sets": [prompt_set_json(row) for row in rows]}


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
