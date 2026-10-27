"""Signing in, signing out, and signing up.

No session cookie: a bearer token is what a `curl`, a script, the dashboard and the desktop
client can all use without a CSRF story. See ``auth.py`` for the token design, the throttle, and
why an unknown email costs the same as a wrong password.

**Signup is here rather than in the users API** because it is the one account route that is not
an admin operation: it is how somebody installing the desktop client gets an account at all. It
creates `role="user"` and nothing else -- an admin comes from `adduser.py` or from another admin
-- and it is off when `MS_SIGNUP_ENABLED` says so, which `/healthz` reports so the client can
hide the tab instead of discovering it by being refused.

**Plans** are asked for here too (``POST /plan``) and granted in the users API: a user picks
free, pro or max in the desktop client's settings, and the request waits for an admin the way a
sign-up does. Until then the account stays on the plan it has.

It also returns a token, exactly as a login does. Signing up and then being asked to sign in is
two round trips for one intention, and the second one would be the first thing a new account
could get wrong.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, field_validator

from auth import (
    Account,
    AccountDep,
    ControlDep,
    bearer_token,
    check_password,
    error,
    hash_token,
    login,
    new_token,
)
from routes.fields import Name, Password, Plan, hash_password_async, normalise_email
from store.control import UserRow

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/auth", tags=["auth"])


class LoginBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str


class SignupBody(BaseModel):
    """Email, name, password -- and deliberately no role.

    An ``extra="forbid"`` model, like every other body in this server, which here is load
    bearing rather than tidy: it is what makes `{"role": "admin"}` a 422 instead of a field
    quietly ignored by a reader who assumed it was honoured.
    """

    model_config = ConfigDict(extra="forbid")

    email: str
    name: Name
    password: Password

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        return normalise_email(value)


def account_json(account: Account | UserRow) -> dict:
    """The account as its own user sees it. ``requested_plan`` is a plan waiting for an admin,
    or null."""
    return {
        "id": str(account.id),
        "email": account.email,
        "name": account.name,
        "role": account.role,
        "plan": account.plan,
        "requested_plan": account.requested_plan,
    }


@router.post("/login")
async def post_login(body: LoginBody, request: Request, control: ControlDep) -> dict:
    """Exchange an email and password for a bearer token.

    The only unauthenticated route that does real work, and the only one that burns CPU doing
    it -- hence the throttle, which is on `app.state` so it is per process rather than per
    request.
    """
    account, issued = await login(
        control,
        email=body.email,
        password=body.password,
        ttl_s=request.app.state.settings.auth_token_ttl_s,
        throttle=request.app.state.login_throttle,
        peer=request.client.host if request.client else "",
    )
    return {
        "token": issued.token,
        "token_type": "bearer",
        "expires_at": issued.expires_at,
        "user": account_json(account),
    }


@router.post("/signup", status_code=201)
async def post_signup(body: SignupBody, request: Request, control: ControlDep) -> dict:
    """Create a `user` account and sign it in -- or, when `signup_requires_approval` is on (the
    default), create it waiting for an admin and return no token: ``approval_required: true``.
    The second unauthenticated route.

    Unauthenticated *and* it burns a core, like the login above, so the argon2 hash runs behind
    the same semaphore -- `LoginThrottle.gate`, two at a time, so a burst of signups cannot
    claim the cores the transcriber needs. There is no per-account failure window to apply here
    (there is no account yet to fail against), and the gate is what the denial-of-service
    argument actually rests on.
    """
    settings = request.app.state.settings
    if not settings.signup_enabled:
        # 403 rather than 404: the route exists and the capability is turned off, which is the
        # same distinction `control_store` draws with its 503. The message says who to ask.
        raise error(
            403,
            "signup_disabled",
            "this server does not accept sign-ups. An administrator creates accounts with "
            "POST /v1/users or `adduser.py`.",
        )

    async with request.app.state.login_throttle.gate:
        password_hash = await hash_password_async(body.password)

    needs_approval = settings.signup_requires_approval
    user = await control.create_user(
        email=body.email,
        name=body.name,
        role="user",
        password_hash=password_hash,
        approved=not needs_approval,
    )
    if user is None:
        # The one place this server does tell you an address is taken. It has to: the
        # alternative is an unresolvable error on the only screen a new user has, and an
        # attacker learns the same thing from a login attempt anyway.
        raise error(409, "duplicate_email", f"{body.email} already has an account")

    account = account_json(user)
    if needs_approval:
        # No token: the account cannot log in until an admin approves it on the Users page.
        logger.info("signup: %s, waiting for approval", user.email)
        return {"user": account, "approval_required": True}

    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=settings.auth_token_ttl_s)
    token = new_token()
    await control.issue_token(user.id, token_hash=hash_token(token), expires_at=expires_at, now=now)
    logger.info("signup: %s", user.email)
    return {
        "token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": account,
        "approval_required": False,
    }


@router.post("/logout", status_code=204, response_class=Response)
async def post_logout(
    request: Request,
    control: ControlDep,
    account: AccountDep,
) -> Response:
    """Revoke the presented token. Idempotent, and revokes only this one: a second window
    stays logged in, which is what anyone would expect of a logout button."""
    await control.revoke_token(hash_token(bearer_token(request)))
    return Response(status_code=204)


@router.get("/me")
async def get_me(account: AccountDep) -> dict:
    """Who this token belongs to. For a dashboard deciding whether to show the edit controls --
    the server enforces that regardless, in ``require_admin``."""
    return account_json(account)


class MeBody(BaseModel):
    """What an account may change about itself: its name. Not its email (see the users API's
    `UpdateBody`), not its role, and its password only through ``POST /password``."""

    model_config = ConfigDict(extra="forbid")

    name: Name

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


@router.patch("/me")
async def patch_me(body: MeBody, control: ControlDep, account: AccountDep) -> dict:
    """Change your own name."""
    user = await control.update_user(account.id, name=body.name)
    if user is None:
        raise error(404, "unknown_user", "this account no longer exists")
    return account_json(user)


class PlanBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: Plan


@router.post("/plan")
async def post_plan(body: PlanBody, control: ControlDep, account: AccountDep) -> dict:
    """Ask for a plan. It waits for an admin to approve it on the dashboard's Users page, and
    the account stays on its current plan until then. Asking again replaces the request, and
    asking for the plan you are on withdraws it."""
    user = await control.request_plan(account.id, body.plan)
    if user is None:
        raise error(404, "unknown_user", "this account no longer exists")
    if user.requested_plan is None:
        logger.info("plan request withdrawn by %s", user.email)
    else:
        logger.info("plan request: %s asks for %s (on %s)", user.email, body.plan, user.plan)
    return account_json(user)


class PasswordBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str
    new_password: Password


@router.post("/password")
async def post_password(
    body: PasswordBody, request: Request, control: ControlDep, account: AccountDep
) -> dict:
    """Change your own password, given the current one.

    Every token of the account is revoked, as when an admin resets it -- whoever else is
    signed in as you is signed out -- and a fresh one is returned for the caller, the same
    shape a login returns, so changing your password does not sign you out of this app.
    """
    throttle = request.app.state.login_throttle
    await check_password(
        control,
        account,
        body.current_password,
        throttle=throttle,
        peer=request.client.host if request.client else "",
    )
    async with throttle.gate:
        password_hash = await hash_password_async(body.new_password)
    user = await control.update_user(account.id, password_hash=password_hash)
    if user is None:
        raise error(404, "unknown_user", "this account no longer exists")
    revoked = await control.revoke_tokens_for(account.id)

    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=request.app.state.settings.auth_token_ttl_s)
    token = new_token()
    await control.issue_token(user.id, token_hash=hash_token(token), expires_at=expires_at, now=now)
    logger.info("password changed by %s; revoked %d token(s)", user.email, revoked)
    return {
        "token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": account_json(user),
    }
