"""Login and logout, for the admin API.

Three routes and no session cookie: a bearer token is what a `curl`, a script and the dashboard
that is coming can all use without a CSRF story. See ``auth.py`` for the token design, the
throttle, and why an unknown email costs the same as a wrong password.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict

from auth import Account, AccountDep, ControlDep, bearer_token, hash_token, login

router = APIRouter(prefix="/v1/auth", tags=["auth"])


class LoginBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str


def account_json(account: Account) -> dict:
    return {
        "id": str(account.id),
        "email": account.email,
        "name": account.name,
        "role": account.role,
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
