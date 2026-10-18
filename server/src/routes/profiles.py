"""Profiles: the role prompts a user saves and starts sessions with.

A profile is a title and a body. The body is the prompt every ask of a session carries: who the
user is and what they are interviewing for. The desktop client lists them, the user picks one,
and the session starts with it -- the client sends the content with each ask, and names the
profile in the stream hello so the meeting records which one it was (see ``routes/stream.py``).

**Your own, and only your own -- admins included.** A profile is somebody's notes about
themselves, not server configuration, and nothing an admin does needs to read one. Every route
filters on the account in SQL, and somebody else's profile is the same 404 a missing one is.

Editing or deleting a profile never changes a past session: a meeting keeps a copy of the
profile it was started with.
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict, field_validator

from auth import AccountDep, ControlDep, error
from store.control import ProfileRow
from store.models import PROFILE_CONTENT_MAX, PROFILE_TITLE_MAX

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/profiles", tags=["profiles"])


def _title(value: str) -> str:
    title = value.strip()
    if not title:
        raise ValueError("cannot be empty")
    if len(title) > PROFILE_TITLE_MAX:
        raise ValueError(f"is longer than {PROFILE_TITLE_MAX} characters")
    return title


def _content(value: str) -> str:
    # Trailing whitespace only: indentation and blank lines inside a prompt are the user's.
    content = value.strip("\n\r\t ")
    if not content:
        raise ValueError("cannot be empty")
    if len(content) > PROFILE_CONTENT_MAX:
        raise ValueError(f"is longer than {PROFILE_CONTENT_MAX} characters")
    return content


class CreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    content: str

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str) -> str:
        return _title(value)

    @field_validator("content")
    @classmethod
    def _check_content(cls, value: str) -> str:
        return _content(value)


class UpdateBody(BaseModel):
    """Either field, or both. Absent means unchanged."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    content: str | None = None

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str | None) -> str | None:
        return None if value is None else _title(value)

    @field_validator("content")
    @classmethod
    def _check_content(cls, value: str | None) -> str | None:
        return None if value is None else _content(value)


def profile_json(row: ProfileRow) -> dict:
    return {
        "id": str(row.id),
        "title": row.title,
        "content": row.content,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


@router.get("")
async def list_profiles(control: ControlDep, account: AccountDep) -> dict:
    """Your profiles, most recently edited first."""
    rows = await control.list_profiles(account.id)
    return {"profiles": [profile_json(row) for row in rows]}


@router.post("", status_code=201)
async def create_profile(body: CreateBody, control: ControlDep, account: AccountDep) -> dict:
    row = await control.create_profile(account.id, title=body.title, content=body.content)
    return profile_json(row)


@router.patch("/{profile_id}")
async def update_profile(
    profile_id: uuid.UUID, body: UpdateBody, control: ControlDep, account: AccountDep
) -> dict:
    row = await control.update_profile(
        profile_id, owner_id=account.id, title=body.title, content=body.content
    )
    if row is None:
        raise error(404, "unknown_profile", "no profile with that id")
    return profile_json(row)


@router.delete("/{profile_id}", status_code=204, response_class=Response)
async def delete_profile(
    profile_id: uuid.UUID, control: ControlDep, account: AccountDep
) -> Response:
    """Delete a profile. Sessions started with it keep their copy."""
    if not await control.delete_profile(profile_id, owner_id=account.id):
        raise error(404, "unknown_profile", "no profile with that id")
    return Response(status_code=204)
