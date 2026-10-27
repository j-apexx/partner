"""Prompt sets: a Pro or Max user's own output contracts, picked before a session starts.

The server answers every ask under two output contracts, ``answer_output_contract`` for the
answer and ``answer_quick_output_contract`` for the pre-answer (see ``contracts.py``). On the
Free plan those are the only ones there are, and their text is not shown to the account (the
configuration API hides it from anyone but an admin). On Pro and Max a user can keep several
sets of their own, each a tag name and its two prompts, and start a session with one: the
desktop client names it in the stream hello (``prompt_set_id``), and that session's asks are
answered under the set's prompts instead (see ``routes/stream.py``).

``GET /defaults`` hands a Pro or Max account the server's two contracts, which is what a new
set starts from in the client. The verdict line the pre-answer contract asks for is read by the
server (``answers.take_quick_verdict``); a set whose quick prompt drops it simply never ends an
ask early, which is the safe direction.

**History**: every change writes a version (``prompt_set_versions``), by hand or by the Interview
Coach, and ``GET /{id}/versions`` lists them; ``POST /{id}/versions/{vid}/restore`` puts one back,
as a new version of its own.

**Your own to change**: every route here filters on the account in SQL, and somebody else's set
is the same 404 a missing one is, admins included. An admin can *read* any account's sets on the
dashboard's Users page, through ``GET /v1/users/{id}/prompt-sets``. Every route here also
needs a Pro or Max plan (``403 plan_required``). A downgraded account keeps its sets, but cannot
read or use them until it is upgraded again.
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, field_validator

from auth import ControlDep, PromptSetsDep, error
from store.control import PromptSetRow, PromptSetVersionRow
from store.models import PROMPT_SET_CONTRACT_MAX, PROMPT_SET_TAG_MAX

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/prompt-sets", tags=["prompt-sets"])


def _tag(value: str) -> str:
    tag = value.strip()
    if not tag:
        raise ValueError("cannot be empty")
    if len(tag) > PROMPT_SET_TAG_MAX:
        raise ValueError(f"is longer than {PROMPT_SET_TAG_MAX} characters")
    return tag


def _contract(value: str) -> str:
    # Outer whitespace only: the layout inside a prompt is the user's.
    contract = value.strip("\n\r\t ")
    if not contract:
        raise ValueError("cannot be empty")
    if len(contract) > PROMPT_SET_CONTRACT_MAX:
        raise ValueError(f"is longer than {PROMPT_SET_CONTRACT_MAX} characters")
    return contract


class CreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tag: str
    answer_contract: str
    quick_contract: str

    @field_validator("tag")
    @classmethod
    def _check_tag(cls, value: str) -> str:
        return _tag(value)

    @field_validator("answer_contract", "quick_contract")
    @classmethod
    def _check_contract(cls, value: str) -> str:
        return _contract(value)


class UpdateBody(BaseModel):
    """Any of the three fields. Absent means unchanged."""

    model_config = ConfigDict(extra="forbid")

    tag: str | None = None
    answer_contract: str | None = None
    quick_contract: str | None = None

    @field_validator("tag")
    @classmethod
    def _check_tag(cls, value: str | None) -> str | None:
        return None if value is None else _tag(value)

    @field_validator("answer_contract", "quick_contract")
    @classmethod
    def _check_contract(cls, value: str | None) -> str | None:
        return None if value is None else _contract(value)


def prompt_set_json(row: PromptSetRow) -> dict:
    return {
        "id": str(row.id),
        "tag": row.tag,
        "answer_contract": row.answer_contract,
        "quick_contract": row.quick_contract,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


@router.get("")
async def list_prompt_sets(control: ControlDep, account: PromptSetsDep) -> dict:
    """Your prompt sets, most recently edited first."""
    rows = await control.list_prompt_sets(account.id)
    return {"prompt_sets": [prompt_set_json(row) for row in rows]}


@router.get("/defaults")
async def get_defaults(request: Request, account: PromptSetsDep) -> dict:
    """The server's two contracts as they are in force now: what a new set starts from."""
    settings = request.app.state.llm.current().settings
    return {
        "answer_contract": settings.answer_output_contract,
        "quick_contract": settings.answer_quick_output_contract,
    }


@router.post("", status_code=201)
async def create_prompt_set(body: CreateBody, control: ControlDep, account: PromptSetsDep) -> dict:
    row = await control.create_prompt_set(
        account.id,
        tag=body.tag,
        answer_contract=body.answer_contract,
        quick_contract=body.quick_contract,
    )
    return prompt_set_json(row)


@router.patch("/{prompt_set_id}")
async def update_prompt_set(
    prompt_set_id: uuid.UUID, body: UpdateBody, control: ControlDep, account: PromptSetsDep
) -> dict:
    row = await control.update_prompt_set(
        prompt_set_id,
        owner_id=account.id,
        tag=body.tag,
        answer_contract=body.answer_contract,
        quick_contract=body.quick_contract,
    )
    if row is None:
        raise error(404, "unknown_prompt_set", "no prompt set with that id")
    return prompt_set_json(row)


@router.delete("/{prompt_set_id}", status_code=204, response_class=Response)
async def delete_prompt_set(
    prompt_set_id: uuid.UUID, control: ControlDep, account: PromptSetsDep
) -> Response:
    """Delete a prompt set. A session already running with it keeps its prompts."""
    if not await control.delete_prompt_set(prompt_set_id, owner_id=account.id):
        raise error(404, "unknown_prompt_set", "no prompt set with that id")
    return Response(status_code=204)


def version_json(row: PromptSetVersionRow) -> dict:
    return {
        "id": str(row.id),
        "prompt_set_id": str(row.prompt_set_id),
        "version_no": row.version_no,
        "tag": row.tag,
        "answer_contract": row.answer_contract,
        "quick_contract": row.quick_contract,
        "source": row.source,
        "coach_run_id": None if row.coach_run_id is None else str(row.coach_run_id),
        "created_at": row.created_at,
    }


@router.get("/{prompt_set_id}/versions")
async def list_versions(
    prompt_set_id: uuid.UUID, control: ControlDep, account: PromptSetsDep
) -> dict:
    """Every saved state of the set, newest first. Empty until the set is first changed."""
    rows = await control.list_prompt_set_versions(prompt_set_id, owner_id=account.id)
    if rows is None:
        raise error(404, "unknown_prompt_set", "no prompt set with that id")
    return {"versions": [version_json(row) for row in rows]}


@router.post("/{prompt_set_id}/versions/{version_id}/restore")
async def restore_version(
    prompt_set_id: uuid.UUID, version_id: uuid.UUID, control: ControlDep, account: PromptSetsDep
) -> dict:
    """Put a set back the way one of its versions had it. The restore is itself a version, so
    it can be undone the same way."""
    version = await control.get_prompt_set_version(version_id, owner_id=account.id)
    if version is None or version.prompt_set_id != prompt_set_id:
        raise error(404, "unknown_version", "no version with that id for this prompt set")
    row = await control.update_prompt_set(
        prompt_set_id,
        owner_id=account.id,
        tag=version.tag,
        answer_contract=version.answer_contract,
        quick_contract=version.quick_contract,
        source="restore",
    )
    if row is None:
        raise error(404, "unknown_prompt_set", "no prompt set with that id")
    return prompt_set_json(row)
