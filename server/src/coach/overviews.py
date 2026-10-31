"""The overview of a session, written when it ends.

The same read of the whole interview a coach run starts with (``prompts.overview``, replying
with ``schemas.Overview``), on a recorded session's transcript and the profile it was started
with, stored against the meeting (``meeting_overviews``) for the session's Overview tab. One
model call, so none of the coach run's machinery: no checkpoints, no events, no Max plan.

The desktop client asks for it when a session ends (``POST /v1/sessions/{id}/overview``). The
call is a background task here, because a thinking model can take a minute over a long
interview: the row says ``running`` until it is done, and the client polls. A row left
``running`` by a process that stopped has no task behind it, and the route shows it as
``interrupted`` so the client can ask again.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from typing import Any

from coach import prompts
from coach.llm import CoachModel, CoachModelError
from coach.runner import _retry_wait
from coach.schemas import Overview
from coach.transcript import Transcript

logger = logging.getLogger(__name__)

#: Seconds to wait before each retry of a failed overview call that a wait may fix (a rate
#: limit, a timeout). Fewer than a coach run's: somebody is looking at the tab.
RETRY_WAITS: tuple[float, ...] = (20.0, 45.0, 60.0)


class OverviewUnavailable(RuntimeError):
    """The coach has no model to write an overview with: no key for its provider."""


class OverviewJobs:
    """The overviews this process is writing, one task per meeting. One per app, on
    ``app.state.overviews``."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}

    def is_active(self, meeting_id: uuid.UUID) -> bool:
        task = self._tasks.get(meeting_id)
        return task is not None and not task.done()

    def model(self) -> CoachModel | None:
        # The coach's factory, so a test that scripts the coach's model scripts this too.
        return self.app.state.coach.model_factory(self.app.state.llm.current())

    def start(self, meeting_id: uuid.UUID, transcript: Transcript, profile: str) -> None:
        """Write the overview in the background. The caller has marked the row ``running``.

        Raises :class:`OverviewUnavailable` when there is no model.
        """
        if self.is_active(meeting_id):
            return
        model = self.model()
        if model is None:
            raise OverviewUnavailable(
                "overviews are not set up on this server: an administrator needs to add a key "
                "for the coach's provider"
            )
        task = asyncio.create_task(
            self._write(meeting_id, transcript, profile, model), name=f"overview-{meeting_id}"
        )
        self._tasks[meeting_id] = task
        task.add_done_callback(lambda _task, key=meeting_id: self._tasks.pop(key, None))

    async def _write(
        self, meeting_id: uuid.UUID, transcript: Transcript, profile: str, model: CoachModel
    ) -> None:
        control = self.app.state.control
        system, user = prompts.overview(transcript, profile)
        try:
            tries = 0
            while True:
                try:
                    reply = await model.json(
                        Overview, system=system, user=user, label="the overview"
                    )
                    break
                except CoachModelError as exc:
                    wait = _retry_wait(exc.code, exc.retryable, tries, RETRY_WAITS, forever=False)
                    if wait is None:
                        raise
                    tries += 1
                    logger.info(
                        "overview of %s failed (%s); retrying in %.0fs", meeting_id, exc, wait
                    )
                    await asyncio.sleep(wait)
            await control.put_meeting_overview(
                meeting_id, status="done", overview=reply.model_dump()
            )
        except asyncio.CancelledError:
            # A shutdown. The row stays `running`, which reads as interrupted from now on.
            raise
        except CoachModelError as exc:
            logger.warning("overview of %s failed: %s", meeting_id, exc)
            with contextlib.suppress(Exception):
                await control.put_meeting_overview(meeting_id, status="failed", error=str(exc))
        except Exception:
            logger.exception("overview of %s failed", meeting_id)
            with contextlib.suppress(Exception):
                await control.put_meeting_overview(
                    meeting_id, status="failed", error="the overview could not be written"
                )
        finally:
            with contextlib.suppress(Exception):
                await model.aclose()

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
