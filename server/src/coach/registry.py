"""The coach runs this server is working on, and who is watching them.

One per app, on ``app.state.coach``. It owns:

- the task running each active run, so a command reaches the right one and a shutdown can stop
  them all (they become ``interrupted``, and resume from their stored state later);
- the server-wide slots: runs share the event loop with live interviews, so only
  ``coach_max_concurrent`` of them do model work at once, and the rest wait their turn;
- the pacer, through which those runs send their model requests one at a time;
- the live subscribers, each a bounded queue, fed every event a run emits.

The store and the answer configuration are read through the app at the moment of use rather
than captured, because both are replaced while the server runs (the control plane in the
lifespan, the configuration by an admin).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Callable
from typing import Any

from coach.llm import CoachLlm, CoachModel, build_coach_model
from coach.pacer import Pacer
from coach.runner import Runner
from runtime import LlmRuntime
from store.control import CoachRunRow

logger = logging.getLogger(__name__)

#: Events a slow watcher may miss before it is dropped: the live view refetches the run
#: and catches up from the stored events when it reconnects.
SUBSCRIBER_QUEUE = 1000


class CoachUnavailable(RuntimeError):
    """The coach has no model to work with: no key for its provider."""


class CoachRegistry:
    def __init__(self, app: Any) -> None:
        self.app = app
        self._runners: dict[uuid.UUID, Runner] = {}
        self._subscribers: dict[uuid.UUID, set[asyncio.Queue]] = {}
        self._slots: asyncio.Semaphore | None = None
        self._slot_size = 0
        #: Swapped by tests for a scripted model.
        self.model_factory: Callable[[LlmRuntime], CoachModel | None] = build_coach_model
        #: Every run's model requests, one at a time (see `coach/pacer.py`).
        self.pacer = Pacer(lambda: self.llm.current().settings.coach_call_gap_s)

    # ------------------------------------------------------------------ what it reads

    @property
    def control(self):
        return self.app.state.control

    @property
    def llm(self):
        return self.app.state.llm

    @property
    def settings(self):
        return self.app.state.settings

    # ------------------------------------------------------------------ runs

    def is_active(self, run_id: uuid.UUID) -> bool:
        runner = self._runners.get(run_id)
        return runner is not None and runner.task is not None and not runner.task.done()

    def active_for(self, user_id: uuid.UUID) -> uuid.UUID | None:
        for run_id, runner in self._runners.items():
            if runner.user_id == user_id and self.is_active(run_id):
                return run_id
        return None

    def start(self, row: CoachRunRow) -> None:
        """Start (or resume) a run. Raises :class:`CoachUnavailable` with no model."""
        if self.is_active(row.id):
            return
        model = self.model_factory(self.llm.current())
        if model is None:
            raise CoachUnavailable(
                "the Interview Coach has no model: an administrator needs to add a key for "
                "its provider"
            )
        if isinstance(model, CoachLlm):
            model.pacer = self.pacer
        runner = Runner(self, row, model)
        self._runners[row.id] = runner
        runner.task = asyncio.create_task(runner.main(), name=f"coach-{row.id}")
        runner.task.add_done_callback(lambda task, run_id=row.id: self._finished(run_id, task))

    def _finished(self, run_id: uuid.UUID, task: asyncio.Task) -> None:
        self._runners.pop(run_id, None)
        if not task.cancelled() and task.exception() is not None:
            logger.error("coach run %s ended with %r", run_id, task.exception())

    async def command(self, run_id: uuid.UUID, msg: dict) -> None:
        """Hand a user's command to the run. Raises ``LookupError`` when the run is not active
        and ``ValueError`` when it cannot take this command now."""
        runner = self._runners.get(run_id)
        if runner is None or not self.is_active(run_id):
            raise LookupError("this run is not running; resume it first")
        await runner.command(msg)

    def runner(self, run_id: uuid.UUID) -> Runner | None:
        return self._runners.get(run_id)

    async def shutdown(self) -> None:
        runners = list(self._runners.values())
        for runner in runners:
            if runner.task is not None:
                runner.task.cancel()
        for runner in runners:
            if runner.task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await runner.task
        for queues in self._subscribers.values():
            for queue in queues:
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(None)

    # ------------------------------------------------------------------ slots

    def _semaphore(self) -> asyncio.Semaphore:
        size = self.llm.current().settings.coach_max_concurrent
        if self._slots is None or size != self._slot_size:
            # A changed size applies to runs that start work from now on; a run holding a slot
            # of the old semaphore releases it there.
            self._slots = asyncio.Semaphore(size)
            self._slot_size = size
        return self._slots

    def slot_free(self) -> bool:
        return not self._semaphore().locked()

    def slot(self) -> asyncio.Semaphore:
        return self._semaphore()

    # ------------------------------------------------------------------ watching

    def subscribe(self, run_id: uuid.UUID) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE)
        self._subscribers.setdefault(run_id, set()).add(queue)
        return queue

    def unsubscribe(self, run_id: uuid.UUID, queue: asyncio.Queue) -> None:
        queues = self._subscribers.get(run_id)
        if queues is not None:
            queues.discard(queue)
            if not queues:
                del self._subscribers[run_id]

    def publish(self, run_id: uuid.UUID, event: dict) -> None:
        for queue in list(self._subscribers.get(run_id, ())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # This watcher has fallen too far behind. Ending its stream makes it
                # reconnect and catch up from the stored events, which is better than
                # silently missing some.
                self.unsubscribe(run_id, queue)
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                queue.put_nowait(None)
