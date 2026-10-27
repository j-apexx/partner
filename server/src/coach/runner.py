"""One Interview Coach run, start to finish, as a state machine that survives a restart.

The phases, in order (``phase`` on the run):

=============  ============================================================================
``intake``     Group the transcript into exchanges (question, answer, reaction).
``exchanges``  Checkpoint: the user confirms or corrects the grouping.
``overview``   One read of the whole interview.
``grading``    Grade each of the candidate's real answers; the reaction is evidence.
``review``     Checkpoint: the user can override a grade or add a note.
``replay``     Replay each question through the live answer stages under the prompt set.
``scoring``    Grade each replayed answer against the rubric and the real one.
``improve``    Rewrite the set's contracts and verify each rewrite, up to ``coach_max_rounds``.
``approve``    Checkpoint: the user applies the best verified rewrite, edits it, or rejects it.
``done``
=============  ============================================================================

Everything a phase produces is written into the run's ``state`` as soon as it exists, and every
phase starts by looking at what is already there. So resuming an interrupted run is just running
it again: finished work is skipped, half-finished work is finished. That is also why no phase
keeps anything important in a local variable across an ``await`` that could be the last one.

Why rewrite at the end rather than after each question: an edit made from one exchange overfits
it, and every later grade would then be against a moving baseline. At the end the rewriter sees
the patterns across every question, and verification compares two fixed prompt sets. See
``gate.py`` for what "verified" means.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from statistics import mean
from typing import TYPE_CHECKING, Any

from coach import prompts
from coach.gate import QuestionResult, decide, looks_like_markdown, score
from coach.llm import CoachModel, CoachModelError, Usage
from coach.replay import replay_ask
from coach.schemas import Exchanges, HumanGrade, Overview, PairJudgment, Rewrite, SessionGrade
from coach.transcript import (
    Transcript,
    candidate_exchanges,
    fill_gaps,
    locate,
    most_important,
    parse,
    text_of,
    validate_exchanges,
)
from session import PromptContracts
from store.control import CoachEventRow, CoachRunRow
from store.models import PROMPT_SET_CONTRACT_MAX

if TYPE_CHECKING:
    from coach.registry import CoachRegistry

logger = logging.getLogger(__name__)

#: Questions a run will work on. A long interview is graded whole, but replaying and verifying
#: more than this many questions costs more than the extra ones teach.
MAX_EXCHANGES = 24
#: Questions from this set's earlier runs re-verified with every rewrite.
REGRESSION_QUESTIONS = 10
#: Replays per question per prompt set in a verification.
SAMPLES = 2
#: How often a long model reply reports progress, in characters.
PROGRESS_EVERY = 600
#: Seconds to wait before each retry of a replay the provider failed (a rate limit, a timeout,
#: an outage). The coach is a background job: waiting a minute beats grading an answer that
#: never came, and an answer that never came says nothing about the prompts.
REPLAY_RETRY_WAITS: tuple[float, ...] = (15.0, 45.0, 60.0, 60.0, 60.0, 120.0, 120.0)
#: Seconds to wait before each retry of a coach step whose model call failed. Rate limits on
#: free-tier keys lift within a minute, so a run waits them out rather than stopping for a
#: resume. For the failures in `KEEP_TRYING` the last wait repeats for as long as it takes;
#: anything else a wait might fix (a reply that was not valid JSON) gets these tries only.
#: A quota spent for the day on every key, or a bad setting, stops the run at once.
STEP_RETRY_WAITS: tuple[float, ...] = (60.0, 60.0, 60.0, 60.0, 60.0, 120.0)
#: Provider failures that always lift by themselves: the run never stops over them.
KEEP_TRYING = frozenset(
    {
        "answer_rate_limited",
        "answer_quota",
        "answer_timeout",
        "answer_stalled",
        "answer_upstream",
        "answer_unavailable",
        "answer_failed",
        "timeout",
    }
)
#: Replay failures that are the provider's, not the prompt set's.
PROVIDER_FAULTS = frozenset(
    {
        "answer_rate_limited",
        "answer_quota",
        "answer_timeout",
        "answer_stalled",
        "answer_upstream",
        "answer_unavailable",
        "answer_failed",
        "answer_auth",
    }
)


def _retry_wait(
    code: str,
    retryable: bool,
    tries: int,
    waits: tuple[float, ...],
    *,
    forever: bool | None = None,
) -> float | None:
    """Seconds to wait before try number ``tries + 1``, or ``None`` to give up."""
    if not retryable:
        return None
    if tries < len(waits):
        return waits[tries]
    if forever if forever is not None else code in KEEP_TRYING:
        return waits[-1] if waits else 60.0
    return None


def _has_failed_judgments(round_: dict) -> bool:
    return any("error" in p for pairs in round_.get("judgments", {}).values() for p in pairs)


class RunStopped(Exception):
    """The user cancelled the run."""


class RunError(RuntimeError):
    """The run cannot continue. The message is shown to the user."""


class Runner:
    def __init__(self, registry: CoachRegistry, row: CoachRunRow, model: CoachModel) -> None:
        self.registry = registry
        self.row = row
        self.id = row.id
        self.user_id = row.user_id
        self.model = model
        model.usage = Usage.from_json(row.usage)
        self.state: dict[str, Any] = copy.deepcopy(row.state) or {}
        self.status = row.status
        self.phase = row.phase
        self.transcript: Transcript = parse(row.transcript)
        self.seq = 0
        self._save_lock = asyncio.Lock()
        self._resume = asyncio.Event()
        self._resume.set()
        self._cancel_requested = False
        #: The checkpoint being waited at: its name, the command types that answer it, and the
        #: future the answer goes into.
        self._waiting: tuple[str, frozenset[str], asyncio.Future] | None = None
        self.task: asyncio.Task | None = None

    # ------------------------------------------------------------------ the run

    async def main(self) -> None:
        self.seq = await self._last_seq()
        final = "completed"
        error: str | None = None
        try:
            async with self._work():
                await self._intake()
            await self._confirm_exchanges()
            async with self._work():
                await self._overview()
                await self._grade_candidate()
            await self._review()
            async with self._work():
                await self._replay_baseline()
                await self._grade_session()
                await self._improve()
            await self._approve()
        except RunStopped:
            final = "cancelled"
        except asyncio.CancelledError:
            # The server is stopping (or the user cancelled, which `cancel` flags). Either way
            # nothing else may be awaited for long, and the run must not look finished.
            final = "cancelled" if self._cancel_requested else "interrupted"
            await self._close(final, None, shielded=True)
            raise
        except (RunError, CoachModelError) as exc:
            final, error = "failed", str(exc)
        except Exception as exc:
            logger.exception("coach run %s failed", self.id)
            final, error = "failed", f"internal error: {type(exc).__name__}"
        finally:
            with contextlib.suppress(Exception):
                await self.model.aclose()
        await self._close(final, error)

    async def _close(self, status: str, error: str | None, *, shielded: bool = False) -> None:
        self.state["summary"] = self._summary()
        self.status = status
        self.phase = "done" if status == "completed" else self.phase

        async def write() -> None:
            await self._save(finished=status != "interrupted", error=error)
            await self.emit(
                "status",
                {
                    "status": status,
                    "phase": self.phase,
                    "error": error,
                    "summary": self.state["summary"],
                },
            )

        if shielded:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(write()), timeout=3.0)
        else:
            await write()

    # ------------------------------------------------------------------ phases

    async def _intake(self) -> None:
        if "exchanges" in self.state:
            return
        await self._phase("intake")
        await self.log("Reading the transcript and finding the questions.")
        proposed: list[dict] = []
        try:
            system, user = prompts.segment(self.transcript)
            reply = await self._ask(Exchanges, system, user, "finding the questions")
            proposed = validate_exchanges(
                self.transcript, [e.model_dump() for e in reply.exchanges]
            )
        except CoachModelError as exc:
            await self.log(f"Could not group the questions with the model ({exc}); using turns.")
        if not proposed:
            proposed = validate_exchanges(self.transcript, candidate_exchanges(self.transcript))
            for exchange in proposed:
                exchange.setdefault("kind", "other")
                exchange.setdefault("topic", "")
                exchange.setdefault(
                    "question", text_of(self.transcript, exchange["question_turns"])[:200]
                )
        else:
            proposed, added = fill_gaps(self.transcript, proposed)
            if added:
                await self.log(
                    f"Added {added} answered follow-up{'s' if added != 1 else ''} the first pass "
                    "left out."
                )
        if not proposed:
            raise RunError("the transcript has no question the candidate answered")
        if len(proposed) > MAX_EXCHANGES:
            await self.log(
                f"The interview has {len(proposed)} questions; the coach works on the "
                f"{MAX_EXCHANGES} that matter most (logistics and small talk go first)."
            )
            proposed = most_important(self.transcript, proposed, MAX_EXCHANGES)
        self._set_exchanges(proposed)
        await self._save()
        await self.emit("exchanges", {"exchanges": self._exchange_shapes()})

    async def _confirm_exchanges(self) -> None:
        if self.state.get("exchanges_confirmed"):
            return
        if not self.row.options.get("auto_run"):
            reply = await self._wait("exchanges", {"confirm_exchanges"})
            edited = reply.get("exchanges")
            if isinstance(edited, list):
                kept = validate_exchanges(
                    self.transcript, [dict(e) for e in edited if isinstance(e, dict)]
                )
                if not kept:
                    raise RunError("no usable question was left after the edit")
                dropped = len([e for e in edited if isinstance(e, dict)]) - len(kept)
                if dropped > 0:
                    await self.log(
                        f"{dropped} of your edited questions could not be used (an answer has to "
                        "come after its question, and no turn can be in two questions); the "
                        "others are kept."
                    )
                self._set_exchanges(kept[:MAX_EXCHANGES])
                await self.emit("exchanges", {"exchanges": self._exchange_shapes()})
        self.state["exchanges_confirmed"] = True
        await self._save()

    async def _overview(self) -> None:
        if "overview" in self.state:
            return
        await self._phase("overview")
        await self.log("Reading the whole interview.")
        system, user = prompts.overview(self.transcript, self.row.profile_content)
        reply = await self._ask(Overview, system, user, "the overview")
        self.state["overview"] = reply.model_dump()
        await self._save()
        await self.emit("overview", {"overview": self.state["overview"]})

    async def _grade_candidate(self) -> None:
        todo = [e for e in self.state["exchanges"] if "human" not in e]
        if not todo:
            return
        await self._phase("grading")
        await self.log(f"Grading your {len(todo)} answers.")

        async def one(exchange: dict) -> None:
            await self._pause_point()
            note = (exchange.get("override") or {}).get("note")
            system, user = prompts.human_grade(
                self.transcript, self.row.profile_content, exchange, note
            )
            reply = await self._ask(
                HumanGrade, system, user, f"grading answer {exchange['idx'] + 1}"
            )
            grade = reply.model_dump()
            grade["highlights"] = self._place_highlights(exchange, grade["highlights"])
            if reply.reaction.evidence and exchange.get("reaction_turn") is not None:
                turn = self.transcript.turns[exchange["reaction_turn"]]
                found = locate(
                    self.transcript.text, reply.reaction.evidence, within=(turn.start, turn.end)
                )
                grade["reaction"]["span"] = list(found) if found else None
            exchange["human"] = grade
            await self._save()
            await self.emit("human_grade", {"idx": exchange["idx"], "grade": grade})

        await self._each(todo, one)

    async def _review(self) -> None:
        if self.state.get("review_done") or self.row.options.get("auto_run"):
            self.state["review_done"] = True
            return
        await self._wait("review", {"review_done"})
        self.state["review_done"] = True
        await self._save()

    async def _replay_baseline(self) -> None:
        todo = [e for e in self.state["exchanges"] if not e.get("replays", {}).get("baseline")]
        if not todo:
            return
        await self._phase("replay")
        await self.log(
            f"Replaying {len(todo)} questions through your prompt set '{self.row.prompt_set_tag}', "
            "the way a live session would answer them."
        )
        contracts = self._baseline_contracts()

        async def one(exchange: dict) -> None:
            await self._pause_point()
            replay = await self._replay(
                key=self._key(exchange),
                variant="baseline",
                sample=0,
                contracts=contracts,
                profile=self.row.profile_content,
                context=self._context(exchange),
            )
            exchange.setdefault("replays", {})["baseline"] = [replay]
            await self._save()

        await self._each(todo, one)

    async def _grade_session(self) -> None:
        # A question whose replay failed is left for a resume: there is nothing to grade.
        todo = [
            e
            for e in self.state["exchanges"]
            if "session" not in e and e.get("replays", {}).get("baseline")
        ]
        if not todo:
            return
        await self._phase("scoring")
        await self.log("Grading what the session would have said.")

        async def one(exchange: dict) -> None:
            await self._pause_point()
            replay = exchange["replays"]["baseline"][0]
            system, user = prompts.session_grade(
                self.transcript, self.row.profile_content, exchange, replay, exchange.get("human")
            )
            reply = await self._ask(
                SessionGrade, system, user, f"grading the session's answer {exchange['idx'] + 1}"
            )
            exchange["session"] = reply.model_dump()
            await self._save()
            await self.emit("session_grade", {"idx": exchange["idx"], "grade": exchange["session"]})

        await self._each(todo, one)

    async def _improve(self) -> None:
        if self.state.get("improve_done"):
            return
        await self._phase("improve")
        rounds: list[dict] = self.state.setdefault("rounds", [])
        await self._regression_items()
        settings = self.registry.llm.current().settings
        for round_ in rounds:
            if round_.get("status") in ("verified", "failed") and _has_failed_judgments(round_):
                # Gated, by an older version, on the judgments that got through. Judge the rest
                # and gate it again.
                await self.log(f"Finishing round {round_['n']}'s comparisons that failed before.")
                round_["status"] = "verifying"
                round_.pop("gate", None)
                await self._verify(round_)
        while not any((r.get("gate") or {}).get("passed") for r in rounds):
            if len([r for r in rounds if r.get("source") == "coach"]) >= settings.coach_max_rounds:
                break
            current = rounds[-1] if rounds else None
            if current is None or current.get("status") in ("verified", "failed", "lint_failed"):
                current = await self._rewrite(len(rounds) + 1)
                rounds.append(current)
                await self._save()
                await self.emit("round", {"round": self._round_shape(current)})
            if current["status"] == "lint_failed":
                continue
            await self._verify(current)
        best = self._best_round()
        if best is None or not best["gate"]["passed"]:
            await self.log(
                "No rewrite beat your current prompts on the replays, so nothing will be changed. "
                "Your answers' grades and the session's are still worth reading."
            )
        self.state["improve_done"] = True
        await self._save()

    async def _approve(self) -> None:
        while True:
            best = self._best_round()
            if best is None or not best["gate"]["passed"] or self.state.get("decision"):
                return
            reply = await self._wait("approve", {"approve", "reject"})
            if reply["type"] == "reject":
                self.state["decision"] = "rejected"
                await self._save()
                await self.log("Rejected. Your prompt set is unchanged.")
                return
            chosen = self._round(reply.get("round")) or best
            answer = reply.get("answer_contract")
            quick = reply.get("quick_contract")
            edited = (
                isinstance(answer, str) and answer.strip() != chosen["answer_contract"].strip()
            ) or (isinstance(quick, str) and quick.strip() != chosen["quick_contract"].strip())
            if edited:
                async with self._work():
                    chosen = await self._verify_edit(chosen, answer, quick)
                if not chosen["gate"]["passed"]:
                    await self.log(
                        "Your edit did not pass verification, so it was not applied: "
                        + "; ".join(chosen["gate"]["reasons"])
                    )
                    continue
            elif not (chosen.get("gate") or {}).get("passed"):
                await self.emit("problem", {"message": "that rewrite did not pass verification"})
                continue
            if await self._apply(chosen, force=bool(reply.get("force"))):
                return

    # ------------------------------------------------------------------ rewrite and verify

    async def _rewrite(self, n: int) -> dict:
        await self._pause_point()
        await self.log(f"Rewriting your prompts (round {n}).")
        base_answer, base_quick = (
            self.row.baseline_answer_contract,
            self.row.baseline_quick_contract,
        )
        previous = self.state["rounds"][-1] if self.state["rounds"] else None
        settings = self.registry.llm.current().settings
        system, user = prompts.rewrite(
            answer_contract=base_answer,
            quick_contract=base_quick,
            brief=settings.answer_brief,
            findings=self._findings(),
            notes=[n["text"] for n in self.state.get("notes", [])],
            feedback=self._feedback(previous) if previous else None,
            keep_verdict=_has_verdict(base_quick),
        )
        # Not streamed: the rewriter is shown the server's brief, which users do not see.
        reply = await self._ask(Rewrite, system, user, f"rewriting (round {n})", stream=False)
        round_ = {
            "n": n,
            "source": "coach",
            "answer_contract": reply.answer_contract.strip(),
            "quick_contract": reply.quick_contract.strip(),
            "changelog": [c.model_dump() for c in reply.changelog],
            "profile_suggestions": [p.model_dump() for p in reply.profile_suggestions],
            "replays": {},
            "judgments": {},
            "gate": None,
        }
        problems = self._lint(round_)
        round_["lint"] = problems
        round_["status"] = "lint_failed" if problems else "verifying"
        if problems:
            await self.log("That rewrite was refused before testing: " + "; ".join(problems))
        return round_

    async def _verify(self, round_: dict) -> None:
        items = self._items()
        await self.log(
            f"Verifying round {round_['n']}: replaying {len(items)} questions under the old and "
            "the new prompts, and comparing the answers blind."
        )
        await self._baseline_samples(items)
        contracts = PromptContracts(
            answer=round_["answer_contract"], quick=round_["quick_contract"]
        )
        replays: dict = round_.setdefault("replays", {})
        judgments: dict = round_.setdefault("judgments", {})

        async def one(item: dict) -> None:
            key = item["key"]
            samples = replays.setdefault(key, [])
            while len(samples) < SAMPLES:
                await self._pause_point()
                samples.append(
                    await self._replay(
                        key=key,
                        variant=f"round{round_['n']}",
                        sample=len(samples),
                        contracts=contracts,
                        profile=item["profile"],
                        context=item["context"],
                    )
                )
                await self._save()
            pairs = judgments.setdefault(key, [])
            # Runs from before failed judgments were left undone stored them as errors. Pairs
            # line up with samples by index, so everything from the first one is judged again.
            failed = next((i for i, p in enumerate(pairs) if "error" in p), None)
            if failed is not None:
                del pairs[failed:]
            baseline = self.state["verify_baseline"][key]
            while len(pairs) < SAMPLES:
                await self._pause_point()
                i = len(pairs)
                pairs.append(
                    await self._judge(
                        item, candidate=samples[i], baseline=baseline[i], candidate_first=i % 2 == 0
                    )
                )
                await self._save()
                await self.emit(
                    "judgment", {"round": round_["n"], "key": key, "pair": i, "judgment": pairs[-1]}
                )

        await self._each(items, one)
        if any(len(judgments.get(item["key"], [])) < SAMPLES for item in items):
            # `_each` stops the run when a step fails, so this is a guard, not a path.
            raise RunError("some comparisons were not finished; resume the run to finish them")
        # Failed means no answer came. A replay can carry an error and still have answered:
        # the answer proper was slow, the fallback started alongside it and was refused, and
        # the answer proper then arrived and was the one shown.
        failures = sum(1 for k in replays for r in replays[k] if not _spoken(r))
        total = sum(len(v) for v in replays.values()) or 1
        if failures / total > 0.5:
            raise RunError(
                "most replays failed, so the answer provider looks unavailable; "
                "resume the run later"
            )
        result = decide([self._question_result(item, round_) for item in items])
        round_["gate"] = result.to_json()
        round_["status"] = "verified" if result.passed else "failed"
        await self._save()
        await self.emit("gate", {"round": round_["n"], "gate": round_["gate"]})
        metrics = result.metrics
        if result.passed:
            await self.log(
                f"Round {round_['n']} passed: won {metrics['wins']} of {metrics['decided']} "
                f"comparisons, mean score {metrics['mean_gain']:+.2f}."
            )
        else:
            await self.log(f"Round {round_['n']} did not pass: " + "; ".join(result.reasons))

    async def _verify_edit(self, chosen: dict, answer: str | None, quick: str | None) -> dict:
        rounds = self.state["rounds"]
        round_ = {
            "n": len(rounds) + 1,
            "source": "user",
            "based_on": chosen["n"],
            "answer_contract": (
                answer if isinstance(answer, str) else chosen["answer_contract"]
            ).strip(),
            "quick_contract": (
                quick if isinstance(quick, str) else chosen["quick_contract"]
            ).strip(),
            "changelog": chosen.get("changelog", []),
            "profile_suggestions": chosen.get("profile_suggestions", []),
            "replays": {},
            "judgments": {},
            "gate": None,
        }
        round_["lint"] = self._lint(round_, edited=True)
        rounds.append(round_)
        await self.emit("round", {"round": self._round_shape(round_)})
        if round_["lint"]:
            round_["status"] = "lint_failed"
            round_["gate"] = {"passed": False, "reasons": round_["lint"], "metrics": {}}
            await self._save()
            return round_
        round_["status"] = "verifying"
        await self._phase("approve")
        await self._verify(round_)
        return round_

    async def _apply(self, round_: dict, *, force: bool) -> bool:
        control = self.registry.control
        if self.row.prompt_set_id is None:
            raise RunError("the prompt set this run tuned has been deleted")
        current = await control.get_prompt_set(self.row.prompt_set_id, owner_id=self.user_id)
        if current is None:
            raise RunError("the prompt set this run tuned has been deleted")
        changed = (
            current.answer_contract != self.row.baseline_answer_contract
            or current.quick_contract != self.row.baseline_quick_contract
        )
        if changed and not force:
            await self.emit(
                "conflict",
                {
                    "message": "the prompt set was edited after this run started; applying will "
                    "replace those edits"
                },
            )
            return False
        row = await control.update_prompt_set(
            self.row.prompt_set_id,
            owner_id=self.user_id,
            answer_contract=round_["answer_contract"],
            quick_contract=round_["quick_contract"],
            source="coach",
            coach_run_id=self.id,
        )
        if row is None:
            raise RunError("the prompt set this run tuned has been deleted")
        self.state["decision"] = "applied"
        self.state["applied_round"] = round_["n"]
        await self._save(applied_version_id=row.version_id)
        await self.emit(
            "applied",
            {"round": round_["n"], "version_id": str(row.version_id) if row.version_id else None},
        )
        await self.log(f"Applied round {round_['n']} to '{row.tag}'. The old version is kept.")
        return True

    # ------------------------------------------------------------------ verification pieces

    def _items(self) -> list[dict]:
        items = [
            {
                "key": self._key(e),
                "split": e.get("split", "train"),
                "profile": self.row.profile_content,
                "context": self._context(e),
                "question": text_of(self.transcript, e["question_turns"]),
            }
            for e in self.state["exchanges"]
        ]
        return items + [dict(item, split="regression") for item in self.state.get("regression", [])]

    async def _regression_items(self) -> None:
        if "regression" in self.state or self.row.prompt_set_id is None:
            self.state.setdefault("regression", [])
            return
        items: list[dict] = []
        try:
            runs = await self.registry.control.list_finished_coach_runs_for_set(
                self.row.prompt_set_id, owner_id=self.user_id, limit=5
            )
        except Exception:
            logger.exception("coach run %s: could not read earlier runs", self.id)
            runs = []
        for run in runs:
            if run.id == self.id:
                continue
            try:
                transcript = parse(run.transcript)
            except ValueError:
                continue
            for exchange in run.state.get("exchanges", []):
                if len(items) >= REGRESSION_QUESTIONS:
                    break
                items.append(
                    {
                        "key": f"r{str(run.id)[:6]}-{exchange['idx'] + 1}",
                        "profile": run.profile_content,
                        "context": transcript.render(max(exchange["question_turns"])),
                        "question": text_of(transcript, exchange["question_turns"]),
                        "from_run": str(run.id),
                    }
                )
        self.state["regression"] = items
        if items:
            await self.log(
                f"Also re-checking {len(items)} questions from earlier runs on this set, so a new "
                "rewrite cannot undo an earlier gain."
            )
        await self._save()

    async def _baseline_samples(self, items: list[dict]) -> None:
        baseline: dict = self.state.setdefault("verify_baseline", {})
        contracts = self._baseline_contracts()
        for exchange in self.state["exchanges"]:
            first = exchange.get("replays", {}).get("baseline", [])
            if first and self._key(exchange) not in baseline:
                baseline[self._key(exchange)] = [first[0]]

        async def one(item: dict) -> None:
            samples = baseline.setdefault(item["key"], [])
            while len(samples) < SAMPLES:
                await self._pause_point()
                samples.append(
                    await self._replay(
                        key=item["key"],
                        variant="baseline",
                        sample=len(samples),
                        contracts=contracts,
                        profile=item["profile"],
                        context=item["context"],
                    )
                )
                await self._save()

        await self._each([i for i in items if len(baseline.get(i["key"], [])) < SAMPLES], one)

    async def _judge(
        self, item: dict, *, candidate: dict, baseline: dict, candidate_first: bool
    ) -> dict:
        """One blind comparison. Which side the candidate is on alternates between pairs."""
        a, b = (candidate, baseline) if candidate_first else (baseline, candidate)
        empty_a, empty_b = not _spoken(a), not _spoken(b)
        if empty_a or empty_b:
            # A replay that produced nothing loses; two that did are a tie.
            winner = "tie" if empty_a and empty_b else ("B" if empty_a else "A")
            judgment = PairJudgment(
                winner=winner,
                a=1 if empty_a else 5,
                b=1 if empty_b else 5,
                a_verdict_right=None,
                b_verdict_right=None,
                reason="one answer was empty",
            )
        else:
            system, user = prompts.judge(
                profile=item["profile"],
                context=item["context"],
                question=item["question"],
                a=a,
                b=b,
            )
            # A failure is not recorded: it propagates, the pair is left undone, and a resume
            # judges it. A gate decided on the judgments that happened to get through is not a
            # verdict on the rewrite.
            judgment = await self._ask(
                PairJudgment, system, user, f"comparing answers to {item['key']}", stream=False
            )
        side = {
            "A": "candidate" if candidate_first else "baseline",
            "B": "baseline" if candidate_first else "candidate",
            "tie": "tie",
        }
        cand_score, base_score = (
            (judgment.a, judgment.b) if candidate_first else (judgment.b, judgment.a)
        )
        cand_right, base_right = (
            (judgment.a_verdict_right, judgment.b_verdict_right)
            if candidate_first
            else (judgment.b_verdict_right, judgment.a_verdict_right)
        )
        return {
            "winner": side[judgment.winner],
            "candidate_score": cand_score,
            "baseline_score": base_score,
            "candidate_verdict_right": cand_right,
            "baseline_verdict_right": base_right,
            "reason": judgment.reason,
            "candidate_first": candidate_first,
        }

    def _question_result(self, item: dict, round_: dict) -> QuestionResult:
        key = item["key"]
        pairs = [p for p in round_["judgments"].get(key, []) if "error" not in p]
        cand = round_["replays"].get(key, [])
        base = self.state["verify_baseline"].get(key, [])
        return QuestionResult(
            key=key,
            split=item["split"],
            baseline_scores=[p["baseline_score"] for p in pairs],
            candidate_scores=[p["candidate_score"] for p in pairs],
            winners=[p["winner"] for p in pairs],
            baseline_verdict_parsed=[r.get("verdict") is not None for r in base[:SAMPLES]],
            candidate_verdict_parsed=[r.get("verdict") is not None for r in cand],
            baseline_verdict_right=[p["baseline_verdict_right"] for p in pairs],
            candidate_verdict_right=[p["candidate_verdict_right"] for p in pairs],
            baseline_markdown=[looks_like_markdown(_spoken(r)) for r in base[:SAMPLES]],
            candidate_markdown=[looks_like_markdown(_spoken(r)) for r in cand],
        )

    def _lint(self, round_: dict, *, edited: bool = False) -> list[str]:
        """Deterministic checks a rewrite must pass before it is worth replaying."""
        problems: list[str] = []
        answer, quick = round_["answer_contract"], round_["quick_contract"]
        for name, text in (("answer prompt", answer), ("pre-answer prompt", quick)):
            if not text.strip():
                problems.append(f"the {name} is empty")
            elif len(text) > PROMPT_SET_CONTRACT_MAX:
                problems.append(f"the {name} is longer than {PROMPT_SET_CONTRACT_MAX} characters")
        if (
            answer.strip() == self.row.baseline_answer_contract.strip()
            and quick.strip() == self.row.baseline_quick_contract.strip()
        ):
            problems.append("nothing was changed")
        if _has_verdict(self.row.baseline_quick_contract) and not _has_verdict(quick):
            problems.append(
                "the pre-answer prompt no longer asks for the COMPLETE/MORE verdict line"
            )
        if edited:
            return problems
        brief = self.registry.llm.current().settings.answer_brief
        for name, text in (("answer prompt", answer), ("pre-answer prompt", quick)):
            if brief and _shared_run(text, brief) >= 120:
                problems.append(f"the {name} repeats the server's brief")
            if _shared_run(text, self.transcript.text) >= 60:
                problems.append(f"the {name} copies text from this interview")
            if _shared_run(text, self.row.profile_content) >= 60:
                problems.append(f"the {name} copies text from the profile")
        return problems

    # ------------------------------------------------------------------ text for the rewriter

    def _findings(self) -> str:
        blocks: list[str] = []
        for e in self.state["exchanges"]:
            if e.get("split") != "train" or "session" not in e:
                continue
            session, human = e["session"], e.get("human") or {}
            replay = e["replays"]["baseline"][0]
            lines = [
                f"Exchange {e['idx'] + 1} ({e.get('kind', 'other')}: {e.get('topic', '')})",
                f"Question: {text_of(self.transcript, e['question_turns'])[:800]}",
                f"Session's suggested answer, scored {session['overall']:.1f}/10 "
                f"(versus what the candidate said: {session['versus_candidate']}):",
                _clip(_spoken(replay), 1500),
                f"Problems: {', '.join(session['failure_tags']) or 'none tagged'}",
            ]
            if session.get("invented_facts"):
                lines.append(
                    "Invented about the candidate: " + "; ".join(session["invented_facts"])
                )
            lines.append(f"Grader's notes: {session.get('notes', '')}")
            lines.append(f"A strong senior answer: {_clip(session.get('senior_answer', ''), 1200)}")
            if human:
                reaction = human.get("reaction", {})
                lines.append(
                    f"The candidate's own answer scored {human.get('overall', 0):.1f}/10; "
                    f"interviewer's reaction: {reaction.get('signal', 'none')} -- "
                    f"{reaction.get('reading', '')}"
                )
            override = e.get("override") or {}
            if override.get("note"):
                lines.append(f"The candidate's note on this exchange: {override['note']}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks) or "(no findings)"

    def _feedback(self, previous: dict) -> str:
        if previous.get("status") == "lint_failed":
            return "It was refused before testing: " + "; ".join(previous.get("lint", []))
        gate = previous.get("gate") or {}
        lines = ["Why it failed: " + "; ".join(gate.get("reasons", []))]
        train = {self._key(e) for e in self.state["exchanges"] if e.get("split") == "train"}
        for key, pairs in previous.get("judgments", {}).items():
            # Only the questions the rewriter was shown: telling it why it lost held-out
            # questions would be showing it the held-out questions.
            if key not in train:
                continue
            for pair in pairs:
                if pair["winner"] == "baseline":
                    lines.append(f"- {key}: the old prompts won. {pair['reason']}")
        lines.append(
            "Your previous answer contract was:\n"
            + _clip(previous.get("answer_contract", ""), 3000)
        )
        lines.append(
            "Your previous pre-answer contract was:\n"
            + _clip(previous.get("quick_contract", ""), 2000)
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------ commands

    async def command(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "note":
            text = str(msg.get("text") or "").strip()[:2000]
            if not text:
                return
            note = {"text": text, "at": _now().isoformat()}
            self.state.setdefault("notes", []).append(note)
            await self._save()
            await self.emit("note", note)
            return
        if kind == "override":
            idx = msg.get("idx")
            exchanges = self.state.get("exchanges", [])
            if not isinstance(idx, int) or not 0 <= idx < len(exchanges):
                raise ValueError("no exchange with that number")
            override = exchanges[idx].setdefault("override", {})
            if msg.get("overall") is not None:
                override["overall"] = max(1.0, min(10.0, float(msg["overall"])))
            if msg.get("note") is not None:
                override["note"] = str(msg["note"]).strip()[:2000]
            await self._save()
            await self.emit("override", {"idx": idx, "override": override})
            return
        if kind == "pause":
            if self._resume.is_set():
                self._resume.clear()
                await self._set_status("paused")
            return
        if kind == "resume":
            if not self._resume.is_set():
                self._resume.set()
                await self._set_status("waiting" if self._waiting else "running")
            return
        if kind == "cancel":
            self._cancel_requested = True
            if self.task is not None:
                self.task.cancel()
            return
        if self._waiting is not None and kind in self._waiting[1]:
            future = self._waiting[2]
            if not future.done():
                future.set_result(msg)
            return
        raise ValueError(f"the run is not waiting for {kind!r}")

    # ------------------------------------------------------------------ plumbing

    async def _wait(self, name: str, accepts: set[str]) -> dict:
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiting = (name, frozenset(accepts), future)
        await self._phase(name, status="waiting")
        await self.emit("checkpoint", {"name": name})
        try:
            return await future
        finally:
            self._waiting = None
            await self._set_status("running")

    @contextlib.asynccontextmanager
    async def _work(self):
        """Hold one of the server's coach slots while doing model work."""
        if self.registry.slot_free():
            async with self.registry.slot():
                yield
            return
        await self._set_status("queued")
        async with self.registry.slot():
            await self._set_status("running")
            yield

    async def _pause_point(self) -> None:
        if self._cancel_requested:
            raise RunStopped
        await self._resume.wait()

    async def _each(self, items: list, fn: Callable[[Any], Awaitable[None]]) -> None:
        """Run ``fn`` over ``items``, a few at a time.

        A failed item is left undone and, once the items already started have finished, the
        run stops so a resume can finish it. It is not skipped: a phase that moved on would
        grade, rewrite or gate on whatever happened to get through -- which, on a day the
        provider's quota runs out, is a fraction of the interview.
        """
        if not items:
            return
        limit = asyncio.Semaphore(self.registry.llm.current().settings.coach_concurrency)
        failures: list[CoachModelError] = []

        async def guarded(item: Any) -> None:
            async with limit:
                try:
                    await fn(item)
                except CoachModelError as exc:
                    failures.append(exc)

        try:
            async with asyncio.TaskGroup() as group:
                for item in items:
                    group.create_task(guarded(item))
        except BaseExceptionGroup as group:
            raise group.exceptions[0] from None
        if failures:
            done = len(items) - len(failures)
            raise RunError(
                f"{len(failures)} of {len(items)} steps could not be finished ({failures[0]}). "
                f"Resume the run to finish them; the {done} finished are kept."
                if done
                else str(failures[0])
            )

    async def _ask(self, schema, system: str, user: str, label: str, *, stream: bool = True):
        await self._pause_point()
        received = 0
        last = 0

        async def progress(text: str) -> None:
            nonlocal received, last
            received += len(text)
            if received - last >= PROGRESS_EVERY:
                last = received
                await self.emit("progress", {"label": label, "chars": received}, persist=False)

        tries = 0
        while True:
            wait: float | None = None
            try:
                return await self.model.json(
                    schema,
                    system=system,
                    user=user,
                    label=label,
                    on_text=progress if stream else None,
                )
            except CoachModelError as exc:
                wait = _retry_wait(exc.code, exc.retryable, tries, STEP_RETRY_WAITS)
                if wait is None:
                    raise
                tries += 1
                await self.log(
                    f"The coach model failed on {label} ({exc}); retrying in {wait:.0f}s."
                )
            finally:
                await self.emit("usage", {"usage": self.model.usage.to_json()}, persist=False)
                # A switch to the fallback model and back, said where the user reads the run.
                notices = getattr(self.model, "notices", None)
                while notices:
                    await self.log(notices.pop(0))
            await asyncio.sleep(wait)
            await self._pause_point()
            received = last = 0

    async def _replay(
        self,
        *,
        key: str,
        variant: str,
        sample: int,
        contracts: PromptContracts,
        profile: str,
        context: str,
    ) -> dict:
        where = {"key": key, "variant": variant, "sample": sample}
        await self.emit("replay_start", where, persist=False)

        async def on_delta(stage: str, text: str) -> None:
            await self.emit("replay_delta", {**where, "stage": stage, "text": text}, persist=False)

        tries = 0
        while True:
            replay = await replay_ask(
                self.registry.llm,
                self.registry.settings,
                contracts=contracts,
                profile=profile,
                transcript=context,
                on_delta=on_delta,
            )
            # The answer proper is what failed to come: a pre-answer alone, when it said there
            # was more to say, is not what the session would have said.
            cut_short = not replay.primary.strip() and not replay.quick_only
            if not (cut_short and replay.error_code in PROVIDER_FAULTS):
                break
            # A spent quota or a refused key keeps to the listed tries: the session's own
            # failover is already behind this replay, so it may not lift today.
            code = replay.error_code or ""
            forever = code in KEEP_TRYING and code != "answer_quota"
            wait = _retry_wait(code, True, tries, REPLAY_RETRY_WAITS, forever=forever)
            tries += 1
            if wait is None:
                # Left undone rather than stored: an empty answer would be graded, or lose a
                # comparison, for the provider's failure. A resume tries it again.
                raise CoachModelError("replay_failed", replay.error or "the replay failed")
            await self.log(
                f"The session's provider failed ({replay.error}); retrying in {wait:.0f}s."
            )
            await asyncio.sleep(wait)
        result = replay.to_json()
        await self.emit("replay_done", {**where, "replay": result})
        return result

    async def emit(self, kind: str, payload: dict, *, persist: bool = True) -> None:
        at = _now()
        seq = None
        if persist:
            self.seq += 1
            seq = self.seq
            try:
                await self.registry.control.append_coach_events(
                    self.id, [CoachEventRow(seq=seq, type=kind, payload=payload, at=at)]
                )
            except Exception:
                logger.exception("coach run %s: could not store event %s", self.id, kind)
        self.registry.publish(
            self.id, {"seq": seq, "kind": kind, "payload": payload, "at": at.isoformat()}
        )

    async def log(self, text: str) -> None:
        await self.emit("log", {"text": text})

    async def _phase(self, phase: str, *, status: str = "running") -> None:
        self.phase = phase
        await self._set_status(status)

    async def _set_status(self, status: str) -> None:
        if not self._resume.is_set() and status != "paused":
            status = "paused"
        self.status = status
        await self._save()
        await self.emit("status", {"status": status, "phase": self.phase})

    async def _save(
        self, *, finished: bool = False, error: str | None = None, applied_version_id=None
    ) -> None:
        async with self._save_lock:
            try:
                await self.registry.control.update_coach_run(
                    self.id,
                    status=self.status,
                    phase=self.phase,
                    state=self.state,
                    usage=self.model.usage.to_json(),
                    error=error,
                    applied_version_id=applied_version_id,
                    finished=finished,
                )
            except Exception:
                logger.exception("coach run %s: could not save", self.id)

    async def _last_seq(self) -> int:
        try:
            events = await self.registry.control.list_coach_events(self.id, after_seq=0)
        except Exception:
            return 0
        return events[-1].seq if events else 0

    # ------------------------------------------------------------------ helpers

    def _set_exchanges(self, exchanges: list[dict]) -> None:
        holdout = len(exchanges) >= 6
        for i, exchange in enumerate(exchanges):
            exchange["idx"] = i
            exchange.setdefault("kind", "other")
            exchange.setdefault("topic", "")
            if not exchange.get("question"):
                exchange["question"] = text_of(self.transcript, exchange["question_turns"])[:200]
            # Every third question, spread over the interview, is never shown to the rewriter.
            exchange["split"] = "holdout" if holdout and i % 3 == 2 else "train"
            q0, q1 = self.transcript.span(exchange["question_turns"])
            a0, a1 = self.transcript.span(exchange["answer_turns"])
            exchange["question_span"] = [q0, q1]
            exchange["answer_span"] = [a0, a1]
            reaction = exchange.get("reaction_turn")
            exchange["reaction_span"] = (
                list(self.transcript.span([reaction])) if reaction is not None else None
            )
        self.state["exchanges"] = exchanges

    def _exchange_shapes(self) -> list[dict]:
        keep = (
            "idx",
            "question_turns",
            "answer_turns",
            "reaction_turn",
            "kind",
            "topic",
            "question",
            "split",
            "question_span",
            "answer_span",
            "reaction_span",
        )
        return [{k: e.get(k) for k in keep} for e in self.state["exchanges"]]

    def _place_highlights(self, exchange: dict, highlights: list[dict]) -> list[dict]:
        placed = []
        for h in highlights:
            spans = [exchange["answer_span"], exchange["question_span"]]
            if h["kind"] == "missed":
                spans.reverse()
            found = None
            for lo, hi in spans:
                found = locate(self.transcript.text, h["quote"], within=(lo, hi))
                if found:
                    break
            if found:
                placed.append({**h, "start": found[0], "end": found[1]})
        return placed

    def _context(self, exchange: dict) -> str:
        return self.transcript.render(max(exchange["question_turns"]))

    @staticmethod
    def _key(exchange: dict) -> str:
        return f"q{exchange['idx'] + 1}"

    def _baseline_contracts(self) -> PromptContracts:
        return PromptContracts(
            answer=self.row.baseline_answer_contract, quick=self.row.baseline_quick_contract
        )

    def _round(self, n: Any) -> dict | None:
        for r in self.state.get("rounds", []):
            if r["n"] == n:
                return r
        return None

    def _best_round(self) -> dict | None:
        from coach.gate import GateResult

        scored = [
            r for r in self.state.get("rounds", []) if r.get("gate") and r["gate"].get("metrics")
        ]
        if not scored:
            return None
        return max(scored, key=lambda r: score(GateResult(**r["gate"])))

    @staticmethod
    def _round_shape(round_: dict) -> dict:
        return {k: v for k, v in round_.items() if k not in ("replays", "judgments")}

    def _summary(self) -> dict:
        exchanges = self.state.get("exchanges", [])
        human = [e["human"]["overall"] for e in exchanges if e.get("human")]
        session = [e["session"]["overall"] for e in exchanges if e.get("session")]
        best = self._best_round()
        return {
            "questions": len(exchanges),
            "candidate_mean": round(mean(human), 2) if human else None,
            "session_mean": round(mean(session), 2) if session else None,
            "rounds": len(self.state.get("rounds", [])),
            "passed": bool(best and best["gate"]["passed"]),
            "best_round": best["n"] if best else None,
            "mean_gain": best["gate"]["metrics"].get("mean_gain") if best else None,
            "win_rate": best["gate"]["metrics"].get("win_rate") if best else None,
            "decision": self.state.get("decision"),
        }


def _spoken(replay: dict) -> str:
    quick, primary = (replay.get("quick") or "").strip(), (replay.get("primary") or "").strip()
    if replay.get("quick_only") or not primary:
        return quick
    return f"{quick}\n\n{primary}".strip()


def _has_verdict(contract: str) -> bool:
    return "COMPLETE" in contract and "MORE" in contract


def _shared_run(a: str, b: str) -> int:
    """The longest stretch of text two strings share, ignoring case."""
    if not a or not b:
        return 0
    a, b = a.lower(), b.lower()
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " [...]"


def _now() -> datetime:
    return datetime.now(UTC)


def day_ago() -> datetime:
    return _now() - timedelta(days=1)
