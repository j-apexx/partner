"""One Interview Coach run, start to finish, as a state machine that survives a restart.

The phases, in order (``phase`` on the run):

=============  ============================================================================
``intake``     Group the transcript into exchanges (question, answer, reaction).
``exchanges``  Checkpoint: the user confirms or corrects the grouping.
``overview``   One read of the whole interview.
``grading``    Grade each of the candidate's real answers; the reaction is evidence.
``review``     Checkpoint: the user can override a grade or add a note.
``replay``     Replay a question through the live answer stages under the prompt set.
``scoring``    Grade that replayed answer against the rubric and the real one; then the next
               question is replayed. One question at a time, in the interview's order.
``replayed``   Checkpoint: the user picks the questions the first round learns from.
``improve``    One round: rewrite the set's contracts and verify the rewrite.
``rounds``     Checkpoint: the user starts another round (with its own questions), edits a
               round, approves one round's prompts, or finishes without changing anything.
``approve``    Applying the approved round's prompts.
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
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from statistics import mean
from typing import TYPE_CHECKING, Any

from coach import prompts
from coach.gate import (
    ANSWER_BUDGET,
    QUICK_BUDGET,
    Budget,
    GateResult,
    QuestionResult,
    decide,
    describe,
    looks_like_markdown,
    register,
    score,
)
from coach.llm import CoachModel, CoachModelError, Usage
from coach.replay import coach_quick_engine, replay_ask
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
from coach.verdict import verdict_by_rule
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
#: The most a pre-answer can score in a comparison when it ended the answer against its own
#: rules (see `coach/verdict.py`): "poor" on the rubric, because the candidate would have been
#: left with two sentences and nothing behind them, however well those two sentences read.
WRONG_VERDICT_SCORE = 3.0
#: How often a long model reply reports progress, in characters.
PROGRESS_EVERY = 600
#: Seconds to wait before each retry of a replay the provider failed (a rate limit, a timeout,
#: an outage). The coach is a background job: waiting a minute beats grading an answer that
#: never came, and an answer that never came says nothing about the prompts.
REPLAY_RETRY_WAITS: tuple[float, ...] = (15.0, 45.0, 60.0, 60.0, 60.0, 120.0, 120.0)
#: Times an answer that came back empty with no error is asked again before the empty answer
#: is kept as what the prompt produced.
EMPTY_ANSWER_RETRIES = 2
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
#: Seconds to wait before each replay again whose pre-answer failed (a rate limit, its
#: time limit). After these the answer is kept without one, and the log says so: the answer
#: proper is what the grading needs, and a live session drops a failed pre-answer too.
QUICK_RETRY_WAITS: tuple[float, ...] = (20.0, 45.0, 60.0)
#: The longest a replay waits for a pre-answer key to come back. Past it (a daily cap, which
#: Groq lifts in tens of minutes) waiting only stalls the run: it goes on without pre-answers,
#: which then count for neither prompt.
QUICK_MAX_WAIT_S = 90.0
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


#: The two prompts a round rewrites. Their stages run side by side on the same transcript and
#: neither reads the other's output, so one set of replays verifies both -- each judged on its
#: own -- and each can be approved without the other.
PARTS = ("quick", "answer")
PART_LABEL = {"quick": "pre-answer prompt", "answer": "answer prompt"}
CONTRACT = {"quick": "quick_contract", "answer": "answer_contract"}


def _unusable(pair: dict) -> bool:
    """A comparison to judge again: it failed, or was judged as one whole by an older version."""
    return "error" in pair or not all(part in pair for part in PARTS)


def _has_failed_judgments(round_: dict) -> bool:
    return any(_unusable(p) for pairs in round_.get("judgments", {}).values() for p in pairs)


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
        #: Replays in flight at once, across every phase of the run (see
        #: `coach_replay_concurrency`). Grading and judging keep `coach_concurrency`.
        #: Why replays went on without pre-answers, said once each (see `_quick_notice`).
        self._quick_notices: set[str] = set()
        self._replay_slots = asyncio.Semaphore(
            registry.llm.current().settings.coach_replay_concurrency
        )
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
                await self._replay_and_grade()
            await self._improve()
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

    async def _replay_and_grade(self) -> None:
        """Replay each question under the set and grade what came back, one question at a
        time and in the interview's order: a question is replayed, then graded, before the next
        one starts, the way a live session answers one ask after another.

        A question whose replay failed is left for a resume, ungraded: there is nothing to
        grade. A grade from before the verdict was decided by rule, which called a COMPLETE
        right where the rules say it was wrong, is graded again, with the rule.
        """
        exchanges = self.state["exchanges"]

        def replayed(e: dict) -> bool:
            return bool(e.get("replays", {}).get("baseline"))

        stale = [
            e for e in exchanges if replayed(e) and "session" in e and _grade_contradicts_rule(e)
        ]
        todo = [e for e in exchanges if not replayed(e) or "session" not in e or e in stale]
        if not todo:
            return
        unreplayed = sum(1 for e in todo if not replayed(e))
        await self._phase("replay" if unreplayed else "scoring")
        if unreplayed:
            await self.log(
                f"Replaying {unreplayed} question{'s' if unreplayed != 1 else ''} through your "
                f"prompt set '{self.row.prompt_set_tag}' one at a time, the way a live session "
                "would answer them, and grading each answer as it comes back."
            )
        else:
            await self.log("Grading what the session would have said.")
        if stale:
            await self.log(
                f"Grading {len(stale)} answer{'s' if len(stale) != 1 else ''} again: the "
                "pre-answer ended the answer there, which its rules do not allow for that kind "
                "of question, and the earlier grade took it for right."
            )
        await self._family_notice()
        contracts = self._baseline_contracts()

        async def one(exchange: dict) -> None:
            await self._pause_point()
            if not replayed(exchange):
                if self.phase != "replay":
                    await self._phase("replay")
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
                await self._pause_point()
            if self.phase != "scoring":
                await self._phase("scoring")
            replay = exchange["replays"]["baseline"][0]
            system, user = prompts.session_grade(
                self.transcript, self.row.profile_content, exchange, replay, exchange.get("human")
            )
            reply = await self._ask(
                SessionGrade, system, user, f"grading the session's answer {exchange['idx'] + 1}"
            )
            exchange["session"] = _apply_verdict_rule(exchange, replay, reply.model_dump())
            await self._save()
            await self.emit("session_grade", {"idx": exchange["idx"], "grade": exchange["session"]})

        await self._each(todo, one, limit=1)

    async def _family_notice(self) -> None:
        """Say when the coach is judging its own model family's answers. A model prefers its
        own family's register, and the grades, the comparisons and so the gate inherit that."""
        settings = self.registry.llm.current().settings
        _, _, coach_model = settings.coach_provider_config()
        _, _, answer_model = settings.answer_provider_config()
        if _family(settings.coach_provider, coach_model) != _family(
            settings.answer_provider, answer_model
        ):
            return
        coach_name = coach_model or settings.coach_provider
        answer_name = answer_model or settings.answer_provider
        await self.log(
            f"The coach grades and judges on {coach_name}, the same model family as the answers "
            f"it is grading ({answer_name}). A model tends to prefer its own family's answers, so "
            "the comparisons lean its way; another family under Interview Coach in the settings "
            "makes them more trustworthy."
        )

    async def _improve(self) -> None:
        """Rewrite & verify, one round at a time, each started by the user.

        A round learns from the questions the user picked for it (`new_round`); the rest are
        held out, the check that the rewrite did not just fit the ones it was written from.
        After each round the run waits: for another round, an edit of a round (verified as a
        round of its own), the approval of one round's prompts (`approve`: applied, and the run
        is done), or the end without changes (`reject`).
        """
        if self.state.get("decision"):
            return
        rounds: list[dict] = self.state.setdefault("rounds", [])
        async with self._work():
            await self._regression_items()
            for round_ in rounds:
                unfinished = round_.get("status") == "verifying"
                if round_.get("status") in ("verified", "failed") and _has_failed_judgments(round_):
                    # Gated, by an older version, on the judgments that got through. Judge the
                    # rest and gate it again.
                    await self.log(
                        f"Finishing round {round_['n']}'s comparisons that failed before."
                    )
                    round_["status"] = "verifying"
                    round_.pop("gate", None)
                    unfinished = True
                if unfinished:
                    await self._phase("improve")
                    await self._verify(round_)
                    await self._round_done(round_)
        while not self.state.get("decision"):
            if not rounds and self.row.options.get("auto_run"):
                reply: dict = {"type": "new_round"}
            elif not rounds:
                reply = await self._wait("replayed", {"new_round", "reject"})
            else:
                reply = await self._wait("rounds", {"new_round", "edit_round", "approve", "reject"})
            kind = reply["type"]
            if kind == "new_round":
                selected = self._selection(reply.get("selected"))
                if not selected:
                    await self.emit(
                        "problem", {"message": "choose at least one question for the round"}
                    )
                    continue
                async with self._work():
                    await self._phase("improve")
                    round_ = await self._rewrite(len(rounds) + 1, selected)
                    rounds.append(round_)
                    await self._save()
                    await self.emit("round", {"round": self._round_shape(round_)})
                    if round_["status"] != "lint_failed":
                        await self._verify(round_)
                    await self._round_done(round_)
            elif kind == "edit_round":
                await self._edit_round(reply)
            elif kind == "reject":
                self.state["decision"] = "rejected"
                await self._save()
                await self.emit("decided", {"decision": "rejected"})
                await self.log("Finished without changes: your prompts are as they were.")
            else:
                await self._approve(reply)

    async def _round_done(self, round_: dict) -> None:
        await self.log(
            f"Round {round_['n']} is done. Approve it, edit it, or start a new round with the "
            "questions it should learn from."
        )

    def _selection(self, value: Any) -> list[int]:
        """The questions (by number) a round learns from: every one when the command does not
        say, as for a run that goes straight through."""
        count = len(self.state.get("exchanges", []))
        if value is None:
            return list(range(count))
        if not isinstance(value, list):
            return []
        return sorted(
            {v for v in value if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < count}
        )

    async def _edit_round(self, reply: dict) -> None:
        """The user's edit of a round, verified as a round of its own before it can be
        approved."""
        chosen = self._round(reply.get("round"))
        if chosen is None or chosen.get("status") not in ("verified", "failed", "lint_failed"):
            await self.emit("problem", {"message": "only a finished round can be edited"})
            return
        edits = {
            p: reply[CONTRACT[p]]
            for p in PARTS
            if isinstance(reply.get(CONTRACT[p]), str)
            and reply[CONTRACT[p]].strip() != chosen[CONTRACT[p]].strip()
        }
        if not edits:
            await self.emit("problem", {"message": "nothing was edited"})
            return
        async with self._work():
            await self._phase("improve")
            round_ = await self._verify_edit(chosen, edits)
            await self._round_done(round_)

    async def _approve(self, reply: dict) -> None:
        """Apply one finished round's prompts, and so finish the run. A round with a prompt
        that did not pass is applied only when the user said to apply it anyway."""
        round_ = self._round(reply.get("round"))
        if round_ is None or round_.get("status") not in ("verified", "failed"):
            await self.emit("problem", {"message": "only a finished, tested round can be approved"})
            return
        parts = [p for p in PARTS if self._changed(round_, p)]
        if not parts:
            await self.emit(
                "problem", {"message": f"round {round_['n']} left both prompts as they are"}
            )
            return
        gates = self._gates(round_)
        unverified = [p for p in parts if not (gates.get(p) or {}).get("passed")]
        if unverified and not reply.get("unverified"):
            what = " and ".join(PART_LABEL[p] for p in unverified)
            await self.emit(
                "problem",
                {
                    "message": f"round {round_['n']}'s {what} did not pass verification; "
                    "approve it anyway to apply it"
                },
            )
            return
        await self._phase("approve")
        if not await self._apply(round_, parts, force=bool(reply.get("force"))):
            return
        if unverified:
            await self.log(
                "Applied although the "
                + " and ".join(PART_LABEL[p] for p in unverified)
                + " did not pass verification, as you asked."
            )
        self.state["decision"] = "applied"
        await self._save()
        await self.emit("decided", {"decision": "applied"})

    # ------------------------------------------------------------------ rewrite and verify

    async def _rewrite(self, n: int, selected: list[int]) -> dict:
        await self._pause_point()
        await self.log(f"Rewriting your prompts (round {n}).")
        base_answer, base_quick = (
            self.row.baseline_answer_contract,
            self.row.baseline_quick_contract,
        )
        previous = self.state["rounds"][-1] if self.state["rounds"] else None
        settings = self.registry.llm.current().settings
        # A prompt that already passed is settled: this round rewrites only the other, so its
        # verification says whether that one improved, and the user can take each from its own
        # round.
        settled = self._passed_parts()
        train = {self._key(e) for e in self.state["exchanges"] if e["idx"] in selected}
        feedback = self._feedback(previous, train) if previous else None
        if settled:
            names = {"quick": "quick_contract", "answer": "answer_contract"}
            feedback = "\n".join(
                [feedback or ""]
                + [
                    f"The {names[p]} already passed verification and is settled: return it "
                    "exactly as given, and change only the other contract."
                    for p in sorted(settled)
                ]
            ).strip()
        system, user = prompts.rewrite(
            answer_contract=base_answer,
            quick_contract=base_quick,
            brief=settings.answer_brief,
            findings=self._findings(selected),
            notes=[n["text"] for n in self.state.get("notes", [])],
            feedback=feedback,
            keep_verdict=_has_verdict(base_quick),
            keep_never_ask=_never_asks(base_quick) or _never_asks(base_answer),
        )
        # Not streamed: the rewriter is shown the server's brief, which users do not see.
        reply = await self._ask(Rewrite, system, user, f"rewriting (round {n})", stream=False)
        answer, quick = (
            _unescape_quotes(reply.answer_contract, base_answer),
            _unescape_quotes(reply.quick_contract, base_quick),
        )
        if (answer, quick) != (reply.answer_contract, reply.quick_contract):
            await self.log(
                "The rewrite came back with its quotation marks escaped, as JSON inside JSON; "
                "they were unescaped before testing."
            )
        round_ = {
            "n": n,
            "source": "coach",
            "answer_contract": answer.strip(),
            "quick_contract": quick.strip(),
            "changelog": [c.model_dump() for c in reply.changelog],
            "left_alone": _left_alone(reply, selected),
            "profile_suggestions": [p.model_dump() for p in reply.profile_suggestions],
            "selected": selected,
            "replays": {},
            "judgments": {},
            "gate": None,
        }
        for part in settled:
            # The version that passed, so approving this round does not lose it. It is
            # replayed with the rest, and so verified again.
            best = self._best_round_for(part)
            round_[CONTRACT[part]] = (
                best[CONTRACT[part]] if best is not None else self._baseline_contract(part)
            )
        problems = self._lint(round_)
        round_["lint"] = problems
        round_["status"] = "lint_failed" if problems else "verifying"
        if problems:
            await self.log("That rewrite was refused before testing: " + "; ".join(problems))
        return round_

    async def _verify(self, round_: dict) -> None:
        items = self._items(round_)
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
            failed = next((i for i, p in enumerate(pairs) if _unusable(p)), None)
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
        gates: dict = {}
        for part in PARTS:
            if not self._changed(round_, part):
                gates[part] = None
                continue
            result = decide(
                [self._question_result(item, round_, part) for item in items],
                budget=_budget(part),
            )
            gates[part] = result.to_json()
            untested = self._quick_untested(items, round_) if part == "quick" else None
            if untested:
                # Lost to no one: its pre-answers never came. The gate's own reasons would read
                # as a verdict on the rewrite ("no comparison had a winner"), which it is not.
                gates[part].update(passed=False, untested=True, reasons=[untested])
        round_["gates"] = gates
        round_["gate"] = _overall(gates)
        round_["status"] = "verified" if round_["gate"]["passed"] else "failed"
        await self._save()
        await self.emit(
            "gate", {"round": round_["n"], "gate": round_["gate"], "gates": round_["gates"]}
        )
        for part in PARTS:
            gate = gates[part]
            if gate is None:
                continue
            metrics = gate["metrics"]
            name = PART_LABEL[part][0].upper() + PART_LABEL[part][1:]
            if gate.get("untested"):
                await self.log(f"Round {round_['n']}: {name} was {gate['reasons'][0]}.")
            elif gate["passed"]:
                await self.log(
                    f"Round {round_['n']}: {name} passed -- won {metrics['wins']} of "
                    f"{metrics['decided']} comparisons, mean score {metrics['mean_gain']:+.2f}."
                )
            else:
                await self.log(
                    f"Round {round_['n']}: {name} did not pass: " + "; ".join(gate["reasons"])
                )

    async def _verify_edit(self, chosen: dict, edits: dict[str, str]) -> dict:
        """A round of the user's edit of ``chosen``, verified before it can be approved: the
        edited prompts, and the round's others as they were. It holds out what ``chosen`` did."""
        rounds = self.state["rounds"]
        round_ = {
            "n": len(rounds) + 1,
            "source": "user",
            "based_on": chosen["n"],
            "changelog": chosen.get("changelog", []),
            "left_alone": chosen.get("left_alone", []),
            "profile_suggestions": chosen.get("profile_suggestions", []),
            "replays": {},
            "judgments": {},
            "gate": None,
        }
        if "selected" in chosen:
            round_["selected"] = list(chosen["selected"])
        for part in PARTS:
            round_[CONTRACT[part]] = edits.get(part, chosen[CONTRACT[part]]).strip()
        round_["lint"] = self._lint(round_, edited=True)
        rounds.append(round_)
        await self.emit("round", {"round": self._round_shape(round_)})
        if round_["lint"]:
            round_["status"] = "lint_failed"
            round_["gate"] = {"passed": False, "reasons": round_["lint"], "metrics": {}}
            round_["gates"] = {
                p: dict(round_["gate"]) if self._changed(round_, p) else None for p in PARTS
            }
            await self._save()
            return round_
        round_["status"] = "verifying"
        await self._save()
        await self._verify(round_)
        return round_

    async def _apply(self, round_: dict, parts: list[str], *, force: bool) -> bool:
        """Write ``parts`` of ``round_`` to the prompt set, leaving the other prompt as it is."""
        control = self.registry.control
        if self.row.prompt_set_id is None:
            raise RunError("the prompt set this run tuned has been deleted")
        current = await control.get_prompt_set(self.row.prompt_set_id, owner_id=self.user_id)
        if current is None:
            raise RunError("the prompt set this run tuned has been deleted")
        written: dict = self.state.setdefault("applied_contracts", {})
        expected = {p: written.get(p, self._baseline_contract(p)) for p in PARTS}
        changed = (
            current.answer_contract != expected["answer"]
            or current.quick_contract != expected["quick"]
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
        new = {
            p: round_[CONTRACT[p]] if p in parts else getattr(current, CONTRACT[p]) for p in PARTS
        }
        row = await control.update_prompt_set(
            self.row.prompt_set_id,
            owner_id=self.user_id,
            answer_contract=new["answer"],
            quick_contract=new["quick"],
            source="coach",
            coach_run_id=self.id,
        )
        if row is None:
            raise RunError("the prompt set this run tuned has been deleted")
        applied: dict = self.state.setdefault("applied_parts", {})
        for p in parts:
            applied[p] = round_["n"]
            written[p] = round_[CONTRACT[p]]
        self.state["applied_round"] = round_["n"]
        await self._save(applied_version_id=row.version_id)
        await self.emit(
            "applied",
            {
                "round": round_["n"],
                "parts": parts,
                "version_id": str(row.version_id) if row.version_id else None,
            },
        )
        what = " and ".join(PART_LABEL[p] for p in parts)
        await self.log(
            f"Applied the {what} from round {round_['n']} to '{row.tag}'. The old version is kept."
        )
        return True

    # ------------------------------------------------------------------ verification pieces

    def _items(self, round_: dict | None = None) -> list[dict]:
        """The questions to verify ``round_`` on. Those it learned from are its train split
        and the rest are held out; a round from before questions were picked per round uses
        the run's split."""
        selected = (round_ or {}).get("selected")

        def split(e: dict) -> str:
            if selected is None:
                return e.get("split", "train")
            return "train" if e["idx"] in selected else "holdout"

        items = [
            {
                "key": self._key(e),
                "split": split(e),
                "profile": self.row.profile_content,
                "context": self._context(e),
                "question": text_of(self.transcript, e["question_turns"]),
                # What kind of question it is decides whether a pre-answer may end the answer
                # on it (see `coach/verdict.py`).
                "kind": e.get("kind") or "other",
                # How this interviewer took the candidate's real answer: shown to the judge
                # as evidence of what they probe and doubt.
                "reaction": _reaction_of(e, self.transcript),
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
                        "kind": exchange.get("kind") or "other",
                        "from_run": str(run.id),
                        "reaction": _reaction_of(exchange, transcript),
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
        """One blind comparison, judged for each prompt: the pre-answers, and the full answers.
        Which side the candidate is on alternates between pairs."""
        a, b = (candidate, baseline) if candidate_first else (baseline, candidate)
        outcomes = {"quick": _quick_outcome(a, b), "answer": _answer_outcome(a, b)}
        # What the pre-answer's own rules say about each side's verdict, where they say
        # anything: an item from before kinds were carried leaves it to the judge.
        kind = item.get("kind")
        ruled = {
            "A": verdict_by_rule(kind, a.get("verdict")),
            "B": verdict_by_rule(kind, b.get("verdict")),
        }
        judgment: PairJudgment | None = None
        if "judge" in outcomes.values():
            system, user = prompts.judge(
                profile=item["profile"],
                context=item["context"],
                question=item["question"],
                a=a,
                b=b,
                reaction=item.get("reaction"),
                kind=kind,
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

        def part(outcome: str | None, winner, score_a, score_b, reason: str) -> dict | None:
            if outcome is None:
                return None
            if outcome == "judge":
                if winner is None or score_a is None or score_b is None:
                    return None
            else:
                # A side that produced nothing loses.
                winner, reason = outcome, "one answer was empty"
                score_a, score_b = (5, 1) if outcome == "A" else (1, 5)
            cand, base = (score_a, score_b) if candidate_first else (score_b, score_a)
            return {
                "winner": side[winner],
                "candidate_score": cand,
                "baseline_score": base,
                "reason": reason,
            }

        j = judgment
        quick_winner, quick_a, quick_b, quick_reason = (
            (j.quick_winner, j.quick_a, j.quick_b, j.quick_reason) if j else (None, None, None, "")
        )
        if j and outcomes["quick"] == "judge":
            quick_winner, quick_a, quick_b, quick_reason = _overrule_wrong_verdicts(
                ruled, quick_winner, quick_a, quick_b, quick_reason
            )
        quick = part(outcomes["quick"], quick_winner, quick_a, quick_b, quick_reason)
        answer = part(
            outcomes["answer"], j and j.winner, j and j.a, j and j.b, j.reason if j else ""
        )
        right_a = j.a_verdict_right if j and outcomes["quick"] == "judge" else None
        right_b = j.b_verdict_right if j and outcomes["quick"] == "judge" else None
        if outcomes["quick"] is not None:
            # The rule's decision stands whatever the judge said, and even when one side had
            # no pre-answer to compare: the other's verdict is still right or wrong.
            right_a = ruled["A"] if ruled["A"] is not None else right_a
            right_b = ruled["B"] if ruled["B"] is not None else right_b
        cand_right, base_right = (right_a, right_b) if candidate_first else (right_b, right_a)
        return {
            "quick": quick,
            "answer": answer,
            "candidate_verdict_right": cand_right,
            "baseline_verdict_right": base_right,
            "candidate_first": candidate_first,
        }

    def _question_result(self, item: dict, round_: dict, part: str) -> QuestionResult:
        key = item["key"]
        pairs = [
            p[part]
            for p in round_["judgments"].get(key, [])
            if not _unusable(p) and p.get(part) is not None
        ]
        cand = round_["replays"].get(key, [])
        base = self.state["verify_baseline"].get(key, [])[:SAMPLES]
        if part == "quick":
            # A pre-answer whose provider failed is not the prompt's doing.
            cand = [r for r in cand if not r.get("quick_error")]
            base = [r for r in base if not r.get("quick_error")]
        result = QuestionResult(
            key=key,
            split=item["split"],
            baseline_scores=[p["baseline_score"] for p in pairs],
            candidate_scores=[p["candidate_score"] for p in pairs],
            winners=[p["winner"] for p in pairs],
        )
        if part == "quick":
            judged = [p for p in round_["judgments"].get(key, []) if not _unusable(p)]
            result.baseline_verdict_parsed = [r.get("verdict") is not None for r in base]
            result.candidate_verdict_parsed = [r.get("verdict") is not None for r in cand]
            result.baseline_verdict_right = [p["baseline_verdict_right"] for p in judged]
            result.candidate_verdict_right = [p["candidate_verdict_right"] for p in judged]
            result.baseline_markdown = [looks_like_markdown(r.get("quick") or "") for r in base]
            result.candidate_markdown = [looks_like_markdown(r.get("quick") or "") for r in cand]
            result.baseline_register = _registers(base, "quick")
            result.candidate_register = _registers(cand, "quick")
        else:
            base = [r for r in base if not r.get("quick_only")]
            cand = [r for r in cand if not r.get("quick_only")]
            result.baseline_markdown = [looks_like_markdown(r.get("primary") or "") for r in base]
            result.candidate_markdown = [looks_like_markdown(r.get("primary") or "") for r in cand]
            result.baseline_register = _registers(base, "primary")
            result.candidate_register = _registers(cand, "primary")
        return result

    def _quick_untested(self, items: list[dict], round_: dict) -> str | None:
        """Why the pre-answer prompt was not tested in ``round_``, or None when it was.

        A pre-answer whose provider failed counts for neither prompt (see `_quick_outcome`).
        When that leaves fewer than half the comparisons, the gate is deciding on what got
        through, if anything: that is not a test of the rewrite."""
        pairs = compared = 0
        errors: list[str] = []
        baseline = self.state["verify_baseline"]
        for item in items:
            key = item["key"]
            for i, pair in enumerate(round_["judgments"].get(key, [])):
                if _unusable(pair):
                    continue
                pairs += 1
                if pair.get("quick") is not None:
                    compared += 1
                    continue
                for replay in (round_["replays"][key][i], baseline[key][i]):
                    if replay.get("quick_error"):
                        errors.append(replay["quick_error"])
        if not errors or compared * 2 >= pairs:
            return None
        why = Counter(errors).most_common(1)[0][0]
        return (
            f"not tested: {compared} of {pairs} comparisons had a pre-answer from both "
            f"prompts ({why})"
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
        for part, name, text in (
            ("quick", "pre-answer prompt", quick),
            ("answer", "answer prompt", answer),
        ):
            # A question back hands the floor to the interviewer as the real answer arrives:
            # the rule is kept the way the verdict words are, by name.
            if _never_asks(self._baseline_contract(part)) and not _never_asks(text):
                problems.append(
                    f"the {name} no longer tells the model never to ask the interviewer anything"
                )
        if edited:
            return problems
        for part, name, text in (
            ("quick", "pre-answer prompt", quick),
            ("answer", "answer prompt", answer),
        ):
            # The two ways the coach's own rewrites went wrong in the runs that never passed,
            # each caught before an hour of replays: a number on names or sentence length,
            # whose vaguer and choppier answers lost every comparison it was meant to win; and
            # a contract returned as one block, unreadable and uneditable.
            base = self._baseline_contract(part)
            if _lost_layout(base, text):
                problems.append(
                    f"the {name} came back as one block: its paragraphs and line breaks are gone"
                )
            caps = _numeric_caps(text) - _numeric_caps(base)
            if caps:
                problems.append(
                    f'the {name} puts a number on product names or sentence length ("'
                    + sorted(caps)[0]
                    + '"), which made answers vague and choppy, and they lost; say which names '
                    "the story needs instead"
                )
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

    def _findings(self, selected: list[int]) -> str:
        """What the rewriter is shown: the patterns across the questions picked for the round,
        then each of them -- the pre-answer and the full answer apart, since each has its own
        prompt -- and nothing of the ones held out."""
        picked = [e for e in self.state["exchanges"] if e["idx"] in selected and "session" in e]
        if not picked:
            return "(no findings)"
        blocks: list[str] = [self._patterns(picked)]
        for e in picked:
            session, human = e["session"], e.get("human") or {}
            replay = e["replays"]["baseline"][0]
            verdict = replay.get("verdict")
            verdict_text = (
                "COMPLETE" if verdict is True else "MORE" if verdict is False else "no verdict"
            )
            right = session.get("verdict_right")
            if verdict_by_rule(e.get("kind"), verdict) is False:
                verdict_text += (
                    f", wrong by its own rules: {e.get('kind', 'this kind of')} questions are "
                    "always MORE, so this was the whole answer"
                )
            elif right is not None:
                verdict_text += ", judged right" if right else ", judged wrong"
            quick = (replay.get("quick") or "").strip()
            primary = (replay.get("primary") or "").strip()
            lines = [
                f"Exchange {e['idx'] + 1} ({e.get('kind', 'other')}: {e.get('topic', '')})",
                f"Question: {text_of(self.transcript, e['question_turns'])[:800]}",
                f"Session's suggested answer, scored {session['overall']:.1f}/10 "
                f"(versus what the candidate said: {session['versus_candidate']}):",
                f"Pre-answer (verdict {verdict_text}; {describe(register(quick))}):"
                if quick
                else "Pre-answer: (none)",
                _clip(quick, 600) if quick else "",
                "Full answer: (none -- the pre-answer ended the answer)"
                if replay.get("quick_only")
                else f"Full answer ({describe(register(primary))}):"
                if primary
                else "Full answer: (none)",
                _clip(primary, 1500) if primary and not replay.get("quick_only") else "",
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
            if override.get("overall") is not None:
                lines.append(
                    f"The candidate rated their own answer {override['overall']:.1f}/10 "
                    "themselves, which overrides the grade above."
                )
            if override.get("note"):
                lines.append(f"The candidate's note on this exchange: {override['note']}")
            blocks.append("\n".join(line for line in lines if line))
        return "\n\n".join(blocks)

    def _patterns(self, picked: list[dict]) -> str:
        """What recurs across ``picked``, for the rewriter to fix patterns rather than
        questions: the problems and the kinds of question they cluster in, how the interviewer
        reacted, and what the session's answers measured against what the gate allows."""
        n = len(picked)
        lines = [f"Patterns across the {n} question{'s' if n != 1 else ''} picked for this round:"]
        session_scores = [e["session"]["overall"] for e in picked]
        # The candidate's correction of their own grade stands in for it, as it does per
        # exchange below.
        human_scores = [
            (e.get("override") or {}).get("overall", e["human"]["overall"])
            for e in picked
            if e.get("human")
        ]
        scored = f"- The session's answers scored {mean(session_scores):.1f}/10 on average"
        if human_scores:
            scored += f"; the candidate's own {mean(human_scores):.1f}/10"
        lines.append(scored + ".")

        tagged: dict[str, list[int]] = {}
        for e in picked:
            for tag in e["session"].get("failure_tags", []):
                tagged.setdefault(tag, []).append(e["idx"] + 1)
        if tagged:
            lines.append(
                "- Problems, most frequent first: "
                + "; ".join(
                    f"{tag} ({len(idxs)} of {n}: exchange{'s' if len(idxs) != 1 else ''} "
                    + ", ".join(map(str, idxs))
                    + ")"
                    for tag, idxs in sorted(tagged.items(), key=lambda kv: -len(kv[1]))
                )
                + "."
            )

        by_kind: dict[str, list[dict]] = {}
        for e in picked:
            by_kind.setdefault(e.get("kind", "other"), []).append(e)
        if len(by_kind) > 1:
            parts = []
            for kind, group in by_kind.items():
                tags = Counter(t for e in group for t in e["session"].get("failure_tags", []))
                common = ", ".join(t for t, _ in tags.most_common(3)) or "none tagged"
                average = mean(e["session"]["overall"] for e in group)
                parts.append(f"{kind} ({len(group)}) scored {average:.1f}, problems {common}")
            lines.append("- By kind of question: " + "; ".join(parts) + ".")

        reactions: dict[str, list[int]] = {}
        for e in picked:
            signal = ((e.get("human") or {}).get("reaction") or {}).get("signal")
            if signal and signal != "none":
                reactions.setdefault(signal, []).append(e["idx"] + 1)
        if reactions:
            lines.append(
                "- How the interviewer reacted to the candidate's own answers: "
                + "; ".join(
                    f"{signal} on exchange{'s' if len(idxs) != 1 else ''} "
                    + ", ".join(map(str, idxs))
                    for signal, idxs in sorted(reactions.items(), key=lambda kv: -len(kv[1]))
                )
                + "."
            )

        invented = sum(1 for e in picked if e["session"].get("invented_facts"))
        if invented:
            lines.append(
                f"- Facts the profile does not support were invented in {invented} of {n} "
                "answers (listed under each exchange)."
            )

        replays = [e["replays"]["baseline"][0] for e in picked]
        full = [
            (r.get("primary") or "").strip()
            for r in replays
            if not r.get("quick_only") and (r.get("primary") or "").strip()
        ]
        quick = [(r.get("quick") or "").strip() for r in replays if (r.get("quick") or "").strip()]
        if full:
            lines.append(
                "- What the session's full answers measure, with the limit verification holds "
                "a rewrite's answers to (a limit, not a target: measuring lower wins nothing): "
                + _register_summary(full, ANSWER_BUDGET)
                + "."
            )
        if quick:
            lines.append(
                "- The pre-answers, the same way: " + _register_summary(quick, QUICK_BUDGET) + "."
            )
        return "\n".join(lines)

    def _feedback(self, previous: dict, train: set[str]) -> str:
        """Why ``previous`` did not pass, told about the questions in ``train`` only: the ones
        the new round learns from."""
        if previous.get("status") == "lint_failed":
            return "It was refused before testing: " + "; ".join(previous.get("lint", []))
        gates = self._gates(previous)
        lines = [
            f"The {PART_LABEL[p]} was {g['reasons'][0]}; nothing is known about how it did."
            if g.get("untested")
            else f"Why the {PART_LABEL[p]} failed: " + "; ".join(g.get("reasons", []))
            for p, g in gates.items()
            if g and not g.get("passed")
        ] or ["Why it failed: " + "; ".join((previous.get("gate") or {}).get("reasons", []))]
        for p, g in gates.items():
            measured = _register_feedback(g, _budget(p))
            if measured:
                lines.append(f"What the {PART_LABEL[p]}'s answers measured: {measured}")
        history = self._history()
        if history:
            lines.append(history)
        # What worked as well as what lost: told only its losses, the rewriter reworked edits
        # that had fixed their questions, and no round built on another (run 732f9870).
        lines.extend(_what_won(previous.get("judgments", {}), train))
        for key, pairs in previous.get("judgments", {}).items():
            # Only the questions the rewriter was shown: telling it why it lost held-out
            # questions would be showing it the held-out questions.
            if key not in train:
                continue
            for pair in pairs:
                for p in PARTS:
                    judged = pair.get(p)
                    if isinstance(judged, dict) and judged.get("winner") == "baseline":
                        lines.append(f"- {key}: the old {PART_LABEL[p]} won. {judged['reason']}")
        # Whole, not clipped: the rewriter can only keep what worked in it if it sees it all.
        lines.append(
            "Your previous answer contract was:\n"
            + _clip(previous.get("answer_contract", ""), PROMPT_SET_CONTRACT_MAX)
        )
        lines.append(
            "Your previous pre-answer contract was:\n"
            + _clip(previous.get("quick_contract", ""), PROMPT_SET_CONTRACT_MAX)
        )
        return "\n".join(lines)

    def _history(self) -> str | None:
        """Every earlier round in one place -- what it changed and how it did -- so the
        rewriter can see the run as a whole. Shown only the round before it, a rewriter added
        a restriction, saw it lose, took it out, saw that lose too, and put it back: six rounds
        of one sentence in and out (run 67bb2b10), each measuring within judge noise."""
        rounds = self.state.get("rounds", [])
        if len(rounds) < 2:
            return None
        lines = ["Every round so far, oldest first:"]
        for round_ in rounds:
            changed = "; ".join(
                _clip(c.get("change", "").strip().rstrip("."), 200)
                for c in round_.get("changelog", [])
            )
            if round_.get("source") != "coach":
                changed = "the candidate's own edit"
            if round_.get("status") == "lint_failed":
                outcome = "refused before testing: " + "; ".join(round_.get("lint", []))
            else:
                outcomes = []
                for part, gate in self._gates(round_).items():
                    if not gate:
                        continue
                    if gate.get("untested"):
                        outcomes.append(f"{PART_LABEL[part]} untested")
                        continue
                    m = gate.get("metrics") or {}
                    outcomes.append(
                        f"{PART_LABEL[part]} won {m.get('wins', 0)} of {m.get('decided', 0)} "
                        f"({m.get('win_rate', 0):.0%}), mean {m.get('mean_gain', 0):+.2f}, "
                        + ("passed" if gate.get("passed") else "failed")
                    )
                outcome = "; ".join(outcomes) or "not verified"
            lines.append(
                f"- Round {round_['n']}: {changed or 'no change listed'}. Result: {outcome}."
            )
        lines.append(
            "Two judge scores of the same answer differ by close to a point, so an edit that "
            "adds or removes one sentence measures as noise: a 50% win rate and a gain near zero "
            "mean the answers did not change in any way the judge could see. Passing takes a "
            "change in how the answers are given that shows on most questions. An edit an "
            "earlier round tried and lost with is not worth trying again, and neither is "
            "undoing it; go after what the judges' reasons above say decided the comparisons."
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

    async def _each(
        self, items: list, fn: Callable[[Any], Awaitable[None]], *, limit: int | None = None
    ) -> None:
        """Run ``fn`` over ``items``, a few at a time (``limit``; `coach_concurrency` when
        not given), in order when one at a time.

        A failed item is left undone and, once the items already started have finished, the
        run stops so a resume can finish it. It is not skipped: a phase that moved on would
        grade, rewrite or gate on whatever happened to get through -- which, on a day the
        provider's quota runs out, is a fraction of the interview.
        """
        if not items:
            return
        slots = asyncio.Semaphore(limit or self.registry.llm.current().settings.coach_concurrency)
        failures: list[CoachModelError] = []

        async def guarded(item: Any) -> None:
            async with slots:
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

        async def on_delta(stage: str, text: str) -> None:
            await self.emit("replay_delta", {**where, "stage": stage, "text": text}, persist=False)

        tries = quick_tries = empty_tries = 0
        while True:
            run = self.registry.llm.current()
            quick = coach_quick_engine(run, run.settings.coach_quick_share)
            try:
                async with self._replay_slots:
                    # Said once the replay has its slot, not while it waits for one: the live
                    # view shows only the replays actually running.
                    await self.emit("replay_start", where, persist=False)
                    replay = await replay_ask(
                        self.registry.llm,
                        self.registry.settings,
                        contracts=contracts,
                        profile=profile,
                        transcript=context,
                        on_delta=on_delta,
                        quick_engine=quick,
                    )
            finally:
                if quick is not None:
                    await quick.shutdown()  # type: ignore[attr-defined]
            # The answer proper is what failed to come: a pre-answer alone, when it said there
            # was more to say, is not what the session would have said.
            cut_short = not replay.primary.strip() and not replay.quick_only
            if cut_short and replay.error_code is None and empty_tries < EMPTY_ANSWER_RETRIES:
                # Nothing came and nothing said why: a blip more often than the prompt, and
                # one empty answer loses its comparison outright and can fail the round
                # (run 732f9870). Asked again; one that stays empty is the prompt's result.
                empty_tries += 1
                await self.log(
                    f"The answer to {key} came back empty with no error; replaying it again."
                )
                await self._pause_point()
                continue
            if not (cut_short and replay.error_code in PROVIDER_FAULTS):
                if replay.quick_error is None:
                    break
                pool = run.pools.get(run.settings.answer_quick_provider)
                ready = pool.ready_in(replay.quick_model) if pool and replay.quick_model else 0.0
                wait = _quick_wait(replay.quick_error_code, ready, quick_tries)
                if wait is None:
                    await self._quick_notice(replay, ready)
                    break
                quick_tries += 1
                await self.log(
                    f"The pre-answer failed ({replay.quick_error}); replaying again in {wait:.0f}s."
                )
                await asyncio.sleep(wait)
                await self._pause_point()
                continue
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

    async def _quick_notice(self, replay, ready: float) -> None:
        """Say once per run, not per replay, why replays go on without pre-answers."""
        notices = self._quick_notices
        if replay.quick_error_code == "coach_share":
            kind = "share"
            text = (
                f"The pre-answer stopped: {replay.quick_error}. Replays go on without "
                "pre-answers, which count for neither prompt."
            )
        elif ready > QUICK_MAX_WAIT_S:
            kind = "limited"
            text = (
                f"Every pre-answer key is limited for about {ready / 60:.0f} more minutes "
                f"({replay.quick_error}). Replays go on without pre-answers until then; those "
                "count for neither prompt."
            )
        else:
            kind = "failing"
            text = (
                f"The pre-answer kept failing ({replay.quick_error}); keeping this answer "
                "without one."
            )
        if kind == "failing" or kind not in notices:
            notices.add(kind)
            await self.log(text)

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
        # No split here: each round holds out the questions the user did not pick for it.
        for i, exchange in enumerate(exchanges):
            exchange["idx"] = i
            exchange.setdefault("kind", "other")
            exchange.setdefault("topic", "")
            if not exchange.get("question"):
                exchange["question"] = text_of(self.transcript, exchange["question_turns"])[:200]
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
        scored = [
            r for r in self.state.get("rounds", []) if r.get("gate") and r["gate"].get("metrics")
        ]
        if not scored:
            return None
        return max(scored, key=lambda r: _gate_score(r["gate"]))

    def _baseline_contract(self, part: str) -> str:
        return (
            self.row.baseline_quick_contract
            if part == "quick"
            else self.row.baseline_answer_contract
        )

    def _changed(self, round_: dict, part: str) -> bool:
        return round_[CONTRACT[part]].strip() != self._baseline_contract(part).strip()

    def _gates(self, round_: dict) -> dict:
        """Each prompt's verification in ``round_``: None for one it left as it was. A round
        verified by an older version has one gate for both, which stands for each it changed."""
        if "gates" in round_:
            return round_["gates"] or {}
        gate = round_.get("gate")
        return {p: gate if gate and self._changed(round_, p) else None for p in PARTS}

    def _passed_parts(self) -> set[str]:
        return {
            p
            for r in self.state.get("rounds", [])
            for p, g in self._gates(r).items()
            if g and g.get("passed")
        }

    def _tried_parts(self) -> set[str]:
        """Prompts some verified round changed and tested. One whose replays never got to it
        (see `_quick_untested`) is not counted: another round would not get to it either."""
        return {
            p
            for r in self.state.get("rounds", [])
            if r.get("status") in ("verified", "failed")
            for p, g in self._gates(r).items()
            if g and not g.get("untested")
        }

    def _untested_parts(self) -> set[str]:
        """Prompts some round changed, but no round could test."""
        untested = {
            p
            for r in self.state.get("rounds", [])
            for p, g in self._gates(r).items()
            if g and g.get("untested")
        }
        return untested - self._tried_parts()

    def _best_round_for(self, part: str) -> dict | None:
        passed = [
            r
            for r in self.state.get("rounds", [])
            if (self._gates(r).get(part) or {}).get("passed")
        ]
        if not passed:
            return None
        return max(passed, key=lambda r: _gate_score(self._gates(r)[part]))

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
            "parts_passed": [p for p in PARTS if p in self._passed_parts()],
            "parts_untested": [p for p in PARTS if p in self._untested_parts()],
            "applied_parts": dict(self.state.get("applied_parts", {})),
        }


def _quick_wait(code: str | None, ready: float, tries: int) -> float | None:
    """Seconds to wait before replaying for a pre-answer that failed, or None to go on
    without it: when the coach has used its share, when no key is back for longer than is
    worth waiting, or after the listed tries."""
    if code == "coach_share" or ready > QUICK_MAX_WAIT_S or tries >= len(QUICK_RETRY_WAITS):
        return None
    return max(ready, 1.0) if ready else QUICK_RETRY_WAITS[tries]


def _gate_score(gate: dict) -> float:
    return score(GateResult(gate["passed"], gate["reasons"], gate["metrics"]))


def _overall(gates: dict) -> dict:
    """One gate for the round as a whole: passed when either prompt did, with the best one's
    numbers, for picking and summarising rounds."""
    tested = {p: g for p, g in gates.items() if g}
    if not tested:
        return {"passed": False, "reasons": ["nothing was changed"], "metrics": {}}
    best = max(tested.values(), key=lambda g: _gate_score(g))
    return {
        "passed": any(g["passed"] for g in tested.values()),
        "reasons": [
            f"{PART_LABEL[p]}: {reason}"
            for p, g in tested.items()
            if not g["passed"]
            for reason in g["reasons"]
        ],
        "metrics": dict(best["metrics"]),
        "parts": {p: g["passed"] for p, g in tested.items()},
    }


#: A question's mean score change, over its comparisons, that counts as the rewrite having
#: helped it. One judgment's score varies by about 0.8, so a mean of two under a point is not
#: told apart from noise.
CLEAR_GAIN = 1.0


def _what_won(judgments: dict, train: set[str]) -> list[str]:
    """For the rewriter, per prompt: how each question it was shown scored under its previous
    rewrite, and the judges' reasons where the rewrite clearly helped, so the next round keeps
    those edits rather than reworking them."""
    lines: list[str] = []
    for p in PARTS:
        gains: dict[str, list[float]] = {}
        reasons: dict[str, list[str]] = {}
        for key, pairs in judgments.items():
            if key not in train:
                continue
            for pair in pairs or []:
                judged = pair.get(p) if isinstance(pair, dict) else None
                if not isinstance(judged, dict):
                    continue
                cand, base = judged.get("candidate_score"), judged.get("baseline_score")
                if cand is None or base is None:
                    continue
                gains.setdefault(key, []).append(float(cand) - float(base))
                if judged.get("winner") == "candidate" and judged.get("reason"):
                    reasons.setdefault(key, []).append(judged["reason"])
        if not gains:
            continue
        means = {key: mean(values) for key, values in gains.items()}
        lines.append(
            f"How each question scored under your previous {PART_LABEL[p]}, against the current "
            f"one (mean change; under {CLEAR_GAIN:.0f} point is within the judges' noise): "
            + ", ".join(f"{key} {gain:+.1f}" for key, gain in means.items())
        )
        helped = [key for key, gain in means.items() if gain >= CLEAR_GAIN and key in reasons]
        if helped:
            lines.append(
                f"Where your previous {PART_LABEL[p]} clearly helped. Keep the edits behind "
                "these unless they cost more elsewhere:"
            )
            lines.extend(
                f"- {key} ({means[key]:+.1f}): {_clip(reasons[key][0], 400)}" for key in helped
            )
    return lines


def _left_alone(reply: Rewrite, selected: list[int]) -> list[dict]:
    """The rewriter's reasons for the picked questions no change addresses, by exchange number
    (one-based, as the changelog's are): one per question, and only for questions that were
    picked and that no change claims."""
    picked = {i + 1 for i in selected}
    addressed = {n for c in reply.changelog for n in c.addresses}
    out: dict[int, dict] = {}
    for item in reply.left_alone:
        if item.exchange in picked and item.exchange not in addressed and item.why.strip():
            out.setdefault(item.exchange, {"exchange": item.exchange, "why": item.why.strip()})
    return [out[n] for n in sorted(out)]


def _apply_verdict_rule(exchange: dict, replay: dict, grade: dict) -> dict:
    """The session grade with the verdict decided by rule where the rules decide it (see
    `coach/verdict.py`): a COMPLETE on a question they reserve for MORE is wrong, and the
    answer -- those few sentences -- too short, whatever the grader made of them."""
    right = verdict_by_rule(exchange.get("kind"), replay.get("verdict"))
    if right is None:
        return grade
    grade["verdict_right"] = right
    if right is False:
        tags = list(grade.get("failure_tags") or [])
        for tag in ("wrong_verdict", "too_short"):
            if tag not in tags:
                tags.append(tag)
        grade["failure_tags"] = tags
    return grade


def _grade_contradicts_rule(exchange: dict) -> bool:
    """A stored grade that took a COMPLETE for right where the rules say it was wrong."""
    replay = (exchange.get("replays") or {}).get("baseline") or [{}]
    ruled = verdict_by_rule(exchange.get("kind"), replay[0].get("verdict"))
    return ruled is False and exchange["session"].get("verdict_right") is not False


def _overrule_wrong_verdicts(
    ruled: dict, winner, score_a, score_b, reason: str
) -> tuple[Any, Any, Any, str]:
    """The judge's call on the pre-answers, overruled where a side ended the answer against
    its own rules: that side scores at most `WRONG_VERDICT_SCORE`, and loses to a side that
    went on. Both wrong, and the judge's winner stands between two poor openings."""
    wrong = {side for side, right in ruled.items() if right is False}
    if not wrong:
        return winner, score_a, score_b, reason
    if "A" in wrong and score_a is not None:
        score_a = min(float(score_a), WRONG_VERDICT_SCORE)
    if "B" in wrong and score_b is not None:
        score_b = min(float(score_b), WRONG_VERDICT_SCORE)
    if len(wrong) == 1:
        loser = next(iter(wrong))
        winner = "B" if loser == "A" else "A"
        reason = (
            f"{loser} claimed to be the whole answer on a question its rules reserve for MORE, "
            "leaving the candidate with those sentences and nothing behind them. " + reason
        ).strip()
    return winner, score_a, score_b, reason


def _quick_outcome(a: dict, b: dict) -> str | None:
    """How the pre-answers are compared: "judge", a side that wins for the other being empty,
    or None when neither said anything."""
    if a.get("quick_error") or b.get("quick_error"):
        # Its provider failed, which says nothing about the prompt: not compared.
        return None
    has_a, has_b = bool((a.get("quick") or "").strip()), bool((b.get("quick") or "").strip())
    if has_a and has_b:
        return "judge"
    if has_a or has_b:
        return "A" if has_a else "B"
    return None


def _answer_outcome(a: dict, b: dict) -> str | None:
    """As `_quick_outcome`, for the full answers. A side whose pre-answer ended the answer has
    no full answer to compare, which is not a failure of the answer prompt: no comparison."""
    if a.get("quick_only") or b.get("quick_only"):
        return None
    has_a = bool((a.get("primary") or "").strip())
    has_b = bool((b.get("primary") or "").strip())
    if has_a and has_b:
        return "judge"
    if has_a or has_b:
        return "A" if has_a else "B"
    return None


def _spoken(replay: dict) -> str:
    quick, primary = (replay.get("quick") or "").strip(), (replay.get("primary") or "").strip()
    if replay.get("quick_only") or not primary:
        return quick
    return f"{quick}\n\n{primary}".strip()


def _has_verdict(contract: str) -> bool:
    return "COMPLETE" in contract and "MORE" in contract


_NEVER_ASKS = re.compile(r"\bnever\s+(?:ask|answer\s+with\s+a\s+question)\b", re.IGNORECASE)


def _never_asks(contract: str) -> bool:
    """Whether the contract keeps the rule that the model never asks the interviewer anything
    (the answer's "never answer with a question", the pre-answer's "never ask anything")."""
    return bool(_NEVER_ASKS.search(contract))


def _budget(part: str) -> Budget:
    return QUICK_BUDGET if part == "quick" else ANSWER_BUDGET


def _registers(replays: list[dict], stage: str) -> list[dict]:
    """The register of each replay's ``stage`` text that said anything. An empty one is a
    lost comparison already; measuring it would only pull the averages down."""
    return [register(r[stage]) for r in replays if (r.get(stage) or "").strip()]


def _register_summary(texts: list[str], budget: Budget) -> str:
    """Each measure's mean over ``texts``, with the most a rewrite's answers may measure
    before the gate fails them: the ceiling, or what they measure now plus the slack when that
    is already past it (`gate.decide`). The limit, not the ceiling: told "at most 4" with
    answers at 6, the rewriter capped product names to one a response, and the vaguer answers
    that made lost three rounds out of three."""
    regs = [register(t) for t in texts]
    parts = []
    for rule in budget.rules:
        now = mean(rule.value(r) for r in regs)
        limit = max(now + rule.slack, rule.ceiling)
        parts.append(f"{rule.label} {_fmt(now)} (limit {_fmt(limit)})")
    return ", ".join(parts)


def _register_feedback(gate: dict | None, budget: Budget) -> str | None:
    """How a failed round's answers measured against the baseline's, for the next rewrite. A
    rewrite that cut names and sentence length and still lost is told that measuring lower is
    not what wins; one that went past a limit has that in the gate's reasons already."""
    if not gate or gate.get("passed") or gate.get("untested"):
        return None
    metrics = (gate.get("metrics") or {}).get("register") or {}
    parts, down = [], False
    for rule in budget.rules:
        m = metrics.get(rule.key) or {}
        base, cand = m.get("baseline"), m.get("candidate")
        if base is None or cand is None or round(base, 2) == round(cand, 2):
            continue
        parts.append(
            f"{rule.label} {_fmt(cand)}, {'up' if cand > base else 'down'} from {_fmt(base)}"
        )
        down = down or cand < base
    if not parts:
        return None
    text = "; ".join(parts) + "."
    lost = any(r.startswith(("won ", "no comparison", "mean score gain")) for r in gate["reasons"])
    if down and lost:
        text += (
            " It measured lower and still lost: the comparisons are won on substance, and "
            "answers that go vague or choppy to measure lower lose them."
        )
    return text


_NUMBER_WORD = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|"
    r"twenty-five|thirty|forty)"
)
_CAP_WORDS = (
    r"(?:at most|no more than|not more than|(?:a )?maximum of|up to|only|limited? to|"
    r"capped? (?:at|to)|under|below|fewer than|less than|no longer than|over|longer than|"
    r"above|more than|exceeding)"
)
_NAME_WORDS = r"(?:brand|product|tool|vendor|proper|technology|technologies)"
#: A rule that puts a number on product names or on the words in a sentence: "at most one
#: brand or tool name per response", "sentences strictly under 20 words". The rewrites of the
#: three rounds that never passed each added one, and the answers it made were vaguer and
#: choppier than the ones they replaced, which is what the judge compares.
_NUMERIC_CAPS = (
    re.compile(
        rf"\b{_CAP_WORDS}\s+{_NUMBER_WORD}(?:\s+or\s+{_NUMBER_WORD})?\s+(?:[\w-]+\s+){{0,3}}?"
        rf"{_NAME_WORDS}(?:\s+or\s+[\w-]+)?\s+names?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_NAME_WORDS}\s+names?\s+(?:[\w-]+\s+){{0,2}}?(?:to|at)\s+(?:{_CAP_WORDS}\s+)?"
        rf"{_NUMBER_WORD}\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bsentences?\s+(?:[\w-]+\s+){{0,3}}?{_CAP_WORDS}\s+{_NUMBER_WORD}\s+words\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_CAP_WORDS}\s+{_NUMBER_WORD}\s+words\s+(?:per|a|each|in a|in any|to a)\s+sentence\b",
        re.IGNORECASE,
    ),
)


def _numeric_caps(contract: str) -> set[str]:
    """The numeric caps in ``contract`` (see `_NUMERIC_CAPS`), as written and lowercased, so a
    rewrite is held only to the ones it adds: a cap the set already had is the user's."""
    return {m.group(0).lower() for pattern in _NUMERIC_CAPS for m in pattern.finditer(contract)}


def _unescape_quotes(contract: str, baseline: str) -> str:
    """A contract the rewriter returned with its quotation marks escaped (``\\"``), as happens
    when a model writes JSON inside the JSON it was asked for: round 6 of run 67bb2b10 had 32
    of them, so `"What should I say?"` no longer matched, and an hour of replays tested a
    prompt nobody wrote. Left alone when the baseline itself had them."""
    if '\\"' in contract and '\\"' not in baseline:
        return contract.replace('\\"', '"')
    return contract


def _lost_layout(before: str, after: str) -> bool:
    """Whether ``after`` has lost the paragraphs of ``before``: a contract that came back as
    one block (round 2 of run 94d60f45 returned 8,600 characters on one line)."""
    breaks = before.count("\n")
    return breaks >= 4 and after.count("\n") < breaks / 4


def _fmt(value: float) -> str:
    return f"{value:.0f}" if value == int(value) and value >= 10 else f"{value:.2g}"


def _reaction_of(exchange: dict, transcript: Transcript) -> dict | None:
    """How the interviewer took the candidate's real answer to ``exchange``, with what the
    candidate had said, for the judge. None when it was not graded or there was no reaction."""
    reaction = (exchange.get("human") or {}).get("reaction") or {}
    if not reaction.get("signal") or reaction["signal"] == "none":
        return None
    return {
        "signal": reaction["signal"],
        "reading": reaction.get("reading", ""),
        "evidence": reaction.get("evidence", ""),
        "said": _clip(text_of(transcript, exchange["answer_turns"]), 400),
    }


def _family(provider: str, model: str) -> str:
    """The model family behind a provider setting: Gemini is Google's; a routed model names
    its vendor ("openai/gpt-oss-120b"); otherwise the provider stands for it."""
    if provider == "gemini":
        return "google"
    if "/" in model:
        return model.split("/", 1)[0].lower()
    return provider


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
