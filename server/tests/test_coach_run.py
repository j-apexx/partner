"""A coach run end to end, through the API, on a scripted coach model and real replays.

The coach model is scripted (``ScriptedModel``), but the replays are not: each one goes through
a real ``Session`` whose answer engine says something different depending on the prompt it was
built from -- "tuned" when the set's contract says TUNED, "plain" otherwise. So the scripted
judge can tell a rewrite's answers from the old ones, and these tests check the real thing: the
rewritten contracts reach the answer stages, and the gate, the checkpoints and the apply are
driven by what came back.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import replace

import pytest
from conftest import (
    FAKE_PASSWORD,
    FakeAnswerEngine,
    FakeControlStore,
    FakePersistence,
    FakeTranscriber,
    fake_meeting,
)
from fastapi.testclient import TestClient

from answers import VERDICT_COMPLETE, VERDICT_MORE, AnswerError
from app import create_app
from coach.llm import CoachModelError, Usage
from coach.schemas import (
    Exchanges,
    HumanGrade,
    Overview,
    PairJudgment,
    ProposedExchange,
    Rewrite,
    SessionGrade,
)
from coach.transcript import parse
from config import LlmSettings, Settings
from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER
from store.control import TurnRow

VIEWER = "viewer@example.com"

TRANSCRIPT = """\
They: Tell me about yourself.
You: I'm a backend engineer. I've spent eight years on payments.
They: Great. How did you scale the ledger?
You: We sharded by merchant id and moved writes to an outbox.
They: Interesting, why an outbox?
You: To keep the publish and the write in one transaction.
They: Makes sense. Thanks, that's all from me.
"""

BASE = {
    "tag": "Mine",
    "answer_contract": "Answer well.",
    "quick_contract": "Say COMPLETE or MORE first.",
}
TUNED = {
    "answer_contract": "TUNED: lead with the answer in one sentence, then one example.",
    "quick_contract": "Start with COMPLETE or MORE on its own line. TUNED bridge.",
}


class PromptAwareEngine(FakeAnswerEngine):
    """Answers "tuned" under a TUNED contract and "plain" otherwise."""

    def stream(self, *, system_prompt, transcript, **kwargs):
        self.pieces = (
            ["A tuned, direct answer."] if "TUNED" in system_prompt else ["A plain answer."]
        )
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


class PromptAwareQuick(FakeAnswerEngine):
    """A pre-answer that says "tuned bridge" under a TUNED contract."""

    def __init__(self) -> None:
        super().__init__([f"{VERDICT_MORE}\nSure."])

    def stream(self, *, system_prompt, transcript, **kwargs):
        self.pieces = (
            [f"{VERDICT_MORE}\nA tuned bridge."]
            if "TUNED" in system_prompt
            else [f"{VERDICT_MORE}\nSure."]
        )
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


class EndsTheAnswer(FakeAnswerEngine):
    """A pre-answer that claims to be the whole answer under the old contract -- a polished
    two-sentence pitch -- and goes on under a TUNED one."""

    def __init__(self) -> None:
        super().__init__([f"{VERDICT_COMPLETE}\nI'm a backend engineer, eight years on payments."])

    def stream(self, *, system_prompt, transcript, **kwargs):
        self.pieces = (
            [f"{VERDICT_MORE}\nA tuned bridge."]
            if "TUNED" in system_prompt
            else [f"{VERDICT_COMPLETE}\nI'm a backend engineer, eight years on payments."]
        )
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


class FlakyEngine(PromptAwareEngine):
    """Rate-limits the first ``fails`` answers to the ledger question, as a busy provider does."""

    def __init__(self, fails: int, code: str = "answer_rate_limited") -> None:
        super().__init__()
        self.fails = fails
        self.code = code

    def stream(self, *, system_prompt, transcript, **kwargs):
        if "scale the ledger" in transcript and "outbox" not in transcript and self.fails > 0:
            self.fails -= 1

            async def limited():
                raise AnswerError(self.code, "the provider rate limited the request", status=429)
                yield ""

            return limited()
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


class ScriptedModel:
    description = "scripted"

    def __init__(self, *, rewrite_wins: bool = True, quick_wins: bool | None = None) -> None:
        self.usage = Usage()
        self.calls: list[str] = []
        #: What the rewriter was shown, per round.
        self.rewrite_prompts: list[str] = []
        #: What the judge was shown, per comparison.
        self.judge_prompts: list[str] = []
        #: What the session grader was shown, per question.
        self.grade_prompts: list[str] = []
        #: Whether the rewrite's full answers win, and its pre-answers.
        self.rewrite_wins = rewrite_wins
        self.quick_wins = rewrite_wins if quick_wins is None else quick_wins

    async def aclose(self) -> None:
        return None

    async def json(self, schema, *, system, user, label, on_text=None):
        self.calls.append(schema.__name__)
        self.usage.calls += 1
        if on_text is not None:
            await on_text("{" * 700)
        if schema is Exchanges:
            return Exchanges(
                exchanges=[
                    ProposedExchange(
                        question_turns=[q],
                        answer_turns=[q + 1],
                        reaction_turn=q + 2,
                        kind="experience",
                        topic=f"topic {q}",
                        question=f"question {q}",
                    )
                    for q in (0, 2, 4)
                ]
            )
        if schema is Overview:
            return Overview(
                role="Backend",
                interview_type="technical",
                interviewer_style="friendly",
                topics=["ledgers"],
                went_well=["clear"],
                went_badly=["short"],
                outcome_signals="positive",
                summary="Went fine.",
                overall=6,
            )
        scores = {
            "directness": 6,
            "depth": 6,
            "specificity": 6,
            "structure": 6,
            "seniority": 6,
            "credibility": 6,
        }
        if schema is HumanGrade:
            return HumanGrade(
                scores=scores,
                overall=6,
                reaction={
                    "signal": "probing",
                    "evidence": "why an outbox",
                    "reading": "digging in",
                },
                highlights=[
                    {"quote": "eight years on payments", "kind": "strength", "comment": "context"},
                    {"quote": "sharded by merchant id", "kind": "strength", "comment": "concrete"},
                    {"quote": "a sentence nobody said", "kind": "weakness", "comment": "dropped"},
                ],
                summary="Solid but short.",
                better="Give a number.",
            )
        if schema is SessionGrade:
            self.grade_prompts.append(user)
            return SessionGrade(
                scores=scores,
                overall=5,
                versus_candidate="candidate",
                versus_reason="vague",
                invented_facts=[],
                verdict_right=True,
                failure_tags=["generic"],
                senior_answer="Lead with the answer.",
                notes="Too plain.",
            )
        if schema is Rewrite:
            self.rewrite_prompts.append(user)
            return Rewrite(
                **TUNED,
                changelog=[
                    {"change": "lead with the answer", "why": "generic", "addresses": [1, 2]}
                ],
                left_alone=[{"exchange": 3, "why": "already strong"}],
                profile_suggestions=[{"suggestion": "add ledger numbers", "why": "specifics"}],
            )
        if schema is PairJudgment:
            self.judge_prompts.append(user)
            a_block = user.split("<answer_A>")[1].split("</answer_A>")[0]
            a_quick, _, a_full = a_block.partition("Full answer:")
            quick_a = "tuned" in a_quick.lower() and "bridge" in a_quick.lower()
            full_a = "tuned" in a_full
            quick_first = quick_a == self.quick_wins
            full_first = full_a == self.rewrite_wins
            return PairJudgment(
                quick_winner="A" if quick_first else "B",
                quick_a=8 if quick_first else 5,
                quick_b=5 if quick_first else 8,
                a_verdict_right=True,
                b_verdict_right=True,
                quick_reason="A opens better" if quick_first else "B opens better",
                winner="A" if full_first else "B",
                a=8 if full_first else 5,
                b=5 if full_first else 8,
                reason="A is direct" if full_first else "B is direct",
            )
        raise AssertionError(f"unexpected schema {schema}")


def make(
    plan: str = "max",
    *,
    model: ScriptedModel | None = None,
    engine: PromptAwareEngine | None = None,
    fallback_engine: FakeAnswerEngine | None = None,
    quick_engine: FakeAnswerEngine | None = None,
    **llm,
):
    control = FakeControlStore()
    account = control.accounts[VIEWER].account
    asyncio.run(control.update_user(account.id, plan=plan))
    prompt_set = asyncio.run(control.create_prompt_set(account.id, **BASE))
    app = create_app(
        Settings(_env_file=None, caption_engine="off"),
        llm_config=LlmSettings(
            **{"answer_delta_flush_ms": 0, "coach_daily_runs": 0, "coach_call_gap_s": 0, **llm}
        ),
        transcriber=FakeTranscriber(),
        persistence=FakePersistence(control=control),
        answer_engine=engine or PromptAwareEngine(),
        fallback_answer_engine=fallback_engine,
        quick_answer_engine=quick_engine or PromptAwareQuick(),
    )
    scripted = model or ScriptedModel()
    app.state.coach.model_factory = lambda run: scripted
    return TestClient(app), control, prompt_set, scripted


def login(client) -> dict:
    response = client.post("/v1/auth/login", json={"email": VIEWER, "password": FAKE_PASSWORD})
    assert response.status_code == 200, response.text
    return {"authorization": f"Bearer {response.json()['token']}"}


def start(client, headers, prompt_set, **extra) -> dict:
    response = client.post(
        "/v1/coach/runs",
        json={
            "prompt_set_id": str(prompt_set.id),
            "transcript": TRANSCRIPT,
            "profile": {"title": "Senior backend", "content": "Eight years of payments at Acme."},
            **extra,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


def wait_for(client, headers, run_id, predicate, timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        run = client.get(f"/v1/coach/runs/{run_id}", headers=headers).json()
        if predicate(run):
            return run
        if time.monotonic() > deadline:
            raise AssertionError(
                f"timed out; run is {run['status']}/{run['phase']}: {run['error']}"
            )
        time.sleep(0.02)


def at(phase):
    return lambda run: run["status"] == "waiting" and run["phase"] == phase


def finished(run):
    return run["status"] in ("completed", "failed", "cancelled")


def command(client, headers, run_id, **body):
    response = client.post(f"/v1/coach/runs/{run_id}/commands", json=body, headers=headers)
    assert response.status_code == 204, response.text


def events(client, headers, run_id) -> list[dict]:
    return client.get(f"/v1/coach/runs/{run_id}/events", headers=headers).json()["events"]


def logs(client, headers, run_id) -> list[str]:
    return [
        e["payload"].get("text", "") for e in events(client, headers, run_id) if e["kind"] == "log"
    ]


def problem_after(client, headers, run_id, seq: int) -> str:
    """The first problem the run reported after event ``seq``."""
    deadline = time.monotonic() + 10
    while True:
        for e in events(client, headers, run_id):
            if e["seq"] > seq and e["kind"] == "problem":
                return e["payload"]["message"]
        if time.monotonic() > deadline:
            raise AssertionError("no problem was reported")
        time.sleep(0.02)


def last_seq(client, headers, run_id) -> int:
    return events(client, headers, run_id)[-1]["seq"]


def test_a_run_stops_at_each_checkpoint_and_applies_a_verified_rewrite():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set)

        run = wait_for(client, headers, run["id"], at("exchanges"))
        assert [e["question_turns"] for e in run["state"]["exchanges"]] == [[0], [2], [4]]
        command(client, headers, run["id"], type="confirm_exchanges")

        run = wait_for(client, headers, run["id"], at("review"))
        exchange = run["state"]["exchanges"][0]
        # Quotes found in the transcript are placed; the invented one is dropped.
        highlights = exchange["human"]["highlights"]
        assert [h["quote"] for h in highlights] == ["eight years on payments"]
        start_, end_ = highlights[0]["start"], highlights[0]["end"]
        assert run["transcript"][start_:end_] == "eight years on payments"
        command(client, headers, run["id"], type="override", idx=1, overall=9, note="They loved it")
        command(client, headers, run["id"], type="note", text="Keep answers short")
        command(client, headers, run["id"], type="review_done")

        # Replayed and graded, then it waits for the questions the first round learns from.
        run = wait_for(client, headers, run["id"], at("replayed"))
        state = run["state"]
        assert not state.get("rounds") and "Rewrite" not in model.calls
        # The session was replayed under the set as it was, and graded.
        replay = state["exchanges"][0]["replays"]["baseline"][0]
        assert replay["primary"] == "A plain answer." and replay["verdict"] is False
        assert all("session" in e for e in state["exchanges"])
        # A round needs a question to learn from.
        seq = last_seq(client, headers, run["id"])
        command(client, headers, run["id"], type="new_round", selected=[])
        assert "choose at least one question" in problem_after(client, headers, run["id"], seq)
        run = wait_for(client, headers, run["id"], at("replayed"))
        command(client, headers, run["id"], type="new_round", selected=[0, 1, 2])

        # One round, then it waits: no second round, and nothing applied.
        run = wait_for(client, headers, run["id"], at("rounds"))
        state = run["state"]
        assert model.calls.count("Rewrite") == 1 and "decision" not in state
        [round_] = state["rounds"]
        assert round_["selected"] == [0, 1, 2]
        assert round_["gate"]["passed"], round_["gate"]
        # Each prompt verified on its own.
        assert round_["gates"]["quick"]["passed"] and round_["gates"]["answer"]["passed"]
        # Every question was replayed twice under the rewrite, and the rewrite reached the
        # answer stage: the replays say "tuned".
        assert all(
            r["primary"] == "A tuned, direct answer."
            for rs in round_["replays"].values()
            for r in rs
        )
        assert sum(len(v) for v in round_["replays"].values()) == 6

        command(client, headers, run["id"], type="approve", round=1)
        run = wait_for(client, headers, run["id"], finished)
        assert run["status"] == "completed", run["error"]
        assert run["state"]["decision"] == "applied"
        assert run["applied_version_id"]

        tuned = client.get("/v1/prompt-sets", headers=headers).json()["prompt_sets"][0]
        assert tuned["answer_contract"] == TUNED["answer_contract"]
        assert tuned["quick_contract"] == TUNED["quick_contract"]
        assert run["state"]["applied_parts"] == {"quick": 1, "answer": 1}
        versions = client.get(f"/v1/prompt-sets/{prompt_set.id}/versions", headers=headers).json()[
            "versions"
        ]
        assert [(v["source"], v["coach_run_id"]) for v in versions] == [
            ("coach", run["id"]),
            ("initial", None),
        ]
        summary = client.get("/v1/coach/runs", headers=headers).json()["runs"][0]
        assert summary["summary"]["passed"] and summary["summary"]["decision"] == "applied"


def test_edited_questions_are_kept_and_an_unusable_edit_is_reported():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set)["id"]
        wait_for(client, headers, run_id, at("exchanges"))
        edits = [
            # The second and third questions merged the way the client does it: both answers,
            # the follow-up question left between them as context.
            {"question_turns": [2], "answer_turns": [3, 5], "reaction_turn": 6},
            # Unusable: an answer turn before one of its question turns.
            {"question_turns": [0, 2], "answer_turns": [1]},
        ]
        command(client, headers, run_id, type="confirm_exchanges", exchanges=edits)
        run = wait_for(client, headers, run_id, at("review"))
        assert [(e["question_turns"], e["answer_turns"]) for e in run["state"]["exchanges"]] == [
            ([2], [3, 5])
        ]
        events = client.get(f"/v1/coach/runs/{run_id}/events", headers=headers).json()["events"]
        assert any("could not be used" in e["payload"].get("text", "") for e in events)
        command(client, headers, run_id, type="cancel")


def test_each_round_is_started_by_the_user_and_the_run_waits_after_it():
    model = ScriptedModel(rewrite_wins=False)
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        # Straight through to the first round, on every question, and no further.
        run = wait_for(client, headers, run_id, at("rounds"))
        [first] = run["state"]["rounds"]
        assert first["selected"] == [0, 1, 2] and not first["gate"]["passed"]
        time.sleep(0.2)
        assert model.calls.count("Rewrite") == 1

        command(client, headers, run_id, type="new_round", selected=[0, 2])
        run = wait_for(
            client, headers, run_id, lambda r: len(r["state"]["rounds"]) == 2 and at("rounds")(r)
        )
        assert run["state"]["rounds"][1]["selected"] == [0, 2]
        assert model.calls.count("Rewrite") == 2

        command(client, headers, run_id, type="reject")
        run = wait_for(client, headers, run_id, finished)
        assert run["status"] == "completed", run["error"]
        assert run["state"]["decision"] == "rejected"
        assert current_set(control, prompt_set).answer_contract == BASE["answer_contract"]


def test_the_rewriter_is_told_what_its_previous_rewrite_won_not_only_what_it_lost():
    from coach.runner import _what_won

    def pair(cand, base, winner, reason):
        return {
            "answer": {
                "candidate_score": cand,
                "baseline_score": base,
                "winner": winner,
                "reason": reason,
            },
            "quick": None,
        }

    judgments = {
        "q1": [pair(8, 5, "candidate", "covers the stumbling point"), pair(7, 6, "candidate", "x")],
        "q2": [pair(8, 8, "tie", "same"), pair(7, 8, "baseline", "lost")],
        "q3": [pair(9, 5, "candidate", "held out, never shown")],
    }
    lines = _what_won(judgments, {"q1", "q2"})
    text = "\n".join(lines)
    assert "q1 +2.0" in text and "q2 -0.5" in text
    # A clear gain is told with the judges' reason, so the edit behind it is kept.
    assert "- q1 (+2.0): covers the stumbling point" in text
    # A held-out question is not shown, nor its reason.
    assert "q3" not in text and "never shown" not in text
    # No pre-answer comparisons: nothing said about that prompt.
    assert "pre-answer" not in text.lower()


def test_left_alone_keeps_one_reason_per_picked_question_no_change_addresses():
    from coach.runner import _left_alone

    reply = Rewrite(
        answer_contract="a",
        quick_contract="q",
        changelog=[{"change": "lead with it", "why": "buried", "addresses": [1]}],
        left_alone=[
            {"exchange": 1, "why": "addressed after all"},  # a change claims it
            {"exchange": 2, "why": "held out"},  # not picked
            {"exchange": 4, "why": "  "},  # no reason
            {"exchange": 3, "why": " already strong "},
            {"exchange": 3, "why": "said twice"},
        ],
        profile_suggestions=[],
    )
    assert _left_alone(reply, [0, 2, 3]) == [{"exchange": 3, "why": "already strong"}]


def test_a_round_learns_only_from_the_questions_picked_and_is_checked_on_the_rest():
    model = ScriptedModel()
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        # Every question picked: nothing held out, so no held-out check.
        assert run["state"]["rounds"][0]["gates"]["answer"]["metrics"]["holdout_gain"] is None
        assert all(f"Exchange {n} (" in model.rewrite_prompts[0] for n in (1, 2, 3))
        # Changes address exchanges 1 and 2; the third is left alone, with the reason.
        assert run["state"]["rounds"][0]["left_alone"] == [{"exchange": 3, "why": "already strong"}]

        command(client, headers, run_id, type="new_round", selected=[0, 2])
        run = wait_for(
            client, headers, run_id, lambda r: len(r["state"]["rounds"]) == 2 and at("rounds")(r)
        )
        shown = model.rewrite_prompts[1]
        assert "Exchange 1 (" in shown and "Exchange 3 (" in shown
        # Q2 was held out: never shown, and the rewrite is checked on it.
        assert "Exchange 2 (" not in shown and "q2" not in shown
        second = run["state"]["rounds"][1]
        assert second["gates"]["answer"]["metrics"]["holdout_gain"] is not None
        assert set(second["replays"]) == {"q1", "q2", "q3"}
        command(client, headers, run_id, type="cancel")


class QuotaOnJudgments(ScriptedModel):
    """Runs out of quota on the third comparison, as a free-tier key does mid-verification."""

    def __init__(self) -> None:
        super().__init__()
        self.judged = 0
        self.out_of_quota = True

    async def json(self, schema, *, system, user, label, on_text=None):
        if schema is PairJudgment:
            self.judged += 1
            if self.out_of_quota and self.judged >= 3:
                self.calls.append("PairJudgment!")
                raise CoachModelError(
                    "answer_quota",
                    "gemini says this key has used up its daily quota",
                    retryable=False,
                )
        return await super().json(schema, system=system, user=user, label=label, on_text=on_text)


def test_a_failed_comparison_stops_the_run_and_a_resume_finishes_it():
    model = QuotaOnJudgments()
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, finished)
        assert (run["status"], run["phase"]) == ("failed", "improve")
        assert "Resume" in run["error"] or "quota" in run["error"]
        round_ = run["state"]["rounds"][0]
        # Not gated on what got through, and no failure stored as a tie.
        assert not round_.get("gate") and round_["status"] == "verifying"
        assert not any("error" in p for v in round_["judgments"].values() for p in v)

        model.out_of_quota = False
        assert client.post(f"/v1/coach/runs/{run_id}/resume", headers=headers).status_code == 200
        run = wait_for(client, headers, run_id, lambda r: r["status"] == "waiting")
        round_ = run["state"]["rounds"][0]
        assert round_["gate"]["passed"]
        assert all(len(v) == 2 for v in round_["judgments"].values())
        command(client, headers, run_id, type="cancel")


class DropsJudgments(ScriptedModel):
    """Fails the first few comparisons the way a dropped connection or a per-minute limit does."""

    def __init__(self, fails: int, code: str = "answer_rate_limited") -> None:
        super().__init__()
        self.fails = fails
        self.code = code

    async def json(self, schema, *, system, user, label, on_text=None):
        if schema is PairJudgment and self.fails > 0:
            self.fails -= 1
            raise CoachModelError(
                "answer_upstream",
                "gemini returned 503 (This model is currently experiencing high demand.)",
            )
        return await super().json(schema, system=system, user=user, label=label, on_text=on_text)


def test_a_step_that_fails_for_a_minute_is_waited_out_not_stopped(monkeypatch):
    monkeypatch.setattr("coach.runner.STEP_RETRY_WAITS", (0.0,))
    model = DropsJudgments(fails=5)
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["status"] in ("waiting", "failed"))
        assert run["status"] == "waiting" and not run.get("error")
        got = client.get(f"/v1/coach/runs/{run_id}/events", headers=headers).json()["events"]
        retried = [e for e in got if e["kind"] == "log"]
        assert any("retrying in" in e["payload"]["text"] for e in retried)
        assert model.fails == 0
        round_ = run["state"]["rounds"][0]
        assert round_["gate"]["passed"]
        command(client, headers, run_id, type="cancel")


def test_an_answer_that_came_is_not_a_failed_replay_whatever_the_fallback_said(monkeypatch):
    """The answer proper was slow, the fallback was refused (Groq: request too large for its
    per-minute token limit), and the answer proper then arrived. That replay answered."""
    import coach.runner as runner_module

    real = runner_module.replay_ask

    async def with_a_refused_fallback(*args, **kwargs):
        replay = await real(*args, **kwargs)
        replay.error = "groq returned 413 (Request too large for model `openai/gpt-oss-120b`)"
        replay.error_code = "answer_upstream"
        return replay

    monkeypatch.setattr(runner_module, "replay_ask", with_a_refused_fallback)
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["status"] in ("waiting", "failed"))
        assert run["status"] == "waiting", run["error"]
        assert run["state"]["rounds"][0]["gate"]["passed"]
        command(client, headers, run_id, type="cancel")


def test_replays_wait_for_a_slow_answer_rather_than_use_the_fallback():
    """A replay grades the answer proper under the prompts being tested; the fallback (Groq
    by default) is a different model, and on Groq's free tier refuses a long ask anyway."""
    fallback = FakeAnswerEngine(["From the fallback."])
    client, control, prompt_set, model = make(
        engine=PromptAwareEngine(first_delay=0.8),
        fallback_engine=fallback,
        answer_fallback_after_s=0.5,
    )
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(
            client, headers, run_id, lambda r: r["status"] in ("waiting", "failed"), timeout=30
        )
        assert run["status"] == "waiting", run["error"]
        assert fallback.calls == []
        replays = run["state"]["rounds"][0]["replays"]
        assert all(r["primary"] and not r["error"] for v in replays.values() for r in v)
        command(client, headers, run_id, type="cancel")


def prompt_set_owner(control):
    return control.accounts[VIEWER].account.id


def test_an_edited_round_is_verified_as_a_round_of_its_own_then_approved():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set, auto_run=True)
        run = wait_for(client, headers, run["id"], at("rounds"))
        edited = "TUNED: my own words, lead with the answer."
        command(client, headers, run["id"], type="edit_round", round=1, answer_contract=edited)
        run = wait_for(
            client, headers, run["id"], lambda r: len(r["state"]["rounds"]) == 2 and at("rounds")(r)
        )
        last = run["state"]["rounds"][-1]
        assert (last["source"], last["based_on"], last["gate"]["passed"]) == ("user", 1, True)
        # The edited prompt, and round 1's other prompt as it was; the same questions held out.
        assert last["answer_contract"] == edited
        assert last["quick_contract"] == TUNED["quick_contract"]
        assert last["selected"] == [0, 1, 2]
        # Not applied until approved.
        assert current_set(control, prompt_set).answer_contract == BASE["answer_contract"]

        command(client, headers, run["id"], type="approve", round=2)
        run = wait_for(client, headers, run["id"], finished)
        assert run["state"]["decision"] == "applied"
        assert run["state"]["applied_parts"] == {"quick": 2, "answer": 2}
        current = current_set(control, prompt_set)
        assert (current.answer_contract, current.quick_contract) == (
            edited,
            TUNED["quick_contract"],
        )


def test_a_set_edited_during_the_run_is_not_overwritten_without_saying_so():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set, auto_run=True)
        run = wait_for(client, headers, run["id"], at("rounds"))
        client.patch(
            f"/v1/prompt-sets/{prompt_set.id}", json={"answer_contract": "Edited."}, headers=headers
        )
        command(client, headers, run["id"], type="approve", round=1)
        time.sleep(0.2)
        run = wait_for(client, headers, run["id"], at("rounds"))
        assert any(e["kind"] == "conflict" for e in events(client, headers, run["id"]))
        command(client, headers, run["id"], type="approve", round=1, force=True)
        run = wait_for(client, headers, run["id"], finished)
        assert run["state"]["decision"] == "applied"


def test_reject_leaves_the_set_alone():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set, auto_run=True)
        wait_for(client, headers, run["id"], at("rounds"))
        command(client, headers, run["id"], type="reject")
        run = wait_for(client, headers, run["id"], finished)
        assert run["state"]["decision"] == "rejected"
        assert client.get(f"/v1/prompt-sets/{prompt_set.id}/versions", headers=headers).json() == {
            "versions": []
        }


def test_an_interrupted_run_resumes_without_redoing_finished_work():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set)
        run_id = run["id"]
        wait_for(client, headers, run_id, at("exchanges"))
        command(client, headers, run_id, type="confirm_exchanges")
        wait_for(client, headers, run_id, at("review"))
        graded = model.calls.count("HumanGrade")
        # What a restart does to it.
        client.portal.call(client.app.state.coach.shutdown)
        run = client.get(f"/v1/coach/runs/{run_id}", headers=headers).json()
        assert run["status"] == "interrupted"

        assert client.post(f"/v1/coach/runs/{run_id}/resume", headers=headers).status_code == 200
        wait_for(client, headers, run_id, at("review"))
        assert model.calls.count("HumanGrade") == graded
        assert model.calls.count("Exchanges") == 1


@pytest.mark.parametrize("fails", [1, 12])
def test_a_rate_limited_replay_is_waited_out_and_never_graded_empty(monkeypatch, fails):
    # Past the listed waits too: a rate limit always lifts, so the run never stops over one.
    monkeypatch.setattr("coach.runner.REPLAY_RETRY_WAITS", (0.0,))
    engine = FlakyEngine(fails)
    client, control, prompt_set, model = make(engine=engine)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(
            client, headers, run_id, lambda r: r["phase"] in ("improve", "rounds") or finished(r)
        )
        assert run["status"] != "failed"
        ledger = run["state"]["exchanges"][1]  # "How did you scale the ledger?"
        assert engine.fails == 0
        assert ledger["replays"]["baseline"][0]["primary"]
        assert "session" in ledger
        client.post(f"/v1/coach/runs/{run_id}/commands", json={"type": "cancel"}, headers=headers)


def test_a_replay_out_of_quota_stops_for_a_resume_and_is_never_graded(monkeypatch):
    monkeypatch.setattr("coach.runner.REPLAY_RETRY_WAITS", (0.0,))
    engine = FlakyEngine(99, code="answer_quota")
    client, control, prompt_set, model = make(engine=engine)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        # Never answered: the run stops for a resume rather than going on to the rewrite
        # without it. Never graded either; the questions that did get answered were graded one
        # by one as they came back, and are kept.
        run = wait_for(client, headers, run_id, finished)
        assert run["status"] == "failed" and run["phase"] in ("replay", "scoring")
        assert "1 of 3 steps" in run["error"] and "Resume" in run["error"]
        ledger = run["state"]["exchanges"][1]
        assert not ledger.get("replays", {}).get("baseline")
        assert "session" not in ledger
        others = [e for e in run["state"]["exchanges"] if e is not ledger]
        assert all(e["replays"]["baseline"] and "session" in e for e in others)
        assert not run["state"].get("rounds")
        client.post(f"/v1/coach/runs/{run_id}/commands", json={"type": "cancel"}, headers=headers)


class CountingEngine(PromptAwareEngine):
    """Notes the most answers it was ever asked for at once."""

    def __init__(self) -> None:
        super().__init__()
        self.now = self.most = 0

    def stream(self, *, system_prompt, transcript, **kwargs):
        inner = super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)

        async def counted():
            self.now += 1
            self.most = max(self.most, self.now)
            try:
                await asyncio.sleep(0.02)
                async for piece in inner:
                    yield piece
            finally:
                self.now -= 1

        return counted()


def test_replays_run_one_at_a_time_like_a_live_interview():
    engine = CountingEngine()
    client, control, prompt_set, model = make(engine=engine)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["status"] in ("waiting", "failed"))
        assert run["status"] == "waiting"
        assert engine.most == 1
        command(client, headers, run_id, type="cancel")


class InFlight:
    """Requests in flight right now, across the coach's model and both answer stages."""

    def __init__(self) -> None:
        self.now = self.most = 0

    async def during(self, inner):
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            await asyncio.sleep(0.01)
            async for piece in inner:
                yield piece
        finally:
            self.now -= 1


class InFlightEngine(PromptAwareEngine):
    def __init__(self, flight: InFlight) -> None:
        super().__init__()
        self.flight = flight

    def stream(self, **kwargs):
        return self.flight.during(super().stream(**kwargs))


class InFlightQuick(PromptAwareQuick):
    def __init__(self, flight: InFlight) -> None:
        super().__init__()
        self.flight = flight

    def stream(self, **kwargs):
        return self.flight.during(super().stream(**kwargs))


class InFlightModel(ScriptedModel):
    def __init__(self, flight: InFlight) -> None:
        super().__init__()
        self.flight = flight

    async def json(self, schema, **kwargs):
        self.flight.now += 1
        self.flight.most = max(self.flight.most, self.flight.now)
        try:
            await asyncio.sleep(0.01)
            return await super().json(schema, **kwargs)
        finally:
            self.flight.now -= 1


def test_a_run_never_has_two_model_requests_in_flight():
    flight = InFlight()
    client, control, prompt_set, model = make(
        model=InFlightModel(flight),
        engine=InFlightEngine(flight),
        quick_engine=InFlightQuick(flight),
    )
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["status"] in ("waiting", "failed"))
        assert run["status"] == "waiting"
        assert flight.most == 1
        command(client, headers, run_id, type="cancel")


def test_each_question_is_replayed_then_graded_before_the_next_one_starts():
    model = ScriptedModel()
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        wait_for(client, headers, run_id, at("rounds"))
        stored = events(client, headers, run_id)
        order = [
            ("replay", e["payload"]["key"])
            if e["kind"] == "replay_done"
            else ("grade", f"q{e['payload']['idx'] + 1}")
            for e in stored
            if e["kind"] == "session_grade"
            or (
                e["kind"] == "replay_done"
                and e["payload"]["variant"] == "baseline"
                and e["payload"]["sample"] == 0
            )
        ]
        assert order[:6] == [
            ("replay", "q1"),
            ("grade", "q1"),
            ("replay", "q2"),
            ("grade", "q2"),
            ("replay", "q3"),
            ("grade", "q3"),
        ]
        command(client, headers, run_id, type="cancel")


class FlakyQuick(PromptAwareQuick):
    """Rate-limits the first ``fails`` pre-answers to the ledger question."""

    def __init__(self, fails: int) -> None:
        super().__init__()
        self.fails = fails

    def stream(self, *, system_prompt, transcript, **kwargs):
        if "scale the ledger" in transcript and "outbox" not in transcript and self.fails > 0:
            self.fails -= 1

            async def limited():
                raise AnswerError(
                    "answer_rate_limited", "groq rate limited the request", status=429
                )
                yield ""

            return limited()
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


class EmptyEngine(PromptAwareEngine):
    """Says nothing, and no error, for the first ``empties`` answers to the ledger question."""

    def __init__(self, empties: int) -> None:
        super().__init__()
        self.empties = empties

    def stream(self, *, system_prompt, transcript, **kwargs):
        if "scale the ledger" in transcript and "outbox" not in transcript and self.empties > 0:
            self.empties -= 1

            async def nothing():
                return
                yield ""

            return nothing()
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


@pytest.mark.parametrize("empties", [2, 99])
def test_an_answer_that_came_back_empty_is_asked_again_then_kept(empties):
    engine = EmptyEngine(empties)
    # The default pre-answer says MORE, so an empty answer is not the pre-answer ending it.
    client, control, prompt_set, model = make(engine=engine)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["phase"] in ("improve", "rounds"))
        assert run["status"] != "failed"
        ledger = run["state"]["exchanges"][1]["replays"]["baseline"][0]
        if empties == 2:
            # Two empty answers, then one: the replay is the answer that came.
            assert ledger["primary"].strip()
        else:
            # Still empty after the retries: kept as what the prompt produced.
            assert not ledger["primary"].strip() and not ledger["quick_only"]
        command(client, headers, run_id, type="cancel")


@pytest.mark.parametrize("fails", [2, 99])
def test_a_replay_whose_pre_answer_failed_is_replayed(monkeypatch, fails):
    monkeypatch.setattr("coach.runner.QUICK_RETRY_WAITS", (0.0, 0.0, 0.0))
    quick = FlakyQuick(fails)
    client, control, prompt_set, model = make(quick_engine=quick)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["phase"] in ("improve", "rounds"))
        assert run["status"] != "failed"
        ledger = run["state"]["exchanges"][1]["replays"]["baseline"][0]
        got = client.get(f"/v1/coach/runs/{run_id}/events", headers=headers).json()["events"]
        logs = [e["payload"].get("text", "") for e in got if e["kind"] == "log"]
        assert ledger["primary"]
        if fails == 2:
            assert "Sure." in ledger["quick"] and not ledger["quick_error"]
            assert sum("pre-answer failed" in t for t in logs) == 2
        else:
            # Kept without one after the listed tries: the answer proper is what is graded.
            assert not ledger["quick"] and "rate limited" in ledger["quick_error"]
            assert any("kept failing" in t for t in logs)
        command(client, headers, run_id, type="cancel")


def current_set(control, prompt_set):
    return asyncio.run(control.get_prompt_set(prompt_set.id, owner_id=prompt_set_owner(control)))


def test_a_round_that_did_not_pass_is_applied_only_when_asked():
    model = ScriptedModel(rewrite_wins=False, quick_wins=True)
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        gates = run["state"]["rounds"][0]["gates"]
        assert gates["quick"]["passed"] and not gates["answer"]["passed"]
        seq = last_seq(client, headers, run_id)
        command(client, headers, run_id, type="approve", round=1)
        assert "approve it anyway" in problem_after(client, headers, run_id, seq)
        run = wait_for(client, headers, run_id, at("rounds"))
        assert "decision" not in run["state"]
        assert current_set(control, prompt_set).answer_contract == BASE["answer_contract"]

        command(client, headers, run_id, type="approve", round=1, unverified=True)
        run = wait_for(client, headers, run_id, finished)
        assert run["status"] == "completed", run["error"]
        assert run["state"]["decision"] == "applied"
        # The round's prompts, both of them: the run is done.
        assert run["state"]["applied_parts"] == {"quick": 1, "answer": 1}
        current = current_set(control, prompt_set)
        assert (current.quick_contract, current.answer_contract) == (
            TUNED["quick_contract"],
            TUNED["answer_contract"],
        )
        assert any(
            "did not pass verification, as you asked" in t for t in logs(client, headers, run_id)
        )


def test_a_pre_answer_that_passed_is_carried_into_the_next_round():
    model = ScriptedModel(rewrite_wins=False, quick_wins=True)
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        wait_for(client, headers, run_id, at("rounds"))
        command(client, headers, run_id, type="new_round", selected=[0, 1, 2])
        run = wait_for(
            client, headers, run_id, lambda r: len(r["state"]["rounds"]) == 2 and at("rounds")(r)
        )
        first, second = run["state"]["rounds"]
        assert first["gates"]["quick"]["passed"] and not first["gates"]["answer"]["passed"]
        # The rewriter was told it is settled, and round 2 carries the version that passed, so
        # approving round 2 does not lose it. It was replayed with the rest, so checked again.
        assert "already passed verification" in model.rewrite_prompts[1]
        assert second["quick_contract"] == first["quick_contract"] == TUNED["quick_contract"]
        assert second["gates"]["quick"]["passed"] and not second["gates"]["answer"]["passed"]
        command(client, headers, run_id, type="cancel")


class SpentQuick(PromptAwareQuick):
    """The coach's share of the pre-answer's day is used up."""

    def stream(self, *, system_prompt, transcript, **kwargs):
        async def refused():
            raise AnswerError("coach_share", "the coach has used its share of gpt-oss today")
            yield ""

        return refused()


def test_replays_go_on_without_pre_answers_once_the_coachs_share_is_used():
    client, control, prompt_set, model = make(quick_engine=SpentQuick())
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, lambda r: r["status"] in ("waiting", "failed"))
        assert run["status"] == "waiting", run["error"]
        got = client.get(f"/v1/coach/runs/{run_id}/events", headers=headers).json()["events"]
        logs = [e["payload"].get("text", "") for e in got if e["kind"] == "log"]
        assert not any("replaying again" in t for t in logs)  # nothing waited for
        # Said once, not per replay.
        assert sum(t.startswith("The pre-answer stopped") for t in logs) == 1
        round_ = run["state"]["rounds"][0]
        # The answer prompt is verified as usual; the pre-answers were not compared.
        assert round_["gates"]["answer"]["passed"]
        quick = round_["gates"]["quick"]
        assert quick["metrics"]["comparisons"] == 0
        # Not a loss: it was never tested, and says why.
        assert quick["untested"] and not quick["passed"]
        assert quick["reasons"] == [
            f"not tested: 0 of {quick['metrics']['questions'] * 2} comparisons had a pre-answer "
            "from both prompts (the coach has used its share of gpt-oss today)"
        ]
        assert len(run["state"]["rounds"]) == 1
        assert any("Pre-answer prompt was not tested" in t for t in logs)
        command(client, headers, run_id, type="cancel")


def test_a_run_whose_pre_answers_never_came_does_not_say_its_rewrite_lost():
    model = ScriptedModel(rewrite_wins=False)
    client, control, prompt_set, _ = make(model=model, quick_engine=SpentQuick())
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        [round_] = run["state"]["rounds"]
        assert round_["gates"]["quick"]["untested"]
        assert not any("no comparison had a winner" in r for r in round_["gate"]["reasons"])
        command(client, headers, run_id, type="reject")
        run = wait_for(client, headers, run_id, finished)
        assert run["status"] == "completed", run["error"]
        assert run["state"]["summary"]["parts_untested"] == ["quick"]


def test_cancel_stops_a_run():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set)
        wait_for(client, headers, run["id"], at("exchanges"))
        command(client, headers, run["id"], type="cancel")
        run = wait_for(client, headers, run["id"], finished)
        assert run["status"] == "cancelled"
        resumed = client.post(f"/v1/coach/runs/{run['id']}/resume", headers=headers)
        assert resumed.status_code == 409


def test_one_run_at_a_time_and_a_daily_limit():
    client, control, prompt_set, model = make(coach_daily_runs=1)
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set)
        body = {
            "prompt_set_id": str(prompt_set.id),
            "transcript": TRANSCRIPT,
            "profile": {"title": "t", "content": "c"},
        }
        assert client.post("/v1/coach/runs", json=body, headers=headers).status_code == 409
        command(client, headers, run["id"], type="cancel")
        wait_for(client, headers, run["id"], finished)
        limited = client.post("/v1/coach/runs", json=body, headers=headers)
        assert limited.status_code == 429 and limited.json()["detail"]["code"] == "daily_limit"


@pytest.mark.parametrize("plan", ["free", "pro"])
def test_the_coach_is_for_max_only(plan):
    client, control, prompt_set, model = make(plan)
    with client:
        headers = login(client)
        response = client.get("/v1/coach/runs", headers=headers)
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "plan_required"


def test_a_bad_transcript_is_refused_with_its_line():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        response = client.post(
            "/v1/coach/runs",
            json={
                "prompt_set_id": str(prompt_set.id),
                "transcript": "Interviewer: hi\nYou: hello",
                "profile": {"title": "t", "content": "c"},
            },
            headers=headers,
        )
        assert response.status_code == 422
        assert "line 1" in response.json()["detail"]["message"]


def test_runs_are_the_owners_only():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set)
        other = next(email for email in control.accounts if email != VIEWER)
        asyncio.run(control.update_user(control.accounts[other].account.id, plan="max"))
        response = client.post("/v1/auth/login", json={"email": other, "password": FAKE_PASSWORD})
        theirs = {"authorization": f"Bearer {response.json()['token']}"}
        assert client.get(f"/v1/coach/runs/{run['id']}", headers=theirs).status_code == 404
        assert (
            client.post(
                f"/v1/coach/runs/{run['id']}/commands", json={"type": "cancel"}, headers=theirs
            ).status_code
            == 404
        )
        command(client, headers, run["id"], type="cancel")


def test_the_stream_replays_stored_events_then_sends_live_ones():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        run = start(client, headers, prompt_set)
        wait_for(client, headers, run["id"], at("exchanges"))
        token = headers["authorization"].split()[1]
        with client.websocket_connect("/v1/coach/stream") as ws:
            ws.send_json({"type": "hello", "token": token, "run_id": run["id"], "after_seq": 0})
            ready = ws.receive_json()
            assert ready["type"] == "ready" and ready["active"]
            seen = []
            while not seen or seen[-1]["kind"] != "checkpoint":
                frame = ws.receive_json()
                assert frame["type"] == "event"
                seen.append(frame)
            seqs = [f["seq"] for f in seen]
            assert seqs == sorted(seqs) and seqs[0] == 1
            last = seqs[-1]
            # A command over the socket moves the run on, and its events arrive live.
            ws.send_json({"type": "confirm_exchanges"})
            types = set()
            while "human_grade" not in types:
                frame = ws.receive_json()
                if frame.get("seq") is not None:
                    assert frame["seq"] > last
                types.add(frame.get("kind"))
            # A command the run is not waiting for is a problem, not a crash.
            ws.send_json({"type": "approve"})
            while True:
                frame = ws.receive_json()
                if frame["type"] == "problem":
                    break
        # A client that saw everything up to `last` gets nothing older when it reconnects.
        with client.websocket_connect("/v1/coach/stream") as ws:
            ws.send_json({"type": "hello", "token": token, "run_id": run["id"], "after_seq": last})
            assert ws.receive_json()["type"] == "ready"
            assert ws.receive_json()["seq"] == last + 1
        command(client, headers, run["id"], type="cancel")


def test_the_stream_refuses_strangers():
    client, control, prompt_set, model = make()
    with client:
        with client.websocket_connect("/v1/coach/stream") as ws:
            ws.send_json({"type": "hello", "token": "nope", "run_id": str(uuid.uuid4())})
            assert ws.receive_json() == {"type": "error", "code": "not_authenticated"}


def recorded(control, *, owner, ended=True, hidden=False, profile=True):
    """A finished session of ``owner``'s, recorded with TRANSCRIPT's turns."""
    detail = fake_meeting(owner=owner, ended=ended)
    meeting = replace(
        detail.meeting,
        hidden_at=detail.meeting.started_at if hidden else None,
        profile_id=None,
        profile_title="Payments lead" if profile else None,
        profile_content="Ten years of payments." if profile else None,
    )
    control.meetings[meeting.id] = replace(detail, meeting=meeting)
    turns = []
    for number, line in enumerate(TRANSCRIPT.strip().splitlines(), start=1):
        speaker, text = line.split(": ", 1)
        turns.append(
            TurnRow(
                turn_no=number,
                source=SOURCE_SPEAKER if speaker == "They" else SOURCE_MIC,
                text=text,
                start_s=float(number),
                end_s=number + 0.5,
                reason="silence",
                at=meeting.started_at,
            )
        )
    control.turns[meeting.id] = turns
    return meeting


def test_a_run_can_start_from_a_finished_session():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        owner = control.accounts[VIEWER].account
        meeting = recorded(control, owner=owner)
        response = client.post(
            "/v1/coach/runs",
            json={"prompt_set_id": str(prompt_set.id), "session_id": str(meeting.id)},
            headers=headers,
        )
        assert response.status_code == 201, response.text
        run = response.json()
        # The transcript and the profile are the session's, as recorded.
        assert run["transcript"] == parse(TRANSCRIPT).text
        assert (run["profile_title"], run["profile_content"]) == (
            "Payments lead",
            "Ten years of payments.",
        )
        assert run["session_id"] == str(meeting.id)
        [summary] = client.get("/v1/coach/runs", headers=headers).json()["runs"]
        assert summary["session_id"] == str(meeting.id)
        command(client, headers, run["id"], type="cancel")
        wait_for(client, headers, run["id"], finished)


def test_a_session_run_keeps_a_profile_and_transcript_it_is_given():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        meeting = recorded(control, owner=control.accounts[VIEWER].account, profile=False)
        run = start(client, headers, prompt_set, session_id=str(meeting.id))
        assert run["profile_title"] == "Senior backend" and run["session_id"] == str(meeting.id)
        command(client, headers, run["id"], type="cancel")
        wait_for(client, headers, run["id"], finished)


def test_a_session_that_is_not_yours_live_or_hidden_is_refused():
    client, control, prompt_set, model = make()
    with client:
        headers = login(client)
        mine = control.accounts[VIEWER].account
        cases = [
            (recorded(control, owner=uuid.uuid4()), 404, "unknown_session"),
            (recorded(control, owner=mine, hidden=True), 404, "unknown_session"),
            (recorded(control, owner=mine, ended=False), 409, "session_live"),
            (recorded(control, owner=mine, profile=False), 422, "profile_required"),
        ]
        for meeting, status, code in cases:
            response = client.post(
                "/v1/coach/runs",
                json={"prompt_set_id": str(prompt_set.id), "session_id": str(meeting.id)},
                headers=headers,
            )
            assert (response.status_code, response.json()["detail"]["code"]) == (status, code)
        missing = client.post(
            "/v1/coach/runs",
            json={"prompt_set_id": str(prompt_set.id), "profile": {"title": "t", "content": "c"}},
            headers=headers,
        )
        assert missing.json()["detail"]["code"] == "transcript_required"


def test_the_rewriter_sees_patterns_and_the_judge_sees_the_interviewer():
    model = ScriptedModel()
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        shown = model.rewrite_prompts[0]
        # The patterns across the picked questions come first: the problems, how the
        # interviewer reacted, and what the replays measured, with the limit the gate holds a
        # rewrite to -- the ceiling here, since these answers are under it -- as a limit, not
        # a target.
        assert "Patterns across the 3 questions" in shown
        assert "generic (3 of 3: exchanges 1, 2, 3)" in shown
        assert "probing on exchanges 1, 2, 3" in shown
        assert "What the session's full answers measure" in shown and "(limit 300)" in shown
        assert "a limit, not a target" in shown
        # Each prompt's output is shown apart, with its verdict and its measured counts.
        assert "Pre-answer (verdict MORE, judged right; " in shown
        assert "Full answer (" in shown and "A plain answer." in shown
        # The judge is told how this interviewer took the candidate's real answer, and what
        # each answer measures.
        judged = model.judge_prompts[0]
        assert "<how_this_interviewer_reacted>" in judged and "probing" in judged
        assert "What the candidate had said: I'm a backend engineer." in judged
        assert "(measured:" in judged
        # The gate measured the answers too.
        gate = run["state"]["rounds"][0]["gates"]["answer"]
        assert gate["metrics"]["register"]["words"]["candidate"] == 4
        # And the run said the coach is judging its own model family: both default to Gemini.
        events = client.get(f"/v1/coach/runs/{run_id}/events", headers=headers).json()["events"]
        assert any("same model family" in e["payload"].get("text", "") for e in events)
        command(client, headers, run_id, type="cancel")


def test_a_rewrite_that_drops_the_never_ask_rule_is_refused_before_testing():
    # The scripted rewrite (TUNED) says nothing about asking; a set whose prompts forbid it
    # may not lose that rule, any more than the verdict line.
    model = ScriptedModel()
    client, control, _, _ = make(model=model)
    account = control.accounts[VIEWER].account
    asks = asyncio.run(
        control.create_prompt_set(
            account.id,
            tag="Asks",
            answer_contract="Answer well. Never answer with a question.",
            quick_contract="Say COMPLETE or MORE first. Never ask anything.",
        )
    )
    with client:
        headers = login(client)
        run_id = start(client, headers, asks, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        [round_] = run["state"]["rounds"]
        assert round_["status"] == "lint_failed"
        assert [p for p in round_["lint"] if "never to ask" in p] == [
            "the pre-answer prompt no longer tells the model never to ask the interviewer anything",
            "the answer prompt no longer tells the model never to ask the interviewer anything",
        ]
        assert not round_["replays"]
        command(client, headers, run_id, type="cancel")


class CappedRewrite(ScriptedModel):
    """Rewrites the way the coach's model did in the runs that never passed: the contracts
    it is given back, whatever they are."""

    def __init__(self, answer_contract: str, quick_contract: str) -> None:
        super().__init__()
        self.answer_contract, self.quick_contract = answer_contract, quick_contract

    async def json(self, schema, *, system, user, label, on_text=None):
        if schema is Rewrite:
            self.calls.append("Rewrite")
            self.rewrite_prompts.append(user)
            return Rewrite(
                answer_contract=self.answer_contract,
                quick_contract=self.quick_contract,
                changelog=[],
                left_alone=[],
                profile_suggestions=[],
            )
        return await super().json(schema, system=system, user=user, label=label, on_text=on_text)


LAYERED = (
    "Answer well.\n\nLead with the answer.\n\nThen one example from my notes.\n\n"
    "Then stop.\n\nNo more than one or two product names in any one sentence."
)


def test_a_rewrite_that_caps_names_or_flattens_the_prompt_is_refused_before_testing():
    # Round 1 of run cd0d5249 added "at most one brand or tool name per response", round 1 of
    # 94d60f45 "at most two ... names" and "sentences strictly under 20 words", and its round
    # 2 came back with every line break gone. Each cost an hour of replays and lost. The cap
    # the set already had is the user's and is not held against the rewrite.
    model = CappedRewrite(
        answer_contract=LAYERED.replace("\n\n", " ")
        + " Mention at most two specific brand or tool names across the entire response.",
        quick_contract="Say COMPLETE or MORE first. Keep sentences strictly under 15 words each.",
    )
    client, control, _, _ = make(model=model)
    account = control.accounts[VIEWER].account
    layered = asyncio.run(
        control.create_prompt_set(
            account.id,
            tag="Layered",
            answer_contract=LAYERED,
            quick_contract=BASE["quick_contract"],
        )
    )
    with client:
        headers = login(client)
        run_id = start(client, headers, layered, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        [round_] = run["state"]["rounds"]
        assert round_["status"] == "lint_failed"
        assert round_["lint"] == [
            'the pre-answer prompt puts a number on product names or sentence length ("sentences '
            'strictly under 15 words"), which made answers vague and choppy, and they lost; say '
            "which names the story needs instead",
            "the answer prompt came back as one block: its paragraphs and line breaks are gone",
            'the answer prompt puts a number on product names or sentence length ("at most two '
            'specific brand or tool names"), which made answers vague and choppy, and they lost; '
            "say which names the story needs instead",
        ]
        assert not round_["replays"]
        # The next round's rewriter is told why.
        command(client, headers, run_id, type="new_round")
        run = wait_for(
            client, headers, run_id, lambda r: len(r["state"]["rounds"]) == 2 and at("rounds")(r)
        )
        shown = model.rewrite_prompts[1]
        assert "refused before testing" in shown and "puts a number on product names" in shown
        command(client, headers, run_id, type="cancel")


def test_a_rewrite_with_escaped_quotes_is_unescaped_unless_the_set_had_them():
    from coach.runner import _unescape_quotes

    base = 'My message ends with "What should I say?", which means the above.'
    escaped = base.replace('"', '\\"')
    assert _unescape_quotes(escaped, base) == base
    assert _unescape_quotes(base, base) == base
    # A set whose own text has them is left as written.
    assert _unescape_quotes(escaped, escaped) == escaped


def test_numeric_caps_are_found_as_the_rewrites_wrote_them():
    from coach.runner import _lost_layout, _numeric_caps

    assert _numeric_caps(
        "To sound natural, keep product and tool names to an absolute minimum -- mention at "
        "most one brand or tool name per response. Keep sentences strictly under 20 words each."
    ) == {"at most one brand or tool name", "sentences strictly under 20 words"}
    assert _numeric_caps("Limit product names to two. Use under 15 words per sentence.") == {
        "product names to two",
        "under 15 words per sentence",
    }
    # The few names the story needs, and a breath, are not numbers.
    assert not _numeric_caps(
        "Only the tools the story needs, by name. Each sentence short enough to say in a breath."
    )
    assert _lost_layout(LAYERED, LAYERED.replace("\n\n", " "))
    assert not _lost_layout(LAYERED, LAYERED.replace("Then stop.\n\n", ""))
    assert not _lost_layout("One line.", "Still one line, reworded.")


def test_the_next_round_is_told_what_the_failed_rewrites_answers_measured():
    model = ScriptedModel(rewrite_wins=False)
    client, control, prompt_set, _ = make(model=model)
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        assert not run["state"]["rounds"][0]["gate"]["passed"]
        command(client, headers, run_id, type="new_round")
        run = wait_for(
            client, headers, run_id, lambda r: len(r["state"]["rounds"]) == 2 and at("rounds")(r)
        )
        shown = model.rewrite_prompts[1]
        # "A tuned, direct answer." against "A plain answer.": a word longer, and lost.
        assert "What the answer prompt's answers measured: words per answer 4, up from 3" in shown
        # The previous contracts are shown whole.
        assert TUNED["answer_contract"] in shown and TUNED["quick_contract"] in shown
        command(client, headers, run_id, type="cancel")


def test_a_pre_answer_that_ends_an_experience_answer_is_wrong_whatever_the_grader_says():
    # The scripted grader calls every verdict right and the scripted judge prefers the old
    # pre-answer (quick_wins=False): the polished pitch a model likes. The questions are all
    # "experience", which the pre-answer's rules reserve for MORE, so the rule decides.
    model = ScriptedModel(quick_wins=False)
    client, control, prompt_set, _ = make(model=model, quick_engine=EndsTheAnswer())
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        run = wait_for(client, headers, run_id, at("rounds"))
        for exchange in run["state"]["exchanges"]:
            [replay] = exchange["replays"]["baseline"]
            assert replay["verdict"] is True and replay["quick_only"]
            # Graded as the whole answer: the grader's verdict_right is overruled and the
            # answer tagged, whatever else it said.
            assert exchange["session"]["verdict_right"] is False
            assert exchange["session"]["failure_tags"] == ["generic", "wrong_verdict", "too_short"]
        shown = model.grade_prompts[0]
        assert '<question kind="experience">' in shown
        assert "By the pre-answer's own rules a COMPLETE here is wrong" in shown
        # The rewriter is told the pattern in those words.
        assert (
            "wrong by its own rules: experience questions are always MORE"
            in (model.rewrite_prompts[0])
        )
        # In verification the old pre-answer loses every comparison, scored as poor, although
        # the judge preferred it; the new one, which went on, is right by rule.
        [round_] = run["state"]["rounds"]
        for pairs in round_["judgments"].values():
            for pair in pairs:
                assert pair["quick"]["winner"] == "candidate"
                assert pair["quick"]["baseline_score"] == 3
                assert pair["quick"]["candidate_score"] == 5
                assert "claimed to be the whole answer" in pair["quick"]["reason"]
                assert pair["baseline_verdict_right"] is False
                assert pair["candidate_verdict_right"] is True
                # The old prompts' pre-answer ended the answer, so there was no full answer
                # to compare: that is the pre-answer prompt's fault, not the answer prompt's.
                assert pair["answer"] is None
        assert "<verdict_rule>" in model.judge_prompts[0]
        gates = round_["gates"]
        assert gates["quick"]["passed"]
        assert gates["quick"]["metrics"]["verdict_right_rate"] == {
            "baseline": 0.0,
            "candidate": 1.0,
        }
        assert gates["answer"]["reasons"][0] == "no comparison had a winner"
        command(client, headers, run_id, type="cancel")


def test_a_grade_that_took_a_wrong_complete_for_right_is_graded_again_on_resume():
    # A run graded before the rule existed stored the grader's own verdict. Resumed, it grades
    # those answers again rather than carrying the mistake into the rewrite.
    model = ScriptedModel()
    client, control, prompt_set, _ = make(model=model, quick_engine=EndsTheAnswer())
    with client:
        headers = login(client)
        run_id = start(client, headers, prompt_set, auto_run=True)["id"]
        wait_for(client, headers, run_id, at("rounds"))
        graded = model.calls.count("SessionGrade")
        client.portal.call(client.app.state.coach.shutdown)
        row = next(r for r in control.coach_runs.values() if str(r.id) == run_id)
        stale = row.state["exchanges"][0]["session"]
        stale["verdict_right"] = True
        stale["failure_tags"] = ["generic"]

        assert client.post(f"/v1/coach/runs/{run_id}/resume", headers=headers).status_code == 200
        run = wait_for(client, headers, run_id, at("rounds"))
        assert model.calls.count("SessionGrade") == graded + 1
        assert run["state"]["exchanges"][0]["session"]["verdict_right"] is False
        assert "wrong_verdict" in run["state"]["exchanges"][0]["session"]["failure_tags"]
        assert any("Grading 1 answer again" in line for line in logs(client, headers, run_id))
        command(client, headers, run_id, type="cancel")
