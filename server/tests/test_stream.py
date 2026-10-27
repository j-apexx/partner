"""WebSocket contract tests. No model is loaded."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from conftest import (
    BoomRecorder,
    FakeAnswerEngine,
    FakeCaptionEngine,
    FakeControlStore,
    FakePersistence,
    FakeScreenEngine,
    FakeTranscriber,
    HangingRecorder,
    clicks,
    silence,
    speech,
)
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from answers import AnswerError
from app import create_app
from auth import hash_token
from config import LlmSettings, Settings
from contracts import QUICK_NOTE, QUICK_SCREEN_NOTE
from meeting_protocol import (
    SOURCE_MIC,
    SOURCE_SPEAKER,
    encode_audio_frame,
    frame_bytes,
)

TEST_SETTINGS = dict(
    hangover_ms=200,
    preroll_ms=100,
    min_utterance_ms=100,
    soft_flush_ms=1500,
    max_utterance_ms=2000,
    idle_flush_ms=60000,
    echo_suppression=False,
    language="en",
    # Off unless a test injects a fake engine: otherwise create_app would look for a real
    # streaming model on disk.
    caption_engine="off",
    # Same reasoning: off unless injected, so no test ever reaches a real provider. Both
    # stages have to be named. `_env_file=None` below keeps a developer's `.env` out, but not
    # an exported GROQ_API_KEY, and the pre-answer provider defaults to groq -- so without
    # this line the whole suite would quietly start calling Groq on a machine with a key.
    answer_provider="off",
    answer_quick_provider="off",
    screen_provider="off",
    # Send every delta straight through, so assertions do not depend on wall-clock timing.
    answer_delta_flush_ms=0,
)


def split_overrides(overrides: dict) -> tuple[dict, dict]:
    """Route each override to the model that owns it.

    The answer settings are no longer `Settings` fields -- they come from the database, so they
    live on `LlmSettings` (see config.py). `Settings` ignores extra keys, so without this split
    a test asking for `answer_provider="off"` would silently get the default instead.
    """
    llm = {k: v for k, v in overrides.items() if k in LlmSettings.model_fields}
    env = {k: v for k, v in overrides.items() if k not in LlmSettings.model_fields}
    return env, llm


def make_client(
    transcriber=None,
    caption_engine=None,
    answer_engine=None,
    quick_answer_engine=None,
    screen_engine=None,
    fallback_answer_engine=None,
    screen_answer_engine=None,
    persistence=None,
    **overrides,
) -> TestClient:
    # `_env_file=None`: Settings otherwise reads `.env` from the working directory, so a
    # developer's real configuration would leak into these tests and change their meaning.
    env, llm = split_overrides({**TEST_SETTINGS, **overrides})
    settings = Settings(_env_file=None, **env)
    app = create_app(
        settings,
        llm_config=LlmSettings(**llm),
        transcriber=transcriber or FakeTranscriber(),
        caption_engine=caption_engine,
        answer_engine=answer_engine,
        quick_answer_engine=quick_answer_engine,
        screen_engine=screen_engine,
        fallback_answer_engine=fallback_answer_engine,
        screen_answer_engine=screen_answer_engine,
        # Left as None by almost every test in this file, which is the point: with no store
        # configured the server must behave exactly as it did before persistence existed, and
        # every assertion here is the regression gate for that.
        persistence=persistence,
    )
    return TestClient(app)


def hello(ws, sources=(SOURCE_MIC, SOURCE_SPEAKER), token: str | None = None, **extra) -> dict:
    ws.send_json(
        {
            "type": "hello",
            "session_id": "test",
            "sample_rate": 16000,
            "sources": list(sources),
            "language": "en",
            # Omitted entirely when there is none: an unauthenticated stream is the CLI's
            # normal case, and `None` is not the same message as absent.
            **({"token": token} if token is not None else {}),
            **extra,
        }
    )
    message = ws.receive_json()
    while message["type"] == "loading":
        message = ws.receive_json()
    return message


def send_audio(ws, source: int, pcm: bytes, start: int = 0, frame_ms: int = 40) -> int:
    """Stream ``pcm`` as wire frames, returning the next sample index."""
    size = frame_bytes(frame_ms)
    index = start
    for offset in range(0, len(pcm), size):
        chunk = pcm[offset : offset + size]
        ws.send_bytes(encode_audio_frame(source, index, chunk))
        index += len(chunk) // 2
    return index


def next_of(ws, *types: str) -> dict:
    """Read until a message of one of ``types`` arrives."""
    for _ in range(50):
        message = ws.receive_json()
        if message["type"] in types:
            return message
    raise AssertionError(f"never saw any of {types}")


def test_handshake_reports_the_model():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        ready = hello(ws)
        assert ready["type"] == "ready"
        assert ready["session_id"] == "test"
        assert ready["language"] == "en"
        assert ready["partials"] is False


def test_healthz_is_ok_once_loaded():
    with make_client() as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        # No keys configured on this build, so the same `null` convention as `answers`.
        assert response.json()["answer_keys"] is None


def test_an_answer_setting_left_in_the_environment_is_called_out(caplog, monkeypatch):
    """These variables used to configure the answer path and now configure nothing.

    Refusing to start would be worse -- a stale variable is not a reason to take transcription
    down -- but silence would be worst: the operator would be reading a value the server has
    never seen. So: one warning, naming every one of them.
    """
    monkeypatch.setenv("MS_ANSWER_MODEL", "stale/model")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_stale")

    with caplog.at_level(logging.WARNING), make_client(answer_provider="groq") as client:
        body = client.get("/healthz").json()
        # Neither variable is in effect: no keys, so no answers at all.
        assert body["answers"] is None
        assert body["answer_keys"] is None
        assert client.app.state.llm.current().settings.answer_model == ""

    warning = next(
        r.getMessage() for r in caplog.records if "no longer configure" in r.getMessage()
    )
    assert "MS_ANSWER_MODEL" in warning and "GROQ_API_KEY" in warning
    assert "/v1/config/llm" in warning


def test_healthz_counts_the_provider_keys_without_naming_them():
    """An operator needs to see that rotation has keys left; nobody needs the keys in a
    response that takes no credentials at all."""
    with make_client(groq_api_keys=["gsk_first", "gsk_second"]) as client:
        body = client.get("/healthz").json()
        assert body["answer_keys"] == {"groq": {"ok": 2, "cooling": 0}}
        assert "gsk_" not in str(body)


def test_speech_produces_a_final_with_timestamps():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        send_audio(ws, SOURCE_SPEAKER, silence(100) + speech(600) + silence(500))
        final = next_of(ws, "final")
        assert final["source"] == SOURCE_SPEAKER
        assert final["seq"] == 0
        assert final["text"]
        assert final["start"] == pytest.approx(0.0, abs=0.15)
        assert final["end"] == pytest.approx(0.7, abs=0.2)


def test_both_sources_are_attributed_independently():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        send_audio(ws, SOURCE_SPEAKER, silence(100) + speech(600) + silence(500))
        send_audio(ws, SOURCE_MIC, silence(100) + speech(600) + silence(500))
        sources = {next_of(ws, "final")["source"] for _ in range(2)}
        assert sources == {SOURCE_MIC, SOURCE_SPEAKER}


def test_silence_alone_produces_no_transcript():
    transcriber = FakeTranscriber()
    with make_client(transcriber) as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        send_audio(ws, SOURCE_SPEAKER, silence(3000))
        ws.send_json({"type": "flush"})
        ws.send_json({"type": "bye"})
    assert transcriber.calls == []


def test_a_text_control_frame_inside_the_audio_stream_does_not_break_the_loop():
    """receive_bytes() would raise KeyError('bytes') here; the raw receive() loop must not."""
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        index = send_audio(ws, SOURCE_MIC, silence(100) + speech(600))
        ws.send_json({"type": "flush", "source": SOURCE_MIC})
        assert next_of(ws, "final")["text"]
        # the socket is still usable afterwards
        send_audio(ws, SOURCE_MIC, speech(600) + silence(500), start=index)
        assert next_of(ws, "final")["seq"] == 1


def test_flush_closes_an_utterance_that_has_no_trailing_silence():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        send_audio(ws, SOURCE_MIC, speech(800))
        ws.send_json({"type": "flush"})
        assert next_of(ws, "final")["reason"] == "flush"


def test_unparseable_control_frame_is_reported_not_fatal():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        ws.send_text("{not json")
        assert next_of(ws, "warning")["code"] == "bad_control"


def test_malformed_audio_frame_is_reported_not_fatal():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        ws.send_bytes(b"\x09\x00\x00\x00\x00\x00\x00\x00")  # bad version
        assert next_of(ws, "warning")["code"] == "bad_frame"
        send_audio(ws, SOURCE_MIC, silence(100) + speech(600) + silence(500))
        assert next_of(ws, "final")["text"]


def test_hello_must_come_first():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["code"] == "bad_hello"


def test_wrong_sample_rate_is_refused():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        ws.send_json({"type": "hello", "sample_rate": 48000, "sources": [SOURCE_MIC]})
        assert ws.receive_json()["code"] == "bad_sample_rate"


# ---------------------------------------------------------------- whose meeting this is
#
# The hello's token is optional and buys attribution, not access: it is what lets the desktop
# client list the sessions that are its user's. See `routes/stream.py`.


def signed_in(email="viewer@example.com") -> tuple[FakePersistence, str, object]:
    """A persistence layer whose control plane knows one live token."""
    control = FakeControlStore()
    account = control.accounts[email].account
    token = "a-live-token"
    control.tokens[hash_token(token)] = (account.id, datetime.now(UTC) + timedelta(hours=1))
    return FakePersistence(control=control), token, account


def test_a_token_in_the_hello_attributes_the_meeting():
    persistence, token, account = signed_in()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws, token=token)["type"] == "ready"
    assert persistence.opened["user_id"] == account.id


def test_the_connection_records_the_model_that_is_running():
    """A model chosen on the dashboard, not the environment's ``MS_WHISPER_MODEL``."""
    persistence, _, _ = signed_in()
    with make_client(persistence=persistence) as client:
        runtime = client.app.state.whisper
        runtime.active = runtime.active.model_copy(update={"whisper_model": "large-v3"})
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["model"] == "large-v3"
    assert client.app.state.settings.whisper_model != "large-v3"
    assert persistence.opened["whisper_model"] == "large-v3"


def test_a_stream_without_a_token_belongs_to_nobody():
    """What `client_cli` does, and must keep doing: transcribed and recorded, owned by no one."""
    persistence, _, _ = signed_in()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["type"] == "ready"
    assert persistence.opened["user_id"] is None


@pytest.mark.parametrize("token", ["not-a-token", "", "   "])
def test_a_token_the_store_rejects_closes_the_socket(token):
    """A *rejected* token, unlike one that could not be checked (below): a client that believed
    it was signed in would show an empty session list and no way to find out why."""
    persistence, _, _ = signed_in()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json(
                {"type": "hello", "session_id": "test", "sample_rate": 16000, "token": token}
            )
            assert ws.receive_json()["code"] == "bad_token"
    # And no meeting was opened for it.
    assert persistence.opened is None


def test_a_token_on_a_server_with_no_accounts_is_transcribed_anyway():
    """Degrades to anonymous rather than refusing.

    Transcription is entirely local, so a session must not be lost over a control plane that
    cannot answer -- and there is nothing to attribute on such a server anyway.
    """
    persistence = FakePersistence()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws, token="x")["type"] == "ready"
    assert persistence.opened["user_id"] is None


# ---------------------------------------------------------------- the profile it was started with


def test_a_profile_in_the_hello_is_copied_onto_the_meeting():
    persistence, token, account = signed_in()
    control = persistence.control
    profile = asyncio.run(
        control.create_profile(account.id, title="Backend role", content="I am a backend dev.")
    )
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws, token=token, profile_id=str(profile.id))["type"] == "ready"
    opened = persistence.opened["profile"]
    assert (opened.id, opened.title, opened.content) == (
        profile.id,
        "Backend role",
        "I am a backend dev.",
    )


@pytest.mark.parametrize("whose", ["someone-else", "missing", "garbage"])
def test_a_profile_the_account_does_not_have_is_ignored_not_refused(whose):
    """It labels the record; it must never cost a live interview."""
    persistence, token, _ = signed_in()
    control = persistence.control
    other = control.accounts["admin@example.com"].account
    theirs = asyncio.run(control.create_profile(other.id, title="Theirs", content="private"))
    profile_id = {
        "someone-else": str(theirs.id),
        "missing": "11111111-1111-4111-8111-111111111111",
        "garbage": "not-a-uuid",
    }[whose]
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws, token=token, profile_id=profile_id)["type"] == "ready"
    assert persistence.opened["profile"] is None


def test_a_profile_without_a_token_is_ignored():
    persistence, _, account = signed_in()
    profile = asyncio.run(persistence.control.create_profile(account.id, title="t", content="c"))
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws, profile_id=str(profile.id))["type"] == "ready"
    assert persistence.opened["profile"] is None


# ---------------------------------------------------------------- the prompt set it started with


def _on_plan(control, account, plan: str) -> None:
    asyncio.run(control.update_user(account.id, plan=plan))


def _prompt_set_session(plan: str, *, whose: str = "mine", with_token: bool = True):
    """Run one ask with a prompt set named in the hello; return what each engine was sent."""
    persistence, token, account = signed_in()
    control = persistence.control
    _on_plan(control, account, plan)
    owner = account if whose == "mine" else control.accounts["admin@example.com"].account
    row = asyncio.run(
        control.create_prompt_set(
            owner.id,
            tag="Terse",
            answer_contract="ANSWER IN ONE LINE.",
            quick_contract="BRIDGE IN THREE WORDS.",
        )
    )
    primary = FakeAnswerEngine(["ok"])
    quick = FakeAnswerEngine(["MORE\n", "hm"])
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, persistence=persistence
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            extra = {"prompt_set_id": str(row.id)}
            assert hello(ws, token=token if with_token else None, **extra)["type"] == "ready"
            ask(ws)
            drain_answer(ws)
    return primary.calls[0][0], quick.calls[0][0]


@pytest.mark.parametrize("plan", ["pro", "max"])
def test_a_paid_plan_answers_under_its_own_prompt_set(plan):
    from contracts import OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT

    answer, bridge = _prompt_set_session(plan)
    assert answer.endswith("ANSWER IN ONE LINE.")
    assert bridge.endswith("BRIDGE IN THREE WORDS.")
    assert OUTPUT_CONTRACT not in answer
    assert QUICK_OUTPUT_CONTRACT not in bridge


@pytest.mark.parametrize(
    ("plan", "whose", "with_token"),
    [("free", "mine", True), ("pro", "theirs", True), ("pro", "mine", False)],
    ids=["free-plan", "someone-elses-set", "no-token"],
)
def test_otherwise_the_server_prompts_are_used(plan, whose, with_token):
    """Ignored rather than refused, like a profile: it must never cost a live interview."""
    from contracts import OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT

    answer, bridge = _prompt_set_session(plan, whose=whose, with_token=with_token)
    assert answer.endswith(OUTPUT_CONTRACT)
    assert bridge.endswith(QUICK_OUTPUT_CONTRACT)


def test_source_restart_resets_the_timeline():
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        send_audio(ws, SOURCE_MIC, silence(100) + speech(600) + silence(500), start=5_000_000)
        assert next_of(ws, "final")["start"] > 300
        ws.send_json({"type": "source_restart", "source": SOURCE_MIC, "reason": "test"})
        send_audio(ws, SOURCE_MIC, silence(100) + speech(600) + silence(500), start=0)
        assert next_of(ws, "final")["start"] == pytest.approx(0.0, abs=0.15)


def test_overload_is_reported_rather_than_silently_dropped():
    # A slow model plus a burst of utterances must overflow the per-source queue.
    slow = FakeTranscriber(delay=0.4)
    with make_client(slow, pending_per_source=1) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            index = 0
            for _ in range(8):
                index = send_audio(ws, SOURCE_MIC, speech(400) + silence(400), start=index)
            assert next_of(ws, "warning")["code"] == "overload"


def test_disconnect_still_delivers_the_last_utterance():
    """The last sentence of a meeting must survive the client hanging up.

    The transcriber is deliberately slow so the utterance is still inside the model when the
    client says goodbye: shutdown has to wait for in-flight work, not just for the queue to
    look empty.
    """
    with make_client(FakeTranscriber(delay=0.5)) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_MIC, speech(900))  # no trailing silence, no flush
            ws.send_json({"type": "bye"})
            final = next_of(ws, "final")
            assert final["source"] == SOURCE_MIC
            assert final["text"]
            assert final["reason"] == "flush"


def test_echo_from_the_microphone_is_suppressed():
    """Same speech on both sources (laptop speakers) must print once, as 'They:'."""
    transcriber = FakeTranscriber(texts=["the migration is scheduled for next tuesday"])
    with make_client(
        transcriber, echo_suppression=True, echo_hold_ms=50, suppress_immediate_repeat=False
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            audio = silence(100) + speech(800) + silence(500)
            send_audio(ws, SOURCE_SPEAKER, audio)
            send_audio(ws, SOURCE_MIC, audio)
            first = next_of(ws, "final")
            assert first["source"] == SOURCE_SPEAKER
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "bye"})
            messages = []
            with pytest.raises(WebSocketDisconnect):
                while True:
                    messages.append(ws.receive_json())
    assert not [m for m in messages if m.get("type") == "final"]
    assert [m for m in messages if m.get("code") == "echo"]


def test_genuine_cross_talk_is_not_suppressed():
    """Overlapping in time but different words: both lines must survive the *text* test.

    The acoustic test is off here: this sends the same audio on both sources, which is what an
    echo sounds like, and it would rightly catch it. It has its own tests below.
    """
    transcriber = FakeTranscriber(texts=["can we push that to thursday", "totally different"])
    with make_client(
        transcriber, echo_suppression=True, echo_hold_ms=50, echo_acoustic=False
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            audio = silence(100) + speech(800) + silence(500)
            send_audio(ws, SOURCE_SPEAKER, audio)
            send_audio(ws, SOURCE_MIC, audio)
            sources = {next_of(ws, "final")["source"] for _ in range(2)}
    assert sources == {SOURCE_MIC, SOURCE_SPEAKER}


def own_voice() -> bytes:
    """Speech with its own rhythm: syllables and pauses that do not line up with `speech()`."""
    parts = [silence(400)]
    for i, (on, off) in enumerate(
        [(220, 90), (160, 140), (300, 70), (180, 200), (260, 110), (140, 90)]
    ):
        parts += [speech(on, f0=210, seed=i), silence(off)]
    return b"".join(parts) + silence(500)


def test_an_echo_with_different_words_is_caught_by_its_sound():
    """What laptop speakers actually produce: the mic's copy transcribed as other words.

    Text alone cannot catch this -- "Robert killing" came back as "Robert Kelly" -- but the
    mic's loudness follows the speaker's syllable for syllable.
    """
    transcriber = FakeTranscriber(
        texts=["i'm a senior network engineer", "i'm the senior director"]
    )
    with make_client(transcriber, echo_suppression=True, echo_hold_ms=50) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            audio = silence(100) + speech(1600) + silence(500)
            send_audio(ws, SOURCE_SPEAKER, audio)
            send_audio(ws, SOURCE_MIC, audio)
            assert next_of(ws, "final")["source"] == SOURCE_SPEAKER
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "bye"})
            messages = []
            with pytest.raises(WebSocketDisconnect):
                while True:
                    messages.append(ws.receive_json())
    assert not [m for m in messages if m.get("type") == "final"]


def test_an_echo_is_caught_before_the_speaker_channel_has_cut_its_turn():
    """The interviewer is still talking -- their utterance is not cut, so the speaker channel
    has no speech interval yet -- when the mic's copy of it comes back. The sound test must not
    wait for one: that gate is what let most echo through untested."""
    transcriber = FakeTranscriber(texts=["i'm the senior director"])
    with make_client(transcriber, echo_suppression=True, echo_hold_ms=50) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            audio = silence(100) + speech(1600)
            # No trailing silence on the speaker side: their turn is still open.
            send_audio(ws, SOURCE_SPEAKER, audio)
            send_audio(ws, SOURCE_MIC, audio + silence(800))
            # Whichever comes first: the echo warning, or the mic final it should have stopped.
            first = next_of(ws, "warning", "final")
            ws.send_json({"type": "bye"})
            messages = []
            with pytest.raises(WebSocketDisconnect):
                while True:
                    messages.append(ws.receive_json())
    assert first["type"] == "warning" and first["code"] == "echo", first
    assert not [m for m in messages if m.get("type") == "final" and m["source"] == SOURCE_MIC]


def test_your_own_voice_over_theirs_survives_the_sound_test():
    """Talking over the interviewer is not echo: different rhythm, so both lines stay."""
    transcriber = FakeTranscriber(texts=["can we push that to thursday", "totally different"])
    with make_client(transcriber, echo_suppression=True, echo_hold_ms=50) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, silence(100) + speech(1600) + silence(500))
            send_audio(ws, SOURCE_MIC, own_voice())
            sources = {next_of(ws, "final")["source"] for _ in range(2)}
    assert sources == {SOURCE_MIC, SOURCE_SPEAKER}


def test_an_echoed_live_caption_is_taken_off_the_screen():
    """The mic's caption of the meeting audio shows briefly, then is cleared, not left up."""
    engine = FakeCaptionEngine(["our network", "our network is primarily"])
    with make_client(
        FakeTranscriber(texts=["our network is primarily"]),
        caption_engine=engine,
        echo_suppression=True,
        echo_hold_ms=50,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            audio = silence(100) + speech(1800) + silence(800)
            # Interleaved, as a real client sends them, so each mic frame has its speaker
            # counterpart on the server already.
            for offset in range(0, len(audio), 1280):
                send_audio(ws, SOURCE_SPEAKER, audio[offset : offset + 1280], start=offset // 2)
                send_audio(ws, SOURCE_MIC, audio[offset : offset + 1280], start=offset // 2)
            ws.send_json({"type": "bye"})
            messages = []
            with pytest.raises(WebSocketDisconnect):
                while True:
                    messages.append(ws.receive_json())
    # The echoed segment only. The fake caption engine replays its script after every cut,
    # silence included, which a real model does not; that later segment proves nothing here.
    mic = [
        m["text"]
        for m in messages
        if m.get("type") == "partial" and m["source"] == SOURCE_MIC and m["start"] < 1.9
    ]
    assert mic and mic[0], "expected the mic caption to show before it was recognised as echo"
    # Cleared once, and nothing from that echo put back up afterwards.
    assert mic.count("") == 1
    assert mic[-1] == ""
    assert not [m for m in messages if m.get("type") == "final" and m["source"] == SOURCE_MIC]


def interviewer(seconds: float) -> bytes:
    """Their voice: syllables and pauses at their own irregular rhythm."""
    rng = np.random.default_rng(11)
    parts, total = [silence(200)], 200
    while total < seconds * 1000:
        on, off = int(rng.integers(120, 320)), int(rng.integers(60, 260))
        parts += [speech(on, f0=120, seed=total), silence(off)]
        total += on + off
    return b"".join(parts)


def through_the_speakers(audio: bytes, delay_ms: int = 60, gain: float = 0.08) -> bytes:
    """What the mic hears of it on laptop speakers: later, much quieter, over a faint hiss."""
    x = np.frombuffer(silence(delay_ms) + audio, "<i2")[: len(audio) // 2] * gain
    x = x + np.random.default_rng(5).standard_normal(len(x)) * 20
    return np.clip(x, -32768, 32767).astype("<i2").tobytes()


def run_mic(mic: bytes, speaker: bytes, **overrides):
    """Drive a Session directly and collect what the mic's segmenter hands the transcriber."""
    from session import Session

    env, _ = split_overrides({**TEST_SETTINGS, "echo_suppression": True, **overrides})
    session = Session(
        session_id="t",
        settings=Settings(_env_file=None, **env),
        transcriber=FakeTranscriber(),
        sources=[SOURCE_MIC, SOURCE_SPEAKER],
    )
    cut = []
    session._enqueue = lambda state, u: cut.append(u) if state.source == SOURCE_MIC else None
    base = 48_000  # the desktop client's clock does not start at zero
    for offset in range(0, min(len(mic), len(speaker)), 640):
        session.on_audio(SOURCE_SPEAKER, base + offset // 2, speaker[offset : offset + 640])
        session.on_audio(SOURCE_MIC, base + offset // 2, mic[offset : offset + 640])
    return cut, session


def test_once_echo_is_heard_the_meeting_audio_never_opens_a_mic_utterance():
    """The interviewer through laptop speakers, with the server too far behind to have their
    own line to compare against: the mic must not turn it into "You:" lines."""
    theirs = interviewer(12)
    cut, session = run_mic(through_the_speakers(theirs), theirs)
    assert session._echo_heard_at is not None
    assert session._echo_gate is not None and session._echo_gate.vetoed > 100
    # The first second or two, before echo has been heard, still reach the utterance tests.
    assert sum(u.duration for u in cut) < 3.0
    assert all(u.end < 3.0 + 4.0 for u in cut), [(u.start, u.end) for u in cut]

    ungated, _ = run_mic(through_the_speakers(theirs), theirs, echo_gate=False)
    assert sum(u.duration for u in ungated) > 6.0


def test_with_headphones_talking_over_them_is_kept():
    """No echo is ever heard, so the gate never arms, whatever it learned from your voice."""
    theirs = interviewer(8)
    yours = silence(2000) + speech(2500, f0=210, amplitude=9000, seed=4) + silence(3500)
    cut, session = run_mic(yours, theirs)
    assert session._echo_heard_at is None
    # Split by the test settings' 2 s hard cut, but all of it, and nothing else.
    assert cut and cut[0].start == pytest.approx(2.0 + 3.0, abs=0.35)
    assert sum(u.duration for u in cut) == pytest.approx(2.5, abs=0.3)


STRICT_TEXTS = [
    "bridges carry heavy freight",
    "violins sound sweetest indoors",
    "quarterly budgets frighten managers",
    "penguins waddle across glaciers",
    "copper wiring conducts electricity",
    "orchards bloom during springtime",
    "telescopes reveal distant galaxies",
    "bakers knead dough before sunrise",
    "submarines dive beneath icebergs",
    "lanterns flicker along harbors",
    "volcanoes erupt without warning",
    "chess grandmasters ponder endgames",
    "falcons hunt above canyons",
    "tailors stitch tweed jackets",
    "rivers erode limestone cliffs",
    "astronauts orbit planet earth",
]


def strict_meeting(**overrides) -> list[dict]:
    """Echo heard first, then you over the interviewer, then you while they listen."""
    theirs = interviewer(8)
    yours = speech(1500, f0=210, amplitude=9000, seed=4)
    mic = (
        through_the_speakers(theirs)  # 0-8 s: the echo that arms it
        + silence(500)
        + yours  # 8.5-10 s: said over them
        + silence(1500)
        + yours  # 11.5-13 s: said into a quiet call
        + silence(1000)
    )
    speaker = theirs + interviewer(3.5) + silence(len(mic) // 32 - 11_500)
    # Lines with no words in common, so the text test never mistakes one for another.
    transcriber = FakeTranscriber(texts=STRICT_TEXTS)
    with make_client(transcriber, echo_suppression=True, echo_hold_ms=50, **overrides) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            for offset in range(0, len(mic), 1280):
                send_audio(ws, SOURCE_SPEAKER, speaker[offset : offset + 1280], start=offset // 2)
                send_audio(ws, SOURCE_MIC, mic[offset : offset + 1280], start=offset // 2)
            ws.send_json({"type": "bye"})
            messages = []
            with pytest.raises(WebSocketDisconnect):
                while True:
                    messages.append(ws.receive_json())
    return messages


def test_once_echo_is_heard_what_is_said_over_the_meeting_is_dropped():
    """The echo the two tests are unsure of comes back as "You:" lines every few minutes, so
    once the mic is known to hear the meeting, a line said over it is not trusted."""
    messages = strict_meeting()
    mic = [m for m in messages if m.get("type") == "final" and m["source"] == SOURCE_MIC]
    assert not [m for m in mic if 8.0 <= m["start"] < 10.5], mic
    assert [m for m in mic if m["start"] >= 11.0], mic
    warning = next(m for m in messages if m.get("code") == "echo")
    assert "while they are talking" in warning["message"]


def test_once_echo_is_heard_captions_said_over_the_meeting_stay_hidden():
    messages = strict_meeting(caption_engine=EagerCaptionEngine())
    shown = [
        m
        for m in messages
        if m.get("type") == "partial" and m["source"] == SOURCE_MIC and m["text"]
    ]
    assert not [m for m in shown if 8.0 <= m["start"] < 10.5], shown
    assert [m for m in shown if m["start"] >= 11.0], shown


def test_strict_mode_can_be_turned_off():
    mic = [
        m
        for m in strict_meeting(echo_strict=False)
        if m.get("type") == "final" and m["source"] == SOURCE_MIC
    ]
    assert [m for m in mic if 8.0 <= m["start"] < 10.5], mic


class EagerCaptionStream:
    """A decoder that writes words for anything at all, the way a real one does for noise."""

    def __init__(self) -> None:
        self._n = 0

    async def feed(self, audio, *, speaking: bool = True):
        from captions import split_trailing_word

        self._n += 1
        return split_trailing_word(" ".join(["word"] * self._n))

    def reset(self) -> None:
        self._n = 0

    async def flush(self):
        return None

    def close(self) -> None:
        return None


class EagerCaptionEngine(FakeCaptionEngine):
    def create_stream(self):
        return EagerCaptionStream()


def test_mic_captions_wait_for_a_voice():
    """Room noise is decoded into words by a streaming model; none of them may reach the
    screen as yours, and the caption of what you then say must not start with them."""
    with make_client(FakeTranscriber(), caption_engine=EagerCaptionEngine()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            index = send_audio(ws, SOURCE_MIC, clicks(1500))
            send_audio(ws, SOURCE_MIC, speech(600) + silence(400), start=index)
            final = next_of(ws, "final")
            ws.send_json({"type": "bye"})
            messages = []
            with pytest.raises(WebSocketDisconnect):
                while True:
                    messages.append(ws.receive_json())
    mic = [m for m in messages if m.get("type") == "partial" and m["source"] == SOURCE_MIC]
    assert final["source"] == SOURCE_MIC
    shown = [m for m in mic if m["text"]]
    # The final is read first, so the captions that preceded it are not in `messages`; what
    # is left must all belong to the speech, never to the noise before it.
    assert all(m["start"] >= 1.2 for m in shown), shown


# ---------------------------------------------------------------- live captions


def test_captions_arrive_while_speech_is_still_in_progress():
    """The point of the whole feature: text before the speaker stops talking."""
    engine = FakeCaptionEngine(["what", "what your", "what your country"])
    with make_client(FakeTranscriber(), caption_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ready = hello(ws)
            assert ready["partials"] is True
            assert ready["captions"] == "fake captions"
            # Speech with no trailing silence: no final can exist yet.
            send_audio(ws, SOURCE_SPEAKER, speech(1000))
            caption = next_of(ws, "partial")

    assert caption["source"] == SOURCE_SPEAKER
    assert caption["text"]
    assert "seq" not in caption  # the utterance has not been counted yet


def test_committed_caption_text_is_a_prefix_and_only_grows():
    engine = FakeCaptionEngine(
        ["the", "the migration", "the migration is", "the migration is scheduled"]
    )
    with make_client(FakeTranscriber(), caption_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(1000))
            seen = [next_of(ws, "partial") for _ in range(4)]

    for message in seen:
        # The client slices text by len(committed), so this has to hold.
        assert message["text"].startswith(message.get("committed", ""))
    committed = [m.get("committed", "") for m in seen]
    for earlier, later in zip(committed, committed[1:], strict=False):
        assert later.startswith(earlier)


def test_only_the_trailing_word_is_provisional():
    engine = FakeCaptionEngine(["what your coun"])
    with make_client(FakeTranscriber(), caption_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(1000))
            caption = next_of(ws, "partial")
    # Streaming output is append-only, so everything but the word being spelled out is settled.
    assert caption["committed"] == "what your"
    assert caption["text"] == "what your coun"


def test_a_final_still_follows_the_captions():
    engine = FakeCaptionEngine(["the accur"])
    with make_client(
        FakeTranscriber(texts=["the accurate version"]), caption_engine=engine
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            final = next_of(ws, "final")
    assert final["text"] == "the accurate version"
    assert final["seq"] == 0


def test_caption_segments_are_cut_where_utterances_are():
    """Caption lines and finals must describe the same span."""
    engine = FakeCaptionEngine(["first", "first line"])
    with make_client(FakeTranscriber(), caption_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws, sources=[SOURCE_SPEAKER])
            index = send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            next_of(ws, "final")
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500), start=index)
            next_of(ws, "final")
    assert engine.streams, "no caption stream was created"
    assert engine.streams[0].resets >= 1


def test_captions_get_float32_audio_not_int16():
    """sherpa-onnx silently accepts int16 and quietly degrades, so this must not regress."""
    engine = FakeCaptionEngine(["anything"])
    with make_client(FakeTranscriber(), caption_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws, sources=[SOURCE_SPEAKER])
            send_audio(ws, SOURCE_SPEAKER, speech(400))
            next_of(ws, "partial")
    assert engine.streams[0].fed_dtypes
    assert set(engine.streams[0].fed_dtypes) == {"float32"}


def test_engine_off_yields_finals_only():
    with make_client(FakeTranscriber(), caption_engine=None) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ready = hello(ws)
            assert ready["partials"] is False
            assert ready["captions"] is None
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            assert next_of(ws, "partial", "final")["type"] == "final"


def test_captions_are_skipped_while_the_engine_is_still_loading():
    class _SlowToLoad(FakeCaptionEngine):
        async def load_async(self) -> None:
            return None  # never finishes loading

    engine = _SlowToLoad(["never sent"], loaded=False)
    with make_client(FakeTranscriber(texts=["only the final"]), caption_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            assert next_of(ws, "partial", "final")["type"] == "final"


def test_a_caption_failure_does_not_stop_the_transcript():
    class _Broken(FakeCaptionEngine):
        def create_stream(self):
            stream = super().create_stream()

            async def boom(audio, *, speaking=True):
                raise RuntimeError("decoder exploded")

            stream.feed = boom
            return stream

    with make_client(FakeTranscriber(texts=["still working"]), caption_engine=_Broken()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            assert next_of(ws, "warning")["code"] == "captions_failed"
            assert next_of(ws, "final")["text"] == "still working"


# ---------------------------------------------------------------- answers


def ask(ws, *, ask_id="a1", prompt="help me", transcript="They: tell me about VPCs") -> None:
    ws.send_json(
        {
            "type": "ask",
            "ask_id": ask_id,
            "system_prompt": prompt,
            "transcript": transcript,
        }
    )


def drain_answer(ws, ask_id="a1") -> tuple[str, str]:
    """Read one answer stream to its end, returning ``(text, reason)``."""
    text = ""
    for _ in range(200):
        message = ws.receive_json()
        if message.get("ask_id") != ask_id:
            continue
        if message["type"] == "answer_delta":
            text += message["text"]
        elif message["type"] == "answer_end":
            return text, message["reason"]
    raise AssertionError("answer never ended")


def test_an_ask_streams_an_answer():
    engine = FakeAnswerEngine(["Sure. ", "Start with ", "a hub and spoke."])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert next_of(ws, "answer_start")["ask_id"] == "a1"
            text, reason = drain_answer(ws)
    # Concatenation, not just arrival: proves nothing was dropped or reordered on the way out.
    assert text == "Sure. Start with a hub and spoke."
    assert reason == "stop"


def test_the_transcript_reaches_the_provider_verbatim():
    engine = FakeAnswerEngine(["ok"])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, prompt="you are a candidate", transcript="They: why us?")
            drain_answer(ws)
    assert engine.calls[0][1] == "They: why us?"


def test_the_output_contract_is_appended_to_the_client_prompt():
    """The guardrail is applied in the session, so every engine gets it -- assert that it is.

    The server's brief comes first and the client's notes survive intact under their heading;
    the server's formatting contract follows them, which is what stops an answer coming back
    as a table full of emoji.
    """
    from contracts import OUTPUT_CONTRACT

    engine = FakeAnswerEngine(["ok"])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, prompt="you are a candidate", transcript="They: why us?")
            drain_answer(ws)

    from contracts import ANSWER_BRIEF, NOTES_HEADING

    sent = engine.calls[0][0]
    assert sent.startswith(ANSWER_BRIEF)
    assert f"{NOTES_HEADING}\n\nyou are a candidate" in sent
    assert sent.endswith(OUTPUT_CONTRACT)


def test_an_ask_without_an_engine_still_terminates():
    """The one failure this feature cannot have is a "thinking" indicator that never clears."""
    with make_client(answer_engine=None) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ready = hello(ws)
            assert ready["answers"] is None
            ask(ws)
            assert next_of(ws, "warning")["code"] == "answer_unavailable"
            end = next_of(ws, "answer_end")
            assert (end["ask_id"], end["reason"]) == ("a1", "unavailable")


def test_ready_advertises_the_answer_engine():
    with make_client(answer_engine=FakeAnswerEngine()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["answers"] == "fake answers"


def test_a_second_ask_supersedes_the_first():
    engine = FakeAnswerEngine(["one ", "two ", "three"], delay=0.2)
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, ask_id="first")
            next_of(ws, "answer_start")
            ask(ws, ask_id="second")
            # The abandoned stream reports its own end, under its own id.
            first_end = next_of(ws, "answer_end")
            assert (first_end["ask_id"], first_end["reason"]) == ("first", "superseded")
            assert drain_answer(ws, "second")[1] == "stop"


def test_a_provider_failure_is_reported_and_not_fatal():
    from answers import AnswerError

    engine = FakeAnswerEngine(error=AnswerError("answer_upstream", "groq is down"))
    with make_client(FakeTranscriber(texts=["still working"]), answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert next_of(ws, "error")["code"] == "answer_upstream"
            assert drain_answer(ws)[1] == "error"
            # The session survives: transcription keeps working afterwards.
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            assert next_of(ws, "final")["text"] == "still working"


def test_an_answer_with_no_text_is_named_and_explained():
    """The failure that is impossible to diagnose from outside: "thinking..." then nothing.

    A reasoning model can spend the entire token budget thinking and emit no answer at all.
    Measured against Groq: gpt-oss-120b produced 1753 characters of hidden reasoning and
    zero answer tokens. Reporting that as `stop` tells the candidate nothing.
    """
    engine = FakeAnswerEngine([], finish_reason="length")
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            warning = next_of(ws, "warning")
            assert warning["code"] == "answer_empty"
            assert "answer_reasoning_effort" in warning["message"]
            assert drain_answer(ws)[1] == "empty"


def test_a_truncated_answer_says_so_rather_than_looking_complete():
    engine = FakeAnswerEngine(["cut off mid-"], finish_reason="length")
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            text, reason = drain_answer(ws)
    assert text == "cut off mid-"
    assert reason == "length"


def test_a_complete_answer_still_reports_stop():
    engine = FakeAnswerEngine(["all of it"], finish_reason="stop")
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert drain_answer(ws) == ("all of it", "stop")


def test_a_stalled_provider_is_distinguished_from_an_error():
    from answers import AnswerError

    engine = FakeAnswerEngine(error=AnswerError("answer_stalled", "stopped sending"))
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert drain_answer(ws)[1] == "stalled"


def test_an_unexpected_provider_exception_still_ends_the_answer():
    engine = FakeAnswerEngine(error=RuntimeError("boom"))
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert next_of(ws, "error")["code"] == "answer_failed"
            assert drain_answer(ws)[1] == "error"


def test_an_answer_times_out_rather_than_hanging():
    engine = FakeAnswerEngine(["slow"], delay=5.0)
    with make_client(answer_engine=engine, answer_total_timeout_s=0.1) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert drain_answer(ws)[1] == "timeout"


def test_deltas_are_coalesced():
    """One WebSocket frame per token would swamp a queue that drops when full."""
    pieces = [c for c in "a rather long answer streamed one character at a time"]
    engine = FakeAnswerEngine(list(pieces))
    with make_client(answer_engine=engine, answer_delta_flush_ms=500) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            deltas = 0
            text = ""
            while True:
                message = ws.receive_json()
                if message["type"] == "answer_delta":
                    deltas += 1
                    text += message["text"]
                elif message["type"] == "answer_end":
                    break
    assert text == "".join(pieces)
    assert deltas < len(pieces)


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "ask", "system_prompt": "p", "transcript": "t"},  # no ask_id
        {"type": "ask", "ask_id": "", "system_prompt": "p", "transcript": "t"},
        {"type": "ask", "ask_id": 7, "system_prompt": "p", "transcript": "t"},
    ],
)
def test_an_ask_with_no_usable_id_is_warned_about(payload):
    engine = FakeAnswerEngine()
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ws.send_json(payload)
            assert next_of(ws, "warning")["code"] == "bad_ask"
    assert engine.calls == []


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        # No prompt: still malformed, and still caught synchronously in `on_ask`.
        ({"type": "ask", "ask_id": "a1", "transcript": "t"}, "bad_ask"),
        # No transcript, or a blank one, is no longer malformed -- the field is an optional
        # fallback now, and a client told the server owns the transcript stops sending it. So
        # these are refused one step later, by `_run_ask`, once it knows that neither the
        # server nor the client has anything to answer from.
        ({"type": "ask", "ask_id": "a1", "system_prompt": "p"}, "no_transcript"),
        (
            {"type": "ask", "ask_id": "a1", "system_prompt": "p", "transcript": "   "},
            "no_transcript",
        ),
    ],
)
def test_a_malformed_ask_is_rejected_but_still_ends(payload, code):
    """Whichever gate refuses it, the invariant is the same: one warning, one answer_end, and
    no provider request."""
    engine = FakeAnswerEngine()
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ws.send_json(payload)
            assert next_of(ws, "warning")["code"] == code
            assert next_of(ws, "answer_end")["reason"] == "error"
    assert engine.calls == []


def test_an_oversized_ask_is_refused():
    engine = FakeAnswerEngine()
    with make_client(answer_engine=engine, answer_max_request_chars=50) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, transcript="x" * 500)
            assert next_of(ws, "warning")["code"] == "bad_ask"
            assert next_of(ws, "answer_end")["reason"] == "error"
    assert engine.calls == []


def test_closing_while_an_answer_streams_does_not_hang():
    """A provider that stops sending must not hold the socket for the whole drain timeout."""
    engine = FakeAnswerEngine(["partial"], stall=True)
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            ws.send_json({"type": "bye"})
            with pytest.raises(WebSocketDisconnect):
                for _ in range(50):
                    ws.receive_json()


# ---------------------------------------------------------------- the pre-answer stage


def drain_staged_answer(ws, ask_id="a1") -> tuple[list[tuple[str, str]], str]:
    """Read one answer to its end, returning ``([(stage, text), ...], reason)``.

    Stages are kept per delta rather than concatenated, because the ordering between them is
    most of what these tests are about.
    """
    deltas: list[tuple[str, str]] = []
    for _ in range(400):
        message = ws.receive_json()
        if message.get("ask_id") != ask_id:
            continue
        if message["type"] == "answer_delta":
            deltas.append((message.get("stage", "primary"), message["text"]))
        elif message["type"] == "answer_end":
            return deltas, message["reason"]
    raise AssertionError("answer never ended")


def staged_text(deltas, stage: str) -> str:
    return "".join(text for got, text in deltas if got == stage)


def collect_until_end(ws, ask_id="a1") -> list[dict]:
    """Every message up to and including this ask's ``answer_end``.

    Needed wherever a test cares about a warning or error *and* about the text around it:
    `next_of` discards what it passes, and the pre-answer's deltas are what it would discard.
    """
    seen: list[dict] = []
    for _ in range(400):
        message = ws.receive_json()
        seen.append(message)
        if message["type"] == "answer_end" and message.get("ask_id") == ask_id:
            return seen
    raise AssertionError("answer never ended")


def staged_from(seen) -> tuple[list[tuple[str, str]], str]:
    deltas = [(m.get("stage", "primary"), m["text"]) for m in seen if m["type"] == "answer_delta"]
    end = next(m for m in seen if m["type"] == "answer_end")
    return deltas, end["reason"]


def test_the_pre_answer_arrives_before_the_full_answer():
    """The ordinary case: the bridge lands while the answer is still being written."""
    quick = FakeAnswerEngine(["The short version is ", "I would stabilise the write path."])
    primary = FakeAnswerEngine(["There are three things ", "going on here."], first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            start = next_of(ws, "answer_start")
            deltas, reason = drain_staged_answer(ws)

    # The client is told which stage speaks first, and which model wrote each half.
    assert start["stage"] == "quick"
    assert start["quick_model"] == "fake answers"
    stages = [stage for stage, _ in deltas]
    assert stages == sorted(stages, key=lambda s: 0 if s == "quick" else 1)
    assert staged_text(deltas, "quick") == "The short version is I would stabilise the write path."
    assert staged_text(deltas, "primary") == "There are three things going on here."
    assert reason == "stop"


def test_the_full_answer_is_held_until_the_pre_answer_finishes():
    """The test that fails on any implementation forwarding both stages live.

    The answer is complete while the bridge is still mid-sentence, and must wait anyway: the
    candidate reads one region top to bottom, and text that rearranges itself while being
    spoken is worse than text that arrives a moment later.
    """
    quick = FakeAnswerEngine(["one ", "two ", "three"], delay=0.05)
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.07)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            deltas, reason = drain_staged_answer(ws)

    stages = [stage for stage, _ in deltas]
    assert stages == sorted(stages, key=lambda s: 0 if s == "quick" else 1)
    assert staged_text(deltas, "quick") == "one two three"
    assert staged_text(deltas, "primary") == "the full answer"
    assert reason == "stop"


def test_a_stalled_pre_answer_does_not_hold_the_full_answer_for_long():
    """answer_quick_total_timeout_s is a display deadline, not just a request deadline."""
    quick = FakeAnswerEngine(["half a sent"], stall=True)
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, answer_quick_total_timeout_s=0.1
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            deltas, reason = drain_staged_answer(ws)

    # Whatever the bridge managed is kept; the answer is complete and unaffected.
    assert staged_text(deltas, "primary") == "the full answer"
    assert reason == "stop"


def test_without_a_pre_answer_engine_nothing_changes():
    primary = FakeAnswerEngine(["just the one answer"])
    with make_client(answer_engine=primary, quick_answer_engine=None) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ready = hello(ws)
            assert ready["answers_quick"] is None
            ask(ws)
            start = next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    assert start["stage"] == "primary"
    assert "quick_model" not in start
    assert all(stage == "primary" for stage, _ in deltas)
    assert staged_text(deltas, "primary") == "just the one answer"
    assert reason == "stop"
    # No bridge means no verdict is ever written, so an ask can never end early.
    assert "quick_only" not in end_of(seen)


@pytest.mark.parametrize(
    "broken",
    [
        {"error": AnswerError("answer_auth", "groq rejected the API key")},
        {"error": RuntimeError("boom")},
        {"pieces": []},
    ],
)
def test_a_failing_pre_answer_is_invisible(broken):
    """A bonus that fails has to fail silently: the answer arrives as it would have anyway.

    Not even a warning frame. An operator problem belongs in the log and in /healthz, where
    it is discoverable before an interview -- a red line on screen mid-question costs more
    than the bridge is worth.
    """
    quick = FakeAnswerEngine(**broken)
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    assert [m for m in seen if m["type"] in ("error", "warning")] == []
    assert len([m for m in seen if m["type"] == "answer_end"]) == 1
    assert reason == "stop"
    assert staged_text(deltas, "primary") == "the full answer"


def test_the_pre_answer_is_not_counted_as_answer_text():
    """`empty` has to keep meaning "the answer said nothing", bridge on screen or not."""
    quick = FakeAnswerEngine(["something to say"])
    primary = FakeAnswerEngine([], finish_reason="length", first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            # Collected rather than filtered with next_of: the bridge's deltas are on the
            # wire *before* the warning, and next_of would discard them on its way past.
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    warnings = [m for m in seen if m["type"] == "warning"]
    assert [m["code"] for m in warnings] == ["answer_empty"]
    assert staged_text(deltas, "quick") == "something to say"
    assert staged_text(deltas, "primary") == ""
    assert reason == "empty"


def test_a_failed_answer_after_a_pre_answer_still_reports_the_failure():
    quick = FakeAnswerEngine(["I would start with the write path."])
    primary = FakeAnswerEngine(
        error=AnswerError("answer_upstream", "gemini is down"), first_delay=0.05
    )
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    # The bridge is kept -- it was already spoken -- but the candidate is told that is all.
    assert [m["code"] for m in seen if m["type"] == "error"] == ["answer_upstream"]
    assert staged_text(deltas, "quick") == "I would start with the write path."
    assert staged_text(deltas, "primary") == ""
    assert reason == "error"


def test_a_second_ask_cancels_both_stages():
    quick = FakeAnswerEngine(["bridge ", "text"], delay=0.2)
    primary = FakeAnswerEngine(["one ", "two ", "three"], delay=0.2)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, ask_id="first")
            next_of(ws, "answer_start")
            ask(ws, ask_id="second")
            first_end = next_of(ws, "answer_end")
            assert (first_end["ask_id"], first_end["reason"]) == ("first", "superseded")
            seen = collect_until_end(ws, "second")
            deltas, reason = staged_from(seen)

    # Nothing from the abandoned ask leaked past its own end, and the new one answered fully.
    assert [m for m in seen if m.get("ask_id") == "first"] == []
    assert reason == "stop"
    assert staged_text(deltas, "primary") == "one two three"


@pytest.mark.parametrize(
    "broken",
    [
        {},
        {"error": AnswerError("answer_auth", "no key")},
        {"pieces": []},
        {"pieces": ["stuck"], "stall": True},
        # The path that drops the answer proper: still exactly one end, for the same ask.
        {"pieces": ["COMPLETE\n", "done"]},
    ],
)
def test_two_stages_still_produce_exactly_one_answer_end(broken):
    """The protocol's headline guarantee, re-asserted against the stage that could break it."""
    quick = FakeAnswerEngine(**broken)
    primary = FakeAnswerEngine(["answered"], first_delay=0.05)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, answer_quick_total_timeout_s=0.1
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            ends = 0
            for _ in range(200):
                message = ws.receive_json()
                if message["type"] == "answer_end":
                    ends += 1
                    break
            assert ends == 1


def test_each_stage_gets_its_own_contract():
    from contracts import OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT

    quick = FakeAnswerEngine(["bridge"])
    primary = FakeAnswerEngine(["answer"], first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, prompt="you are a candidate", transcript="They: why us?")
            drain_staged_answer(ws)

    from contracts import ANSWER_BRIEF

    for engine, contract in ((quick, QUICK_OUTPUT_CONTRACT), (primary, OUTPUT_CONTRACT)):
        assert engine.calls[0][0].startswith(ANSWER_BRIEF)
        assert "you are a candidate" in engine.calls[0][0]
        assert engine.calls[0][0].endswith(contract)
    # One transcript, two requests: the stages differ in contract, not in what they were told.
    assert quick.calls[0][1] == primary.calls[0][1] == "They: why us?"


def test_ready_advertises_both_engines():
    with make_client(
        answer_engine=FakeAnswerEngine(description="gemini:big"),
        quick_answer_engine=FakeAnswerEngine(description="groq:small"),
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ready = hello(ws)
    assert ready["answers"] == "gemini:big"
    assert ready["answers_quick"] == "groq:small"


def test_closing_during_the_pre_answer_does_not_hang():
    """The hazard is the child task: cancelled but unawaited, it still holds a response open."""
    quick = FakeAnswerEngine(["bridge"], stall=True)
    primary = FakeAnswerEngine(["answer"], delay=5.0)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            ws.send_json({"type": "bye"})
            with pytest.raises(WebSocketDisconnect):
                for _ in range(50):
                    ws.receive_json()


# ---------------------------------------------------------------- the pre-answer's verdict


def end_of(seen) -> dict:
    ends = [m for m in seen if m["type"] == "answer_end"]
    assert len(ends) == 1, f"expected exactly one answer_end, got {len(ends)}"
    return ends[0]


def test_a_complete_verdict_ends_the_ask_without_the_full_answer():
    """Some turns need no fuller answer, and on those the bridge is the whole thing."""
    quick = FakeAnswerEngine(["COMPLETE\n", "I'm based in Berlin and happy on UK hours."])
    primary = FakeAnswerEngine(["There are three things going on here."], first_delay=0.3)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    assert staged_text(deltas, "quick") == "I'm based in Berlin and happy on UK hours."
    assert staged_text(deltas, "primary") == ""
    end = end_of(seen)
    assert (end["reason"], end["quick_only"]) == ("stop", True)
    # It really was fired in parallel, and really was torn down rather than read to the end.
    assert primary.calls, "the answer proper should still have been requested"
    assert primary.aborted is True


def test_a_more_verdict_leaves_both_stages_exactly_as_they_were():
    quick = FakeAnswerEngine(["MORE\n", "The thing that drives this is the egress path,"])
    primary = FakeAnswerEngine(["There are three things going on here."], first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    stages = [stage for stage, _ in deltas]
    assert stages == sorted(stages, key=lambda s: 0 if s == "quick" else 1)
    assert staged_text(deltas, "quick") == "The thing that drives this is the egress path,"
    assert staged_text(deltas, "primary") == "There are three things going on here."
    assert reason == "stop"
    assert "quick_only" not in end_of(seen)


@pytest.mark.parametrize(
    ("pieces", "bridge"),
    [
        # One chunk, split across chunks, and with the text arriving separately.
        (["COMPLETE\nI'm fine, thanks."], "I'm fine, thanks."),
        (["COMP", "LETE", "\n", "I'm fine, thanks."], "I'm fine, thanks."),
        (["MORE\n", "the bridge"], "the bridge"),
        # Verdict only, never newline-terminated: the word must still not become the bridge.
        (["COMPLETE"], ""),
        # Absent entirely -- an older prompt, or a model that ignored the instruction.
        (["no verdict at all, just a bridge"], "no verdict at all, just a bridge"),
    ],
)
def test_the_verdict_never_reaches_the_client(pieces, bridge):
    quick = FakeAnswerEngine(pieces)
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, _ = staged_from(seen)

    text = "".join(text for _, text in deltas)
    assert "COMPLETE" not in text and "MORE" not in text
    assert staged_text(deltas, "quick") == bridge


@pytest.mark.parametrize(
    ("broken", "why"),
    [
        # A verdict and no text: there is nothing there to be complete.
        ({"pieces": ["COMPLETE\n"]}, "no text"),
        # Truncated at the token cap, so it stops mid-sentence whatever it claimed.
        ({"pieces": ["COMPLETE\n", "I'm based in"], "finish_reason": "length"}, "truncated"),
        # Died after its verdict, by timeout and by error.
        ({"pieces": ["COMPLETE\n", "half a sen"], "stall": True}, "stalled"),
        (
            {
                "pieces": ["COMPLETE\n", "half a sen"],
                "error": AnswerError("answer_upstream", "down"),
                "error_after": 2,
            },
            "errored",
        ),
    ],
)
def test_a_verdict_is_only_believed_from_a_bridge_that_finished(broken, why):
    """Every way of disbelieving it defaults to running the answer proper.

    That is the recoverable direction: a redundant essay costs some screen the candidate can
    skip past, a missing one costs the interview.
    """
    quick = FakeAnswerEngine(**broken)
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, answer_quick_total_timeout_s=0.1
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    assert staged_text(deltas, "primary") == "the full answer", why
    end = end_of(seen)
    assert (end["reason"], "quick_only" in end) == ("stop", False)
    # And a bridge failure is still invisible, however it failed.
    assert [m for m in seen if m["type"] in ("error", "warning")] == []


def test_the_setting_can_refuse_to_let_the_bridge_finish():
    """The valve for a model that over-claims. It governs the verdict, not the prompt."""
    quick = FakeAnswerEngine(["COMPLETE\n", "I'm based in Berlin."])
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, answer_quick_can_finish=False
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, reason = staged_from(seen)

    assert staged_text(deltas, "quick") == "I'm based in Berlin."
    assert staged_text(deltas, "primary") == "the full answer"
    assert "quick_only" not in end_of(seen)
    # The verdict was still asked for, parsed and stripped -- only honouring it changed.
    assert "COMPLETE" not in "".join(text for _, text in deltas)


def test_a_skipped_answer_reports_no_error():
    """A provider failure at 0.2s is not the candidate's problem on an ask already answered.

    This is what the deferred frames are for: the answer proper records what it wanted to say
    and the orchestrator drops it along with the stage.
    """
    quick = FakeAnswerEngine(["COMPLETE\n", "I'm based in Berlin."])
    primary = FakeAnswerEngine(
        error=AnswerError("answer_upstream", "gemini is down"), first_delay=0.02
    )
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)
            deltas, _ = staged_from(seen)

    assert [m for m in seen if m["type"] in ("error", "warning")] == []
    assert staged_text(deltas, "quick") == "I'm based in Berlin."
    end = end_of(seen)
    assert (end["reason"], end["quick_only"]) == ("stop", True)


def test_a_skipped_answer_cannot_warn_that_it_was_empty():
    """`empty` is a diagnosis about an answer that was going to be shown."""
    quick = FakeAnswerEngine(["COMPLETE\n", "I'm based in Berlin."])
    primary = FakeAnswerEngine([], finish_reason="length", first_delay=0.02)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            seen = collect_until_end(ws)

    assert [m for m in seen if m["type"] == "warning"] == []
    assert end_of(seen)["reason"] == "stop"


def test_the_bridge_gets_the_recent_transcript_and_the_answer_gets_all_of_it():
    """The two stages read different amounts on purpose; a future edit must not re-unify them."""
    from answers import TRANSCRIPT_OMITTED_MARKER

    transcript = "\n".join(
        [f"They: question number {n} about the migration" for n in range(40)]
        + ["They (still speaking): so how would you do it differently"]
    )
    quick = FakeAnswerEngine(["MORE\n", "the bridge"])
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, answer_quick_context_chars=200
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, transcript=transcript)
            next_of(ws, "answer_start")
            drain_staged_answer(ws)

    sent_to_quick = quick.calls[0][1]
    assert len(sent_to_quick) <= 200
    assert sent_to_quick.startswith(TRANSCRIPT_OMITTED_MARKER)
    # The question is the last line, and is the one part that can never be dropped.
    assert sent_to_quick.endswith("They (still speaking): so how would you do it differently")
    # The answer proper reasons over the interview, so it still gets every byte.
    assert primary.calls[0][1] == transcript


def test_closing_before_the_verdict_arrives_does_not_hang():
    """Covers the third task: an unawaited stage is still inside an httpx response."""
    quick = FakeAnswerEngine(["COMPLETE\n"], stall=True)
    primary = FakeAnswerEngine(["answer"], delay=5.0)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            next_of(ws, "answer_start")
            ws.send_json({"type": "bye"})
            with pytest.raises(WebSocketDisconnect):
                for _ in range(50):
                    ws.receive_json()


def test_flushing_an_unknown_source_does_not_kill_the_session():
    with make_client(FakeTranscriber(texts=["survived"])) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ws.send_json({"type": "flush", "source": 99})
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            assert next_of(ws, "final")["text"] == "survived"


# ------------------------------------------------------------------ persistence, turned off

# The rest of this file runs with no store configured, so these pin down what that means.
# Everything about the *recording* path is tested in test_persistence.py and the store's own
# tests; what matters here is that an unconfigured server is indistinguishable from the one
# that existed before persistence did.


def test_an_unconfigured_server_says_the_client_owns_the_transcript():
    """The client needs to know before it decides whether to keep sending one, and it cannot
    infer it: "kept nothing" and "kept it and will use it" look identical from outside."""
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        ready = hello(ws)
        assert ready["transcript_owner"] == "client"
        ws.send_json({"type": "bye"})


def test_healthz_reports_both_stores_as_unavailable():
    """`null`, the same convention as `captions` and `answers` -- and readiness does not
    depend on either, so a server with no database is still green."""
    with make_client() as client:
        body = client.get("/healthz").json()
        assert body["status"] == "ok"
        assert body["database"] is None
        assert body["transcript_store"] is None
        assert body["recording"] is None


def test_an_ask_is_still_answered_from_the_clients_transcript():
    """The fallback path, which is what every existing client uses."""
    engine = FakeAnswerEngine(pieces=["fine"])
    with make_client(answer_engine=engine) as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        ws.send_json(
            {
                "type": "ask",
                "ask_id": "a1",
                "system_prompt": "you are a candidate",
                "transcript": "They: what is a VPC?",
            }
        )
        assert next_of(ws, "answer_start")["ask_id"] == "a1"
        assert next_of(ws, "answer_end")["reason"] == "stop"
        # The transcript the client sent is the transcript that was answered.
        assert "what is a VPC?" in engine.calls[0][1]


def test_a_repeat_hello_for_a_different_session_id_is_ignored(caplog):
    """It now selects which meeting's transcript a connection appends to, so honouring a change
    mid-socket would splice two interviews together."""
    with make_client() as client, client.websocket_connect("/v1/stream") as ws:
        hello(ws)
        with caplog.at_level(logging.WARNING):
            ws.send_json({"type": "hello", "session_id": "someone-else", "sample_rate": 16000})
            # Round-trip something to be sure the control frame was processed.
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "bye"})
    assert "different session_id" in caplog.text


# ------------------------------------------------------------------ persistence, turned on

# A fake store rather than a real one: what matters here is what the *server* does with a
# transcript it owns, and the interesting cases -- empty, broken, hanging -- are inconvenient
# to arrange with a real database. The store's own behaviour is covered against real
# PostgreSQL and Redis in test_store_integration.py.


def test_a_server_with_a_store_says_it_owns_the_transcript():
    with make_client(persistence=FakePersistence()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["transcript_owner"] == "server"
            ws.send_json({"type": "bye"})


def test_an_ask_with_no_transcript_is_answered_from_the_recorded_finals():
    """The point of the whole change: the client need not send a transcript at all."""
    engine = FakeAnswerEngine(pieces=["say this"])
    persistence = FakePersistence(
        turns=[(SOURCE_SPEAKER, "What is a VPC?"), (SOURCE_MIC, "A virtual network.")]
    )
    with make_client(answer_engine=engine, persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            # No `transcript` key whatsoever.
            ws.send_json({"type": "ask", "ask_id": "a1", "system_prompt": "p"})
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert engine.calls[0][1] == "They: What is a VPC?\nYou: A virtual network."


def test_the_servers_transcript_beats_one_the_client_sent():
    engine = FakeAnswerEngine(pieces=["ok"])
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "what the server heard")])
    with make_client(answer_engine=engine, persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, transcript="They: what the client sent")
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert "what the server heard" in engine.calls[0][1]
    assert "client sent" not in engine.calls[0][1]


def test_an_empty_store_falls_back_to_the_clients_transcript():
    """Every meeting starts here, and a store that has never seen this session stays here."""
    engine = FakeAnswerEngine(pieces=["ok"])
    persistence = FakePersistence(turns=[])
    with make_client(answer_engine=engine, persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, transcript="They: only the client has this")
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert engine.calls[0][1] == "They: only the client has this"
    assert persistence.recorder.asks[0].transcript.source == "client"


def test_a_broken_store_costs_durability_and_nothing_else():
    """The degradation test with teeth. Every recorder method raises, and the session must
    still transcribe, still caption, and still answer -- from the client's fallback."""
    engine = FakeAnswerEngine(pieces=["still works"])
    persistence = FakePersistence(recorder=BoomRecorder())
    with make_client(
        answer_engine=engine,
        caption_engine=FakeCaptionEngine(texts=["half a sent"]),
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(400) + silence(400))
            assert next_of(ws, "final")["text"]
            ask(ws, transcript="They: a question")
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert engine.calls[0][1] == "They: a question"


def test_a_hanging_store_does_not_hang_the_ask():
    """`resolve_transcript` sleeping forever must cost `MS_TRANSCRIPT_READ_TIMEOUT_S` at most,
    because that wait sits in the seconds the candidate has to start speaking."""
    engine = FakeAnswerEngine(pieces=["fallback answer"])
    persistence = FakePersistence(recorder=HangingRecorder())
    with make_client(
        answer_engine=engine, persistence=persistence, transcript_read_timeout_s=0.05
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, transcript="They: a question")
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert engine.calls[0][1] == "They: a question"


def test_finals_are_recorded_in_the_order_they_were_sent():
    """Stored order has to be wire order, which is why the append sits next to the send."""
    persistence = FakePersistence(turns=[])
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_SPEAKER, speech(400) + silence(400))
            first = next_of(ws, "final")["text"]
            send_audio(ws, SOURCE_MIC, speech(400, f0=160) + silence(400))
            second = next_of(ws, "final")["text"]
    assert [text for _, text in persistence.recorder.appended] == [first, second]


def test_an_overload_drop_is_recorded_even_though_it_has_no_text():
    """The gap it leaves is otherwise invisible, and it is the one thing that makes "the model
    answered the wrong question" diagnosable afterwards.

    Same shape as `test_overload_is_reported_rather_than_silently_dropped` above, including
    advancing `index`: without that the sample timeline restarts on every frame, no utterance
    ever closes, and the test waits out `idle_flush_ms` instead of overflowing anything.
    """
    persistence = FakePersistence(turns=[])
    slow = FakeTranscriber(delay=0.4)
    with make_client(slow, persistence=persistence, pending_per_source=1) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            index = 0
            for _ in range(8):
                index = send_audio(ws, SOURCE_MIC, speech(400) + silence(400), start=index)
            assert next_of(ws, "warning")["code"] == "overload"

    overloads = [r for r in persistence.recorder.discarded if r.kind == "overload"]
    assert overloads, "an utterance dropped under load left no record"
    # No text, because the audio was never transcribed -- but the timing is known, which is
    # what locates the hole in the transcript.
    assert overloads[0].text is None
    assert overloads[0].end >= overloads[0].start


def test_an_ask_is_recorded_with_its_stages():
    engine = FakeAnswerEngine(pieces=["the answer"])
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "a question")])
    with make_client(answer_engine=engine, persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert next_of(ws, "answer_end")["reason"] == "stop"
    record = persistence.recorder.asks[0]
    assert record.ask_id == "a1"
    assert record.end_reason == "stop"
    assert record.transcript.source == "server"
    primary = next(s for s in record.stages if s.stage == "primary")
    assert primary.shown is True
    assert primary.text == "the answer"
    # The latency number every claim in config.py rests on.
    assert primary.first_token_at is not None


def test_the_recorder_is_closed_with_how_the_connection_ended():
    persistence = FakePersistence(turns=[])
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ws.send_json({"type": "bye"})
    assert persistence.recorder.closed == "bye"
    assert persistence.recorder.primed is True


def test_healthz_reports_the_stores_when_they_are_configured():
    with make_client(persistence=FakePersistence()) as client:
        body = client.get("/healthz").json()
        assert body["database"] == "ok"
        assert body["transcript_store"] == "ok"
        assert body["recording"] == "ok"


# ---------------------------------------------------------------- typed questions


def ask_typed(ws, question, *, transcript="They: tell me about VPCs") -> None:
    message = {"type": "ask", "ask_id": "a1", "system_prompt": "help me", "question": question}
    if transcript is not None:
        message["transcript"] = transcript
    ws.send_json(message)


def test_a_typed_question_reaches_both_stages():
    """Typed in the session window, it replaces "What should I say?" for both requests."""
    quick = FakeAnswerEngine(["bridge"])
    primary = FakeAnswerEngine(["answer"], first_delay=0.05)
    with make_client(answer_engine=primary, quick_answer_engine=quick) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_typed(ws, "  How would you size the spines?  ")
            drain_staged_answer(ws)
    assert quick.questions == primary.questions == ["How would you size the spines?"]


def test_the_ask_key_sends_no_question():
    engine = FakeAnswerEngine(["ok"])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_typed(ws, "   ")
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert engine.questions == [None]


def test_a_typed_question_needs_no_transcript():
    """It says what to answer by itself, so it works before anything has been said."""
    engine = FakeAnswerEngine(["ok"])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_typed(ws, "What is my notice period answer?", transcript=None)
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert engine.questions == ["What is my notice period answer?"]


@pytest.mark.parametrize("question", [7, "x" * 2001])
def test_a_bad_typed_question_is_refused(question):
    engine = FakeAnswerEngine(["ok"])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_typed(ws, question)
            assert next_of(ws, "warning")["code"] == "bad_ask"
            assert next_of(ws, "answer_end")["reason"] == "error"
    assert engine.calls == []


def test_a_typed_question_is_recorded():
    engine = FakeAnswerEngine(pieces=["the answer"])
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "a question")])
    with make_client(answer_engine=engine, persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_typed(ws, "What about BFD timers?")
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert persistence.recorder.asks[0].question == "What about BFD timers?"


# ---------------------------------------------------------------- screenshots

SHOT = "data:image/jpeg;base64,/9j/AAAA"


def ask_with_screen(
    ws,
    *,
    ask_id="a1",
    transcript="They: solve the problem on screen",
    question=None,
    screen_count=None,
) -> None:
    message = {
        "type": "ask",
        "ask_id": ask_id,
        "system_prompt": "help me",
        "transcript": transcript,
        "screen": True,
    }
    if question is not None:
        message["question"] = question
    if screen_count is not None:
        message["screen_count"] = screen_count
    ws.send_json(message)


def send_screen(
    ws, *, ask_id="a1", image: object | None = SHOT, images: object | None = None
) -> None:
    message: dict = {"type": "screen", "ask_id": ask_id}
    if images is not None:
        message["images"] = images
    elif image is not None:
        message["image"] = image
    ws.send_json(message)


def test_ready_advertises_the_screen_engine_only_with_an_answer_engine():
    with make_client(answer_engine=FakeAnswerEngine(), screen_engine=FakeScreenEngine()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["screen"] == "fake screen"
    with make_client(answer_engine=FakeAnswerEngine()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["screen"] is None
    with make_client(screen_engine=FakeScreenEngine()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            assert hello(ws)["screen"] is None


def test_the_screen_reaches_the_full_answer_and_not_the_pre_answer():
    quick = FakeAnswerEngine(["bridge"])
    primary = FakeAnswerEngine(["answer"], first_delay=0.05)
    screen = FakeScreenEngine(["Reverse a linked list."])
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, screen_engine=screen
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            deltas, reason = drain_staged_answer(ws)
    assert reason == "stop"
    assert staged_text(deltas, "quick") == "bridge"
    assert staged_text(deltas, "primary") == "answer"
    assert screen.calls[0][1] == [SHOT]
    # The interviewer's latest lines go with the image, to say what on screen matters.
    assert screen.calls[0][2] == "They: solve the problem on screen"
    assert primary.screens == ["Reverse a linked list."]
    assert quick.screens == [None]
    # The pre-answer cannot see the screen, so it is told not to guess at it -- and the
    # answer proper, which can, is not.
    assert quick.notes == [f"{QUICK_NOTE}\n\n{QUICK_SCREEN_NOTE}"]
    assert primary.notes == [None]


def test_an_ask_without_a_screenshot_sends_the_pre_answer_only_the_opening_note():
    quick = FakeAnswerEngine(["MORE\nbridge"])
    primary = FakeAnswerEngine(["answer"], first_delay=0.05)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, screen_engine=FakeScreenEngine()
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            drain_staged_answer(ws)
    assert quick.notes == [QUICK_NOTE]
    assert primary.notes == [None]


def test_a_slow_screen_analysis_does_not_delay_the_pre_answer():
    """The rule this feature was built around: only the full answer waits for the screen."""
    quick = FakeAnswerEngine(["bridge"])
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(["code on screen"], delay=0.6)
    with make_client(
        answer_engine=primary, quick_answer_engine=quick, screen_engine=screen
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            asked = time.monotonic()
            ask_with_screen(ws)
            send_screen(ws)
            first = next_of(ws, "answer_delta")
            first_after = time.monotonic() - asked
            deltas, reason = drain_staged_answer(ws)
    assert first["stage"] == "quick"
    assert first_after < 0.4
    assert reason == "stop"
    assert primary.screens == ["code on screen"]


def test_a_screenshot_that_never_comes_does_not_stop_the_answer():
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine()
    with make_client(answer_engine=primary, screen_engine=screen, screen_wait_s=0.1) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            text, reason = drain_answer(ws)
    assert (text, reason) == ("answer", "stop")
    assert screen.calls == []
    assert primary.screens == [None]


def test_a_screen_message_without_an_image_ends_the_wait_at_once():
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine()
    with make_client(answer_engine=primary, screen_engine=screen, screen_wait_s=30) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            asked = time.monotonic()
            ask_with_screen(ws)
            send_screen(ws, image=None)
            text, reason = drain_answer(ws)
            assert time.monotonic() - asked < 5
    assert (text, reason) == ("answer", "stop")
    assert screen.calls == []


@pytest.mark.parametrize(
    "image", [7, "data:text/plain;base64,aGk=", "data:image/jpeg;base64," + "A" * 8_000_000]
)
def test_a_bad_screenshot_is_ignored_and_the_answer_goes_ahead(image):
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine()
    with make_client(answer_engine=primary, screen_engine=screen) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws, image=image)
            text, reason = drain_answer(ws)
    assert (text, reason) == ("answer", "stop")
    assert screen.calls == []


def test_a_screenshot_for_a_superseded_ask_is_ignored():
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(["the second screen"])
    with make_client(answer_engine=primary, screen_engine=screen, screen_wait_s=5) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, ask_id="first")
            ask_with_screen(ws, ask_id="second")
            send_screen(ws, ask_id="first", image="data:image/jpeg;base64,b2xk")
            send_screen(ws, ask_id="second")
            text, reason = drain_answer(ws, ask_id="second")
    assert (text, reason) == ("answer", "stop")
    assert [call[1] for call in screen.calls] == [[SHOT]]
    assert primary.screens[-1] == "the second screen"


def shot(n: int) -> str:
    return f"data:image/jpeg;base64,c2hvd{n}"


def test_queued_screenshots_are_read_together_in_order():
    """The client's capture queue: one read of all of them, with room to copy each."""
    from contracts import SCREEN_SEVERAL_NOTE

    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(["Screenshots 1-3: architecture diagram"])
    with make_client(answer_engine=primary, screen_engine=screen, screen_max_tokens=2048) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, screen_count=3)
            send_screen(ws, images=[shot(1), shot(2), shot(3)])
            assert drain_answer(ws) == ("answer", "stop")
    assert screen.calls[0][1] == [shot(1), shot(2), shot(3)]
    assert screen.max_tokens == [3 * 2048]
    # The answer is told the reading spans several screenshots, ahead of the reading itself.
    assert primary.screens == [
        f"{SCREEN_SEVERAL_NOTE.format(count=3)}\n\nScreenshots 1-3: architecture diagram"
    ]


def test_one_screenshot_in_a_list_reads_like_one_screenshot():
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(["Reverse a linked list."])
    with make_client(answer_engine=primary, screen_engine=screen) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws, images=[SHOT])
            drain_answer(ws)
    assert screen.calls[0][1] == [SHOT]
    assert screen.max_tokens == [None]
    assert primary.screens == ["Reverse a linked list."]


def test_bad_and_surplus_screenshots_are_dropped_and_the_rest_read():
    from meeting_protocol import MAX_SCREEN_IMAGES

    screen = FakeScreenEngine()
    good = [shot(n) for n in range(MAX_SCREEN_IMAGES + 2)]
    with make_client(answer_engine=FakeAnswerEngine(["answer"]), screen_engine=screen) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, screen_count=len(good) + 1)
            send_screen(ws, images=[good[0], "data:text/plain;base64,aGk=", *good[1:]])
            drain_answer(ws)
    assert screen.calls[0][1] == good[:MAX_SCREEN_IMAGES]


def test_a_list_of_only_bad_screenshots_ends_the_wait_at_once():
    screen = FakeScreenEngine()
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]), screen_engine=screen, screen_wait_s=30
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            asked = time.monotonic()
            ask_with_screen(ws, screen_count=2)
            send_screen(ws, images=[7, "nope"])
            assert drain_answer(ws) == ("answer", "stop")
            assert time.monotonic() - asked < 5
    assert screen.calls == []


def test_a_bigger_upload_is_waited_for_longer():
    """`screen_count` stretches `screen_wait_s`: five screenshots wait three times as long."""
    screen = FakeScreenEngine(["the diagram"])
    primary = FakeAnswerEngine(["answer"])
    with make_client(answer_engine=primary, screen_engine=screen, screen_wait_s=0.2) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, screen_count=5)
            time.sleep(0.35)
            send_screen(ws, images=[shot(n) for n in range(5)])
            drain_answer(ws)
    assert len(screen.calls[0][1]) == 5


def test_a_screen_with_nothing_about_the_interview_adds_nothing():
    primary = FakeAnswerEngine(["answer"])
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "a question")])
    with make_client(
        answer_engine=primary,
        screen_engine=FakeScreenEngine(["NOTHING"]),
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert primary.screens == [None]
    record = next(s for s in persistence.recorder.asks[0].stages if s.stage == "screen")
    assert (record.reason, record.shown) == ("nothing", False)


def test_a_screen_ask_with_nothing_read_tells_the_answer_not_to_invent_one():
    """Session d0361649: the reading was NOTHING and the answer described a dashboard anyway."""
    from contracts import SCREEN_UNREAD_NOTE

    primary = FakeAnswerEngine(["answer"])
    with make_client(answer_engine=primary, screen_engine=FakeScreenEngine(["NOTHING"])) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, transcript="", question="analyze the current web page")
            send_screen(ws)
            drain_answer(ws)
    assert primary.screens == [None]
    assert primary.questions == ["analyze the current web page"]
    assert primary.notes == [SCREEN_UNREAD_NOTE]


@pytest.mark.parametrize("image", [None, SHOT])
def test_a_screen_ask_without_a_reading_gets_the_note_however_the_reading_failed(image):
    from contracts import SCREEN_UNREAD_NOTE

    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(error=AnswerError("answer_rate_limited", "slow down"))
    with make_client(answer_engine=primary, screen_engine=screen) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws, image=image)
            drain_answer(ws)
    assert primary.notes == [SCREEN_UNREAD_NOTE]


def test_a_screen_ask_without_a_screen_engine_gets_the_note():
    from contracts import SCREEN_UNREAD_NOTE

    primary = FakeAnswerEngine(["answer"])
    with make_client(answer_engine=primary) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            drain_answer(ws)
    assert primary.notes == [SCREEN_UNREAD_NOTE]


def test_an_ordinary_ask_gets_no_screen_note():
    primary = FakeAnswerEngine(["answer"])
    with make_client(answer_engine=primary, screen_engine=FakeScreenEngine(["NOTHING"])) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            drain_answer(ws)
    assert primary.notes == [None]


def test_the_typed_question_goes_to_the_screen_model():
    """Without it the vision model judged a web page against "the interview" alone."""
    screen = FakeScreenEngine(["ok"])
    with make_client(answer_engine=FakeAnswerEngine(["answer"]), screen_engine=screen) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, transcript="", question="analyze the current web page")
            send_screen(ws)
            drain_answer(ws)
    assert screen.questions == ["analyze the current web page"]


def test_only_the_interviewers_lines_go_to_the_screen_model_by_default():
    screen = FakeScreenEngine(["ok"])
    persistence = FakePersistence(turns=[])
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]), screen_engine=screen, persistence=persistence
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(
                ws,
                transcript="They: look at the page I shared\nYou: sure\nThey: what stands out",
                question="analyze the current web page",
            )
            send_screen(ws)
            drain_answer(ws)
    assert screen.calls[0][2] == "They: look at the page I shared\nThey: what stands out"
    assert screen.questions == ["analyze the current web page"]
    record = next(s for s in persistence.recorder.asks[0].stages if s.stage == "screen")
    assert record.context_chars == len(screen.calls[0][2])


def test_the_interviewers_lines_can_be_turned_off():
    screen = FakeScreenEngine(["ok"])
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]),
        screen_engine=screen,
        screen_interviewer_chars=0,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            drain_answer(ws)
    assert screen.calls[0][2] is None


def test_a_failing_screen_analysis_is_silent_and_the_answer_goes_ahead():
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(error=AnswerError("answer_rate_limited", "slow down"))
    with make_client(answer_engine=primary, screen_engine=screen) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            seen = collect_until_end(ws)
    assert not [m for m in seen if m["type"] in ("error", "warning")]
    assert seen[-1]["reason"] == "stop"
    assert primary.screens == [None]


def test_a_stalled_screen_analysis_is_cut_off_and_keeps_what_it_read():
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine(["Problem: two sum."], stall=True)
    with make_client(answer_engine=primary, screen_engine=screen, screen_timeout_s=0.1) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            assert drain_answer(ws) == ("answer", "stop")
    assert primary.screens == ["Problem: two sum."]


def test_the_transcript_tail_goes_to_the_screen_model_when_asked_for():
    screen = FakeScreenEngine(["ok"])
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]),
        screen_engine=screen,
        screen_context_chars=600,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws, transcript="They: look at part two")
            send_screen(ws)
            drain_answer(ws)
    assert screen.calls[0][2] == "They: look at part two"


def test_an_ask_without_a_screen_flag_never_waits_for_one():
    """The CLI client, and a desktop client told screenshots are off."""
    primary = FakeAnswerEngine(["answer"])
    screen = FakeScreenEngine()
    with make_client(answer_engine=primary, screen_engine=screen, screen_wait_s=30) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            asked = time.monotonic()
            ask(ws)
            assert drain_answer(ws) == ("answer", "stop")
            assert time.monotonic() - asked < 5
    assert screen.calls == []


def test_the_screen_analysis_is_recorded_without_the_image():
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "a question")])
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]),
        screen_engine=FakeScreenEngine(["def f(): pass"]),
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            assert next_of(ws, "answer_end")["reason"] == "stop"
    stages = persistence.recorder.asks[0].stages
    record = next(s for s in stages if s.stage == "screen")
    assert record.text == "def f(): pass"
    assert (record.reason, record.shown) == ("stop", True)
    assert record.first_token_at is not None
    assert all(SHOT not in (s.text + s.system_prompt) for s in stages)


def test_an_ask_without_a_screenshot_records_no_screen_stage():
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "a question")])
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]),
        screen_engine=FakeScreenEngine(),
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert next_of(ws, "answer_end")["reason"] == "stop"
    assert [s.stage for s in persistence.recorder.asks[0].stages] == ["primary"]


# ---------------------------------------------------------------- screen readings in the transcript


def test_a_screen_reading_goes_into_the_transcript_for_the_next_asks():
    from transcript import SCREEN_TURN_START

    quick = FakeAnswerEngine(["MORE\nbridge"])
    primary = FakeAnswerEngine(["answer"], first_delay=0.05)
    screen = FakeScreenEngine(["def bfs(graph):\n    pass"])
    persistence = FakePersistence(turns=[(SOURCE_SPEAKER, "Have a look at the problem.")])
    with make_client(
        answer_engine=primary,
        quick_answer_engine=quick,
        screen_engine=screen,
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            drain_staged_answer(ws)
            ask(ws, ask_id="a2")
            drain_staged_answer(ws, ask_id="a2")

    [(text, at)] = persistence.recorder.screens
    assert text == "def bfs(graph):\n    pass"
    assert at is not None
    # The first ask had it as the screen right now; the second has it in the transcript, after
    # the line it followed -- and so does its pre-answer.
    assert SCREEN_TURN_START not in primary.calls[0][1]
    for transcript in (primary.calls[1][1], quick.calls[1][1]):
        assert transcript.index("Have a look") < transcript.index("def bfs(graph):")


def test_screen_readings_stay_out_of_the_transcript_when_turned_off():
    persistence = FakePersistence()
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]),
        screen_engine=FakeScreenEngine(["code"]),
        persistence=persistence,
        screen_in_transcript=False,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            assert drain_answer(ws) == ("answer", "stop")
    assert persistence.recorder.screens == []


def test_a_reading_cut_off_by_the_timeout_is_not_kept():
    persistence = FakePersistence()
    with make_client(
        answer_engine=FakeAnswerEngine(["answer"]),
        screen_engine=FakeScreenEngine(["Problem: two sum."], stall=True),
        persistence=persistence,
        screen_timeout_s=0.1,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            assert drain_answer(ws) == ("answer", "stop")
    assert persistence.recorder.screens == []


def test_a_store_that_cannot_keep_the_reading_costs_nothing_else():
    persistence = FakePersistence(recorder=BoomRecorder())
    primary = FakeAnswerEngine(["answer"])
    with make_client(
        answer_engine=primary,
        screen_engine=FakeScreenEngine(["code"]),
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask_with_screen(ws)
            send_screen(ws)
            assert drain_answer(ws) == ("answer", "stop")
    assert primary.screens == ["code"]
