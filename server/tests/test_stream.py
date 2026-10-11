"""WebSocket contract tests. No model is loaded."""

from __future__ import annotations

import pytest
from conftest import FakeAnswerEngine, FakeCaptionEngine, FakeTranscriber, silence, speech
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from app import create_app
from config import Settings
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
    # Same reasoning: off unless injected, so no test ever reaches a real provider.
    answer_provider="off",
    # Send every delta straight through, so assertions do not depend on wall-clock timing.
    answer_delta_flush_ms=0,
)


def make_client(
    transcriber=None, caption_engine=None, answer_engine=None, **overrides
) -> TestClient:
    # `_env_file=None`: Settings otherwise reads `.env` from the working directory, so a
    # developer's real configuration would leak into these tests and change their meaning.
    settings = Settings(_env_file=None, **{**TEST_SETTINGS, **overrides})
    app = create_app(
        settings,
        transcriber=transcriber or FakeTranscriber(),
        caption_engine=caption_engine,
        answer_engine=answer_engine,
    )
    return TestClient(app)


def hello(ws, sources=(SOURCE_MIC, SOURCE_SPEAKER)) -> dict:
    ws.send_json(
        {
            "type": "hello",
            "session_id": "test",
            "sample_rate": 16000,
            "sources": list(sources),
            "language": "en",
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
    """Overlapping in time but different words: both lines must survive."""
    transcriber = FakeTranscriber(texts=["can we push that to thursday", "totally different"])
    with make_client(transcriber, echo_suppression=True, echo_hold_ms=50) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            audio = silence(100) + speech(800) + silence(500)
            send_audio(ws, SOURCE_SPEAKER, audio)
            send_audio(ws, SOURCE_MIC, audio)
            sources = {next_of(ws, "final")["source"] for _ in range(2)}
    assert sources == {SOURCE_MIC, SOURCE_SPEAKER}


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

    The client's role prompt survives intact; the server's formatting contract follows it,
    which is what stops an answer coming back as a table full of emoji.
    """
    from answers import OUTPUT_CONTRACT

    engine = FakeAnswerEngine(["ok"])
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws, prompt="you are a candidate", transcript="They: why us?")
            drain_answer(ws)

    sent = engine.calls[0][0]
    assert sent.startswith("you are a candidate")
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
            assert "MS_ANSWER_REASONING_EFFORT" in warning["message"]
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
    "payload",
    [
        {"type": "ask", "ask_id": "a1", "transcript": "t"},  # no prompt
        {"type": "ask", "ask_id": "a1", "system_prompt": "p"},  # no transcript
        {"type": "ask", "ask_id": "a1", "system_prompt": "p", "transcript": "   "},
    ],
)
def test_a_malformed_ask_is_rejected_but_still_ends(payload):
    engine = FakeAnswerEngine()
    with make_client(answer_engine=engine) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ws.send_json(payload)
            assert next_of(ws, "warning")["code"] == "bad_ask"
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


def test_flushing_an_unknown_source_does_not_kill_the_session():
    with make_client(FakeTranscriber(texts=["survived"])) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ws.send_json({"type": "flush", "source": 99})
            send_audio(ws, SOURCE_SPEAKER, speech(800) + silence(500))
            assert next_of(ws, "final")["text"] == "survived"
