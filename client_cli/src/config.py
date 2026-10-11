"""Client configuration.

Everything here is a constant with a command-line flag over it. The client reads nothing from
the environment and loads no `.env`: there are only a handful of settings, each already has a
flag, and an ambient value that silently fails to apply is worse than one typed in full.
"""

from __future__ import annotations

from dataclasses import dataclass

from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER

#: Where the server is. Override per run with --server; edit here to change the default.
DEFAULT_SERVER = "ws://127.0.0.1:8000/v1/stream"
#: Pinning a language is faster and steadier than detecting it: `auto` costs an extra encoder
#: pass per utterance and can flip between utterances. Override per run with --language.
DEFAULT_LANGUAGE = "en"

#: Who the candidate is, for when they ask "what should I say?". **Edit this for the role you
#: are interviewing for** -- it is the part only you know, and it is what makes an answer
#: right rather than merely well-formed.
#:
#: Say nothing here about formatting. The server appends one of its own output contracts after
#: this text (see server/src/answers.py), both of which require plain speakable sentences and
#: forbid markdown, tables and emoji -- because the answer is read aloud off a terminal, and
#: that is a property of the medium rather than of the role. The contract goes last, so an
#: instruction here that contradicted it would simply lose.
#:
#: This same text is sent twice per ask: once for the full answer and once for the two-sentence
#: pre-answer, whose contract asks for an opening rather than an answer. So nothing here should
#: assume how long the reply is -- the length instruction below ("lead with the answer itself")
#: still earns its keep, because the pre-answer can fail and leave the full answer alone.
#:
#: Deliberately a constant and not an environment variable. A prompt is a paragraph of prose
#: that wants editing and re-reading, not a value to be threaded through a shell -- quoting it
#: on one line is awkward and a typo in it fails silently, as a worse answer.
SYSTEM_PROMPT = """\
I am a candidate in a live job interview for a Senior Cloud Network Engineer position. \
Help me answer the interviewer's questions as they are asked.

You will be given the interview transcript so far. "You" is me, the candidate. "They" is the \
interviewer. A line marked "(still speaking)" is live captioning and may be cut off \
mid-sentence. The most recent "They" line is the question I need to answer right now.

Answer as me, drawing on what a strong senior candidate for this role would actually say:

Be specific. Name real technologies, protocols and trade-offs, and give rough numbers where \
they matter, rather than talking in generalities.

Do not stop at listing the options. Say which one I would pick, what it costs me, and what \
would make me pick differently -- an answer that ends in a recommendation is what separates \
a senior candidate from someone reciting the documentation.

Where it fits, say how I would confirm it: the thing I would measure, the command I would \
run, or the failure I would be watching for.

Lead with the answer itself, then the reasoning behind it. I read this aloud from the top \
while someone is waiting, so the first sentence has to be one I can say immediately and \
have it stand on its own.

If I would not plausibly know a particular fact, say what I do know and how I would find the \
rest out, instead of inventing a detail I could be caught on.

If the question is unclear or was cut off mid-sentence, give me the one clarifying question \
to ask back."""

#: Transcript sent with an ask. Past these, the oldest turns are dropped and the model is
#: told the conversation was truncated.
ASK_CONTEXT_CHARS = 12000
ASK_CONTEXT_TURNS = 200
#: A caption older than this is no longer "still speaking".
ASK_PARTIAL_TTL_S = 8.0


@dataclass
class ClientConfig:
    server: str = DEFAULT_SERVER
    language: str | None = DEFAULT_LANGUAGE
    backend: str = "auto"
    #: Smaller frames mean less buffering before audio leaves the machine. The streaming
    #: caption model decodes every 160ms, so 20ms frames cost nothing but latency saved.
    frame_ms: int = 20

    enable_mic: bool = True
    enable_speaker: bool = True
    mic_device: str | None = None
    speaker_device: str | None = None

    wav_mic: str | None = None
    wav_speaker: str | None = None
    wav_loop: bool = False
    #: Offset the mic replay so the two test streams interleave instead of overlapping exactly.
    mic_delay: float = 0.0
    mic_gain: float = 1.0

    plain: bool = False
    record_dir: str | None = None
    verbose: bool = False

    #: Press this to ask "what should I say?". "none" disables the hotkey.
    ask_key: str = "?"
    system_prompt: str = SYSTEM_PROMPT
    #: Offline testing: fire one ask this many seconds after the server is ready. The hotkey
    #: needs a terminal, which the WAV-replay workflow does not have.
    ask_after: float | None = None

    #: Audio retained while disconnected, then dropped oldest-first. Buffering a whole outage
    #: would both OOM the laptop and deliver minutes of useless stale meeting audio on
    #: reconnect.
    buffer_ms: int = 2000
    reconnect_max_s: float = 30.0
    #: After a WAV source runs out, keep sending silence this long so the server's VAD closes
    #: the final utterance before we say goodbye.
    wav_tail_ms: int = 1500

    def sources(self) -> list[int]:
        out: list[int] = []
        if self.enable_mic:
            out.append(SOURCE_MIC)
        if self.enable_speaker:
            out.append(SOURCE_SPEAKER)
        return out

    def wav_for(self, source: int) -> str | None:
        return self.wav_mic if source == SOURCE_MIC else self.wav_speaker

    def device_for(self, source: int) -> str | None:
        return self.mic_device if source == SOURCE_MIC else self.speaker_device

    def backend_for(self, source: int) -> str:
        """Per-source backend: a WAV path overrides the hardware backend for that source.

        ``auto`` is passed through for ``make_source`` to resolve, so there is exactly one
        place that knows which backends exist on which platform.
        """
        return "wav" if self.wav_for(source) else self.backend


@dataclass
class SessionStats:
    finals: int = 0
    partials: int = 0
    asks: int = 0
    dropped_frames: int = 0
    reconnects: int = 0
    #: Last WebSocket keepalive round-trip, in seconds. On a remote server this can easily
    #: dominate the transcription latency, so it is worth seeing.
    rtt: float = 0.0
