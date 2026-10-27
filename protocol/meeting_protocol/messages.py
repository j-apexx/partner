"""Text (JSON) control and result messages.

Typed dicts rather than pydantic models so this package stays dependency-free and the client
does not have to pull pydantic in just to read a transcript.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

# ---------------------------------------------------------------- client -> server


class Hello(TypedDict):
    type: Literal["hello"]
    session_id: str
    sample_rate: int
    sources: list[int]
    language: NotRequired[str | None]
    t0_epoch_ms: NotRequired[int]
    client: NotRequired[str]
    #: A bearer token from ``POST /v1/auth/login`` or ``/signup``, which names the account this
    #: meeting belongs to.
    #:
    #: Optional, and what it buys is attribution rather than access: the meeting is recorded
    #: against that account, so the desktop client can list the sessions that are *yours* and
    #: delete them. A stream without one is transcribed and recorded exactly as before, just
    #: owned by nobody -- which is what ``client_cli`` does and will keep doing.
    #:
    #: In the hello rather than a header or a query parameter, because the one client that has
    #: a token is a browser-grade WebSocket: it cannot set headers, and a token in a URL ends
    #: up in access logs.
    #:
    #: A token the server *rejects* closes the socket (``bad_token``): a client that thought it
    #: was signed in and silently was not would show an empty session list and no way to tell
    #: why. A token it cannot *check*, because its database is unreachable, degrades to
    #: anonymous instead -- transcription is local, and a live interview must not be lost to a
    #: store being down.
    token: NotRequired[str]
    #: The id of one of that account's profiles (``/v1/profiles``), which the meeting records
    #: a copy of. Ignored without a ``token``, and ignored -- not refused -- when the account
    #: has no such profile: it labels the record, it does not gate the interview.
    profile_id: NotRequired[str]
    #: The id of one of that account's prompt sets (``/v1/prompt-sets``): the session's asks
    #: are answered under its two prompts instead of the server's output contracts. Only on a
    #: Pro or Max plan, and only with a ``token``; otherwise ignored, not refused, and the
    #: server's contracts are used.
    prompt_set_id: NotRequired[str]
    #: Let other signed-in clients join this session by its ``session_id`` (``/v1/join``):
    #: they see its captions and answers, and their asks and display actions are handed to
    #: this client to do (``GuestAction``). Only for a client that can do them, and only with
    #: a ``token``. ``Ready.share`` says whether it took.
    share: NotRequired[bool]


class Flush(TypedDict):
    """Force-close the in-progress utterance on a source (e.g. the user hit a key)."""

    type: Literal["flush"]
    source: NotRequired[int | None]


class SourceRestart(TypedDict):
    """A capture device was reopened; ``sample_index`` restarts at 0 for this source."""

    type: Literal["source_restart"]
    source: int
    reason: NotRequired[str]


class Ask(TypedDict):
    """ "What should I say?" -- answer the interview from the transcript so far.

    The server owns the transcript when it has somewhere to keep one. It receives every final
    and every partial anyway, so it accumulates them against the ``session_id`` from the hello
    -- which the client mints once per process and re-sends on every reconnect, and which is
    therefore a stable name for the meeting rather than for the socket.
    ``Ready.transcript_owner`` says which end is the authority on this connection.

    ``transcript`` is therefore an optional **fallback**, used only when the server has nothing
    for this session: no store is configured, the store is unreachable, or this ``session_id``
    is one it has never seen. A client that always sends it keeps working against every server,
    which is why it is still here; a client told ``transcript_owner: "server"`` can stop
    sending twelve kilobytes on every keypress.

    When neither end has a transcript the ask is refused, with a ``no_transcript`` warning and
    the one ``answer_end`` every ask gets -- unless the ask carries a ``question``.

    ``question`` is what the candidate typed, sent to the model in place of "What should I
    say?". Absent or blank means the ask key was pressed. At most 2000 characters.

    ``screen: true`` marks a screen ask: the answer is written with the server's screen-answer
    model, and when ``Ready.screen`` is set a ``screen`` message with a screenshot for this ask
    follows. An ordinary ask leaves it out and sends no screenshot.

    ``screen_count`` is how many screenshots that message will carry, when it is more than one:
    the candidate's queue of captures (see ``Screen.images``). The server waits longer for a
    bigger upload, and gives the vision model longer to read it. Absent means one.
    """

    type: Literal["ask"]
    #: Correlates the answer stream. The client ignores messages for any other ask.
    ask_id: str
    system_prompt: str
    transcript: NotRequired[str]
    question: NotRequired[str]
    screen: NotRequired[bool]
    screen_count: NotRequired[int]
    #: On a shared session, the id of the guest this ask was made for (``GuestAction.guest``),
    #: so its guests can see who asked. The answer itself is the host's like any other.
    asked_by: NotRequired[str]


class ShareState(TypedDict):
    """A shared session's host display state, shown to its guests: the answers' text size, how
    many screenshots are waiting in the capture queue, and whether the host's windows are hidden
    from screen sharing. Sent whenever any of them changes."""

    type: Literal["share_state"]
    state: HostState


class HostState(TypedDict, total=False):
    font_size: int
    captures: int
    #: Whether the host's session and caption windows are kept out of screen sharing.
    hidden_from_sharing: bool


class ChatSend(TypedDict):
    """A chat message to everyone in a shared session -- from the host on ``/v1/stream``, or
    from a guest on ``/v1/join``. Ignored on an unshared session. At most ``MAX_CHAT_CHARS``
    characters; it is not shown until the server sends it back as a ``Chat``."""

    type: Literal["chat"]
    text: str


#: The longest chat message the server keeps; longer ones are cut.
MAX_CHAT_CHARS = 1000


class Screen(TypedDict):
    """The screenshot for an ask that said one was coming (``Ask.screen``).

    Its own message, sent after the ask rather than inside it, so taking and uploading the
    screenshot never delays the pre-answer: only the answer proper waits for it, and only for
    ``screen_wait_s``. A vision model reads it into text -- the problem statement, code, errors,
    a slide -- and the answer proper is written from that and the transcript together.

    ``image`` is a base64 JPEG or PNG data URL. ``images`` is several of them, in the order they
    were taken: screenshots the candidate captured one by one before asking -- the parts of a
    long diagram scrolled through, or the files of a project -- read together as one. At most
    ``MAX_SCREEN_IMAGES``; the rest are dropped. One screenshot is sent as ``image``.

    Neither means the client could not take one, and lets the answer proper stop waiting. A
    screenshot for any ask but the latest is ignored.
    """

    type: Literal["screen"]
    ask_id: str
    image: NotRequired[str]
    images: NotRequired[list[str]]


#: Most screenshots one screen ask may carry. Matched by the desktop client's capture queue.
MAX_SCREEN_IMAGES = 8


class Bye(TypedDict):
    type: Literal["bye"]


# ---------------------------------------------------------------- server -> client


class Loading(TypedDict):
    type: Literal["loading"]
    message: str


class Ready(TypedDict):
    type: Literal["ready"]
    session_id: str
    model: str
    device: str
    compute_type: str
    language: str | None
    #: Whether live captions are available on this session.
    partials: bool
    #: Human-readable caption engine description, or None when captions are off.
    captions: NotRequired[str | None]
    #: Human-readable answer engine description, or None when answers are off. Sent at
    #: connect time on purpose: the candidate has to learn the hotkey is dead before the
    #: moment they need it, not during.
    answers: NotRequired[str | None]
    #: The same, for the pre-answer stage (see AnswerStage). None when that stage is off,
    #: which costs the bridge but not the answer -- and is worth knowing at connect time for
    #: the same reason as `answers`.
    answers_quick: NotRequired[str | None]
    #: The screen-analysis engine, or None when screenshots are not used: the client should
    #: then not take any. See ``Screen``.
    screen: NotRequired[str | None]
    #: Which end is the authority on the transcript for this connection.
    #:
    #: ``server`` means the server is accumulating it against this hello's ``session_id``, so
    #: an ``ask`` need not carry one and a reconnect resumes with the interview intact.
    #: ``client`` -- or absent, which is what an older server sends -- means the client must
    #: keep sending its own.
    #:
    #: A capability flag rather than something to infer, because the inference is impossible in
    #: both directions: from the outside, "the server kept nothing" and "the server kept it and
    #: will use it" look identical. Guessing wrong either way fails an interview rather than a
    #: request -- drop the transcript against a server that keeps none and every ask is
    #: refused; keep sending it to one that has its own and nothing breaks, which is why this
    #: is safe to ignore entirely.
    transcript_owner: NotRequired[Literal["server", "client"]]
    #: True when other clients can join this session by its id (``Hello.share``). Absent when
    #: they cannot: the hello did not ask, or had no account.
    share: NotRequired[bool]


class Transcript(TypedDict):
    """A transcript line.

    A ``partial`` is provisional: it is superseded by the next message on the same source and
    identified by ``(source, start)``. Only a ``final`` carries ``seq``, which counts the
    finals emitted for that source -- a partial cannot know it, because the utterance it
    describes has not been counted yet.

    On a ``partial``, ``committed`` is the leading portion of ``text`` that two consecutive
    hypotheses agreed on; it is guaranteed to be a prefix of ``text`` and never to shrink or
    change for a given utterance. Render it as settled and the remainder as provisional.
    """

    type: Literal["partial", "final"]
    source: int
    text: str
    start: float
    end: float
    seq: NotRequired[int]
    reason: NotRequired[str]
    committed: NotRequired[str]


#: Which of an answer's stages some text belongs to.
#:
#: ``quick`` is the *pre-answer*: two or three sentences from a small, fast model, sent as soon
#: as they exist so the candidate has something true to start saying out loud. ``primary`` is
#: the answer proper, which takes seconds longer and is what the ask was usually for. Both are
#: requested together at ask time and both arrive under one ``ask_id``, in that order -- one
#: ``answer_start``, then every ``quick`` delta, then every ``primary`` one, then one
#: ``answer_end``. The server does not interleave them: the two texts are read one after the
#: other, so showing them that way is the point.
#:
#: There may be no ``primary`` deltas at all, and that is a success rather than a failure. Some
#: turns need no fuller answer -- a greeting, where the candidate is based -- and on those the
#: pre-answer *is* the answer, the answer proper is abandoned before it has shown anything, and
#: ``answer_end`` says so with ``quick_only``.
#:
#: Absent means ``primary``. A server with the stage turned off, or an older one, therefore
#: looks exactly like a single-stage answer to a client that ignores the field entirely.
AnswerStage = Literal["quick", "primary"]


class AnswerStart(TypedDict):
    """An answer stream is beginning. Always followed by exactly one ``answer_end``.

    The stream may arrive in two stages; see ``AnswerStage``. ``model`` names the engine the
    answer proper was asked for -- which, on a turn the pre-answer finishes, ends up not being
    the model that wrote what the candidate reads.
    """

    type: Literal["answer_start"]
    ask_id: str
    model: NotRequired[str]
    #: Which stage the first deltas will carry, so a client can label or lay out its answer
    #: region before any text exists.
    stage: NotRequired[AnswerStage]
    #: The pre-answer engine, when that stage is running. Two models write one answer here,
    #: and which wrote what is otherwise unanswerable from the outside.
    quick_model: NotRequired[str | None]


class AnswerDelta(TypedDict):
    """Incremental answer text: append it in arrival order. Never a rewrite.

    Deltas are coalesced server-side rather than sent per token, so one message carries
    whatever the provider produced in the last few tens of milliseconds.
    """

    type: Literal["answer_delta"]
    ask_id: str
    text: str
    #: The stage this text belongs to, authoritative per delta (``primary`` when absent).
    #: Carried on each one rather than announced once so it cannot be lost or reordered
    #: relative to the text it describes.
    stage: NotRequired[AnswerStage]


class AnswerEnd(TypedDict):
    """Sent exactly once per ask, on every path including every failure.

    Without that guarantee a client's "thinking" indicator would hang forever, which during
    a live interview is the worst available failure.

    ``reason`` describes the **answer proper**, when there was one. A pre-answer that fails,
    stalls or says nothing is invisible here and reported nowhere else either: it is a bonus,
    and the answer behind it arrives exactly as it would have without it. ``reason`` is one of:

    ``stop`` (complete), ``length`` (hit the token cap, so the text is cut off mid-thought),
    ``empty`` (the stream ended having produced no text at all -- typically a reasoning model
    that spent its whole budget thinking), ``superseded`` (a newer ask replaced it),
    ``timeout``, ``stalled`` (the provider stopped mid-stream), ``error``, or ``unavailable``
    (no answer engine is configured on the server).

    Anything other than ``stop`` is worth showing the candidate: a truncated or missing
    answer is otherwise indistinguishable from a short one.
    """

    type: Literal["answer_end"]
    ask_id: str
    reason: str
    #: True when the pre-answer turned out to be the whole answer and the answer proper was
    #: deliberately abandoned: ``reason`` is ``stop`` and no ``primary`` delta was ever sent.
    #: Absent means an ordinary answer.
    #:
    #: A separate field rather than a new ``reason``, because every value in that vocabulary
    #: other than ``stop`` means something went wrong, and here nothing did -- a client that
    #: ignores this field falls back to printing nothing, which is merely incomplete rather
    #: than actively reporting a failure. Worth showing, though: a candidate who has just read
    #: two sentences cannot otherwise tell whether to keep waiting, and waiting mid-sentence
    #: for an answer that is never coming is the failure this field exists to prevent.
    quick_only: NotRequired[bool]


class Warning_(TypedDict):
    type: Literal["warning"]
    code: str
    message: str
    source: NotRequired[int | None]


class Error(TypedDict):
    type: Literal["error"]
    code: str
    message: str


class GuestInfo(TypedDict):
    id: str
    name: str


#: One chat message on a shared session: ``id`` is unique within the session, so a client sent
#: one twice shows it once; ``at`` is the wall clock in epoch milliseconds; ``from`` is who sent
#: it -- the host's id is ``"host"``, a guest's its ``GuestInfo.id``; ``host`` is true when the
#: host sent it. The functional form, because ``from`` is a keyword.
ChatMessage = TypedDict(
    "ChatMessage",
    {
        "id": str,
        "at": int,
        "from": GuestInfo,
        "text": str,
        "host": NotRequired[bool],
    },
)


class Chat(TypedDict):
    """To the host and every guest: someone sent a chat message, the sender included."""

    type: Literal["chat"]
    message: ChatMessage


class ChatHistory(TypedDict):
    """To a host, when it connects to a session that has a chat already: every message kept,
    oldest first, including ones sent while it was offline. Merge by id with what is shown."""

    type: Literal["chat_history"]
    messages: list[ChatMessage]


class Guests(TypedDict):
    """To a shared session's host: who has joined, sent whenever that changes."""

    type: Literal["guests"]
    guests: list[GuestInfo]


#: What a guest can have its host do: ask, answer from the screen, capture the screen, clear
#: the captures, make the answers' text larger or smaller, and hide the host's windows from
#: screen sharing or show them again.
GuestActionName = Literal[
    "ask",
    "ask_screen",
    "capture",
    "clear_captures",
    "font_larger",
    "font_smaller",
    "hide_from_sharing",
]


class GuestAction(TypedDict):
    """To a shared session's host: a guest pressed something. Do it as if it were pressed here.

    An ``ask`` or ``ask_screen`` carries what the guest typed as ``question``; send it with the
    ask, with ``asked_by`` set to the guest's id. A ``hide_from_sharing`` carries ``hidden``, the
    value to set -- not a toggle, so two people pressing it at once agree.
    """

    type: Literal["guest_action"]
    action: GuestActionName
    guest: GuestInfo
    question: NotRequired[str]
    hidden: NotRequired[bool]


ClientMessage = Hello | Flush | SourceRestart | Ask | Screen | ShareState | ChatSend | Bye
ServerMessage = (
    Loading
    | Ready
    | Transcript
    | AnswerStart
    | AnswerDelta
    | AnswerEnd
    | Guests
    | GuestAction
    | Chat
    | ChatHistory
    | Warning_
    | Error
)


# ---------------------------------------------------------------- a guest, on /v1/join
#
# A guest sends no audio, so its socket is JSON only. It sees a copy of what the host's client
# sees -- filtered as that client filters it -- and has the host do what it presses.


class Join(TypedDict):
    """A guest's first frame: which session, and who is joining. Both are required."""

    type: Literal["join"]
    session_id: str
    token: str
    client: NotRequired[str]


class Action(TypedDict):
    """A guest pressed something; the host does it (see ``GuestAction``)."""

    type: Literal["action"]
    action: GuestActionName
    question: NotRequired[str]
    #: For ``hide_from_sharing``, required: hide the host's windows, or show them.
    hidden: NotRequired[bool]


class SharedAnswer(TypedDict):
    """One answer as a guest is shown it, so far."""

    ask_id: str
    #: Wall clock of the ask, in epoch milliseconds.
    at: int
    screen: bool
    question: NotRequired[str]
    asked_by: NotRequired[GuestInfo]
    #: Its text, one block per stage in the order they arrived.
    blocks: list[dict]
    status: Literal["thinking", "streaming", "done"]
    reason: NotRequired[str]
    quick_only: NotRequired[bool]


class Joined(TypedDict):
    """A guest's first message: the session so far. Live messages follow it.

    ``finals`` carry ``n``, which counts the session's finals, so a guest that rejoins after a
    dropped socket adds only the ones it does not have. ``answers`` are newest first; ``chat``
    is oldest first.
    """

    type: Literal["joined"]
    session_id: str
    you: GuestInfo
    host: dict
    state: HostState
    finals: list[Transcript]
    partials: list[Transcript]
    answers: list[SharedAnswer]
    chat: list[ChatMessage]


class AnswerOpen(TypedDict):
    """To a guest: the host asked. The answer's deltas and its end follow, as the host gets them."""

    type: Literal["answer_open"]
    ask_id: str
    at: int
    screen: bool
    question: NotRequired[str]
    asked_by: NotRequired[GuestInfo]


class HostStatus(TypedDict):
    """To a guest: the host's socket dropped, or came back. A guest's actions wait for it."""

    type: Literal["host"]
    online: bool


class HostStateMessage(TypedDict):
    type: Literal["host_state"]
    state: HostState


class SessionEnded(TypedDict):
    """To a guest: the session is over -- the host ended it (``ended``), never came back
    (``host_gone``), or the server is stopping. The socket closes after it."""

    type: Literal["session_ended"]
    reason: str


GuestClientMessage = Join | Action | ChatSend | Bye
GuestServerMessage = (
    Joined
    | Transcript
    | AnswerOpen
    | AnswerDelta
    | AnswerEnd
    | HostStatus
    | HostStateMessage
    | Chat
    | SessionEnded
    | Warning_
    | Error
)


# ---------------------------------------------------------------- the interview coach
#
# ``WS /v1/coach/stream``: one coach run's live view (see ``server/src/routes/coach.py``). The
# client says which run and the last event it saw; the server sends what was stored after that,
# then new events as the run emits them. Commands go back over the same socket.


class CoachHello(TypedDict):
    type: Literal["hello"]
    token: str
    run_id: str
    #: The last stored event this client has; the server sends the ones after it. 0 for all.
    after_seq: NotRequired[int]


class CoachReady(TypedDict):
    type: Literal["ready"]
    run_id: str
    #: A task is working on the run now. False for a finished or interrupted one.
    active: bool
    status: str


class CoachEvent(TypedDict):
    """One thing a run did. ``seq`` orders the stored ones and is null for live-only events
    (streaming answer text, progress), which are never replayed."""

    type: Literal["event"]
    seq: int | None
    #: status, log, exchanges, overview, human_grade, override, note, replay_start,
    #: replay_delta, replay_done, session_grade, round, judgment, gate, checkpoint, conflict,
    #: applied, problem, progress, usage.
    kind: str
    payload: dict
    at: str


class CoachProblem(TypedDict):
    """A command the run could not take, and why. The socket stays open."""

    type: Literal["problem"]
    command: NotRequired[str]
    message: str


class CoachCommand(TypedDict, total=False):
    """confirm_exchanges (exchanges?), review_done, override (idx, overall?, note?),
    note (text), pause, resume, cancel, approve (round?, answer_contract?, quick_contract?,
    force?), reject."""

    type: str
    exchanges: list[dict]
    idx: int
    overall: float
    note: str
    text: str
    round: int
    answer_contract: str
    quick_contract: str
    force: bool


CoachServerMessage = CoachReady | CoachEvent | CoachProblem | Error
