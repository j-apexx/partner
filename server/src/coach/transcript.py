"""The interview transcript a coach run works from: parsing, exchanges and quote positions.

The user pastes or imports a transcript whose every turn starts with "They:" or "You:" -- the
same two labels a live session renders (``transcript.label``), so a replayed ask sees the
conversation in exactly the shape a live one would. The client maps any other speaker names
onto those two before sending.

The parsed transcript is stored in a *canonical* form: one line per turn, consecutive turns by
the same speaker merged, as ``transcript.render_transcript`` does. Every position the coach
reports -- a highlighted quote, a turn -- is a character offset into that canonical text, so
the client can highlight it without parsing anything itself.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from meeting_protocol import SOURCE_LABELS

Speaker = Literal["They", "You"]

#: An optional timestamp, the label, an optional aside in brackets ("They (Sarah):",
#: "You [00:12]:"), then the colon. Case-insensitive: "they:" is still the interviewer.
_LABEL = re.compile(
    r"^\s*(?:[\[(]?\d{1,2}(?::\d{2}){1,2}(?:\.\d+)?[\])]?\s*[-–]?\s*)?"
    r"(?P<speaker>they|you)\s*(?:[(\[][^)\]]*[)\]])?\s*:\s?(?P<text>.*)$",
    re.IGNORECASE,
)

#: A transcript longer than this is refused rather than truncated: the coach reads all of it.
MAX_TRANSCRIPT_CHARS = 200_000


class TranscriptError(ValueError):
    """The transcript cannot be used. ``line`` is 1-based, or ``None`` for the whole thing."""

    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True, slots=True)
class Turn:
    """One speaker's turn in the canonical transcript. ``start``/``end`` bound its *text*
    (after the "They: " label) in the canonical string."""

    idx: int
    speaker: Speaker
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    turns: tuple[Turn, ...]

    def render(self, upto: int) -> str:
        """The canonical text of turns ``0..upto`` inclusive: what a replayed ask is sent."""
        if upto < 0:
            return ""
        return self.text[: self.turns[min(upto, len(self.turns) - 1)].end]

    def span(self, turn_ids: list[int]) -> tuple[int, int]:
        """Character bounds covering the given turns, label included."""
        first = self.turns[min(turn_ids)]
        last = self.turns[max(turn_ids)]
        return first.start - len(first.speaker) - 2, last.end


def parse(raw: str) -> Transcript:
    """Parse a They/You transcript into canonical form. Raises :class:`TranscriptError`.

    A line without a label continues the turn before it, so a pasted answer that wraps over
    several lines stays one answer. Blank lines are dropped. Text before the first label is an
    error: the user has to say who said it.
    """
    if len(raw) > MAX_TRANSCRIPT_CHARS:
        raise TranscriptError(f"the transcript is longer than {MAX_TRANSCRIPT_CHARS} characters")
    pieces: list[tuple[Speaker, list[str]]] = []
    for number, line in enumerate(raw.splitlines(), start=1):
        line = unicodedata.normalize("NFC", line).strip()
        if not line:
            continue
        match = _LABEL.match(line)
        if match is not None:
            speaker: Speaker = "They" if match["speaker"].lower() == "they" else "You"
            text = match["text"].strip()
            if pieces and pieces[-1][0] == speaker:
                if text:
                    pieces[-1][1].append(text)
            else:
                pieces.append((speaker, [text] if text else []))
        elif pieces:
            pieces[-1][1].append(line)
        else:
            raise TranscriptError('the first line needs a "They:" or "You:" label', number)

    turns: list[Turn] = []
    out: list[str] = []
    offset = 0
    for speaker, texts in pieces:
        text = " ".join(texts).strip()
        if not text:
            continue
        if turns and turns[-1].speaker == speaker:
            # Two turns with an empty one between them: one turn.
            previous = turns.pop()
            out.pop()
            offset = previous.start - len(speaker) - 2
            text = f"{previous.text} {text}"
        line = f"{speaker}: {text}"
        turns.append(Turn(len(turns), speaker, text, offset + len(speaker) + 2, offset + len(line)))
        out.append(line)
        offset += len(line) + 1
    speakers = {turn.speaker for turn in turns}
    if speakers != {"They", "You"}:
        raise TranscriptError('the transcript needs both "They:" and "You:" turns')
    return Transcript(text="\n".join(out), turns=tuple(turns))


def from_turns(turns: Iterable[tuple[int, str]]) -> str:
    """A recorded session's stored finals, ``(source, text)`` in order, as a They/You transcript
    for :func:`parse`. The labels come from the protocol's own table, as the sessions API's do;
    a source that is neither speaker (a screen capture, one this build does not know) is left
    out, because the coach would read it as somebody talking."""
    lines: list[str] = []
    for source, text in turns:
        speaker = SOURCE_LABELS.get(source)
        text = " ".join(text.split())
        if speaker in ("They", "You") and text:
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


#: Turns read per page when a recorded session's transcript is read whole.
SESSION_TURN_PAGE = 2000


async def session_transcript(control, meeting_id, owner_id) -> str:
    """A recorded session's stored finals, every page of them, as a They/You transcript.

    ``owner_id`` scopes the read as ``list_turns`` does: ``None`` reads anybody's (an admin).
    """
    turns: list[tuple[int, str]] = []
    after: int | None = None
    while True:
        page = await control.list_turns(
            meeting_id, limit=SESSION_TURN_PAGE, after_turn_no=after, owner_id=owner_id
        )
        turns.extend((turn.source, turn.text) for turn in page)
        if len(page) < SESSION_TURN_PAGE:
            return from_turns(turns)
        after = page[-1].turn_no


def candidate_exchanges(transcript: Transcript) -> list[dict]:
    """The obvious grouping, before the model refines it: every interviewer turn that the
    candidate answered is a question, the answer is the candidate's next turn, and the reaction
    is the interviewer's turn after that."""
    exchanges: list[dict] = []
    turns = transcript.turns
    for turn in turns:
        if turn.speaker != "They" or turn.idx + 1 >= len(turns):
            continue
        answer = turns[turn.idx + 1]
        reaction = turn.idx + 2 if turn.idx + 2 < len(turns) else None
        exchanges.append(
            {
                "question_turns": [turn.idx],
                "answer_turns": [answer.idx],
                "reaction_turn": reaction,
            }
        )
    return exchanges


def validate_exchanges(transcript: Transcript, exchanges: list[dict]) -> list[dict]:
    """Keep the exchanges whose turn ids are real and in order, fixing what is fixable.

    What the model or the user sends back is checked rather than trusted: question turns must be
    the interviewer's, answer turns the candidate's and after the question, and no turn may be
    in two exchanges. Anything else is dropped.
    """
    turns = transcript.turns
    used: set[int] = set()
    kept: list[dict] = []
    for exchange in sorted(exchanges, key=lambda e: min(e.get("question_turns") or [10**9])):
        question = sorted({i for i in exchange.get("question_turns") or [] if 0 <= i < len(turns)})
        answer = sorted({i for i in exchange.get("answer_turns") or [] if 0 <= i < len(turns)})
        if not question or not answer:
            continue
        if any(turns[i].speaker != "They" for i in question):
            continue
        if any(turns[i].speaker != "You" for i in answer) or min(answer) < max(question):
            continue
        if used & set(question + answer):
            continue
        reaction = exchange.get("reaction_turn")
        if not (
            isinstance(reaction, int)
            and 0 <= reaction < len(turns)
            and turns[reaction].speaker == "They"
            and reaction > max(answer)
        ):
            nxt = max(answer) + 1
            reaction = nxt if nxt < len(turns) and turns[nxt].speaker == "They" else None
        used.update(question + answer)
        kept.append(
            {
                **exchange,
                "question_turns": question,
                "answer_turns": answer,
                "reaction_turn": reaction,
            }
        )
    for idx, exchange in enumerate(kept):
        exchange["idx"] = idx
    return kept


#: A candidate turn this long answered something, whatever the model thought of the question.
SUBSTANTIAL_ANSWER_WORDS = 40
#: A shorter answer still counts when what it answers reads as a prompt.
SHORT_ANSWER_WORDS = 12
_PROMPT_WORDS = re.compile(
    r"\?|\b(let'?s say|suppose|imagine|what if|what|how|why|who|which|where|when|"
    r"tell me|walk me|describe|explain)\b",
    re.IGNORECASE,
)


def _words(text: str) -> int:
    return len(text.split())


def _is_prompt(text: str) -> bool:
    """An interviewer turn that asks for something, as opposed to "right", "okay, go on"."""
    words = _words(text)
    return words >= 4 and (words >= 15 or bool(_PROMPT_WORDS.search(text)))


def split_folded(transcript: Transcript, exchanges: list[dict]) -> list[dict]:
    """Split an exchange whose answer runs over the interviewer's follow-ups.

    "Let's say you already restored it" -- "Who would that be?" -- "The app people don't know
    either": each asks something new, and the candidate's reply to each is an answer to be
    graded on its own, not a part of the first one. An interviewer turn between two of an
    exchange's answer turns starts a new exchange when it reads as a prompt; "mm-hm" and
    "right, go on" do not.
    """
    turns = transcript.turns
    out: list[dict] = []
    for exchange in exchanges:
        answer = exchange["answer_turns"]
        pieces: list[tuple[list[int], list[int]]] = [(exchange["question_turns"], [answer[0]])]
        for prev, cur in zip(answer, answer[1:], strict=False):
            between = [i for i in range(prev + 1, cur) if turns[i].speaker == "They"]
            answered = _words(turns[prev].text) >= SHORT_ANSWER_WORDS
            # A direct follow-up question always asks something new. A longer prompt does
            # only after a real answer: after "we're talking about Florida?" it is the
            # interviewer answering the candidate's clarifying question, and the candidate's
            # answer proper is still to come.
            if any(
                turns[i].text.rstrip().endswith("?") or (answered and _is_prompt(turns[i].text))
                for i in between
            ):
                pieces.append((between, [cur]))
            else:
                pieces[-1][1].append(cur)
        if len(pieces) == 1:
            out.append(exchange)
            continue
        for n, (question, answer_turns) in enumerate(pieces):
            out.append(
                {
                    **exchange,
                    "question_turns": question,
                    "answer_turns": answer_turns,
                    "reaction_turn": None,
                    "question": exchange.get("question", "")
                    if n == 0
                    else text_of(transcript, question)[:200],
                }
            )
    return out


def fill_gaps(transcript: Transcript, exchanges: list[dict]) -> tuple[list[dict], int]:
    """Add back answered prompts the model left out or folded together, and say how many.

    The model groups the interview; this checks it missed nothing worth grading. First a
    follow-up folded into an earlier answer is split out (`split_folded`). Then any candidate
    turn of substance that is in no exchange becomes one, with the interviewer turn before it
    as the question -- a follow-up that adds facts to a scenario ("no deployment for two
    months") reads as nothing to a model looking for questions, and is exactly what an
    interview is judged on. Short replies count only when the turn before them reads as a
    prompt, so "thanks, you too" does not become a question. Validated like the rest.
    """
    turns = transcript.turns
    before = len(exchanges)
    exchanges = split_folded(transcript, exchanges)
    used = {i for e in exchanges for i in [*e["question_turns"], *e["answer_turns"]]}
    added: list[dict] = []
    for turn in turns:
        if turn.speaker != "You" or turn.idx in used or turn.idx == 0:
            continue
        prompt = turns[turn.idx - 1]
        if prompt.speaker != "They" or prompt.idx in used:
            continue
        words = _words(turn.text)
        if words < SUBSTANTIAL_ANSWER_WORDS and not (
            words >= SHORT_ANSWER_WORDS and _PROMPT_WORDS.search(prompt.text)
        ):
            continue
        answer = [turn.idx]
        # The candidate kept going over the interviewer's "mm-hm": one answer.
        nxt = turn.idx + 1
        while (
            nxt + 1 < len(turns)
            and turns[nxt].speaker == "They"
            and _words(turns[nxt].text) <= 3
            and turns[nxt + 1].speaker == "You"
            and nxt + 1 not in used
        ):
            answer.append(nxt + 1)
            nxt += 2
        used.update([prompt.idx, *answer])
        added.append(
            {
                "question_turns": [prompt.idx],
                "answer_turns": answer,
                "reaction_turn": None,
                "kind": "other",
                "topic": "",
                "question": prompt.text[:200],
            }
        )
    if not added and len(exchanges) == before:
        return exchanges, 0
    merged = validate_exchanges(transcript, [*exchanges, *added])
    return merged, len(merged) - before


#: Which questions to keep when an interview has more than a run works on: the ones an
#: interviewer judges a candidate by, then the longest answers.
_KIND_WEIGHT = {
    "system_design": 3,
    "technical": 3,
    "behavioral": 3,
    "experience": 2,
    "other": 1,
    "logistics": 0,
}


def most_important(transcript: Transcript, exchanges: list[dict], limit: int) -> list[dict]:
    """At most ``limit`` exchanges, the most important kept, in interview order."""
    if len(exchanges) <= limit:
        return exchanges

    def weight(exchange: dict) -> tuple[int, int]:
        answer = _words(text_of(transcript, exchange["answer_turns"]))
        return _KIND_WEIGHT.get(exchange.get("kind", "other"), 1), answer

    kept = sorted(exchanges, key=weight, reverse=True)[:limit]
    kept.sort(key=lambda e: min(e["question_turns"]))
    for idx, exchange in enumerate(kept):
        exchange["idx"] = idx
    return kept


def text_of(transcript: Transcript, turn_ids: list[int]) -> str:
    return " ".join(transcript.turns[i].text for i in sorted(turn_ids))


# ------------------------------------------------------------------ quotes


def _normalise(text: str) -> tuple[str, list[int]]:
    """Lowercased, punctuation dropped, whitespace collapsed -- and for each character kept,
    where it was in ``text``, so a match can be mapped back."""
    out: list[str] = []
    where: list[int] = []
    space = True
    for i, ch in enumerate(text):
        if ch.isalnum():
            out.append(ch.lower())
            where.append(i)
            space = False
        elif not space:
            out.append(" ")
            where.append(i)
            space = True
    return "".join(out), where


def locate(
    text: str, quote: str, *, within: tuple[int, int] | None = None
) -> tuple[int, int] | None:
    """Where ``quote`` is in ``text``, as character bounds, or ``None``.

    The model quotes from the transcript but not always character for character -- a dropped
    comma, a changed capital, an "um" left out. So the search is over a normalised form, then
    falls back to the longest matching run when it covers most of the quote. A quote that
    cannot be found is dropped by the caller rather than highlighted somewhere wrong.
    """
    lo, hi = within or (0, len(text))
    haystack, where = _normalise(text[lo:hi])
    needle, _ = _normalise(quote)
    needle = needle.strip()
    if len(needle) < 3:
        return None
    at = haystack.find(needle)
    if at >= 0:
        end = at + len(needle) - 1
        return lo + where[at], lo + where[end] + 1
    # Not verbatim. Anchor on the longest run the two share, then compare the quote against
    # the stretch of transcript it would cover there: a word changed or dropped in the middle
    # still matches, a sentence the model made up does not.
    anchor = SequenceMatcher(None, haystack, needle, autojunk=False).find_longest_match(
        0, len(haystack), 0, len(needle)
    )
    if anchor.size < 8:
        return None
    start = max(0, anchor.a - anchor.b)
    end = min(len(haystack), start + len(needle) + len(needle) // 5)
    window = haystack[start:end]
    blocks = [
        b
        for b in SequenceMatcher(None, window, needle, autojunk=False).get_matching_blocks()
        if b.size
    ]
    matched = sum(b.size for b in blocks)
    if not blocks or matched < 0.85 * len(needle):
        return None
    first = start + blocks[0].a
    last = start + blocks[-1].a + blocks[-1].size - 1
    while last > first and haystack[last] == " ":
        last -= 1
    return lo + where[first], lo + where[last] + 1
