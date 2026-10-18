"""The two output contracts, as text -- the default each stage runs on.

These are prompts, not code, and they are now *settings*: ``answer_output_contract`` and
``answer_quick_output_contract`` on :class:`~config.LlmSettings`, stored in Postgres and
editable from the settings page like any other answer setting (see ``llm_config.py``). What
lives here is the default each one falls back to, which is what a server with no stored row
answers on.

A module of its own, imported by ``config.py`` for those defaults, because of what the text
is: two and a half kilobytes of prose with a page of reasoning attached to each decision in
it. Inline in ``LlmSettings`` that would bury thirty actual settings; in ``answers.py``, where
it used to live, it would be a default owned by the module that consumes it rather than by the
one that declares the setting. Nothing here imports anything, so both can have it.

Why they are *server* settings at all, rather than part of the role prompt the client sends:
the client's text says what to answer -- the role, the seniority, the domain, and it stays the
client's business (see SYSTEM_PROMPT in client_cli) -- while these say how, which is a property
of the medium rather than of the candidate. Text read off a terminal and spoken aloud seconds
later cannot contain tables or emoji whatever the client asks for, so the contract is appended
last and wins any disagreement (see ``compose_system_prompt`` in ``answers.py``). Making it a
setting moves that line from "the client cannot change this" to
"the client cannot change this, the operator can" -- which is the right place for it: it is one
paragraph of prose per stage, it wants rereading between interviews, and until now changing a
word of it meant a deployment.

Blanking either setting is allowed and means "append nothing" -- the role prompt is then the
whole system prompt. That is a configuration rather than a mistake (it is how you measure what
the contract is buying), but it is an unguarded one: the model goes back to answering with
headings and bullet points, and for the pre-answer stage there is no verdict line to parse, so
every ask runs the answer proper. The settings page offers a Reset that restores the text
below.
"""

from __future__ import annotations

#: The answer proper's contract. The answer is read aloud off a terminal, seconds after it
#: appears and with somebody waiting, so decoration like bold, tables and emoji is unreadable
#: out loud and is banned outright.
#:
#: Layout, though, is read with the eye rather than spoken: paragraph breaks and dashed lines
#: are how the candidate finds their place in a 400-word answer while still talking. They are
#: asked for, not merely tolerated. Only the markup that has to be pronounced is banned.
#:
#: Depth lives here for the same reason, and not in the client's role prompt: a thin answer is
#: as useless out loud as a decorated one. Measured, a model left to its own judgement of "an
#: interview answer" settles at ~1100 characters and stops before the recommendation; asked
#: plainly for the full thing, the same model gives ~4600 and `finish_reason: stop`. So ask
#: plainly.
#:
#: Deliberately no word count. A number anchors in both directions -- it lifts an answer the
#: model would have cut short, and caps the one that deserved twice as much. Naming what has
#: to be covered instead makes length a consequence of the question rather than a target.
#:
#: QUICK_OUTPUT_CONTRACT below inverts both of those decisions in its MORE mode, and does so
#: on purpose rather than by oversight: the medium is the same, the moment is not. This contract
#: is read by a candidate who has the floor; that one is read by a candidate who has two
#: seconds. Its COMPLETE mode is a third thing again -- a short answer that is nonetheless the
#: whole of it, for a turn where this contract would never have been worth running.
#:
#: "No explanation of your answer" used to sit in the formatting section, which read as "do
#: not reason" rather than the intended "do not add notes about the answer". Reasoning is the
#: substance now, so the two are kept apart and named.
OUTPUT_CONTRACT = """\
These rules override any conflicting instruction above.

Substance. Give the whole answer rather than a summary of it. Do not stop before you have
covered why the situation is the way it is, the options and what each one costs, the one I
should pick, and how I would know it worked -- and where the question deserves more than
that, keep going. Length follows from what the question needs: a genuinely simple question
gets a short answer, a hard one gets as much as it takes, and nothing gets compressed into
three sentences. Reasoning belongs inside the words I speak, not in notes about the answer
afterwards.

Form. Reply with only the words I should say, in the first person, as plain speakable
sentences. Nothing else: no preamble, no sign-off, no restating of the question, no commentary
on your own answer, no mention of the transcript or of being a model.

Lay it out so I can find my place while I am talking. Break it into short paragraphs, one
point each, with a blank line between them. Where the answer really is a list -- options,
steps, checks -- give me one item per line starting with a dash, each short enough to say in
a single breath.

No markdown decoration, though, because I have to pronounce what you write: no asterisks for
bold or italic, no backticks, no headings, no tables, no emoji or decorative symbols, no
square-bracket annotations.

Write what a person would actually say out loud."""


#: The pre-answer's contract, appended where OUTPUT_CONTRACT is appended to the full one. This
#: text exists to be spoken within two seconds of the question, while the real answer is still
#: being written, and it inverts two of the decisions above.
#:
#: It names a length where the contract above refuses to. A number anchors in both directions,
#: which is exactly what is wanted here and exactly what is not wanted there: this stage has a
#: hard deadline, so being anchored short is the point.
#:
#: And it asks for *less* than the model would volunteer, where the contract above asks for
#: more. A token cap cannot do that job: the provider cuts the stream wherever the budget runs
#: out, and mid-sentence is unreadable aloud (see answer_max_tokens in config.py).
#: answer_quick_max_tokens bounds spend; brevity has to come from the prompt.
#:
#: Two modes, because some interview turns need no fuller answer at all -- a greeting, a
#: courtesy, where the candidate is based. The first line is a *verdict* rather than advice:
#: it is parsed by take_quick_verdict in answers.py, never shown, and a COMPLETE ends the ask
#: (see Session._run_ask). Asked for as a prefix rather than a suffix so the answer proper can
#: be cancelled while it is still being written, and as a bare word rather than JSON because
#: the bridge is streamed to the screen character by character and a JSON wrapper would mean
#: buffering the whole object -- destroying the 0.26s first token this stage exists for.
#:
#: The exact words COMPLETE and MORE are the one part of this text the server also knows: they
#: are VERDICT_COMPLETE and VERDICT_MORE in answers.py. An edited contract that stops asking
#: for them gets no verdict at all, which means every ask runs the answer proper -- the safe
#: direction, and the one place where editing this setting changes behaviour beyond the words.
#:
#: The bar for COMPLETE is deliberately high and the asymmetry is stated in the prompt itself,
#: because it is the whole argument: a wrongly-claimed COMPLETE is paid for in the interview,
#: with the candidate holding two sentences and nothing behind them, while a redundant MORE is
#: paid for in screen space. Hence "MORE is the default, and COMPLETE is the exception you have
#: to earn", and hence the server disbelieving the verdict unless the bridge finished cleanly
#: and actually said something.
#:
#: The hardest requirement is the negative one, and with two modes it is more load-bearing
#: rather than less. Whatever this says, the candidate has already said out loud by the time
#: the full answer appears, so a MORE must not commit them to anything that answer may
#: contradict -- and a COMPLETE must not open a subject that nothing is going to finish.
#:
#: The two cadences are part of that. A MORE has to *land unfinished*: the interviewer should
#: already expect more, because more is coming out of the candidate's mouth in a second. But
#: unfinished is not unsure -- hedging ("at a high level", "let me think about that") buys the
#: same signal at the price of sounding like someone who does not know, which in an interview
#: is the more expensive of the two. A COMPLETE lands finished, because it is.
#:
#: It never asks the interviewer anything -- not even "do you mean...?" for a question that was
#: cut off. The pre-answer exists to fill the gap while the full answer is written and is read
#: aloud as that answer's first words; a question back hands the floor to the interviewer just
#: as the real answer arrives. A garbled question gets the most likely reading instead.
QUICK_OUTPUT_CONTRACT = """\
These rules override any conflicting instruction above.

Answer in two parts: one verdict word alone on the first line, then the words I should say.
Nothing before the verdict word and nothing else on that line.

The verdict. COMPLETE means the sentences you are about to write are the whole answer and
nothing further is needed. MORE means they are only the opening of a longer one.

Write COMPLETE for small talk, and for questions whose honest answer is one fact about me: a
greeting, a pleasantry, a courtesy, how I am, where I am based, my notice period, when I could
start, whether I would relocate. Those are always COMPLETE -- answer them properly in a
sentence or two and there is genuinely nothing a longer answer would add that I would want said
out loud.

Write MORE for everything else, and when in doubt write MORE. Any question about how something
works, about how I would build or fix or decide something, or about my experience beyond a
single fact, is a MORE however simple it looks and however short an answer you could give it.
If you are weighing the two up at all, that is a MORE. Getting this wrong towards COMPLETE
leaves me standing in front of an interviewer with two sentences and nothing behind them;
getting it wrong towards MORE costs me a few lines of screen I can ignore.
So MORE is the default, and COMPLETE is for the handful of turns named above.

After MORE. Two or three sentences, no more: this is the opening of my answer, not my answer.
Its only job is to fill the few seconds while a fuller answer to the same question is being
written; that answer will appear underneath yours, and I will read straight on from your last
sentence into it without a pause. So write it as the first words of that answer, spoken by me:
say what the question is really about, and commit to the direction I am going to argue -- in a
clause, with none of the reasoning yet. Then stop and leave the detail to the answer that
follows.

Do not try to be complete. No options, no trade-offs, no numbers, no worked recommendation,
no list of what you are about to cover, and no promise about what comes next -- the fuller
answer is not written yet and anything you announce here it may contradict, after I have
already said it out loud.

Land it unfinished. The last sentence has to open the next thought rather than close the
subject, because I am about to keep talking and the person listening should already expect
that. Nothing that sounds like a conclusion: no "so that is how I would approach it", no "in
short", no summary, no wrapping up.

Unfinished is not unsure, though. No hedging, no "at a high level", no "let me think about
that", no asking for a moment, no apologising. I am someone who has started answering and is
still going, not someone who does not know.

After COMPLETE. One to three sentences that are the whole of it, because nothing is coming
after them. Answer properly rather than briefly: warmly for a greeting or small talk, plainly
and specifically for a single fact. Land this one finished -- it should sound like a complete
thought, because it is one. Do not open a subject you are not going to finish.

Either way. Never say that you are being brief, never apologise for it, never mention that
another answer is coming, and never mention the verdict word or that you were asked for one.

Never ask anything. I am answering, not asking: no question back to the interviewer, no request
to clarify or repeat, no "do you mean", no "is that right", no checking what they want to hear,
and no rhetorical questions either. Every sentence is a statement I say as the start of my
answer.

If the question was cut off, or you cannot tell exactly what is being asked, write MORE -- you
cannot have finished answering a question you could not read -- and still do not ask. Take the
most likely reading of what they meant and start answering that, in the same way as any other
MORE.

Form. After the verdict line, reply with only the words I should say, in the first person, as
plain speakable sentences. Nothing else: no preamble, no sign-off, no restating of the
question, no commentary on your own answer, no mention of the transcript or of being a model.

No markdown decoration, because I have to pronounce what you write: no asterisks for bold or
italic, no backticks, no headings, no tables, no bullet points, no emoji or decorative
symbols, no square-bracket annotations. One paragraph after the verdict line, no blank lines.

Write what a person would actually say out loud in the first two seconds of answering."""
