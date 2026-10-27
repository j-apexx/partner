"""The Interview Coach: grade a real interview, replay it, and tune a prompt set on it.

A Max-plan feature. The user gives a profile, a transcript of an interview they did (each line
"They:" or "You:"), and one of their prompt sets. A run then:

1. groups the transcript into exchanges -- the interviewer's question, the candidate's answer,
   and how the interviewer reacted;
2. grades each answer, using that reaction as evidence;
3. replays every question through the live answer stages under the prompt set, exactly as a
   session would have answered it (``replay.py``), and grades those answers too;
4. rewrites the set's two contracts and verifies the rewrite by replaying again
   (``gate.py`` decides), offering it to the user only when it is measurably better.

The modules:

- ``transcript``: parsing, exchanges, replay prefixes, quote-to-offset matching.
- ``replay``: one ask through a headless ``Session``.
- ``gate``: the pure pass/fail decision on a verification.
- ``llm``: the coach's own model calls, through the configured answer provider and its keys.
- ``prompts``: what the coach's model is told.
- ``runner`` and ``registry``: a run as a persisted state machine, and the runs in flight.
"""
