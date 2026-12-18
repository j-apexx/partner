# dashboard

The admin console for the server: **sessions, users, settings**, and a sign-in that only admin
accounts get through. React + TypeScript, built with Vite, styled with Tailwind.

From the repository root, with make:

```bash
make run-server      # build this dashboard, then run it and the API together; Ctrl-C stops both
make serve           # build it, then serve it from the API's own origin
make run-frontend    # build and run just this half, against a server already running on :8000
```

Or by hand, from this directory:

```bash
npm install

# development: Vite on 5173, proxying /v1 and /healthz to the server on 8000
npm run dev

# production: a static bundle the server itself serves
npm run build
MS_DASHBOARD_DIR=dashboard/dist uv run python server/src/main.py
```

The proxy target comes from `MS_SERVER` (default `http://127.0.0.1:8000`), which is how
`make run-server PORT=…` keeps both halves pointed at each other.

It needs a server with `MS_DATABASE_URL` set — accounts, recorded sessions and the stored answer
settings all live in Postgres, and without it there is nothing to sign in to. The sign-in page
says so, with the commands to fix it, rather than failing as a wrong password.

The first admin is made on the server, by a human, because there is no bootstrap account and no
default password:

```bash
uv run python server/src/adduser.py --email you@example.com --name You --role admin
```

Everything after that is this dashboard's job.

## The three pages

**Sessions** — every meeting, newest first, with its turn, ask and connection counts. One row is
one meeting, which spans however many reconnects it took. Opening it shows the connections, the
stored transcript (paged by `turn_no`, which is the only ordering there is), and each ask with
its pre-answer and answer side by side — including a primary that was generated and then
*discarded* because the pre-answer turned out to be enough, which is the only way to tell a good
`answer_quick_can_finish` call from a bad one. Deleting a session deletes the transcript and the
asks with it, and purges the live Redis copy.

**Users** — create, edit, delete. An admin may change everything on the server, including the
provider keys; a `user` may only read the answer settings over the API and cannot sign in here.
A password change or a demotion signs that account out everywhere immediately. You cannot delete
the account you are signed in as, and the last admin cannot be demoted — the server enforces
both inside the transaction that would make the change.

**Settings** — the answer settings and the provider keys. The form is generated from the
`fields` descriptor the server sends with every config response, so a setting added to
`LlmSettings` appears here with the right control and no edit to this app. Each row says whether
the value is stored or the default and can be reset to the default individually. Keys are shown
by fingerprint with their rotation health, can be added or removed, and a cooling key can be put
back in rotation now.

Two of those settings are the **output contracts** — the instructions the model is held to about
how an answer is shaped, one per stage, appended after the role prompt the client sends. They
arrive flagged `multiline` and get a textarea rather than an input, because they are a page of
prose each. Editing one applies to the next ask of a meeting already running; blanking it means
the server appends nothing at all, and Reset puts the built-in text back.

## Design notes

**No API base URL, and no CORS.** Requests are relative: in development Vite proxies them, and in
production the server serves this bundle from its own origin. A configurable origin would buy a
preflight on every write, an allowed-origins list to keep in step, and a cross-site bearer token.

**Deep links are real URLs.** The server answers any unknown path with `index.html` (see
`server/src/routes/dashboard.py`), so refreshing `/sessions/<id>` works. API paths are excluded
from that fallback, so a mistyped `/v1/...` stays a JSON error rather than becoming a page of
HTML with a 200 on it.

**Admin-only is enforced twice, and the client half is not the important one.** Every route this
app calls is behind `require_admin`; the sign-in page also refuses a non-admin and revokes the
token it was just issued, because the configuration API is readable by any account and a
dashboard that signs somebody in and then 403s everywhere is worse than one that says no.

**The session is in `localStorage`.** A refresh or a second tab stays signed in, at the cost of a
token readable by any script on this origin. `sessionStorage` would log you out on every refresh
of a console kept open next to a terminal, and an httpOnly cookie would mean the server growing a
cookie session and a CSRF story for an API otherwise driven by `curl`. `expires_at` is stored
alongside and checked on load, so an expired token is never presented.

**Server error messages are shown verbatim.** They are written for whoever caused them — a 503
from the admin API names the exact command to run — so nothing here paraphrases them.

## Checks

```bash
npm run typecheck   # tsc --noEmit; also the first half of `npm run build`
npm run build
```

There is no JS test suite: the behaviour worth testing is the API's, and that is covered by
`server/tests/test_routes_users.py`, `test_routes_sessions.py` and `test_dashboard_mount.py`.

## Dependencies, and two known advisories

`react`, `react-dom`, `react-router-dom`, `@tanstack/react-query`, and Tailwind at build time.
Nothing else: a four-page console does not need a component library.

Vite 7 needs **Node 20.19+** (or 22.12+), and `make` checks for it before installing. React Router
and Tailwind are still on the majors chosen when this ran on Node 18. Two `npm audit` advisories
come with that, and neither is reachable here:

- *react-router open redirect via a backslash in `<Link>`/`useNavigate`* — fixed in react-router
  7, which needs Node 20. Every navigation target in this app is a literal or an id from the
  server; none is user-controlled, which is the precondition for the bug.
- *`braces`/`micromatch` stack exhaustion through deeply nested glob patterns*, via Tailwind 3 —
  fixed in Tailwind 4, which needs Node 20. It runs at build time over the glob in
  `tailwind.config.js`, which is two patterns written here.

`npm install react-router-dom@7 tailwindcss@4 @tailwindcss/vite@4` clears both;
Tailwind 4 also replaces `postcss.config.js` and `tailwind.config.js` with one `@import` line in
`src/index.css`.
