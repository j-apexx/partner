"""Serving the built dashboard off the same origin as the API.

``dashboard/`` is a Vite app; ``npm run build`` puts a hashed bundle and an ``index.html`` in
``dashboard/dist``. Pointing ``MS_DASHBOARD_DIR`` at that directory is the whole of deployment.

**Same origin is the point.** The alternative -- a static host somewhere else -- means CORS, a
preflight on every write, an allowed-origins list to keep in step with wherever the dashboard
moved to, and a bearer token travelling cross-site. Serving the bundle from the process that owns
the API costs one mount and removes all four.

Two things here are load-bearing rather than tidy:

**The catch-all is registered last, and it answers ``/v1`` paths as JSON.** A single-page app
needs every unknown path to return ``index.html``, or a refresh on ``/sessions/<id>`` is a 404.
That is exactly the behaviour that would turn a mistyped API call into a page of HTML with a 200
on it, so paths the API owns are refused here with the project's ``{code, message}`` instead.

**Cache-Control is decided by where the file came from.** Everything under ``assets/`` has a
content hash in its name, so it can be cached forever; ``index.html`` names those files and must
never be, or a browser holding yesterday's HTML asks for a bundle that no longer exists.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response

from auth import error

logger = logging.getLogger(__name__)

#: Hashed filenames, so the only wrong answer is asking again.
_IMMUTABLE = "public, max-age=31536000, immutable"
#: `index.html`, and anything else not content-addressed.
_NO_STORE = "no-store"

#: Path prefixes the API owns. A request for one that reaches the catch-all is a mistake, and
#: saying so beats returning the dashboard with a 200.
_API_PREFIXES = ("v1/", "healthz", "docs", "redoc", "openapi.json")


def mount_dashboard(app: FastAPI, directory: str) -> bool:
    """Serve ``directory`` as a single-page app at ``/``. Whether it was mounted.

    Called last in ``create_app``, after every router: Starlette matches routes in registration
    order, so this cannot shadow the API, the WebSocket, or the generated docs.
    """
    dist = Path(directory).expanduser().resolve()
    index = dist / "index.html"
    if not index.is_file():
        logger.warning(
            "MS_DASHBOARD_DIR is %s but there is no index.html there, so the dashboard is not "
            "being served. Build it with `npm --prefix dashboard run build`; the API is "
            "unaffected.",
            dist,
        )
        return False

    @app.get("/{path:path}", include_in_schema=False)
    async def dashboard(path: str) -> Response:
        if path.startswith(_API_PREFIXES):
            raise error(404, "not_found", f"/{path} is not an endpoint on this server")
        file = _file_in(dist, path)
        if file is None:
            # The SPA fallback: an unknown path is a client-side route, and the app itself
            # decides whether it exists.
            return FileResponse(index, headers={"cache-control": _NO_STORE})
        cache = _IMMUTABLE if path.startswith("assets/") else _NO_STORE
        return FileResponse(file, headers={"cache-control": cache})

    logger.info("serving the dashboard from %s", dist)
    return True


def _file_in(dist: Path, path: str) -> Path | None:
    """The real file ``path`` names inside ``dist``, or ``None``.

    ``resolve()`` then ``is_relative_to`` rather than trusting the match: ``{path:path}``
    happily captures ``../``, and a symlink inside the bundle can point anywhere. Without this
    the dashboard mount would be an arbitrary-file read on an unauthenticated route.
    """
    if not path:
        return None
    candidate = (dist / path).resolve()
    if not candidate.is_relative_to(dist) or not candidate.is_file():
        return None
    return candidate
