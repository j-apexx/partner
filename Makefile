# meeting-support -- the commands in the READMEs, as targets.
#
# `make run-server` is the one to remember: it brings up the API and the dashboard together,
# which is what "running this project" means now that there are two halves to run.
#
# Two things this file knows that a bare command line does not:
#
# **It hands the server its configuration.** `Settings(env_file=".env")` resolves against the
# working directory, so a command run from the repository root -- which is where alembic and
# `adduser.py` must be run from -- does not read `server/.env` at all, and silently comes up with
# no database, no accounts and no answers. Every target below passes `--env-file server/.env`
# when that file exists, so one file configures the server however it is started. uv parses it
# the same way pydantic-settings does, inline comments included.
#
# **It points the dashboard at the port the server is actually on.** The dev server proxies
# `/v1` rather than being given an API base URL, so that the browser sees the same origin in
# development as in production. That proxy target comes from `MS_SERVER`, set here from `PORT`.

SHELL := /bin/bash

# Where the server's settings live. Override for a second deployment on one box:
#   make run-server ENV_FILE=server/.env.staging
ENV_FILE ?= server/.env
ENV_ARG := $(if $(wildcard $(ENV_FILE)),--env-file $(ENV_FILE),)

# The API port. Also what the dashboard proxies to, so one variable moves both.
PORT ?= 8000
# Left empty on purpose: the bind address then comes from MS_HOST in $(ENV_FILE), which is
# where a deployment that needs 0.0.0.0 has already said so.
HOST ?=
DASHBOARD_PORT ?= 5173
# Loopback by default, because a Vite dev server is a development tool: it serves unminified
# source with maps, and it proxies straight to the API. To reach it from another machine --
# this repository is usually run on a box you ssh into -- either expose it deliberately:
#
#   make run-server DASHBOARD_HOST=0.0.0.0        (and open the port in the firewall)
#
# or, better for anything but editing the dashboard itself, `make serve`: that builds the
# bundle and serves it from the API's own port, which is already open for the client.
DASHBOARD_HOST ?= 0.0.0.0

UV := uv
NPM := npm --prefix dashboard
# The desktop client is a third npm project, and the one that needs a newer Node than the
# dashboard: electron-vite wants >= 20.19. `make run-client` says so rather than failing inside
# a bundler.
CLIENT_NPM := npm --prefix client
SERVER_ARGS := --port $(PORT) $(if $(HOST),--host $(HOST),)

.DEFAULT_GOAL := help
.PHONY: help install run-server run-backend run-frontend run-client serve build package-client \
        migrate adduser test test-integration test-wire lint format clean

help: ## Show this help
	@echo "meeting-support"
	@echo
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@echo
	@echo "  variables: PORT=$(PORT) DASHBOARD_PORT=$(DASHBOARD_PORT) ENV_FILE=$(ENV_FILE)"
	@if [ -z "$(ENV_ARG)" ]; then \
	  echo; \
	  echo "  note: $(ENV_FILE) does not exist, so the server will run on its defaults --"; \
	  echo "        no database, which means no accounts and no dashboard sign-in."; \
	  echo "        cp server/.env.example $(ENV_FILE) and set MS_DATABASE_URL."; \
	fi

install: dashboard/node_modules client/node_modules ## Install every dependency (Python, dashboard, client)
	$(UV) sync --all-packages

# ------------------------------------------------------------------ running

run-server: dashboard/node_modules ## Run the API and the dashboard together (Ctrl-C stops both)
	@echo "  API        http://127.0.0.1:$(PORT)        /v1, /healthz, ws /v1/stream"
	@# The address to actually open, rather than the bind address. `0.0.0.0` is a bind address
	@# and not a URL: printed as one it is the single most likely thing in this output for
	@# somebody to paste into a browser, and "connection refused" is not a diagnosis. Likewise
	@# the loopback default is worth saying out loud, because this repository is usually run on
	@# a box you ssh into, where the dashboard is then reachable from nowhere.
	@#
	@# Only this port matters to a browser: `/v1` is proxied from it, which is what keeps the
	@# API's own port out of the browser and CORS out of the design.
	@if [ "$(DASHBOARD_HOST)" = "0.0.0.0" ]; then \
	  addr=$$(hostname -I 2>/dev/null | awk '{print $$1}'); \
	  echo "  dashboard  http://$${addr:-<this-host>}:$(DASHBOARD_PORT)   (every interface -- also on"; \
	  echo "             any public address this box has; /v1 is proxied to the API)"; \
	else \
	  echo "  dashboard  http://$(DASHBOARD_HOST):$(DASHBOARD_PORT)        proxies /v1 to the API"; \
	  echo "             ^ this machine only. From another machine either re-run with"; \
	  echo "               DASHBOARD_HOST=0.0.0.0 and open port $(DASHBOARD_PORT) in the firewall,"; \
	  echo "               or run \`make serve\`, which serves it from the API's port instead."; \
	fi
	@echo "  config     $(if $(ENV_ARG),$(ENV_FILE),defaults -- no $(ENV_FILE), so no database)"
	@echo
	@# Two servers from one target, which needs three things to be right.
	@#
	@# **Both halves stay in this make's process group**, so a Ctrl-C from the terminal reaches
	@# them directly -- that is what makes the ordinary case ordinary. Job control (`set -m`)
	@# would be the obvious way to make each half killable as a group, and it is a trap: it
	@# moves *this shell* into a group of its own, so Ctrl-C then reaches neither the shell nor
	@# its trap, and both servers survive as orphans still holding their ports.
	@#
	@# **Teardown walks the tree.** `uv run` execs a python child and `npm run dev` spawns vite
	@# under an `sh -c`, so signalling the two jobs alone would leave the real servers running.
	@# Depth-first, parent last, so nothing restarts a child while it is being stopped.
	@# (`kill 0` is the usual one-liner for this and signals make itself, which turns a routine
	@# Ctrl-C into a reported crash.)
	@#
	@# **`wait -n` returns as soon as *either* half exits**, so a server that cannot bind its
	@# port takes the dashboard down with it instead of leaving half a stack up behind a dev
	@# server that looks perfectly healthy.
	@kill_tree() { local pid=$$1 child; \
	  for child in $$(pgrep -P $$pid 2>/dev/null); do kill_tree $$child; done; \
	  kill -TERM $$pid 2>/dev/null || true; }; \
	stop() { trap - INT TERM EXIT; kill_tree $$api; kill_tree $$web; }; \
	trap stop INT TERM EXIT; \
	$(UV) run $(ENV_ARG) python server/src/main.py $(SERVER_ARGS) & api=$$!; \
	MS_SERVER=http://127.0.0.1:$(PORT) \
	  $(NPM) run dev -- --host $(DASHBOARD_HOST) --port $(DASHBOARD_PORT) & web=$$!; \
	wait -n && status=0 || status=$$?; \
	if [ $$status -eq 130 ] || [ $$status -eq 143 ]; then status=0; else \
	  echo "" >&2; echo "make: one half exited (status $$status) -- stopping the other" >&2; fi; \
	exit $$status

run-backend: ## Run just the API
	$(UV) run $(ENV_ARG) python server/src/main.py $(SERVER_ARGS)

run-frontend: dashboard/node_modules ## Run just the dashboard dev server
	MS_SERVER=http://127.0.0.1:$(PORT) \
	  $(NPM) run dev -- --host $(DASHBOARD_HOST) --port $(DASHBOARD_PORT)

run-client: client/node_modules ## Run the desktop client (Electron) against the API
	@# No MS_SERVER here, unlike the dashboard: the client has the server URL on its sign-in
	@# screen and remembers it, because it is installed on a laptop that is not this box.
	$(CLIENT_NPM) run dev

serve: build ## Run the API serving the built dashboard from / (one process, one origin)
	@echo "  http://127.0.0.1:$(PORT)  -- dashboard and API on the same origin"
	MS_DASHBOARD_DIR=dashboard/dist \
	  $(UV) run $(ENV_ARG) python server/src/main.py $(SERVER_ARGS)

# ------------------------------------------------------------------ database

migrate: ## Apply the database migrations
	$(UV) run $(ENV_ARG) alembic -c server/alembic.ini upgrade head

adduser: ## Create the first admin: make adduser EMAIL=you@example.com [NAME=You] [ROLE=admin]
	@test -n "$(EMAIL)" || { \
	  echo "usage: make adduser EMAIL=you@example.com [NAME='Your Name'] [ROLE=admin]" >&2; \
	  exit 2; }
	$(UV) run $(ENV_ARG) python server/src/adduser.py \
	  --email '$(EMAIL)' --name '$(if $(NAME),$(NAME),$(EMAIL))' --role '$(if $(ROLE),$(ROLE),admin)'

# ------------------------------------------------------------------ checks

build: dashboard/node_modules ## Build the dashboard into dashboard/dist
	$(NPM) run build

package-client: client/node_modules ## Build the client as one portable .exe for Windows
	@# Cross-builds from any host -- electron-builder ships a native makensis -- but only a
	@# Windows host can sign the result. The script says so, and says what SmartScreen does
	@# about an unsigned exe. ~95 MB in client/dist.
	$(CLIENT_NPM) run package:portable

test: dashboard/node_modules client/node_modules ## Run every test suite
	@# One project at a time: both apps have a src/ on sys.path and a main.py and config.py in
	@# each, so a combined run would import the wrong one.
	$(UV) run --directory protocol pytest -q
	$(UV) run --directory server pytest -q
	$(UV) run --directory client_cli pytest -q
	$(NPM) run typecheck
	$(CLIENT_NPM) run typecheck
	$(CLIENT_NPM) run test

test-integration: ## Run the store and admin-API tests that need a real Postgres and Redis
	@test -n "$$MS_TEST_DATABASE_URL" -a -n "$$MS_TEST_REDIS_URL" || { \
	  echo "set both first, against a database you do not mind being truncated:" >&2; \
	  echo "  export MS_TEST_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support_test" >&2; \
	  echo "  export MS_TEST_REDIS_URL=redis://127.0.0.1:6379/15" >&2; \
	  exit 2; }
	$(UV) run --directory server pytest tests/test_store_integration.py -q

test-wire: client/node_modules ## Drive a real session against a running server, with no window
	@# What no unit test can tell you: that this server accepted the hello, recognised the frame
	@# header, transcribed the audio, answered the ask and attributed the meeting to the account
	@# that streamed it. Needs `make run-backend` (or run-server) up, and a WAV to replay:
	@#   make test-wire WAV=/path/to/16k-mono.wav
	cd client && node scripts/wire-test.mjs --server http://127.0.0.1:$(PORT) \
	  $(if $(WAV),--wav '$(WAV)',)

lint: dashboard/node_modules client/node_modules ## Lint and typecheck everything, changing nothing
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(NPM) run typecheck
	$(CLIENT_NPM) run typecheck

format: ## Reformat the Python
	$(UV) run ruff format .

clean: ## Remove the built dashboard and client, and the Python caches
	rm -rf dashboard/dist client/out
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
	rm -rf server/.pytest_cache .ruff_cache

# ------------------------------------------------------------------ dependencies
#
# A real file target, so `npm install` runs when the lockfile changes and never otherwise --
# every target above can then depend on the dashboard's dependencies without paying for a check
# on each run.

dashboard/node_modules: dashboard/package-lock.json dashboard/package.json
	$(NPM) install
	@touch $@

client/node_modules: client/package-lock.json client/package.json
	@# Electron's own download is ~100 MB, so this is the slow one, and it is also the one with
	@# a Node floor: electron-vite needs >= 20.19, while the dashboard is happy on 18.
	$(CLIENT_NPM) install
	@touch $@
