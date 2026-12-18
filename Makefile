# Partner -- the READMEs' commands as targets. Start with `make run-server`.
#
# Every target passes `--env-file $(ENV_FILE)` when it exists: the server reads `.env` from the
# working directory, and these run from the repo root, so `server/.env` would otherwise be ignored.

SHELL := /bin/bash

# Override for a second deployment: make run-server ENV_FILE=server/.env.staging
ENV_FILE ?= server/.env
ENV_ARG := $(if $(wildcard $(ENV_FILE)),--env-file $(ENV_FILE),)

# The API port; the dashboard proxies /v1 here.
PORT ?= 8000
# Empty: the bind address comes from MS_HOST in $(ENV_FILE).
HOST ?=
DASHBOARD_PORT ?= 5173
# Exposes the dashboard (`vite preview` of the build) on every interface. `make serve` serves the
# same build from the API's own port instead.
DASHBOARD_HOST ?= 0.0.0.0

UV := uv
NPM := npm --prefix dashboard
# Both need Node >= 20.19: the dashboard for Vite 7, the client for electron-vite.
CLIENT_NPM := npm --prefix client
SERVER_ARGS := --port $(PORT) $(if $(HOST),--host $(HOST),)

# $(call require_node,MAJOR,MINOR,WHAT): fail early with a clear message on an old Node.
require_node = @node -e 'const [a,b]=process.versions.node.split(".").map(Number); \
  if (a<$(1)||(a==$(1)&&b<$(2))) { console.error("$(3) needs Node >= $(1).$(2); this is " + \
  process.version + ". Install a newer Node (e.g. https://github.com/nodesource/distributions)."); \
  process.exit(1) }'

.DEFAULT_GOAL := help
.PHONY: check-node check-node-client help install install-server setup run-server run-backend run-frontend run-client serve \
        build package-client redis createdb migrate backup adduser first-admin fetch-models test test-integration test-wire lint format clean

help: ## Show this help
	@echo "Partner"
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

install-server: ## Install the server's Python dependencies
	@# --inexact keeps packages that `make install` added for the rest of the workspace.
	$(UV) sync --package server --inexact

setup: install-server dashboard/node_modules ## Install deps, Redis and the caption model, migrate the database, make the first admin
	@$(MAKE) --no-print-directory redis
	@$(MAKE) --no-print-directory fetch-models
	@$(MAKE) --no-print-directory migrate
	@$(MAKE) --no-print-directory first-admin

# ------------------------------------------------------------------ running

run-server: setup build ## Set up (see `setup`), build the dashboard, then run the API and the built dashboard (Ctrl-C stops both)
	@echo "  API        http://127.0.0.1:$(PORT)        /v1, /healthz, ws /v1/stream"
	@# Print an address you can open, not the 0.0.0.0 bind address.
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
	@# Both halves stay in make's process group so Ctrl-C reaches them (no `set -m`).
	@# kill_tree stops child processes too (uv -> python, npm -> sh -> vite preview).
	@# wait -n: if either half exits, stop the other.
	@kill_tree() { local pid=$$1 child; \
	  for child in $$(pgrep -P $$pid 2>/dev/null); do kill_tree $$child; done; \
	  kill -TERM $$pid 2>/dev/null || true; }; \
	stop() { trap - INT TERM EXIT; kill_tree $$api; kill_tree $$web; }; \
	trap stop INT TERM EXIT; \
	$(UV) run $(ENV_ARG) python server/src/main.py $(SERVER_ARGS) & api=$$!; \
	MS_SERVER=http://127.0.0.1:$(PORT) \
	  $(NPM) run preview -- --host $(DASHBOARD_HOST) --port $(DASHBOARD_PORT) & web=$$!; \
	wait -n && status=0 || status=$$?; \
	if [ $$status -eq 130 ] || [ $$status -eq 143 ]; then status=0; else \
	  echo "" >&2; echo "make: one half exited (status $$status) -- stopping the other" >&2; fi; \
	exit $$status

run-backend: ## Run just the API
	$(UV) run $(ENV_ARG) python server/src/main.py $(SERVER_ARGS)

run-frontend: build ## Build the dashboard and run just that build
	@# For hot reload while editing it, run the dev server yourself: npm --prefix dashboard run dev
	MS_SERVER=http://127.0.0.1:$(PORT) \
	  $(NPM) run preview -- --host $(DASHBOARD_HOST) --port $(DASHBOARD_PORT)

run-client: client/node_modules ## Run the desktop client (Electron) against the API
	@# The client's server URL is fixed in client/src/shared/server.ts.
	$(CLIENT_NPM) run dev

serve: build ## Run the API serving the built dashboard from / (one process, one origin)
	@echo "  http://127.0.0.1:$(PORT)  -- dashboard and API on the same origin"
	MS_DASHBOARD_DIR=dashboard/dist \
	  $(UV) run $(ENV_ARG) python server/src/main.py $(SERVER_ARGS)

fetch-models: ## Download the live-caption model into models/ (skipped when already there)
	@# Without it the server turns live captions off and shows only finished sentences.
	$(UV) run $(ENV_ARG) python server/src/fetch_models.py

# ------------------------------------------------------------------ database

redis: ## Install and start a local Redis (the live transcript store) and set MS_REDIS_URL
	@# Without it, transcripts are never saved: Postgres is filled from Redis.
	@scripts/setup-redis.sh $(ENV_FILE)

createdb: ## Create the database in MS_DATABASE_URL if it does not exist
	$(UV) run $(ENV_ARG) python server/src/createdb.py

migrate: createdb ## Create the database if needed, and apply the migrations
	$(UV) run $(ENV_ARG) alembic -c server/alembic.ini upgrade head

backup: ## Back up the database to Mega now (the server also does, every MS_BACKUP_INTERVAL_S)
	$(UV) run python scripts/mega_db.py --backup $(ENV_FILE)

first-admin: ## Create an admin only if there are no accounts yet (prompts; EMAIL= skips the email prompt)
	$(UV) run $(ENV_ARG) python server/src/adduser.py --if-none \
	  $(if $(EMAIL),--email '$(EMAIL)',) $(if $(NAME),--name '$(NAME)',) --role '$(if $(ROLE),$(ROLE),admin)'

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
	@# Cross-builds from any host; only Windows can sign it. Output: client/dist.
	$(CLIENT_NPM) run package:portable

test: dashboard/node_modules client/node_modules ## Run every test suite
	@# One project at a time: the apps share module names (main.py, config.py).
	$(UV) run --directory protocol pytest -q
	@# The store tests run too when this machine has Postgres and Redis: see scripts/store_test_env.py.
	@eval "$$($(UV) run python scripts/store_test_env.py $(ENV_FILE))" && \
	  $(UV) run --directory server pytest -q
	$(UV) run --directory client_cli pytest -q
	$(NPM) run typecheck
	$(CLIENT_NPM) run typecheck
	$(CLIENT_NPM) run test

test-integration: ## Run the store and admin-API tests that need a real Postgres and Redis
	@eval "$$($(UV) run python scripts/store_test_env.py $(ENV_FILE))"; \
	test -n "$$MS_TEST_DATABASE_URL" -a -n "$$MS_TEST_REDIS_URL" || { \
	  echo "no local Postgres and Redis in $(ENV_FILE); set both, against a database you do not mind being truncated:" >&2; \
	  echo "  export MS_TEST_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support_test" >&2; \
	  echo "  export MS_TEST_REDIS_URL=redis://127.0.0.1:6379/15" >&2; \
	  exit 2; }; \
	$(UV) run --directory server pytest tests/test_store_integration.py -q

test-wire: client/node_modules ## Drive a real session against a running server, with no window
	@# Needs a running server. Usage: make test-wire WAV=/path/to/16k-mono.wav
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
# File targets: npm install reruns only when package.json or the lockfile changes.

# Order-only (after |), so the check runs every time without forcing a reinstall.
check-node:
	$(call require_node,20,19,The dashboard)

check-node-client:
	$(call require_node,20,19,The desktop client)

dashboard/node_modules: dashboard/package-lock.json dashboard/package.json | check-node
	$(NPM) install
	@touch $@

client/node_modules: client/package-lock.json client/package.json | check-node-client
	@# Slow: Electron is a ~100 MB download.
	$(CLIENT_NPM) install
	@touch $@
