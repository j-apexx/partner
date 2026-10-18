#!/usr/bin/env bash
# Install, configure and start a local Redis for the live transcript, and make sure the env file
# points at it. Safe to re-run: every step is skipped when it is already done.
#
# usage: scripts/setup-redis.sh [ENV_FILE]
set -euo pipefail

ENV_FILE=${1:-server/.env}
DEFAULT_URL=redis://127.0.0.1:6379/0

say() { echo "redis: $*"; }
sudo_() { if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo "$@"; fi; }

# --- which Redis: whatever the env file says, or a local one added to it.
url=""
if [ -f "$ENV_FILE" ]; then
  url=$(grep -E '^[[:space:]]*MS_REDIS_URL=' "$ENV_FILE" | tail -1 | cut -d= -f2- | tr -d '"'"'"' ' || true)
fi
if [ -z "$url" ]; then
  if [ -f "$ENV_FILE" ]; then
    printf '\n# Live transcript store (added by make setup)\nMS_REDIS_URL=%s\n' "$DEFAULT_URL" >>"$ENV_FILE"
    say "added MS_REDIS_URL=$DEFAULT_URL to $ENV_FILE"
  else
    say "no $ENV_FILE; set MS_REDIS_URL=$DEFAULT_URL in it to store transcripts"
  fi
  url=$DEFAULT_URL
fi

hostport=${url#*://}; hostport=${hostport#*@}; hostport=${hostport%%/*}
host=${hostport%%:*}; port=${hostport##*:}; [ "$port" = "$hostport" ] && port=6379
case "$host" in
  127.0.0.1 | localhost | ::1) ;;
  *) say "MS_REDIS_URL points at $host, not this machine; leaving it to you"; exit 0 ;;
esac

# --- install
if ! command -v redis-server >/dev/null 2>&1; then
  say "installing redis-server"
  if command -v apt-get >/dev/null 2>&1; then
    sudo_ apt-get update -qq
    sudo_ env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq redis-server >/dev/null
  elif command -v dnf >/dev/null 2>&1; then
    sudo_ dnf install -y -q redis
  elif command -v brew >/dev/null 2>&1; then
    brew install redis
  else
    say "no apt-get, dnf or brew here; install Redis yourself, then re-run" >&2
    exit 1
  fi
fi

ping() { redis-cli -h "$host" -p "$port" ping >/dev/null 2>&1; }

# --- start
if ! ping; then
  say "starting on port $port"
  if [ "$port" = 6379 ] && command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
    sudo_ systemctl enable --now redis-server >/dev/null 2>&1 \
      || sudo_ systemctl enable --now redis >/dev/null 2>&1 || true
  elif [ "$port" = 6379 ] && command -v brew >/dev/null 2>&1; then
    brew services start redis >/dev/null || true
  fi
  if ! ping; then
    redis-server --port "$port" --bind 127.0.0.1 --daemonize yes >/dev/null
  fi
  for _ in $(seq 1 20); do ping && break; sleep 0.25; done
  ping || { say "did not start on port $port" >&2; exit 1; }
fi

# --- an evicted transcript is a silently truncated prompt, so never evict.
if [ "$(redis-cli -h "$host" -p "$port" config get maxmemory-policy | tail -1)" != noeviction ]; then
  redis-cli -h "$host" -p "$port" config set maxmemory-policy noeviction >/dev/null
  redis-cli -h "$host" -p "$port" config rewrite >/dev/null 2>&1 || true
  say "set maxmemory-policy noeviction"
fi

say "ready at $host:$port"
