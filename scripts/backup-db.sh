#!/usr/bin/env bash
# Back up the Postgres database in MS_DATABASE_URL and upload it to Mega, keeping the newest
# MS_BACKUP_KEEP backups there and deleting older ones. Safe to run from cron: a second copy
# started while one is running exits straight away.
#
# usage: scripts/backup-db.sh [--no-upload] [ENV_FILE]
#
# Read from the environment first, then from ENV_FILE (default server/.env):
#   MS_DATABASE_URL        the database to back up (required)
#   MS_MEGA_EMAIL          Mega account email (required unless --no-upload)
#   MS_MEGA_PASSWORD       Mega account password; only needed for the first login, after which
#                          MEGAcmd keeps the session in ~/.megaCmd
#   MS_MEGA_FOLDER         where on Mega (default /meeting-support/db-backups)
#   MS_BACKUP_KEEP         how many backups to keep on Mega and in MS_BACKUP_DIR (default 30)
#   MS_BACKUP_DIR          also keep a copy in this local folder (default: no local copy)
#   MS_BACKUP_PASSPHRASE   encrypt the dump with gpg (AES256) before it leaves the machine
#
# The dump holds live provider API keys in plaintext (see server/README.md), so set
# MS_BACKUP_PASSPHRASE unless Mega's own encryption is enough for you.
#
# Uploads use MEGAcmd, Mega's official client (https://mega.io/cmd). megatools can no longer
# log in: Mega now asks each login for a proof of work it does not do. On Ubuntu 22.04:
#   curl -fLO https://mega.nz/linux/repo/xUbuntu_22.04/amd64/megacmd-xUbuntu_22.04_amd64.deb
#   sudo apt install ./megacmd-xUbuntu_22.04_amd64.deb
#
# Every night at 03:30 UTC, from cron (crontab -e):
#   30 3 * * * cd /path/to/meeting-support && scripts/backup-db.sh >>/var/log/ms-backup.log 2>&1
#
# Restore (decrypt first when it ends in .gpg: gpg -d FILE.dump.gpg > FILE.dump):
#   pg_restore --clean --if-exists --no-owner -d "$MS_DATABASE_URL" FILE.dump
set -euo pipefail

UPLOAD=1
if [ "${1:-}" = "--no-upload" ]; then UPLOAD=0; shift; fi
ENV_FILE=${1:-server/.env}

say() { echo "backup: $*"; }
die() { echo "backup: error: $*" >&2; exit 1; }

# A setting from the environment, else the last assignment of it in ENV_FILE.
setting() {
  local name=$1 value=${!1:-}
  if [ -z "$value" ] && [ -f "$ENV_FILE" ]; then
    value=$(grep -E "^[[:space:]]*$name=" "$ENV_FILE" | tail -1 | cut -d= -f2- || true)
    value=${value%$'\r'}
    # Strip one pair of surrounding quotes, as the server's env-file reader does.
    if [[ $value =~ ^\"(.*)\"$ || $value =~ ^\'(.*)\'$ ]]; then value=${BASH_REMATCH[1]}; fi
  fi
  printf '%s' "$value"
}

DATABASE_URL=$(setting MS_DATABASE_URL)
MEGA_EMAIL=$(setting MS_MEGA_EMAIL)
MEGA_PASSWORD=$(setting MS_MEGA_PASSWORD)
MEGA_FOLDER=$(setting MS_MEGA_FOLDER); MEGA_FOLDER=${MEGA_FOLDER:-/meeting-support/db-backups}
MEGA_FOLDER=/${MEGA_FOLDER#/}; MEGA_FOLDER=${MEGA_FOLDER%/}
KEEP=$(setting MS_BACKUP_KEEP); KEEP=${KEEP:-30}
LOCAL_DIR=$(setting MS_BACKUP_DIR)
PASSPHRASE=$(setting MS_BACKUP_PASSPHRASE)

[ -n "$DATABASE_URL" ] || die "MS_DATABASE_URL is not set (looked in the environment and $ENV_FILE)"
[[ $KEEP =~ ^[1-9][0-9]*$ ]] || die "MS_BACKUP_KEEP must be a whole number of at least 1, not '$KEEP'"
[ "$MEGA_FOLDER" != / ] || die "MS_MEGA_FOLDER must be a folder, not the whole drive"
if [ "$UPLOAD" = 1 ]; then
  [ -n "$MEGA_EMAIL" ] || die "set MS_MEGA_EMAIL and MS_MEGA_PASSWORD in $ENV_FILE (or pass --no-upload)"
  command -v mega-put >/dev/null || die "MEGAcmd is not installed; see the top of $0"
elif [ -z "$LOCAL_DIR" ]; then
  die "--no-upload needs MS_BACKUP_DIR, or the backup would be thrown away"
fi
for tool in pg_dump pg_restore python3 flock; do
  command -v "$tool" >/dev/null || die "$tool is not installed"
done
[ -z "$PASSPHRASE" ] || command -v gpg >/dev/null || die "gpg is not installed"

# --- one run at a time
exec 9>"${TMPDIR:-/tmp}/meeting-support-db-backup.lock"
flock -n 9 || { say "another backup is running; skipping"; exit 0; }

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
umask 077

# --- connection settings, passed to pg_dump through the environment so the password is not in
# its command line. The server's URL may name a driver (postgresql+asyncpg://); libpq does not.
eval "$(python3 - "$DATABASE_URL" <<'PY'
import shlex, sys
from urllib.parse import unquote, urlsplit
u = urlsplit(sys.argv[1])
if not u.scheme.startswith("postgres"):
    sys.exit(f"MS_DATABASE_URL is not a Postgres URL: {u.scheme}://...")
values = {
    "PGHOST": u.hostname or "", "PGPORT": str(u.port or ""), "PGUSER": unquote(u.username or ""),
    "PGPASSWORD": unquote(u.password or ""), "PGDATABASE": unquote(u.path.lstrip("/")),
}
for name, value in values.items():
    if value:
        print(f"export {name}={shlex.quote(value)}")
PY
)"
[ -n "${PGDATABASE:-}" ] || die "MS_DATABASE_URL names no database"

# --- dump and check it reads back
NAME="$PGDATABASE-$(date -u +%Y%m%d-%H%M%SZ).dump"
say "dumping $PGDATABASE from ${PGHOST:-local socket}"
pg_dump --format=custom --compress=9 --file="$WORK/$NAME" ||
  die "pg_dump failed"
pg_restore --list "$WORK/$NAME" >/dev/null || die "the dump does not read back; not uploading it"
tables=$(pg_restore --list "$WORK/$NAME" | grep -c ' TABLE DATA ' || true)
say "dump ok: $(du -h "$WORK/$NAME" | cut -f1), $tables tables"

if [ -n "$PASSPHRASE" ]; then
  gpg --batch --yes --quiet --pinentry-mode loopback --passphrase-fd 3 \
    --symmetric --cipher-algo AES256 --output "$WORK/$NAME.gpg" "$WORK/$NAME" 3<<<"$PASSPHRASE" ||
    die "gpg failed"
  rm -f "$WORK/$NAME"
  NAME="$NAME.gpg"
  say "encrypted with gpg"
else
  say "warning: not encrypted (set MS_BACKUP_PASSPHRASE); it holds live provider API keys"
fi

# Our backups, oldest first: the timestamp in the name sorts by time.
PATTERN="^$(printf '%s' "$PGDATABASE" | sed 's/[][\.*^$+?(){}|/]/\\&/g')-[0-9]{8}-[0-9]{6}Z\.dump(\.gpg)?$"
mine() { grep -E "$PATTERN" | sort || true; }

# --- local copy
if [ -n "$LOCAL_DIR" ]; then
  mkdir -p "$LOCAL_DIR"
  cp "$WORK/$NAME" "$LOCAL_DIR/$NAME"
  say "saved $LOCAL_DIR/$NAME"
  ls -1 "$LOCAL_DIR" | mine | head -n -"$KEEP" | while IFS= read -r old; do
    rm -f "$LOCAL_DIR/$old" && say "removed old local $old"
  done
fi

[ "$UPLOAD" = 1 ] || { say "done (not uploaded)"; exit 0; }

# --- upload. MEGAcmd keeps its session between runs, so log in only when there is none, and
# refuse to upload into a different account than the one configured.
whoami=$(mega-whoami 2>/dev/null || true)
if [[ $whoami != *@* ]]; then
  [ -n "$MEGA_PASSWORD" ] || die "not logged in to Mega and MS_MEGA_PASSWORD is not set"
  say "logging in to Mega as $MEGA_EMAIL"
  mega-login "$MEGA_EMAIL" "$MEGA_PASSWORD" >/dev/null ||
    die "Mega login failed (check MS_MEGA_EMAIL / MS_MEGA_PASSWORD)"
  whoami=$(mega-whoami 2>/dev/null || true)
fi
shopt -s nocasematch
[[ $whoami == *"$MEGA_EMAIL"* ]] ||
  die "MEGAcmd is logged in as someone else (${whoami:-nobody}); run mega-logout first"
shopt -u nocasematch

say "uploading $NAME to $MEGA_FOLDER"
mega-put -c "$WORK/$NAME" "$MEGA_FOLDER/" >/dev/null ||
  die "upload to Mega failed (check the account's free space)"

listing=$(mega-ls "$MEGA_FOLDER" | sed 's#.*/##') ||
  die "uploaded, but could not list $MEGA_FOLDER to check it"
grep -qxF "$NAME" <<<"$listing" || die "uploaded, but $NAME is not in $MEGA_FOLDER"
say "uploaded $MEGA_FOLDER/$NAME"

# --- keep the newest KEEP on Mega
mine <<<"$listing" | head -n -"$KEEP" | while IFS= read -r old; do
  if mega-rm "$MEGA_FOLDER/$old" >/dev/null; then
    say "removed old $old from Mega"
  else
    say "warning: could not remove $old from Mega"
  fi
done
say "done"
