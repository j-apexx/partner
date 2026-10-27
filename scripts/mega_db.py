#!/usr/bin/env python3
"""Back up the database to Mega, or import it back from there.

usage, from the repository root: uv run python scripts/mega_db.py [--backup] [ENV_FILE]
       (ENV_FILE defaults to server/.env)

It asks what to do, then for the Mega account's email and password (and a two-factor code
when the account has one):

  1. backup  dumps the database in MS_DATABASE_URL with pg_dump and uploads it to the root of
             the Mega drive as "Partner". An older "Partner" there goes to Mega's Rubbish Bin,
             so the previous backup can still be recovered from the website.
  2. import  downloads "Partner" from the root of the Mega drive and restores it over the
             database in MS_DATABASE_URL, in one transaction: if anything fails, nothing
             changes. The database as it was is first saved to ~/meeting-support-backups/.
             Stop the server before importing (pm2 stop msupport); it holds locks the import
             has to wait for.

With --backup it asks nothing and makes one backup. The server runs it this way every
MS_BACKUP_INTERVAL_S (server/src/backup.py); `make backup` runs it by hand. The account comes from MS_MEGA_EMAIL and MS_MEGA_PASSWORD, in the environment or
ENV_FILE. It prints one line, or the error, and exits non-zero on failure. The Mega session is
kept in ~/.cache/meeting-support/ so it does not log in, and solve a proof of work, every run.
An account with two-factor login works if the first --backup is run by hand in a terminal, to
type the code; the session it saves is reused until Mega ends it.

The Rubbish Bin keeps the newest MS_MEGA_KEEP older copies of "Partner" (144, a day of backups
every ten minutes); older ones are deleted for good.

Needs pg_dump and pg_restore (the postgresql-client package). Its one Python package,
`cryptography`, is a server dependency in server/pyproject.toml, so `uv run` (or `make install`)
provides it. Mega encrypts the file on this machine before it is sent,
with a key only the account can open; the dump itself holds live provider API keys.

Mega is spoken to directly rather than through a library or MEGAcmd: the Python libraries are
unmaintained and can no longer log in, because Mega now asks each login for a proof of work.
"""

from __future__ import annotations

import base64
import datetime as dt
import fcntl
import getpass
import hashlib
import json
import os
import random
import shutil
import string
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlsplit

try:
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
except ImportError:  # pragma: no cover - depends on the machine
    sys.exit("The cryptography package is missing. Run this with: uv run python scripts/mega_db.py")

FILE_NAME = "Partner"
# Python 3.10 has no datetime.UTC.
UTC = dt.timezone(dt.timedelta(0))
REPO = Path(__file__).resolve().parent.parent
SAFETY_DIR = Path.home() / "meeting-support-backups"
STATE_DIR = Path.home() / ".cache" / "meeting-support"
SESSION_FILE = STATE_DIR / "mega-session.json"
DEFAULT_KEEP = 144
API_URL = "https://g.api.mega.co.nz/cs"
USER_AGENT = "meeting-support-db/1"

# Mega's API error codes, for the ones a person can do something about.
MEGA_ERRORS = {
    -2: "Mega refused the request as malformed",
    -3: "Mega is busy; try again in a minute",
    -4: "too many requests; wait a few minutes",
    -9: "not found",
    -11: "access denied",
    -13: "the upload was incomplete",
    -14: "the file's key is wrong",
    -15: "the session expired",
    -16: "the account is blocked",
    -17: "the account is over its storage quota",
    -18: "Mega is temporarily unavailable; try again later",
    -26: "a two-factor code is needed",
}


# --backup turns off the progress lines; the server's log gets one line per run.
QUIET = False


def say(*args, **kwargs) -> None:
    if not QUIET:
        print(*args, **kwargs)


class MegaError(Exception):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- crypto helpers


def b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def b64d(text: str) -> bytes:
    text = text.replace(",", "")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def xor(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


def _aes(key: bytes, mode):
    return Cipher(algorithms.AES(key), mode, backend=default_backend())


def ecb_encrypt(key: bytes, data: bytes) -> bytes:
    enc = _aes(key, modes.ECB()).encryptor()
    return enc.update(data) + enc.finalize()


def ecb_decrypt(key: bytes, data: bytes) -> bytes:
    dec = _aes(key, modes.ECB()).decryptor()
    return dec.update(data) + dec.finalize()


def cbc_encrypt(key: bytes, data: bytes, iv: bytes = bytes(16)) -> bytes:
    enc = _aes(key, modes.CBC(iv)).encryptor()
    return enc.update(data) + enc.finalize()


def cbc_decrypt(key: bytes, data: bytes, iv: bytes = bytes(16)) -> bytes:
    dec = _aes(key, modes.CBC(iv)).decryptor()
    return dec.update(data) + dec.finalize()


def pad16(data: bytes) -> bytes:
    return data + b"\0" * (-len(data) % 16)


def chunks(size: int):
    """Mega's chunk boundaries: 128 KiB, 256 KiB, ... up to 1 MiB, then 1 MiB each."""
    pos, step = 0, 0x20000
    while pos + step < size:
        yield pos, step
        pos += step
        if step < 0x100000:
            step += 0x20000
    yield pos, size - pos


def chunk_mac(key: bytes, nonce: bytes, plain: bytes) -> bytes:
    """CBC-MAC of one chunk's plaintext, started from the file's nonce twice."""
    return cbc_encrypt(key, pad16(plain) or bytes(16), iv=nonce + nonce)[-16:]


def meta_mac(key: bytes, macs: bytes) -> bytes:
    file_mac = cbc_encrypt(key, macs)[-16:]
    return xor(file_mac[0:4], file_mac[4:8]) + xor(file_mac[8:12], file_mac[12:16])


def read_mpis(data: bytes, count: int) -> list[int]:
    out, pos = [], 0
    for _ in range(count):
        length = (int.from_bytes(data[pos : pos + 2], "big") + 7) // 8
        out.append(int.from_bytes(data[pos + 2 : pos + 2 + length], "big"))
        pos += 2 + length
    return out


def password_key_v1(password: str) -> bytes:
    """Accounts made before 2018 derive their key with 65536 rounds of AES."""
    raw = password.encode("utf-8")
    blocks = [raw[i : i + 16].ljust(16, b"\0") for i in range(0, max(len(raw), 1), 16)]
    ciphers = [_aes(block, modes.ECB()).encryptor() for block in blocks]
    key = bytes.fromhex("93C467E37DB0C7A4D1BE3F810152CB56")
    for _ in range(0x10000):
        for cipher in ciphers:
            key = cipher.update(key)
    return key


def user_hash_v1(email: str, key: bytes) -> str:
    raw = email.encode("utf-8")
    raw += b"\0" * (-len(raw) % 4)
    h = bytearray(16)
    for i in range(0, len(raw), 4):
        at = (i // 4) % 4 * 4
        h[at : at + 4] = xor(h[at : at + 4], raw[i : i + 4])
    cipher = _aes(key, modes.ECB()).encryptor()
    out = bytes(h)
    for _ in range(0x4000):
        out = cipher.update(out)
    return b64e(out[0:4] + out[8:12])


def solve_hashcash(challenge: str) -> str:
    """Mega's login proof of work: a prefix whose SHA-256 over prefix + 262144 copies of the
    token starts below a threshold. A few seconds of CPU."""
    version, easiness, _issued, token = challenge.split(":")
    if version != "1":
        raise MegaError(f"Mega asked for an unknown proof of work (version {version})")
    e = int(easiness)
    threshold = (((e & 63) << 1) + 1) << ((e >> 6) * 7 + 3)
    buf = bytearray(4) + b64d(token) * 262144
    for n in range(1 << 32):
        struct.pack_into(">I", buf, 0, n)
        if int.from_bytes(hashlib.sha256(buf).digest()[:4], "big") <= threshold:
            return f"1:{token}:{b64e(bytes(buf[:4]))}"
    raise MegaError("could not solve Mega's proof of work")


# --------------------------------------------------------------------------- Mega client


class Mega:
    def __init__(self) -> None:
        self.seq = random.randint(0, 0xFFFFFFFF)
        self.sid: str | None = None
        self.master_key = b""
        self.user = ""

    # -- transport

    def api(self, command: dict):
        delay = 1.0
        for _ in range(8):
            url = f"{API_URL}?id={self.seq}" + (f"&sid={self.sid}" if self.sid else "")
            self.seq += 1
            data = self._post_json(url, [command])
            if isinstance(data, list):
                data = data[0]
            code = data.get("err") if isinstance(data, dict) and set(data) == {"err"} else data
            if isinstance(code, int) and code < 0:
                if code == -3:  # busy: back off and try again
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise MegaError(MEGA_ERRORS.get(code, f"Mega error {code}"), code)
            return data
        raise MegaError(MEGA_ERRORS[-3], -3)

    def _post_json(self, url: str, payload):
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        for attempt in range(4):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    raw = response.read()
                return json.loads(raw) if raw else None
            except urllib.error.HTTPError as error:
                challenge = error.headers.get("X-Hashcash")
                if error.code == 402 and challenge and attempt < 2:
                    say("  Mega asked for a proof of work; solving it (a few seconds)...")
                    headers["X-Hashcash"] = solve_hashcash(challenge)
                    continue
                if error.code >= 500 and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise MegaError(f"Mega answered HTTP {error.code}") from None
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise MegaError(f"could not reach Mega: {error}") from None
        raise MegaError("Mega kept refusing the request")

    # -- session

    def login(self, email: str, password: str) -> None:
        email = email.strip().lower()
        try:
            pre = self.api({"a": "us0", "user": email})
        except MegaError as error:
            raise login_error(error) from None
        if pre.get("v") == 2:
            derived = hashlib.pbkdf2_hmac(
                "sha512", password.encode("utf-8"), b64d(pre["s"]), 100_000, 32
            )
            password_key, user_hash = derived[:16], b64e(derived[16:])
        else:
            password_key = password_key_v1(password)
            user_hash = user_hash_v1(email, password_key)

        command = {"a": "us", "user": email, "uh": user_hash}
        try:
            result = self.api(command)
        except MegaError as error:
            if error.code != -26:
                raise login_error(error) from None
            if not sys.stdin.isatty():
                raise MegaError(
                    "this account needs a two-factor code; run the backup once by hand in a "
                    "terminal to type it, and the session it saves is reused after that",
                    error.code,
                ) from None
            command["mfa"] = input("Two-factor code: ").strip()
            try:
                result = self.api(command)
            except MegaError as again:
                if again.code in (-9, -26):
                    raise MegaError("wrong two-factor code", again.code) from None
                raise

        self.master_key = ecb_decrypt(password_key, b64d(result["k"]))
        if "tsid" in result:
            tsid = b64d(result["tsid"])
            if ecb_encrypt(self.master_key, tsid[:16]) != tsid[-16:]:
                raise MegaError("wrong email or password")
            self.sid = result["tsid"]
        elif "csid" in result:
            p, q, d, _u = read_mpis(ecb_decrypt(self.master_key, b64d(result["privk"])), 4)
            (encrypted,) = read_mpis(b64d(result["csid"]), 1)
            plain = pow(encrypted, d, p * q)
            self.sid = b64e(plain.to_bytes((plain.bit_length() + 7) // 8, "big")[:43])
        else:
            raise MegaError("Mega's login answer had no session in it")
        self.user = result.get("u") or self.api({"a": "ug"})["u"]

    # -- files

    def nodes(self) -> list[dict]:
        """Every node in the account, files decrypted where this account holds their key."""
        nodes = self.api({"a": "f", "c": 1})["f"]
        for node in nodes:
            if node.get("t") in (0, 1):
                self._open(node)
        return nodes

    def _open(self, node: dict) -> None:
        for part in node.get("k", "").split("/"):
            owner, _, encrypted = part.partition(":")
            if not encrypted or owner != self.user:
                continue
            key = ecb_decrypt(self.master_key, b64d(encrypted))
            aes_key = xor(key[:16], key[16:32]) if len(key) == 32 else key[:16]
            try:
                attrs = cbc_decrypt(aes_key, b64d(node["a"]))
            except ValueError:
                continue
            if attrs.startswith(b'MEGA{"'):
                text = attrs[4:].rstrip(b"\0").decode("utf-8", "replace")
                node["name"] = json.loads(text).get("n", "")
                node["key"] = key
                return

    def upload(self, path: Path, name: str, parent: str) -> str:
        size = path.stat().st_size
        target = self.api({"a": "u", "s": size, "ssl": 2})["p"]
        key, nonce = os.urandom(16), os.urandom(8)
        ctr = _aes(key, modes.CTR(nonce + bytes(8))).encryptor()
        macs, handle, sent = b"", "", 0
        with path.open("rb") as source:
            for offset, length in chunks(size):
                plain = source.read(length)
                macs += chunk_mac(key, nonce, plain)
                answer = self._post_chunk(f"{target}/{offset}", ctr.update(plain))
                sent += len(plain)
                say(f"\r  uploaded {human(sent)} of {human(size)}", end="", flush=True)
                if answer:
                    handle = answer
        say()
        if not handle:
            raise MegaError("Mega did not confirm the upload")
        mac = meta_mac(key, macs)
        node_key = xor(key, nonce + mac) + nonce + mac
        attrs = cbc_encrypt(key, pad16(b"MEGA" + json.dumps({"n": name}).encode()))
        created = self.api(
            {
                "a": "p",
                "t": parent,
                "i": request_id(),
                "n": [
                    {
                        "h": handle,
                        "t": 0,
                        "a": b64e(attrs),
                        "k": b64e(ecb_encrypt(self.master_key, node_key)),
                    }
                ],
            }
        )
        return created["f"][0]["h"]

    def _post_chunk(self, url: str, data: bytes) -> str:
        for attempt in range(4):
            request = urllib.request.Request(
                url,
                data=data,
                method="POST",
                headers={"Content-Type": "application/octet-stream", "User-Agent": USER_AGENT},
            )
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    answer = response.read().decode().strip()
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise MegaError(f"upload failed: {error}") from None
            if answer.lstrip("-").isdigit() and answer.startswith("-"):
                code = int(answer)
                if code == -3 and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                reason = MEGA_ERRORS.get(code, f"Mega error {code}")
                raise MegaError(f"upload failed: {reason}", code)
            return answer
        raise MegaError("upload failed")

    def download(self, node: dict, dest: Path) -> None:
        key = node["key"]
        aes_key, nonce, expected = xor(key[:16], key[16:32]), key[16:24], key[24:32]
        info = self.api({"a": "g", "g": 1, "ssl": 2, "n": node["h"]})
        url, size = info["g"], info["s"]
        if isinstance(url, list):
            url = url[0]
        ctr = _aes(aes_key, modes.CTR(nonce + bytes(8))).decryptor()
        macs, got = b"", 0
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=300) as response, dest.open("wb") as out:
            for _offset, length in chunks(size):
                encrypted = read_exact(response, length)
                plain = ctr.update(encrypted)
                macs += chunk_mac(aes_key, nonce, plain)
                out.write(plain)
                got += len(plain)
                print(f"\r  downloaded {human(got)} of {human(size)}", end="", flush=True)
        print()
        if meta_mac(aes_key, macs) != expected:
            raise MegaError("the downloaded file failed its integrity check; it was not used")

    def move(self, handle: str, parent: str) -> None:
        self.api({"a": "m", "n": handle, "t": parent, "i": request_id()})

    def delete(self, handle: str) -> None:
        self.api({"a": "d", "n": handle, "i": request_id()})

    # -- a saved session, so it does not log in every run

    def save_session(self, email: str) -> None:
        STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        data = {"email": email, "sid": self.sid, "user": self.user, "key": b64e(self.master_key)}
        fd = os.open(SESSION_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as out:
            json.dump(data, out)

    def load_session(self, email: str) -> bool:
        try:
            data = json.loads(SESSION_FILE.read_text())
        except (OSError, ValueError):
            return False
        if data.get("email") != email or not data.get("sid"):
            return False
        self.sid, self.user, self.master_key = data["sid"], data["user"], b64d(data["key"])
        return True


def login_error(error: MegaError) -> MegaError:
    if error.code == -9:
        return MegaError("wrong email or password", error.code)
    return error


def read_exact(stream, length: int) -> bytes:
    parts, left = [], length
    while left:
        part = stream.read(left)
        if not part:
            raise MegaError("the download stopped early")
        parts.append(part)
        left -= len(part)
    return b"".join(parts)


def request_id() -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=10))


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size} B"


# --------------------------------------------------------------------------- database


def env_value(env_file: Path, key: str) -> str:
    """KEY from the environment, else from ENV_FILE; empty when neither sets it."""
    found = os.environ.get(key, "")
    if not found and env_file.is_file():
        for line in env_file.read_text().splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == key:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                found = value
    return found


def database_url(env_file: Path) -> str:
    url = env_value(env_file, "MS_DATABASE_URL")
    if not url:
        sys.exit(f"MS_DATABASE_URL is not set (looked in the environment and {env_file}).")
    return url


def pg_settings(url: str) -> tuple[dict, str]:
    """libpq settings for the URL, as environment variables so the password stays out of
    pg_dump's command line. The server's URL may name a driver (postgresql+asyncpg://)."""
    parts = urlsplit(url)
    if not parts.scheme.startswith("postgres"):
        sys.exit(f"MS_DATABASE_URL is not a Postgres URL ({parts.scheme}://...).")
    name = unquote(parts.path.lstrip("/"))
    if not name:
        sys.exit("MS_DATABASE_URL names no database.")
    env = dict(os.environ)
    for var, value in {
        "PGHOST": parts.hostname,
        "PGPORT": parts.port and str(parts.port),
        "PGUSER": parts.username and unquote(parts.username),
        "PGPASSWORD": parts.password and unquote(parts.password),
    }.items():
        if value:
            env[var] = value
    env["PGDATABASE"] = name
    return env, name


def run(args: list[str], env: dict, what: str) -> str:
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{what} failed:\n{result.stderr.strip()}")
    return result.stdout


def dump(env: dict, dest: Path) -> None:
    run(["pg_dump", "--format=custom", "--compress=9", f"--file={dest}"], env, "pg_dump")


def check_dump(env: dict, path: Path) -> int:
    """How many tables' data the dump holds; fails if it is not a readable pg_dump archive."""
    listing = run(["pg_restore", "--list", str(path)], env, "Reading the dump")
    return sum(" TABLE DATA " in line for line in listing.splitlines())


# --------------------------------------------------------------------------- the two jobs


def partner_files(nodes: list[dict], root: str) -> list[dict]:
    files = [
        n for n in nodes if n.get("t") == 0 and n.get("p") == root and n.get("name") == FILE_NAME
    ]
    return sorted(files, key=lambda n: n.get("ts", 0))


def when(node: dict) -> str:
    return dt.datetime.fromtimestamp(node.get("ts", 0), UTC).strftime("%Y-%m-%d %H:%M UTC")


def backup(
    mega: Mega,
    env: dict,
    db_name: str,
    nodes: list[dict],
    root: str,
    rubbish: str | None,
    keep: int,
) -> str:
    """Upload a fresh dump, then retire the older copies. Returns a one-line summary."""
    old = partner_files(nodes, root)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / FILE_NAME
        say(f"Dumping {db_name}...")
        dump(env, path)
        tables = check_dump(env, path)
        size = human(path.stat().st_size)
        say(f"  {size}, {tables} tables")
        say(f'Uploading to the root of the Mega drive as "{FILE_NAME}"...')
        mega.upload(path, FILE_NAME, root)
    summary = f"backed up {db_name}: {size}, {tables} tables"
    if old and rubbish:
        for node in old:
            mega.move(node["h"], rubbish)
        say(f'Moved the previous "{FILE_NAME}" ({when(old[-1])}) to the Rubbish Bin.')
        # Sorted oldest first; what was just moved is the newest.
        binned = partner_files(nodes, rubbish) + old
        expired = binned[: max(len(binned) - keep, 0)]
        for node in expired:
            mega.delete(node["h"])
        if expired:
            say(f"Deleted {len(expired)} older copies from the Rubbish Bin (it keeps {keep}).")
            summary += f"; deleted {len(expired)} expired copies"
    say("Backup done.")
    return summary


def restore(mega: Mega, env: dict, db_name: str, found: list[dict]) -> None:
    if not found:
        raise SystemExit(f'There is no "{FILE_NAME}" in the root of this Mega drive.')
    node = found[-1]
    note = f" (the newest of {len(found)})" if len(found) > 1 else ""
    print(f'Found "{FILE_NAME}"{note}: {human(node.get("s", 0))}, uploaded {when(node)}.')
    print(f'This replaces the tables in the database "{db_name}" with the ones in that backup.')
    if input(f"Type the database name ({db_name}) to go on: ").strip() != db_name:
        raise SystemExit("Not imported.")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / FILE_NAME
        print("Downloading...")
        mega.download(node, path)
        tables = check_dump(env, path)
        print(f"  a pg_dump archive with {tables} tables")

        SAFETY_DIR.mkdir(mode=0o700, exist_ok=True)
        stamp = f"{dt.datetime.now(UTC):%Y%m%d-%H%M%SZ}"
        safety = SAFETY_DIR / f"{db_name}-before-import-{stamp}.dump"
        print(f"Saving the database as it is now to {safety}...")
        dump(env, safety)
        safety.chmod(0o600)

        print("Importing (one transaction: on any error nothing changes)...")
        restore_env = dict(env, PGOPTIONS="-c lock_timeout=30s")
        run(
            [
                "pg_restore",
                "--clean",
                "--if-exists",
                "--no-owner",
                "--single-transaction",
                "--exit-on-error",
                f"--dbname={db_name}",
                str(path),
            ],
            restore_env,
            "The import (nothing was changed; if it waited on a lock, stop the server and retry)",
        )
    print(f"Import done. The previous database is saved at {safety}.")


def drive(mega: Mega) -> tuple[list[dict], str, str | None]:
    nodes = mega.nodes()
    root = next((n["h"] for n in nodes if n.get("t") == 2), None)
    rubbish = next((n["h"] for n in nodes if n.get("t") == 4), None)
    if not root:
        raise MegaError("could not find the root of the Mega drive")
    return nodes, root, rubbish


def unattended(env_file: Path, env: dict, db_name: str) -> None:
    """--backup: one backup with no questions, for the server's backup loop."""
    email = env_value(env_file, "MS_MEGA_EMAIL").strip().lower()
    password = env_value(env_file, "MS_MEGA_PASSWORD")
    if not email or not password:
        sys.exit(f"Set MS_MEGA_EMAIL and MS_MEGA_PASSWORD in {env_file} for --backup.")
    keep_text = env_value(env_file, "MS_MEGA_KEEP") or str(DEFAULT_KEEP)
    if not keep_text.isdigit():
        sys.exit(f"MS_MEGA_KEEP must be a whole number, not {keep_text!r}.")

    # Two runs at once would each move the other's upload to the Rubbish Bin.
    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (STATE_DIR / "backup.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{stamp()} skipped: the previous backup is still running")
        return

    mega = Mega()
    try:
        if not mega.load_session(email):
            raise MegaError("no saved session", -15)
        found = drive(mega)
    except MegaError as error:
        if error.code not in (-15, -11):
            raise
        mega = Mega()
        mega.login(email, password)
        mega.save_session(email)
        found = drive(mega)
    print(f"{stamp()} {backup(mega, env, db_name, *found, keep=int(keep_text))}")


def stamp() -> str:
    return f"{dt.datetime.now(UTC):%Y-%m-%d %H:%M:%SZ}"


def main() -> None:
    global QUIET
    args = sys.argv[1:]
    QUIET = "--backup" in args
    args = [a for a in args if a != "--backup"]
    env_file = Path(args[0]) if args else REPO / "server" / ".env"
    env, db_name = pg_settings(database_url(env_file))
    for tool in ("pg_dump", "pg_restore"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not installed (apt install postgresql-client).")
    if QUIET:
        unattended(env_file, env, db_name)
        return

    print("1. backup")
    print("2. import")
    choice = input("Choose 1 or 2: ").strip()
    if choice not in ("1", "2"):
        sys.exit("Choose 1 (backup) or 2 (import).")
    email = input("Mega email: ").strip()
    password = getpass.getpass("Mega password: ")
    if not email or not password:
        sys.exit("Both the email and the password are needed.")

    mega = Mega()
    print("Logging in to Mega...")
    mega.login(email, password)
    nodes, root, rubbish = drive(mega)

    if choice == "1":
        keep = env_value(env_file, "MS_MEGA_KEEP")
        backup(
            mega, env, db_name, nodes, root, rubbish, int(keep) if keep.isdigit() else DEFAULT_KEEP
        )
    else:
        restore(mega, env, db_name, partner_files(nodes, root))


if __name__ == "__main__":
    try:
        main()
    except MegaError as error:
        sys.exit(f"{stamp()} Mega: {error}" if QUIET else f"Mega: {error}")
    except SystemExit as stop:
        # In the log, a failure needs its time like every other line.
        if QUIET and isinstance(stop.code, str):
            sys.exit(f"{stamp()} {stop.code}")
        raise
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped.")
