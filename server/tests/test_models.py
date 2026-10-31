"""Schema tests that need no database.

The schema is the most expensive thing here to change later, so the properties that must not
drift are pinned without requiring Postgres to be running: the table set, the derived meeting
id, the stable constraint names autogenerate depends on, and the one about passwords.
"""

from __future__ import annotations

import uuid

from sqlalchemy import CheckConstraint, UniqueConstraint
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from passwords import hash_password, needs_rehash, verify_password
from store.models import MEETING_NAMESPACE, Base, meeting_id_for

EXPECTED_TABLES = {
    "answer_stages",
    "asks",
    "auth_tokens",
    "coach_events",
    "coach_runs",
    "connections",
    "discarded_turns",
    "llm_config",
    "meeting_overviews",
    "meetings",
    "profiles",
    "prompt_set_versions",
    "prompt_sets",
    "transcript_turns",
    "users",
}


def test_the_expected_tables_and_no_others() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


# ------------------------------------------------------------------ passwords


def test_no_column_anywhere_is_called_password() -> None:
    """The one assertion in this file that is about a mistake rather than a design.

    A plaintext password column is the kind of thing that survives for years once it ships.
    """
    for table in Base.metadata.tables.values():
        names = {column.name for column in table.columns}
        assert "password" not in names, f"{table.name} has a plaintext password column"


def test_the_user_table_stores_a_hash() -> None:
    columns = Base.metadata.tables["users"].columns
    assert "password_hash" in columns
    assert columns["password_hash"].nullable is False


def test_hashing_round_trips_and_rejects_the_wrong_password() -> None:
    stored = hash_password("correct horse")
    assert stored != "correct horse"
    assert stored.startswith("$argon2id$")
    assert verify_password(stored, "correct horse") is True
    assert verify_password(stored, "Correct horse") is False
    assert verify_password(stored, "") is False


def test_two_hashes_of_one_password_differ() -> None:
    """Salted, so a repeated password is not a repeated hash."""
    assert hash_password("same") != hash_password("same")


def test_a_corrupt_hash_verifies_as_false_rather_than_raising() -> None:
    """A caller deciding whether to let someone in has two useful answers, and an exception
    type that distinguishes "wrong password" from "corrupt hash" is one an attacker can read
    off a response."""
    assert verify_password("not-a-hash", "x") is False
    assert verify_password("", "x") is False
    assert needs_rehash("not-a-hash") is False


def test_a_current_hash_does_not_need_rehashing() -> None:
    assert needs_rehash(hash_password("x")) is False


# ------------------------------------------------------------------ identity


def test_the_meeting_id_is_derived_from_the_client_session_id() -> None:
    """Derivable without Postgres, which is what lets a Redis-only deployment build its keys,
    and what makes get-or-create across a reconnect a single conflict-tolerant insert."""
    assert meeting_id_for("abc") == meeting_id_for("abc")
    assert meeting_id_for("abc") != meeting_id_for("abd")
    assert meeting_id_for("abc") == uuid.uuid5(MEETING_NAMESPACE, "abc")


def test_the_meeting_id_is_a_uuid_whatever_the_session_id_looks_like() -> None:
    """`session_id` is unvalidated client text: the route takes whatever the hello sent. The
    derivation is what keeps that string out of Redis keys entirely."""
    for hostile in ("", "a:b:c", "with space", "n\newline", "x" * 500, "ms:m:*"):
        assert isinstance(meeting_id_for(hostile), uuid.UUID)


def test_a_turn_is_ordered_by_turn_no_and_keyed_on_the_meeting() -> None:
    """The composite PK is the ordering, and it is the idempotency key the incremental flusher
    needs for ON CONFLICT DO NOTHING."""
    turns = Base.metadata.tables["transcript_turns"]
    assert [c.name for c in turns.primary_key.columns] == ["meeting_id", "turn_no"]


def test_no_audio_timestamp_is_part_of_any_key_or_index() -> None:
    """`(source, start)` collides after a source_restart and the two sources' timelines are not
    comparable, so start_s/end_s are diagnostics and must never order anything."""
    for table in Base.metadata.tables.values():
        for index in table.indexes:
            assert not {"start_s", "end_s"} & {c.name for c in index.columns}
        assert not {"start_s", "end_s"} & {c.name for c in table.primary_key.columns}


def test_the_wire_seq_is_nullable_and_scoped_to_a_connection() -> None:
    """It restarts at 0 on every reconnect, so it is meaningless without the connection."""
    turns = Base.metadata.tables["transcript_turns"]
    assert turns.columns["seq"].nullable is True
    assert "connection_id" in turns.columns


def test_a_meeting_can_outlive_the_user_it_belonged_to() -> None:
    user_id = Base.metadata.tables["meetings"].columns["user_id"]
    assert user_id.nullable is True
    fk = next(iter(user_id.foreign_keys))
    assert fk.ondelete == "SET NULL"


def test_turns_and_asks_are_deleted_with_their_meeting() -> None:
    for table_name, column in (
        ("transcript_turns", "meeting_id"),
        ("discarded_turns", "meeting_id"),
        ("asks", "meeting_id"),
        ("connections", "meeting_id"),
        ("answer_stages", "ask_id"),
    ):
        fk = next(iter(Base.metadata.tables[table_name].columns[column].foreign_keys))
        assert fk.ondelete == "CASCADE", f"{table_name}.{column}"


# ------------------------------------------------------------------ names


def test_every_constraint_and_index_has_a_stable_name() -> None:
    """Without this, autogenerate emits `op.drop_constraint(None, ...)` and every migration
    after the first needs hand-editing."""
    for table in Base.metadata.tables.values():
        for constraint in table.constraints:
            assert constraint.name, f"unnamed constraint on {table.name}"
            assert "%" not in str(constraint.name), f"unrendered convention on {table.name}"
        for index in table.indexes:
            assert index.name and "%" not in index.name


def test_the_naming_convention_produced_the_documented_names() -> None:
    """These exact names are quoted in the plan's DDL, so the handwritten SQL and the generated
    migration describe the same schema."""
    names = {
        constraint.name
        for table in Base.metadata.tables.values()
        for constraint in table.constraints
    } | {index.name for table in Base.metadata.tables.values() for index in table.indexes}

    assert {
        "users_pkey",
        "users_email_key",
        "users_role_check",
        "meetings_client_session_id_key",
        "connections_meeting_id_seq_key",
        "transcript_turns_pkey",
        "answer_stages_ask_id_stage_key",
        "answer_stages_stage_check",
        "discarded_turns_kind_check",
        "asks_transcript_source_check",
        "llm_config_pkey",
        "llm_config_singleton_check",
        "llm_config_updated_by_fkey",
        "auth_tokens_pkey",
        "auth_tokens_token_hash_key",
        "auth_tokens_expiry_after_creation_check",
        "auth_tokens_user_id_idx",
    } <= names


def test_the_closed_vocabularies_are_enforced_in_the_database() -> None:
    """Roles, stages, discard kinds and the transcript source are all small fixed sets, and a
    CHECK is what stops a typo becoming a row nothing can interpret."""
    checks = {
        (table.name, constraint.name): str(constraint.sqltext)
        for table in Base.metadata.tables.values()
        for constraint in table.constraints
        if isinstance(constraint, CheckConstraint)
    }
    assert "'admin'" in checks[("users", "users_role_check")]
    assert "'quick'" in checks[("answer_stages", "answer_stages_stage_check")]
    assert "'overload'" in checks[("discarded_turns", "discarded_turns_kind_check")]
    assert "'server'" in checks[("asks", "asks_transcript_source_check")]


def test_one_stage_of_each_kind_per_ask() -> None:
    uniques = [
        tuple(c.name for c in constraint.columns)
        for constraint in Base.metadata.tables["answer_stages"].constraints
        if isinstance(constraint, UniqueConstraint)
    ]
    assert ("ask_id", "stage") in uniques


def test_the_config_table_can_only_ever_have_one_row() -> None:
    """A second row would be a second configuration, silently in force or silently ignored."""
    checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in Base.metadata.tables["llm_config"].constraints
        if isinstance(constraint, CheckConstraint)
    }
    assert checks["llm_config_singleton_check"] == "id = 1"
    # And neither JSONB column can hold a scalar or an array, which would type-check on write
    # and fail on read one restart later, somewhere with no clue where it came from.
    assert "jsonb_typeof(overrides) = 'object'" in checks["llm_config_overrides_object_check"]
    assert "jsonb_typeof(api_keys) = 'object'" in checks["llm_config_api_keys_object_check"]


def test_exactly_one_column_in_the_schema_holds_a_credential() -> None:
    """The keys are plaintext, so the mitigation is structural: one column to keep out of a log
    line, one to deny a reporting role, one to think about before a dump leaves the building."""
    secrets = [
        (table.name, column.name)
        for table in Base.metadata.tables.values()
        for column in table.columns
        if "api_key" in column.name or "secret" in column.name
    ]
    assert secrets == [("llm_config", "api_keys")]


def test_deleting_a_user_keeps_the_configuration_and_drops_their_tokens() -> None:
    """Opposite directions, for opposite reasons: a configuration outlives the admin who set
    it, while a token whose user is gone authenticates nobody."""
    rules = {
        (table.name, column.name): key.ondelete
        for table in Base.metadata.tables.values()
        for key in table.foreign_key_constraints
        for column in key.columns
        if "users.id" in {element.target_fullname for element in key.elements}
    }
    assert rules[("llm_config", "updated_by")] == "SET NULL"
    assert rules[("auth_tokens", "user_id")] == "CASCADE"
    # Unchanged, and for the same reason as the configuration: deleting a user must not destroy
    # transcripts.
    assert rules[("meetings", "user_id")] == "SET NULL"


def test_a_stage_records_a_key_fingerprint_and_not_a_key() -> None:
    columns = Base.metadata.tables["answer_stages"].columns
    assert "key_fingerprint" in columns
    assert not [name for name in columns.keys() if name.endswith("key") and name != "ask_id"]


def test_the_schema_compiles_to_postgres_ddl() -> None:
    """Catches a type or server_default that only Postgres can express being wrong, without
    needing a server to say so."""
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=postgresql.dialect()))
        assert f"CREATE TABLE {table.name}" in ddl
