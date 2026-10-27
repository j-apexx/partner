"""The admin API: reading the configuration, changing it, and what that does to the server.

Against the in-memory control store, so no Postgres -- but with the *real* runtime holder, so a
PATCH here builds a real engine and the assertions about `engines` and `sources` are about the
thing the server would actually answer with.
"""

from __future__ import annotations

import asyncio

from conftest import FAKE_PASSWORD, FakeControlStore, FakePersistence, FakeTranscriber
from fastapi.testclient import TestClient

from app import create_app, reload_llm_config
from config import LlmSettings, Settings
from contracts import QUICK_OUTPUT_CONTRACT
from keypool import fingerprint
from store.control import NEEDS_MIGRATION, NULL_CONTROL, NullControlStore

TEST_SETTINGS = {
    "caption_engine": "off",
    "answer_provider": "off",
    "answer_quick_provider": "off",
}


def make_client(control=None, **overrides) -> TestClient:
    merged = {**TEST_SETTINGS, **overrides}
    llm = {k: v for k, v in merged.items() if k in LlmSettings.model_fields}
    env = {k: v for k, v in merged.items() if k not in LlmSettings.model_fields}
    app = create_app(
        Settings(_env_file=None, **env),
        llm_config=LlmSettings(**llm),
        transcriber=FakeTranscriber(),
        persistence=FakePersistence(control=control if control is not None else NULL_CONTROL),
    )
    return TestClient(app)


def headers_for(client: TestClient, email="admin@example.com") -> dict[str, str]:
    response = client.post("/v1/auth/login", json={"email": email, "password": FAKE_PASSWORD})
    assert response.status_code == 200, response.text
    return {"authorization": f"Bearer {response.json()['token']}"}


# ---------------------------------------------------------------- reading


def test_get_reports_the_value_and_whether_it_is_stored():
    with make_client(FakeControlStore(overrides={"answer_model": "stored/model"})) as client:
        body = client.get("/v1/config/llm", headers=headers_for(client)).json()
    assert body["effective"]["answer_model"] == "stored/model"
    assert body["sources"]["answer_model"] == "db"
    # Nobody has configured this one, so it is the default from LlmSettings.
    assert body["sources"]["answer_retries"] == "default"
    assert body["effective"]["answer_retries"] == 1
    assert body["updated_at"] is None


def test_reading_is_allowed_for_a_non_admin():
    with make_client(FakeControlStore()) as client:
        response = client.get("/v1/config/llm", headers=headers_for(client, "viewer@example.com"))
    assert response.status_code == 200


def test_only_an_admin_is_shown_the_server_prompts():
    """A user's answers are written under them, but their text is the server's own."""
    prompts = {
        "answer_brief",
        "answer_output_contract",
        "answer_quick_output_contract",
        "screen_answer_output_contract",
        "screen_prompt",
    }
    control = FakeControlStore(overrides={"answer_output_contract": "Answer in Latin."})
    with make_client(control) as client:
        user = client.get("/v1/config/llm", headers=headers_for(client, "viewer@example.com"))
        admin = client.get("/v1/config/llm", headers=headers_for(client))
    body = user.json()
    for section in ("effective", "overrides", "sources", "fields"):
        assert not prompts & set(body[section]), section
    assert "Answer in Latin." not in user.text
    assert QUICK_OUTPUT_CONTRACT not in user.text
    # Everything else is still there, and an admin still sees the prompts.
    assert "answer_provider" in body["effective"]
    assert admin.json()["effective"]["answer_output_contract"] == "Answer in Latin."
    assert prompts <= set(admin.json()["fields"])


def test_the_config_api_needs_a_token():
    with make_client(FakeControlStore()) as client:
        assert client.get("/v1/config/llm").status_code == 401


def test_without_a_database_the_config_api_is_a_503():
    with make_client(NULL_CONTROL) as client:
        response = client.get("/v1/config/llm", headers={"authorization": "Bearer x"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "no_database"


def test_an_unmigrated_database_refuses_rather_than_writing():
    with make_client(NullControlStore(NEEDS_MIGRATION)) as client:
        response = client.patch(
            "/v1/config/llm",
            json={"answer_model": "x/y"},
            headers={"authorization": "Bearer x"},
        )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "needs_migration"


# ---------------------------------------------------------------- writing


def test_a_patch_changes_the_setting_and_says_so():
    control = FakeControlStore()
    with make_client(control) as client:
        body = client.patch(
            "/v1/config/llm", json={"answer_model": "from-db"}, headers=headers_for(client)
        ).json()
    assert body["effective"]["answer_model"] == "from-db"
    assert body["overrides"] == {"answer_model": "from-db"}
    assert body["sources"]["answer_model"] == "db"
    assert body["updated_by"] == "admin@example.com"
    assert body["revision"] == 1
    # And it is in the store, which is what a restart will read.
    assert control.overrides == {"answer_model": "from-db"}


def test_a_patch_merges_rather_than_replacing():
    control = FakeControlStore()
    with make_client(control) as client:
        headers = headers_for(client)
        client.patch("/v1/config/llm", json={"answer_model": "x/y"}, headers=headers)
        body = client.patch(
            "/v1/config/llm", json={"answer_temperature": 0.7}, headers=headers
        ).json()
    assert body["overrides"] == {"answer_model": "x/y", "answer_temperature": 0.7}


def test_a_non_admin_cannot_change_anything():
    control = FakeControlStore()
    with make_client(control) as client:
        headers = headers_for(client, "viewer@example.com")
        response = client.patch("/v1/config/llm", json={"answer_model": "x/y"}, headers=headers)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "forbidden"
    assert control.overrides == {}


def test_an_environment_only_setting_is_refused_not_ignored():
    """An admin API that silently drops a field is worse than one that says no."""
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            "/v1/config/llm", json={"partial_model": "large-v3"}, headers=headers_for(client)
        )
    assert response.status_code == 422
    # And it says *why*, naming the variable that does configure it: "Extra inputs are not
    # permitted" would leave the operator guessing.
    message = response.json()["detail"]["message"]
    assert "partial_model is configured by the environment" in message
    assert "MS_PARTIAL_MODEL" in message
    assert control.overrides == {}


def test_a_whisper_setting_sent_to_the_llm_route_points_at_its_own_route():
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            "/v1/config/llm", json={"whisper_model": "large-v3"}, headers=headers_for(client)
        )
    assert response.status_code == 422
    assert "PATCH /v1/config/whisper" in response.json()["detail"]["message"]
    assert control.overrides == {}


def test_a_key_field_in_a_patch_points_at_the_key_routes():
    """The other mistake worth explaining: keys are write-only and go in by fingerprint."""
    with make_client(FakeControlStore()) as client:
        response = client.patch(
            "/v1/config/llm", json={"groq_api_keys": ["k"]}, headers=headers_for(client)
        )
    assert response.status_code == 422
    assert "/v1/config/llm/keys/groq" in response.json()["detail"]["message"]


def test_a_typo_in_a_field_name_is_refused_and_named():
    with make_client(FakeControlStore()) as client:
        response = client.patch(
            "/v1/config/llm", json={"answer_modle": "x/y"}, headers=headers_for(client)
        )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_body"
    assert "answer_modle is not a setting this API manages" in response.json()["detail"]["message"]


def test_a_bad_value_is_refused():
    with make_client(FakeControlStore()) as client:
        headers = headers_for(client)
        assert (
            client.patch(
                "/v1/config/llm", json={"answer_provider": "bogus"}, headers=headers
            ).status_code
            == 422
        )
        assert client.patch("/v1/config/llm", json={}, headers=headers).status_code == 422


def test_an_override_can_be_dropped_by_name():
    control = FakeControlStore(overrides={"answer_model": "from-db"})
    with make_client(control) as client:
        headers = headers_for(client)
        assert (
            client.get("/v1/config/llm", headers=headers).json()["sources"]["answer_model"] == "db"
        )
        body = client.delete("/v1/config/llm/answer_model", headers=headers).json()
    # Back to the default: an empty model means "the provider's own default".
    assert body["effective"]["answer_model"] == ""
    assert body["sources"]["answer_model"] == "default"
    assert control.overrides == {}


def test_an_output_contract_is_edited_and_reset_like_any_other_setting():
    """Which is the whole point of their being settings: the prompt the model is held to used
    to be a deployment, and is now a textarea an operator can put back with Reset.

    The `multiline` flag is asserted here rather than in a unit test because it only matters as
    part of this response -- it is what the dashboard renders that textarea from, and a form
    that offered a one-line input for two kilobytes of prose would be unusable.
    """
    control = FakeControlStore()
    with make_client(control) as client:
        headers = headers_for(client)
        body = client.patch(
            "/v1/config/llm",
            json={"answer_quick_output_contract": "One sentence. No verdict."},
            headers=headers,
        ).json()
        assert body["effective"]["answer_quick_output_contract"] == "One sentence. No verdict."
        assert body["sources"]["answer_quick_output_contract"] == "db"
        assert body["fields"]["answer_quick_output_contract"]["multiline"] is True
        assert body["fields"]["answer_quick_output_contract"]["editable"] is True
        # And the flag is specific to the two contracts, not a property of every string.
        assert body["fields"]["answer_model"]["multiline"] is False

        body = client.delete("/v1/config/llm/answer_quick_output_contract", headers=headers).json()
    assert body["effective"]["answer_quick_output_contract"] == QUICK_OUTPUT_CONTRACT
    assert body["sources"]["answer_quick_output_contract"] == "default"
    assert control.overrides == {}


def test_a_contract_can_be_blanked_rather_than_only_replaced():
    """Blank means "append nothing", so it has to be storable: an operator measuring what the
    contract buys needs to be able to turn it off without deleting the setting."""
    control = FakeControlStore()
    with make_client(control) as client:
        body = client.patch(
            "/v1/config/llm", json={"answer_output_contract": ""}, headers=headers_for(client)
        ).json()
    assert body["effective"]["answer_output_contract"] == ""
    assert body["sources"]["answer_output_contract"] == "db"
    assert control.overrides == {"answer_output_contract": ""}


def test_dropping_an_override_that_is_not_set_is_a_no_op():
    """DELETE is idempotent: "it is already not overridden" is the state asked for."""
    with make_client(FakeControlStore()) as client:
        assert (
            client.delete("/v1/config/llm/answer_model", headers=headers_for(client)).status_code
            == 200
        )


def test_dropping_an_unknown_field_is_a_404():
    with make_client(FakeControlStore()) as client:
        response = client.delete("/v1/config/llm/whisper_model", headers=headers_for(client))
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "unknown_field"


def test_everything_can_be_cleared_at_once():
    control = FakeControlStore(
        overrides={"answer_model": "from-db"}, api_keys={"groq_api_keys": ["k"]}
    )
    with make_client(control) as client:
        body = client.delete("/v1/config/llm", headers=headers_for(client)).json()
    assert body["overrides"] == {}
    assert control.overrides == {} and control.api_keys == {}


# ---------------------------------------------------------------- keys


def test_keys_are_returned_as_fingerprints_with_their_health():
    control = FakeControlStore(api_keys={"groq_api_keys": ["gsk_one", "gsk_two"]})
    with make_client(control) as client:
        body = client.get("/v1/config/llm", headers=headers_for(client)).json()
    assert "gsk_" not in str(body)
    groq = body["keys"]["groq"]
    assert [key["fingerprint"] for key in groq] == [fingerprint("gsk_one"), fingerprint("gsk_two")]
    assert {key["state"] for key in groq} == {"ok"}
    assert {key["source"] for key in groq} == {"db"}
    assert body["effective"]["groq_api_keys"] == [key["fingerprint"] for key in groq]


def test_an_admin_sees_each_keys_last_five_characters():
    """Enough to match a key against the provider's console; never the whole key."""
    long_key = "gsk_abcdefghijklmnopqrstuvwxyz12345"
    control = FakeControlStore(api_keys={"groq_api_keys": [long_key, "gsk_short"]})
    with make_client(control, answer_provider="groq") as client:
        body = client.get("/v1/config/llm", headers=headers_for(client)).json()
    groq = body["keys"]["groq"]
    assert [key["ending"] for key in groq] == ["12345", None]
    assert long_key not in str(body)


def test_a_non_admin_sees_no_key_endings():
    """Any account may read the configuration, so the endings are for admins only."""
    control = FakeControlStore(api_keys={"groq_api_keys": ["gsk_abcdefghijklmnopqrstuvwxyz12345"]})
    with make_client(control, answer_provider="groq") as client:
        viewer = headers_for(client, "viewer@example.com")
        body = client.get("/v1/config/llm", headers=viewer).json()
    assert [key["ending"] for key in body["keys"]["groq"]] == [None]
    assert "12345" not in str(body["keys"])


def test_a_key_can_be_added_and_removed_by_fingerprint():
    control = FakeControlStore()
    with make_client(control) as client:
        headers = headers_for(client)
        body = client.post(
            "/v1/config/llm/keys/groq", json={"key": "gsk_first_key"}, headers=headers
        ).json()
        assert control.api_keys == {"groq_api_keys": ["gsk_first_key"]}
        print_fingerprint = body["keys"]["groq"][0]["fingerprint"]
        body = client.delete(
            f"/v1/config/llm/keys/groq/{print_fingerprint}", headers=headers
        ).json()
    assert body["keys"]["groq"] == []
    assert control.api_keys == {"groq_api_keys": []}


def test_adding_a_key_keeps_the_ones_already_in_rotation():
    """The alternative replaces the list, and losing a working key mid-interview is the worse
    surprise by a long way."""
    control = FakeControlStore(api_keys={"groq_api_keys": ["gsk_already_there"]})
    with make_client(control) as client:
        body = client.post(
            "/v1/config/llm/keys/groq", json={"key": "gsk_added"}, headers=headers_for(client)
        ).json()
    assert control.api_keys["groq_api_keys"] == ["gsk_already_there", "gsk_added"]
    assert len(body["keys"]["groq"]) == 2


def test_the_same_key_twice_is_refused():
    with make_client(FakeControlStore(api_keys={"groq_api_keys": ["gsk_duplicate_key"]})) as client:
        response = client.post(
            "/v1/config/llm/keys/groq",
            json={"key": "gsk_duplicate_key"},
            headers=headers_for(client),
        )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "duplicate_key"


def test_a_whole_key_list_can_be_replaced():
    control = FakeControlStore()
    with make_client(control) as client:
        body = client.put(
            "/v1/config/llm/keys/groq",
            json={"keys": ["gsk_a", "gsk_b", "  "]},
            headers=headers_for(client),
        ).json()
    assert control.api_keys["groq_api_keys"] == ["gsk_a", "gsk_b"]
    assert len(body["keys"]["groq"]) == 2


def test_an_unknown_provider_or_fingerprint_is_a_404():
    with make_client(FakeControlStore()) as client:
        headers = headers_for(client)
        assert (
            client.post(
                "/v1/config/llm/keys/nope", json={"key": "whatever"}, headers=headers
            ).status_code
            == 404
        )
        assert (
            client.delete("/v1/config/llm/keys/groq/deadbeef", headers=headers).status_code == 404
        )


def test_a_cooling_key_can_be_put_back_in_rotation():
    """For the operator who has just topped the account up and does not want to wait out the
    fifteen minutes the pool guessed."""
    control = FakeControlStore(api_keys={"groq_api_keys": ["gsk_one", "gsk_two"]})
    with make_client(control, answer_provider="groq") as client:
        headers = headers_for(client)
        pool = client.app.state.llm.current().pools["groq"]
        lease = pool.acquire()
        pool.report_failure(lease, "answer_quota")
        body = client.get("/v1/config/llm", headers=headers).json()
        states = {key["fingerprint"]: key["state"] for key in body["keys"]["groq"]}
        assert states[lease.fingerprint] == "exhausted"

        body = client.delete(
            f"/v1/config/llm/keys/groq/{lease.fingerprint}/cooldown", headers=headers
        ).json()
        states = {key["fingerprint"]: key["state"] for key in body["keys"]["groq"]}
        assert states[lease.fingerprint] == "ok"
        # No row was written: a cooldown is live state, not configuration.
        assert control.api_keys == {"groq_api_keys": ["gsk_one", "gsk_two"]}


# ---------------------------------------------------------------- effect on the server


def test_a_write_rebuilds_the_engines():
    control = FakeControlStore()
    with make_client(control) as client:
        headers = headers_for(client)
        assert client.get("/v1/config/llm", headers=headers).json()["engines"]["answers"] is None
        client.put("/v1/config/llm/keys/groq", json={"keys": ["gsk_k"]}, headers=headers)
        body = client.patch(
            "/v1/config/llm", json={"answer_provider": "groq"}, headers=headers
        ).json()
    assert body["engines"]["answers"] == "groq:openai/gpt-oss-120b"
    assert body["warnings"] == []


def test_a_configuration_that_turns_answers_off_says_so():
    """It is a valid configuration, it answers 200, and finding out mid-interview instead is
    the failure this warning exists to prevent."""
    with make_client(FakeControlStore()) as client:
        body = client.patch(
            "/v1/config/llm", json={"answer_provider": "openrouter"}, headers=headers_for(client)
        ).json()
    assert body["engines"]["answers"] is None
    assert any("answers are OFF" in warning for warning in body["warnings"])


def test_healthz_follows_the_stored_configuration():
    with make_client(FakeControlStore()) as client:
        assert client.get("/healthz").json()["llm_config"] == "defaults"
        client.patch("/v1/config/llm", json={"answer_model": "x/y"}, headers=headers_for(client))
        assert client.get("/healthz").json()["llm_config"] == "db"


def test_a_stored_override_is_applied_at_startup():
    """The point of storing it at all: a restart has to reproduce what the operator set."""
    control = FakeControlStore(
        overrides={"answer_provider": "groq", "answer_model": "stored/model"},
        api_keys={"groq_api_keys": ["gsk_stored"]},
    )
    with make_client(control) as client:
        body = client.get("/v1/config/llm", headers=headers_for(client)).json()
    assert body["effective"]["answer_model"] == "stored/model"
    assert body["engines"]["answers"] == "groq:stored/model"
    assert body["revision"] == 1


def test_a_stored_setting_this_build_cannot_use_is_ignored_and_reported():
    """A row written by a newer build must cost that entry, not the server."""
    control = FakeControlStore(
        overrides={"answer_model": "x/y", "answer_provider": "from-the-future"}
    )
    with make_client(control) as client:
        body = client.get("/v1/config/llm", headers=headers_for(client)).json()
    assert body["effective"]["answer_model"] == "x/y"
    assert body["effective"]["answer_provider"] == "off"
    assert any("not accepted by this build" in warning for warning in body["warnings"])


# ---------------------------------------------------------------- the reload loop


async def test_a_change_made_outside_this_server_is_picked_up():
    """Why the loop exists: a row edited in psql, or by a second deployment, with no restart."""
    control = FakeControlStore()
    with make_client(control) as client:
        before = client.app.state.llm.current()
        # Somebody else writes the row.
        control.overrides["answer_model"] = "edited/elsewhere"
        control.written = True

        assert await reload_llm_config(client.app) is True
        after = client.app.state.llm.current()
        assert after.settings.answer_model == "edited/elsewhere"
        assert after.revision == before.revision + 1


async def test_a_contract_edited_outside_this_server_is_picked_up_too():
    """The contracts are on the same minute tick as every other stored setting.

    Worth its own test rather than trusting the one above: this is the setting most likely to
    be edited from a second deployment's dashboard, or in psql, during a meeting -- and it is
    also the only one whose value is big enough that somebody might be tempted to special-case
    it out of the reload.
    """
    control = FakeControlStore()
    with make_client(control) as client:
        control.overrides["answer_output_contract"] = "Answer only in Latin."
        control.written = True

        assert await reload_llm_config(client.app) is True
        after = client.app.state.llm.current()
        assert after.settings.answer_output_contract == "Answer only in Latin."


async def test_an_unchanged_row_changes_nothing_at_all():
    """A tick a minute, forever: it must cost one SELECT and leave no trace. A revision bump
    or a log line here would be noise in every deployment's logs for the rest of time."""
    control = FakeControlStore(overrides={"answer_model": "stored/model"})
    with make_client(control) as client:
        before = client.app.state.llm.current()
        for _ in range(3):
            assert await reload_llm_config(client.app) is False
        assert client.app.state.llm.current() is before


async def test_an_unchanged_row_keeps_the_key_cooldowns():
    """The expensive mistake the identity check above prevents: rebuilding the pools every
    minute would forget which keys are cooling and send the next ask back at a spent one."""
    control = FakeControlStore(api_keys={"groq_api_keys": ["gsk_one", "gsk_two"]})
    with make_client(control, answer_provider="groq") as client:
        pool = client.app.state.llm.current().pools["groq"]
        pool.report_failure(pool.acquire(), "answer_rate_limited")
        assert pool.counts() == {"ok": 1, "cooling": 1}

        assert await reload_llm_config(client.app) is False
        assert client.app.state.llm.current().pools["groq"] is pool
        assert pool.counts() == {"ok": 1, "cooling": 1}


async def test_a_failed_read_leaves_the_configuration_alone():
    """A database hiccup is not an empty configuration. Treating the two alike would stop
    answers mid-interview, since the keys live in that row."""
    control = FakeControlStore(overrides={"answer_model": "stored/model"})
    with make_client(control) as client:
        before = client.app.state.llm.current()

        async def boom():
            raise RuntimeError("connection reset")

        control.load_llm_config = boom
        assert await reload_llm_config(client.app) is False
        assert client.app.state.llm.current() is before
        assert client.app.state.llm.current().settings.answer_model == "stored/model"


async def test_an_unavailable_store_leaves_the_configuration_alone():
    """`NullControlStore.load_llm_config` answers `None` rather than raising, so without the
    availability check a store that went away would read as "no overrides" and wipe them."""
    control = FakeControlStore(overrides={"answer_model": "stored/model"})
    with make_client(control) as client:
        before = client.app.state.llm.current()
        client.app.state.control = NullControlStore(NEEDS_MIGRATION)
        assert await reload_llm_config(client.app) is False
        assert client.app.state.llm.current() is before


async def test_a_row_deleted_outside_this_server_restores_the_defaults():
    """The other direction, and it has to work: an empty read from a *healthy* store is a
    real answer, so `DELETE FROM llm_config` in psql takes effect too."""
    control = FakeControlStore(overrides={"answer_model": "stored/model"})
    with make_client(control) as client:
        assert client.app.state.llm.current().settings.answer_model == "stored/model"
        control.overrides.clear()
        control.api_keys.clear()
        control.written = False

        assert await reload_llm_config(client.app) is True
        assert client.app.state.llm.current().settings.answer_model == ""


async def test_a_stored_setting_this_build_rejects_does_not_reapply_every_minute():
    """`validate_stored` drops it, so the resolved map is stable and the tick stays a no-op --
    otherwise a row from a newer build would rebuild the engines once a minute."""
    control = FakeControlStore(
        overrides={"answer_model": "x/y", "answer_provider": "from-the-future"}
    )
    with make_client(control) as client:
        before = client.app.state.llm.current()
        assert await reload_llm_config(client.app) is False
        assert client.app.state.llm.current() is before


async def test_the_loop_is_running_and_ticks_on_its_interval():
    """The tick above is a function; this is the assertion that something calls it."""
    control = FakeControlStore()
    with make_client(control, llm_config_reload_interval_s=0.02) as client:
        control.overrides["answer_model"] = "edited/elsewhere"
        control.written = True
        for _ in range(100):
            if client.app.state.llm.current().settings.answer_model == "edited/elsewhere":
                break
            await asyncio.sleep(0.02)
        assert client.app.state.llm.current().settings.answer_model == "edited/elsewhere"


async def test_a_zero_interval_turns_the_loop_off():
    """For a deployment that would rather its configuration only move when it says so."""
    control = FakeControlStore()
    with make_client(control, llm_config_reload_interval_s=0) as client:
        control.overrides["answer_model"] = "edited/elsewhere"
        control.written = True
        await asyncio.sleep(0.1)
        assert client.app.state.llm.current().settings.answer_model == ""
        # And the explicit tick still works, so a future reload hook has something to call.
        assert await reload_llm_config(client.app) is True
