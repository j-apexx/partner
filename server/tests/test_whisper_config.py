"""Whisper settings from the dashboard: the routes, and the background model swap."""

from __future__ import annotations

import asyncio

from conftest import FakeControlStore
from test_routes_config import headers_for, make_client

from whisper_config import SwappableTranscriber, WhisperRuntime, WhisperSettings

BASE = WhisperSettings(
    whisper_model="base",
    whisper_device="cpu",
    whisper_compute_type="int8",
    whisper_cpu_threads=0,
    whisper_num_workers=2,
)


class Model:
    """A transcriber that records what happened to it."""

    def __init__(self, settings: WhisperSettings, *, fail: bool = False, gate=None) -> None:
        self.settings = settings
        self.fail = fail
        self.gate = gate
        self.loaded = False
        self.released = False

    @property
    def description(self) -> str:
        return self.settings.whisper_model

    async def load_async(self) -> None:
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("no such model")
        self.loaded = True

    def shutdown(self) -> None:
        self.released = True

    def retire(self) -> None:
        self.released = True


# ---------------------------------------------------------------- the routes


def test_get_shows_the_environment_values_when_nothing_is_stored():
    with make_client(FakeControlStore(), whisper_model="small") as client:
        body = client.get("/v1/config/whisper", headers=headers_for(client)).json()
    assert body["effective"]["whisper_model"] == "small"
    assert body["sources"]["whisper_model"] == "env"
    assert body["loading"] is None
    assert "base" in body["models"]


def test_a_patch_is_stored_and_reported():
    control = FakeControlStore()
    with make_client(control) as client:
        body = client.patch(
            "/v1/config/whisper",
            json={"whisper_model": "tiny", "whisper_num_workers": 3},
            headers=headers_for(client),
        ).json()
    assert control.overrides == {"whisper_model": "tiny", "whisper_num_workers": 3}
    assert body["effective"]["whisper_model"] == "tiny"
    assert body["sources"]["whisper_model"] == "db"
    assert body["sources"]["whisper_device"] == "env"


def test_a_bad_value_is_a_422():
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            "/v1/config/whisper", json={"whisper_device": "tpu"}, headers=headers_for(client)
        )
    assert response.status_code == 422
    assert control.overrides == {}


def test_clearing_whisper_leaves_the_answer_settings_alone_and_vice_versa():
    control = FakeControlStore(overrides={"answer_model": "a/b", "whisper_model": "tiny"})
    with make_client(control) as client:
        client.delete("/v1/config/whisper", headers=headers_for(client))
        assert control.overrides == {"answer_model": "a/b"}
        control.overrides["whisper_model"] = "tiny"
        client.delete("/v1/config/llm", headers=headers_for(client))
    assert control.overrides == {"whisper_model": "tiny"}


def test_a_stored_override_applies_at_startup():
    control = FakeControlStore(overrides={"whisper_model": "tiny"})
    with make_client(control) as client:
        body = client.get("/v1/config/whisper", headers=headers_for(client)).json()
    assert body["effective"]["whisper_model"] == "tiny"


def test_only_an_admin_may_change_it():
    control = FakeControlStore()
    with make_client(control) as client:
        response = client.patch(
            "/v1/config/whisper",
            json={"whisper_model": "tiny"},
            headers=headers_for(client, "viewer@example.com"),
        )
    assert response.status_code == 403


# ---------------------------------------------------------------- the swap


async def test_a_new_model_loads_in_the_background_then_replaces_the_old():
    gate = asyncio.Event()
    old = Model(BASE)
    built: list[Model] = []

    def build(settings):
        built.append(Model(settings, gate=gate))
        return built[-1]

    handle = SwappableTranscriber(old)
    runtime = WhisperRuntime(base=BASE, transcriber=handle, build=build)
    runtime.apply({"whisper_model": "tiny"})
    await asyncio.sleep(0)
    # Still loading: the old model keeps serving.
    assert handle.inner is old
    assert runtime.pending is not None and runtime.pending.whisper_model == "tiny"

    gate.set()
    await runtime._task
    assert handle.inner is built[0]
    assert runtime.active.whisper_model == "tiny"
    assert runtime.pending is None
    assert old.released


async def test_a_model_that_will_not_load_leaves_the_current_one_and_says_why():
    old = Model(BASE)
    handle = SwappableTranscriber(old)
    runtime = WhisperRuntime(
        base=BASE, transcriber=handle, build=lambda settings: Model(settings, fail=True)
    )
    runtime.apply({"whisper_model": "nonsense"})
    await runtime._task
    assert handle.inner is old
    assert runtime.active == BASE
    assert runtime.pending is None
    assert "no such model" in runtime.error


async def test_a_change_while_loading_supersedes_it():
    gate = asyncio.Event()
    handle = SwappableTranscriber(Model(BASE))
    runtime = WhisperRuntime(
        base=BASE, transcriber=handle, build=lambda settings: Model(settings, gate=gate)
    )
    runtime.apply({"whisper_model": "tiny"})
    first = runtime._task
    runtime.apply({"whisper_model": "small"})
    gate.set()
    await runtime._task
    assert first.cancelled()
    assert handle.inner.description == "small"


async def test_changing_back_while_loading_cancels_the_load():
    gate = asyncio.Event()
    old = Model(BASE)
    handle = SwappableTranscriber(old)
    runtime = WhisperRuntime(
        base=BASE, transcriber=handle, build=lambda settings: Model(settings, gate=gate)
    )
    runtime.apply({"whisper_model": "tiny"})
    task = runtime._task
    runtime.apply({})
    await asyncio.sleep(0)
    assert task.cancelled()
    assert runtime.pending is None
    assert handle.inner is old
