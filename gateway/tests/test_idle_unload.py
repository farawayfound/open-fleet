"""Watching a model must not keep it loaded.

llama-swap counts a model's ttl from the last request it proxied to that
model, and anything under `/upstream/<id>/` is such a request -- the lever
`touch_upstream()` pulls on purpose. The status builder (`swap_running()`)
used to read `/upstream/<id>/props` for every running model behind a
20-second cache, and status is built every ~10 s on every box (the hub's
telemetry poll of `/admin/api/status`, and each box's own
`_public_overview_warm_loop`). So a model somebody was merely LOOKING at got
a request every 20-odd seconds and was never idle long enough to unload:
on 2026-11-21 server-1 had held a 12.5 GB ttl-900 model for 16 hours since
its last real request (18.8 GB box), blackbox a 17.7 GB one for 17, and
server-1's llama-swap journal showed `/upstream/<model>/props` about 27
times every ten minutes.

These tests count the requests a fake engine receives for the model itself.
The rule they pin: once a load's props are known, N status polls are ZERO
requests to that model -- and every deliberate keep-warm lever still works.

Run with: cd gateway && python -m pytest tests/test_idle_unload.py -q
"""
from __future__ import annotations

import asyncio
import time as _real_time

import pytest

import app as gw


class Clock:
    """The props bookkeeping's clock (app._props_now), with a hand that only
    moves when told to. Only that seam is patched: moving `time` for the
    whole module would move it for the session TestClient's background
    loops too, and every cache they stamped meanwhile would read as fresh,
    or stale, in the tests that run after this file."""

    def __init__(self) -> None:
        self.t = _real_time.time()

    def time(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class _Resp:
    def __init__(self, status_code: int, body=None):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body

    @property
    def text(self) -> str:
        return ""


class FakeEngine:
    """llama-swap, as much of it as telemetry touches. `running` is what
    /running lists right now; every request to a model's own upstream is
    counted in `model_hits`, which is exactly what restarts its ttl."""

    def __init__(self, running: list[dict] | None = None, props_status: int = 200,
                 props: dict | None = None, ollama: list[dict] | None = None):
        self.running = running if running is not None else []
        self.props_status = props_status
        self.props = props or {"n_ctx": 32768}
        self.slots = 2
        self.ollama = ollama
        self.paths: list[str] = []
        self.model_hits: list[str] = []
        self.gate: asyncio.Event | None = None

    async def get(self, path: str, **_kw):
        self.paths.append(path)
        if path.startswith("/upstream/"):
            self.model_hits.append(path)
            if self.gate is not None:
                await self.gate.wait()
            if path.endswith("/props"):
                if self.props_status != 200:
                    return _Resp(self.props_status, {})
                return _Resp(200, {"default_generation_settings": dict(self.props),
                                   "total_slots": self.slots})
            return _Resp(200, {"status": "ok"})
        if path == "/running":
            if self.ollama is not None:
                return _Resp(404, {})
            return _Resp(200, {"running": [dict(r) for r in self.running]})
        if path == "/api/ps":
            if self.ollama is None:
                return _Resp(404, {})
            return _Resp(200, {"models": [dict(m) for m in self.ollama]})
        return _Resp(404, {})


def row(mid: str = "m1", state: str = "ready", ctx: int = 32768, ttl: int = 900) -> dict:
    return {"model": mid, "state": state, "ttl": ttl,
            "cmd": "llama-server -m /models/%s.gguf -c %d --port 5801" % (mid, ctx),
            "proxy": "http://127.0.0.1:5801"}


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    props, seen = dict(gw._props_cache), dict(gw._props_seen)
    gw._props_cache.clear()
    gw._props_seen.clear()
    yield
    gw._props_cache.clear()
    gw._props_cache.update(props)
    gw._props_seen.clear()
    gw._props_seen.update(seen)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(gw, "_props_now", c.time)
    return c


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine(running=[row()])
    monkeypatch.setattr(gw, "client", fake)
    monkeypatch.setattr(gw, "UPSTREAM_MODELS", False)
    return fake


async def poll(clock: Clock, times: int, every: float = 10.0) -> list:
    """`times` status builds, `every` seconds apart -- the cadence the hub's
    telemetry poll and the box's own overview loop both keep."""
    out = []
    for _ in range(times):
        out = (await gw.swap_running())[1]
        clock.advance(every)
    return out


# ---------------------------------------------------------------------------
# the regression: an idle model that is only being watched
# ---------------------------------------------------------------------------

class TestWatchingIsNotUsing:
    @pytest.mark.asyncio
    async def test_status_polls_stop_reaching_the_model_once_its_props_are_known(
            self, clock, engine):
        """Sixty polls at ten-second spacing are ten minutes of an idle box.
        The old 20 s cache sent a /props request on every other one -- thirty
        of them, each restarting the model's ttl. Now the first poll reads the
        load's props and nothing after it reaches the model at all."""
        first = (await gw.swap_running())[1]
        assert engine.model_hits == ["/upstream/m1/props"]
        assert first == [{"id": "m1", "state": "ready", "n_ctx": 32768, "slots": 2}]

        clock.advance(10)
        engine.model_hits.clear()
        last = await poll(clock, 60)

        assert engine.model_hits == [], (
            "%d request(s) reached an idle model in ten minutes of status "
            "polling: each one restarts llama-swap's ttl, so it never unloads"
            % len(engine.model_hits))
        assert last == first, "the dashboard still shows the window the load got"

    @pytest.mark.asyncio
    async def test_an_hour_of_polling_is_still_one_read(self, clock, engine):
        await poll(clock, 360)
        assert engine.model_hits == ["/upstream/m1/props"]

    @pytest.mark.usefixtures("no_systemd")
    def test_the_status_route_the_hub_polls_does_not_touch_the_model(
            self, client, admin_headers, clock, engine):
        """End to end through GET /admin/api/status, the route the hub polls
        every ten seconds with its routed header."""
        for _ in range(40):
            r = client.get("/admin/api/status",
                           headers={**admin_headers, gw.FLEET_ROUTED_HEADER: "1"})
            assert r.status_code == 200
            clock.advance(10)
        assert r.json()["models_running"] == [
            {"id": "m1", "state": "ready", "n_ctx": 32768, "slots": 2}]
        assert engine.model_hits == ["/upstream/m1/props"]

    @pytest.mark.asyncio
    async def test_two_status_builds_racing_for_a_fresh_load_ask_once(
            self, clock, engine):
        """The hub's poll and the box's own overview loop both land on a
        model that has just become ready. One request, not one each."""
        engine.gate = asyncio.Event()
        a = asyncio.ensure_future(gw.swap_running())
        b = asyncio.ensure_future(gw.swap_running())
        for _ in range(5):
            await asyncio.sleep(0)
        engine.gate.set()
        await asyncio.gather(a, b)
        assert engine.model_hits == ["/upstream/m1/props"]
        assert (await gw.swap_running())[1][0]["n_ctx"] == 32768


# ---------------------------------------------------------------------------
# "once per load": a new load is read again, exactly once
# ---------------------------------------------------------------------------

class TestOncePerLoad:
    @pytest.mark.asyncio
    async def test_a_model_that_unloads_and_comes_back_is_read_again_once(
            self, clock, engine):
        await poll(clock, 5)
        engine.running = []                       # its ttl ran out
        assert (await gw.swap_running())[1] == []
        assert "m1" not in gw._props_cache and "m1" not in gw._props_seen
        clock.advance(600)
        engine.running = [row(ctx=16384)]         # a request loaded it again
        engine.props = {"n_ctx": 16384}
        out = await poll(clock, 30)
        assert engine.model_hits == ["/upstream/m1/props"] * 2
        assert out[0]["n_ctx"] == 16384

    @pytest.mark.asyncio
    async def test_a_different_launch_command_is_a_different_load(
            self, clock, engine):
        """Reloaded between two polls with a re-rendered config: never seen
        absent, but llama-swap reports another command, so the cached window
        is not the one this load got."""
        await poll(clock, 3)
        engine.running = [row(ctx=8192)]
        engine.props = {"n_ctx": 8192}
        out = await poll(clock, 30)
        assert out[0]["n_ctx"] == 8192
        assert len(engine.model_hits) == 2

    @pytest.mark.asyncio
    async def test_a_model_still_starting_is_not_asked(self, clock, engine):
        """It cannot answer until it is up -- llama-swap would hold the
        request -- and the old code spent its 4 s timeout finding that out on
        every cache miss, inside the route the hub is waiting on."""
        engine.running = [row(state="starting")]
        out = await poll(clock, 12)
        assert engine.model_hits == []
        assert out == [{"id": "m1", "state": "starting"}]
        engine.running = [row()]
        out = await poll(clock, 12)
        assert engine.model_hits == ["/upstream/m1/props"]
        assert out[0]["n_ctx"] == 32768

    @pytest.mark.asyncio
    async def test_a_stopping_model_is_forgotten_not_asked(self, clock, engine):
        await poll(clock, 2)
        engine.running = [row(state="stopping")]
        out = await poll(clock, 6)
        assert out == [{"id": "m1", "state": "stopping"}]
        assert engine.model_hits == ["/upstream/m1/props"]
        assert "m1" not in gw._props_seen

    @pytest.mark.asyncio
    async def test_an_engine_that_cannot_answer_props_is_not_asked_forever(
            self, clock, engine):
        """A vendor server behind llama-swap with no /props: the old code
        asked every 20 s for as long as the model lived. Bounded per load."""
        engine.props_status = 404
        out = await poll(clock, 120)
        assert len(engine.model_hits) == gw.PROPS_MAX_TRIES
        assert out == [{"id": "m1", "state": "ready"}]

    @pytest.mark.asyncio
    async def test_a_slow_first_answer_is_retried_then_kept(self, clock, engine):
        engine.props_status = 503
        await poll(clock, 1)
        engine.props_status = 200
        out = await poll(clock, 40)
        assert len(engine.model_hits) == 2
        assert out[0]["n_ctx"] == 32768

    @pytest.mark.asyncio
    async def test_each_model_is_tracked_on_its_own(self, clock, engine):
        engine.running = [row("a"), row("b")]
        await poll(clock, 20)
        assert sorted(engine.model_hits) == ["/upstream/a/props", "/upstream/b/props"]
        engine.running = [row("a")]                # b went away, a stayed
        await poll(clock, 20)
        assert len(engine.model_hits) == 2
        engine.running = [row("a"), row("b")]
        await poll(clock, 20)
        assert engine.model_hits.count("/upstream/b/props") == 2
        assert engine.model_hits.count("/upstream/a/props") == 1

    @pytest.mark.asyncio
    async def test_an_unreachable_engine_forgets_nothing_and_asks_nothing(
            self, clock, engine, monkeypatch):
        """One /running read that times out is not a reload. Forgetting on it
        would buy a fresh /props request -- a ttl reset -- per blip."""
        await poll(clock, 2)

        class Down(FakeEngine):
            async def get(self, path, **kw):
                raise OSError("engine restarting")

        monkeypatch.setattr(gw, "client", Down())
        assert await gw.swap_running() == (False, [])
        monkeypatch.setattr(gw, "client", engine)
        out = await poll(clock, 10)
        assert engine.model_hits == ["/upstream/m1/props"]
        assert out[0]["n_ctx"] == 32768


# ---------------------------------------------------------------------------
# what must NOT change
# ---------------------------------------------------------------------------

class TestDeliberateLeversStillWork:
    @pytest.mark.asyncio
    async def test_a_resident_by_design_model_reports_exactly_what_it_did(
            self, clock, engine):
        """ttl 0 / preload / persistent: nothing about its telemetry moves --
        same record, same fields -- it is simply no longer poked."""
        engine.running = [row("qwen3.8-flash-next", ctx=262144, ttl=0)]
        engine.props = {"n_ctx": 131072}
        out = await poll(clock, 50)
        assert out == [{"id": "qwen3.8-flash-next", "state": "ready",
                        "n_ctx": 131072, "slots": 2}]
        assert engine.model_hits == ["/upstream/qwen3.8-flash-next/props"]

    @pytest.mark.asyncio
    async def test_the_keep_warm_touch_still_reaches_the_model(self, clock, engine):
        """touch_upstream() is the hub's deliberate keep-warm (the preload
        loop, PRELOAD_REFRESH): it exists to restart the ttl and still does."""
        await poll(clock, 3)
        engine.model_hits.clear()
        assert await gw.touch_upstream("m1", timeout=5.0) == (True, "ok")
        assert engine.model_hits == ["/upstream/m1/health"]

    @pytest.mark.asyncio
    async def test_the_load_path_still_reads_the_window_back_and_is_not_repeated(
            self, clock, engine):
        """_try_load() drops the cache and asks, to prove the load got the
        window it was configured for. That read stays -- and the status poll
        that follows adopts it instead of asking a second time."""
        gw._props_cache["m1"] = (0.0, {"n_ctx": 1})
        gw._props_cache.pop("m1", None)
        assert (await gw.upstream_props("m1"))["n_ctx"] == 32768
        clock.advance(5)
        out = await poll(clock, 30)
        assert engine.model_hits == ["/upstream/m1/props"]
        assert out[0]["n_ctx"] == 32768

    @pytest.mark.asyncio
    async def test_an_unload_elsewhere_costs_one_fresh_read_not_a_blank_card(
            self, clock, engine):
        """POST /admin/api/models/unload clears the whole props cache. A model
        that is still loaded gets its window back on the next poll."""
        await poll(clock, 3)
        gw._props_cache.clear()
        out = await poll(clock, 30)
        assert out[0]["n_ctx"] == 32768
        assert len(engine.model_hits) == 2

    @pytest.mark.asyncio
    async def test_an_ollama_box_is_untouched(self, clock, monkeypatch):
        """Ollama has no /running and no /upstream: residency is /api/ps,
        which is a read and extends no keep_alive. Same answer as before."""
        fake = FakeEngine(ollama=[{"model": "qwen3.8:9b", "context_length": 8192,
                                   "size_vram": 6_000_000_000,
                                   "expires_at": "2026-11-21T12:00:00Z"}])
        monkeypatch.setattr(gw, "client", fake)
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", False)
        out = await poll(clock, 30)
        assert fake.model_hits == []
        assert set(fake.paths) == {"/running", "/api/ps"}
        assert out == [{"id": "qwen3.8:9b", "state": "ready", "n_ctx": 8192,
                        "vram": 6_000_000_000,
                        "expires_at": "2026-11-21T12:00:00Z"}]
