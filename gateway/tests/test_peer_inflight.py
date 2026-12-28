"""Real in-flight counts: what a box says it is doing, and the hub reading it.

The hub counts only what IT has sent a peer (gw._inflight), so everything a
client sends apu-box-1 directly -- the downstream app's pool key, a laptop, the research
service -- was invisible to it and a busy box could score as free. A box now
reports its own counts: GET /admin/api/served-models carries `inflight`,
`inflight_background` and `inflight_by_model`, GET /health adds
`inflight_background`. The hub keeps the latest report per peer (the routes
sweep brings it every ROUTE_TTL; a light /health poll every few seconds does
for the boxes where load matters -- a lane reserve, resident_only) and scores
on max(what it sent, what the box says). A peer on an older gateway omits all
of it and is scored exactly as before.

Run with: cd gateway && python -m pytest tests/test_peer_inflight.py -q
"""
from __future__ import annotations

import asyncio
import time

import httpx
import pytest

import app as gw
from test_lane_hub import (  # noqa: F401 -- _clean is an autouse fixture
    _clean, lane_hosts, two_homes)
from test_lane_reserve import FLASH
from test_resident_guard import (  # noqa: F401 -- _isolate is an autouse fixture
    _isolate, build, hosts_for, peers_of, served)

pytestmark = pytest.mark.asyncio


def with_load(fleet: dict, **loads) -> dict:
    """Mark boxes in `fleet` as reporting load: host=(inflight, background)."""
    for host, (n, bg) in loads.items():
        fleet[host]["load"] = {"inflight": n, "background": bg}
    return fleet


def served_with_load(fleet: dict):
    base = served(fleet)

    async def _served(p: dict) -> dict:
        out = await base(p)
        load = fleet[p["name"]].get("load")
        if load:
            out["load"] = {"inflight": load["inflight"], "background": load["background"],
                           "by_model": load.get("by_model"),
                           "preempt": load.get("preempt")}
        return out
    return _served


# ---------------------------------------------------------------------------
# what a box reports
# ---------------------------------------------------------------------------

class TestTheBoxReports:
    @pytest.fixture(autouse=True)
    def _box(self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 2},
            {"id": "secret-model", "enabled": True, "private": True}])
        gw._serving.clear()
        yield
        gw._serving.clear()
        for job in [j for j in gw._active.values() if j.get("what") == "x"]:
            gw._job_close(job)

    async def test_an_idle_box_reports_zeros_and_an_empty_map(self, client, admin_headers):
        d = client.get("/admin/api/served-models", headers=admin_headers).json()
        assert d["inflight"] == 0 and d["inflight_background"] == 0
        assert d["inflight_by_model"] == {}
        assert isinstance(d["inflight"], int) and isinstance(d["inflight_background"], int)

    async def test_counts_by_model_and_lane(self, client, admin_headers):
        keep = [gw.lane_admit(FLASH, "interactive"), gw.lane_admit(FLASH, "background"),
                gw._job_open("inference", what="x", lane="interactive"),
                gw._job_open("inference", what="x", lane="background")]
        try:
            d = client.get("/admin/api/served-models", headers=admin_headers).json()
            assert d["inflight_by_model"] == {FLASH: {"total": 2, "background": 1}}
            assert d["inflight"] == 2 and d["inflight_background"] == 1
        finally:
            keep[0]()
            keep[1]()
            gw._job_close(keep[2])
            gw._job_close(keep[3])

    async def test_a_private_model_is_not_named(self, client, admin_headers):
        held = gw.lane_admit("secret-model", "interactive")
        try:
            d = client.get("/admin/api/served-models", headers=admin_headers).json()
            assert "secret-model" not in d["inflight_by_model"]
        finally:
            held()

    async def test_a_box_closed_to_the_fleet_still_reports_what_it_is_doing(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "availability", lambda: {
            "available": False, "reason": "someone is playing", "gated": True})
        d = client.get("/admin/api/served-models", headers=admin_headers).json()
        assert d["models"] == [] and d["inflight"] == 0
        assert d["inflight_background"] == 0 and d["inflight_by_model"] == {}

    async def test_health_adds_the_background_count_and_keeps_inflight_as_it_was(
            self, client):
        before = client.get("/health").json()
        assert before["inflight_background"] == 0 and before["inflight"] == 0
        a = gw._job_open("inference", what="x", lane="background")
        b = gw._job_open("inference", what="x", lane="interactive")
        c = gw._job_open("inference", what="x")                  # a job with no lane
        d = gw._job_open("download", what="x", lane="background")  # not inference at all
        try:
            h = client.get("/health").json()
            assert h["inflight"] == 3                 # inference work: unchanged meaning
            assert h["inflight_background"] == 1
            assert {"status", "upstream", "time", "inflight"} <= set(h)
        finally:
            for j in (a, b, c, d):
                gw._job_close(j)

    async def test_an_inference_job_records_its_lane_when_opened_by_the_proxies(
            self, client, monkeypatch, frozen_routes):
        lanes: list[str] = []
        real = gw._job_open

        def spy(kind, **meta):
            if kind == "inference":
                lanes.append(meta.get("lane"))
            return real(kind, **meta)
        monkeypatch.setattr(gw, "_job_open", spy)

        async def _resolve(model, **kw):
            return [("p1", model)]

        async def _pk(c):
            return "k"

        async def _send(self, request, stream=False, **kw):
            return httpx.Response(200, request=request, json={"choices": []})
        monkeypatch.setattr(gw, "resolve_targets", _resolve)
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        monkeypatch.setattr(gw, "load_peers", lambda: [
            {"name": "p1", "url": "http://p1:8080", "token": "t"}])
        monkeypatch.setattr(httpx.AsyncClient, "send", _send)
        raw, meta = gw.mint_key("careerops:lane")
        gw.db_exec("INSERT INTO agents(key_id,name,updated_at,lane) VALUES (?,?,?,?)",
                   (meta["id"], "a", gw.now(), "background"))
        raw2, _m2 = gw.mint_key("athena")
        for r in (raw, raw2):
            client.post("/v1/chat/completions",
                        headers={"Authorization": "Bearer " + r, "X-Fleet-No-Fallback": "1"},
                        json={"model": "m", "messages": [{"role": "user", "content": "x"}]})
        assert lanes == ["background", "interactive"]


# ---------------------------------------------------------------------------
# what the hub keeps
# ---------------------------------------------------------------------------

class TestWhatTheHubKeeps:
    async def test_a_reading_is_remembered_with_its_time(self):
        gw._note_peer_load("apu-box-1", 2, 1, {FLASH: {"total": 2, "background": 1}})
        rec = gw.peer_load("apu-box-1")
        assert (rec["inflight"], rec["background"]) == (2, 1)
        assert rec["by_model"] == {FLASH: {"total": 2, "background": 1}}
        assert abs(rec["at"] - time.time()) < 5

    @pytest.mark.parametrize("bad", [
        ("x", 0), (None, 0), (-1, 0), (1, -3), ([], 0), ({}, 0)])
    async def test_a_reading_that_is_not_made_of_counts_is_ignored(self, bad):
        gw._note_peer_load("p", *bad)
        assert gw.peer_load("p") is None

    async def test_a_malformed_per_model_row_is_skipped_not_fatal(self):
        gw._note_peer_load("p", 1, 0, {"a": {"total": "x"}, "b": 3,
                                       "c": {"total": 2, "background": 1}})
        assert gw.peer_load("p")["by_model"] == {"c": {"total": 2, "background": 1}}

    async def test_a_health_reading_does_not_wipe_the_per_model_figures(self):
        gw._note_peer_load("p", 2, 1, {FLASH: {"total": 2, "background": 1}})
        gw._note_peer_load("p", 1, 0)               # /health has no per-model map
        rec = gw.peer_load("p")
        assert rec["inflight"] == 1
        assert rec["by_model"] == {FLASH: {"total": 2, "background": 1}}

    async def test_an_old_reading_is_ignored_so_a_silent_peer_never_looks_busy(
            self, monkeypatch):
        gw._note_peer_load("apu-box-1", 2, 0)
        assert gw._host_inflight("apu-box-1") == 2
        gw._peer_load["apu-box-1"]["at"] -= gw.PEER_LOAD_TTL + 1
        assert gw.peer_load("apu-box-1") is None
        assert gw._host_inflight("apu-box-1") == 0
        assert "apu-box-1" not in gw._peer_load            # and it is forgotten

    async def test_a_zero_ttl_switches_peer_counts_off_altogether(self, monkeypatch):
        monkeypatch.setattr(gw, "PEER_LOAD_TTL", 0.0)
        gw._inflight["apu-box-1"] = 1
        gw._note_peer_load("apu-box-1", 5, 5)
        assert gw.peer_load("apu-box-1") is None
        assert gw._host_inflight("apu-box-1") == 1

    async def test_the_count_is_the_larger_of_the_two_never_their_sum(self):
        gw._inflight["apu-box-1"] = 3
        gw._note_peer_load("apu-box-1", 1, 0)
        assert gw._host_inflight("apu-box-1") == 3
        gw._note_peer_load("apu-box-1", 5, 0)
        assert gw._host_inflight("apu-box-1") == 5

    async def test_a_peer_that_never_reported_is_what_this_hub_sent_it(self):
        gw._inflight["mac-desktop-1"] = 2
        assert gw._host_inflight("mac-desktop-1") == 2
        assert gw._host_inflight("nobody") == 0

    async def test_this_box_is_never_read_from_the_peer_table(self, monkeypatch):
        gw._note_peer_load(gw.HOST_NAME, 9, 9)
        gw._inflight[gw.HOST_NAME] = 1
        assert gw._host_inflight(gw.HOST_NAME) == 1


class TestAReadingOutlivesTheWorkItCounted:
    """Review finding: a non-polled peer (mac-desktop-1, mini-pc-1...) is read once per
    routes sweep, which a request starts and which therefore usually runs while
    that request is on the peer. The reading (inflight 1) then lived 45 s, so the
    box scored as busy for 45 s after it went idle: the scorer put it behind free
    boxes, a batch got one worker, a Fleet Pass key could be substituted for
    nothing. The hub now keeps only the part of a reading that was not its own
    traffic when it was taken."""

    @pytest.fixture(autouse=True)
    def _fleet(self):
        gw._inflight.clear()
        gw._inflight_bg.clear()
        gw._peer_load.clear()
        gw._routes_cache.update(cap={("mac-desktop-1", "m"): 1})
        yield
        gw._inflight.clear()
        gw._inflight_bg.clear()
        gw._peer_load.clear()

    async def test_the_peer_is_idle_again_once_the_hubs_request_has_finished(self):
        done = gw._track("mac-desktop-1")                  # the request that started the sweep
        gw._note_peer_load("mac-desktop-1", 1, 0)          # ... and the sweep saw it
        assert gw._host_inflight("mac-desktop-1") == 1 and gw._host_saturated("mac-desktop-1", "m")
        done()
        assert gw._host_inflight("mac-desktop-1") == 0
        assert gw._host_saturated("mac-desktop-1", "m") is False

    async def test_a_reading_of_other_peoples_work_still_counts_and_adds_the_hubs_own(self):
        gw._note_peer_load("mac-desktop-1", 2, 0)          # a direct caller's two, none ours
        assert gw._host_inflight("mac-desktop-1") == 2
        done = gw._track("mac-desktop-1")                  # now the hub sends one too
        assert gw._host_inflight("mac-desktop-1") == 3
        done()
        assert gw._host_inflight("mac-desktop-1") == 2

    async def test_only_the_foreign_part_survives_when_both_were_there(self):
        a = gw._track("mac-desktop-1")
        gw._note_peer_load("mac-desktop-1", 3, 0)          # ours, plus two direct callers
        assert gw._host_inflight("mac-desktop-1") == 3
        a()
        assert gw._host_inflight("mac-desktop-1") == 2
        b = gw._track("mac-desktop-1")
        assert gw._host_inflight("mac-desktop-1") == 3
        b()

    async def test_the_interactive_share_is_cut_the_same_way(self, monkeypatch):
        monkeypatch.setattr(gw, "lane_reserve_slots", lambda h: 1 if h == "apu-box-1" else 0)
        done = gw._track("apu-box-1")                   # interactive: no lane set
        gw._note_peer_load("apu-box-1", 2, 1, preempt=True)   # ours + one background + (1 background direct)
        assert gw._host_interactive_inflight("apu-box-1") == 1
        done()
        assert gw._host_interactive_inflight("apu-box-1") == 0
        assert gw._host_busy_for("apu-box-1", "interactive") == 0
        assert gw._host_inflight("apu-box-1") == 1      # the background direct caller still counts

    async def test_background_work_the_hub_sent_is_not_counted_as_interactive(self):
        token = gw._REQUEST_LANE.set("background")
        try:
            done = gw._track("apu-box-1")
        finally:
            gw._REQUEST_LANE.reset(token)
        gw._note_peer_load("apu-box-1", 2, 1)           # our background one + a direct interactive
        assert gw._host_interactive_inflight("apu-box-1") == 1
        done()
        assert gw._host_interactive_inflight("apu-box-1") == 1      # the direct caller remains
        assert gw._host_inflight("apu-box-1") == 1

    async def test_a_polled_box_is_just_as_exact(self):
        a = gw._track("apu-box-1")
        gw._note_peer_load("apu-box-1", 1, 0)           # a /health poll
        a()
        assert gw._host_inflight("apu-box-1") == 0

    async def test_it_changes_nothing_for_a_peer_with_no_reading(self):
        done = gw._track("mac-desktop-1")
        assert gw._host_inflight("mac-desktop-1") == 1
        done()
        assert gw._host_inflight("mac-desktop-1") == 0


class TestTheRoutesSweepBringsIt:
    async def test_a_peers_report_is_kept_and_changes_the_ranking(self, monkeypatch):
        fleet = with_load(two_homes(), **{"apu-box-1": (1, 0)})
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served_with_load(fleet))
        gw._routes_cache["t"] = 0.0
        await gw._refresh_routes()

        async def _frozen(force=False):
            return gw._routes_cache["map"]
        monkeypatch.setattr(gw, "model_routes", _frozen)
        assert gw.peer_load("apu-box-1")["inflight"] == 1
        assert gw.peer_load("server-1") is None
        assert (await lane_hosts("interactive"))[0] == "apu-box-1"
        assert await lane_hosts("background") == ["server-1", "apu-box-1"]

    async def test_a_peer_that_goes_silent_or_downgrades_loses_its_reading(
            self, monkeypatch):
        fleet = with_load(two_homes(), **{"apu-box-1": (2, 0)})
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served_with_load(fleet))
        gw._routes_cache["t"] = 0.0
        await gw._refresh_routes()
        assert gw.peer_load("apu-box-1")["inflight"] == 2
        del fleet["apu-box-1"]["load"]                  # the same box, now without the fields
        gw._routes_cache["t"] = 0.0
        await gw._refresh_routes()
        assert gw.peer_load("apu-box-1") is None

    async def test_an_older_peer_is_scored_exactly_as_before(self, monkeypatch):
        """No `load` in its answer: no reading, hub-local counts only, and the
        ranking is the one the code before this change gave."""
        await build(monkeypatch, two_homes())
        assert gw.peer_load("apu-box-1") is None and gw.peer_load("server-1") is None
        interactive = await lane_hosts("interactive")
        gw._inflight["apu-box-1"] = 2
        assert await lane_hosts("interactive") == ["server-1", "apu-box-1"]
        gw._inflight["apu-box-1"] = 0
        assert await lane_hosts("interactive") == interactive

    @pytest.fixture
    def slow_dead_peer(self, monkeypatch):
        """mac-desktop-1 answers at once, counting the one request the hub has on it;
        a dead peer holds the gather for its timeout (6 s live, 0.6 s here)."""
        gw._inflight.clear()
        gw._inflight_bg.clear()
        gw._peer_load.clear()
        peers = [{"name": "mac-desktop-1", "url": "http://127.0.0.1:9", "token": "t"},
                 {"name": "gpu-desktop-2", "url": "http://127.0.0.1:9", "token": "t"}]
        monkeypatch.setattr(gw, "load_peers", lambda: peers)
        state = {"macmini_inflight": 1}

        async def _served(p):
            if p["name"] == "mac-desktop-1":
                return {"models": {"m"}, "running": set(), "capacity": {"m": 1}, "ctx": {},
                        "meta": {}, "engine": "ollama", "online": True, "leaving": set(),
                        "canonical": {},
                        "load": {"inflight": state["macmini_inflight"], "background": 0,
                                 "by_model": None, "preempt": False}}
            await asyncio.sleep(0.6)
            return {"models": set(), "running": set(), "capacity": {}, "ctx": {}, "meta": {},
                    "engine": "", "online": False, "canonical": {}}
        monkeypatch.setattr(gw, "_peer_served", _served)
        gw._routes_cache["t"] = 0.0
        yield state
        gw._inflight.clear()
        gw._inflight_bg.clear()
        gw._peer_load.clear()

    async def test_a_hub_request_that_ends_while_a_dead_peer_is_awaited_leaves_no_phantom(
            self, slow_dead_peer):
        """Review finding: every reading was stored after the WHOLE gather, so the
        hub's own count was taken up to 6 s after mac-desktop-1 answered. A request that
        ended in between left 'inflight 1, ours 0' stored, and an idle mac-desktop-1
        read busy until the next sweep or the 45 s TTL."""
        done = gw._track("mac-desktop-1")                  # a hub request is on mac-desktop-1 at sweep start

        async def finish_early():
            await asyncio.sleep(0.2)
            done()                                   # ends while the gather still waits
        t = asyncio.create_task(finish_early())
        await gw._refresh_routes()
        await t
        gw._routes_cache.update(cap={("mac-desktop-1", "m"): 1})
        assert gw._host_inflight("mac-desktop-1") == 0
        assert gw._host_saturated("mac-desktop-1", "m") is False

    async def test_nor_is_a_peers_own_work_hidden_by_a_request_that_starts_during_the_wait(
            self, slow_dead_peer):
        """The other direction: a direct caller's request on mac-desktop-1 (inflight 1,
        none of it the hub's) must not be read as the hub's own because a hub
        request started while the dead peer was being waited for."""
        started = {}

        async def start_late():
            await asyncio.sleep(0.2)
            started["done"] = gw._track("mac-desktop-1")
        t = asyncio.create_task(start_late())
        await gw._refresh_routes()
        await t
        assert gw._host_inflight("mac-desktop-1") == 2     # the direct caller's one, and the hub's
        started["done"]()
        assert gw._host_inflight("mac-desktop-1") == 1     # the direct caller's, still there

    async def test_each_reading_is_stamped_when_its_peer_answered(self, slow_dead_peer):
        before = time.time()
        await gw._refresh_routes()
        assert gw.peer_load("mac-desktop-1")["at"] - before < 0.4, "stamped after the slowest peer"

    async def test_peer_served_reads_the_new_fields_only_from_a_peer_that_has_them(
            self, monkeypatch):
        bodies = {
            "new": {"models": [FLASH], "running": [FLASH], "capacity": {FLASH: 2},
                    "inflight": 2, "inflight_background": 1,
                    "inflight_by_model": {FLASH: {"total": 2, "background": 1}},
                    "lane_preempt": True},
            "old": {"models": [FLASH], "running": [FLASH], "capacity": {FLASH: 2}},
            "partial": {"models": [FLASH], "inflight": 4},   # no background count
        }

        async def _get(self, url, **kw):
            name = url.split("//")[1].split(":")[0]
            return httpx.Response(200, request=httpx.Request("GET", url), json=bodies[name])
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        got = {n: await gw._peer_served({"name": n, "url": "http://%s:8080" % n, "token": "t"})
               for n in bodies}
        assert got["new"]["load"] == {"inflight": 2, "background": 1,
                                      "by_model": {FLASH: {"total": 2, "background": 1}},
                                      "preempt": True}
        assert "load" not in got["old"] and "load" not in got["partial"]
        # Everything the hub always read is read as ever.
        assert got["old"]["models"] == {FLASH} and got["old"]["capacity"] == {FLASH: 2}
        assert got["new"]["models"] == got["old"]["models"]


# ---------------------------------------------------------------------------
# the light /health poll
# ---------------------------------------------------------------------------

def peer(name: str, routed: bool = True) -> dict:
    return {"name": name, "url": "http://%s:8080" % name, "token": "t", "routed": routed}


class TestTheBoxSaysWhetherItPreempts:
    """Review finding: the hub scored an interactive request for a reserve box
    on the HUB's lane_preempt setting, while the box that stops the job reads its
    own (public settings are per box). An operator who turned it off on apu-box-1
    after seeing unwanted preemptions left the hub calling apu-box-1 free for agents,
    who then queued in llama.cpp behind a multi-minute generation. The box now
    reports its own word -- in /admin/api/served-models and /health -- and the
    hub scores on that."""

    @pytest.fixture(autouse=True)
    def _box(self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 2}])
        gw._peer_load.clear()
        yield
        gw._peer_load.clear()

    async def test_a_box_with_a_reserve_and_the_setting_on_says_so(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        assert client.get("/admin/api/served-models", headers=admin_headers
                          ).json()["lane_preempt"] is True
        assert client.get("/health").json()["lane_preempt"] is True

    async def test_the_setting_off_on_the_box_says_so(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        gw.set_public_settings({"lane_preempt": False})
        assert client.get("/admin/api/served-models", headers=admin_headers
                          ).json()["lane_preempt"] is False
        assert client.get("/health").json()["lane_preempt"] is False

    async def test_a_box_with_no_reserve_never_does(self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        assert client.get("/admin/api/served-models", headers=admin_headers
                          ).json()["lane_preempt"] is False
        assert client.get("/health").json()["lane_preempt"] is False

    async def test_a_box_closed_to_the_fleet_still_says_it(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        monkeypatch.setattr(gw, "availability", lambda: {
            "available": False, "reason": "someone is playing", "gated": True})
        d = client.get("/admin/api/served-models", headers=admin_headers).json()
        assert d["models"] == [] and d["lane_preempt"] is True

    async def test_the_sweep_keeps_the_flag(self, monkeypatch):
        fleet = with_load(two_homes(), **{"apu-box-1": (2, 1)})
        fleet["apu-box-1"]["load"]["preempt"] = False
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served_with_load(fleet))
        gw._routes_cache["t"] = 0.0
        await gw._refresh_routes()
        assert gw.peer_load("apu-box-1")["preempt"] is False
        assert gw._host_busy_for("apu-box-1", "interactive") == 2        # the plain count
        fleet["apu-box-1"]["load"]["preempt"] = True
        gw._routes_cache["t"] = 0.0
        await gw._refresh_routes()
        assert gw.peer_load("apu-box-1")["preempt"] is True
        assert gw._host_busy_for("apu-box-1", "interactive") == 1

    async def test_the_poll_keeps_the_flag_and_a_box_that_omits_it_is_taken_not_to(
            self, monkeypatch):
        flag: dict = {"lane_preempt": True}

        async def _get(self, url, **kw):
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "status": "ok", "inflight": 2, "inflight_background": 1, **flag})
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1")])
        await gw.peer_load_poll_once()
        assert gw.peer_load("apu-box-1")["preempt"] is True
        assert gw._host_busy_for("apu-box-1", "interactive") == 1
        flag.clear()                                            # an older box: no flag
        await gw.peer_load_poll_once()
        assert gw.peer_load("apu-box-1")["preempt"] is None
        assert gw._host_busy_for("apu-box-1", "interactive") == 2
        flag["lane_preempt"] = "yes"                            # junk is not a yes
        await gw.peer_load_poll_once()
        assert gw.peer_load("apu-box-1")["preempt"] is None

    async def test_this_box_is_read_from_its_own_setting(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        assert gw._host_preempts("apu-box-1") is True
        gw.set_public_settings({"lane_preempt": False})
        assert gw._host_preempts("apu-box-1") is False


class TestAPrivateModelIsNotNamedWhateverTheAvailability:
    """Review finding: the `unavailable` early return of /admin/api/served-models
    (a box reserved for its local user) reported inflight_by_model unfiltered,
    so a private model id served through a key minted there reached the hub and
    its admin surface -- the one thing the private cut exists to prevent."""

    async def test_the_closed_box_does_not_name_it_either(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 2},
            {"id": "secret-model", "enabled": True, "private": True}])
        monkeypatch.setattr(gw, "availability", lambda: {
            "available": False, "reason": "someone is playing", "gated": True})
        a = gw.lane_admit("secret-model", "interactive")
        b = gw.lane_admit(FLASH, "background")
        try:
            d = client.get("/admin/api/served-models", headers=admin_headers).json()
            assert d["models"] == [] and d["private_count"] == 0
            assert "secret-model" not in d["inflight_by_model"]
            assert d["inflight_by_model"] == {FLASH: {"total": 1, "background": 1}}
        finally:
            a()
            b()


class TestThePoll:
    async def test_it_watches_the_boxes_where_load_matters_and_only_those(
            self, monkeypatch):
        monkeypatch.setattr(gw, "load_peers", lambda: [
            peer("apu-box-1"), peer("mac-desktop-1"), peer("mini-pc-1"), peer("hub"),
            peer("blackbox")])
        assert [p["name"] for p in gw._peer_load_targets()] == ["apu-box-1"]

    async def test_a_reserve_or_resident_only_in_the_spec_is_all_it_takes(
            self, monkeypatch, tmp_path):
        import json
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({
            "mac-desktop-1": {"lane_reserve_slots": 1}, "mini-pc-1": {"resident_only": True},
            "apu-box-1": {"lane_reserve_slots": 0, "resident_only": False}}))
        gw._specs_cache["specs"] = None
        monkeypatch.setattr(gw, "load_peers", lambda: [
            peer("apu-box-1"), peer("mac-desktop-1"), peer("mini-pc-1"), peer("hub")])
        assert sorted(p["name"] for p in gw._peer_load_targets()) == ["mac-desktop-1", "mini-pc-1"]

    async def test_a_peer_taken_out_of_routing_is_not_polled(self, monkeypatch):
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1", routed=False)])
        assert gw._peer_load_targets() == []

    async def test_a_cycle_reads_each_box_and_remembers_it(self, monkeypatch):
        calls: list[str] = []

        async def _get(self, url, **kw):
            if not str(url).endswith("/health"):
                return httpx.Response(200, request=httpx.Request("GET", url), json={})
            calls.append(url)
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "status": "ok", "inflight": 2, "inflight_background": 1})
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1"), peer("mac-desktop-1")])
        assert await gw.peer_load_poll_once() == 1
        assert calls == ["http://apu-box-1:8080/health"]       # unauthenticated, light
        rec = gw.peer_load("apu-box-1")
        assert (rec["inflight"], rec["background"]) == (2, 1)

    async def test_an_older_box_has_no_reading_and_a_stale_one_is_dropped(self, monkeypatch):
        gw._note_peer_load("apu-box-1", 2, 0)

        async def _get(self, url, **kw):
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "status": "ok", "inflight": 7})              # no inflight_background
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1")])
        await gw.peer_load_poll_once()
        assert gw.peer_load("apu-box-1") is None

    @pytest.mark.parametrize("how", ["refused", "500", "html", "slow-timeout"])
    async def test_a_dead_or_odd_box_costs_its_reading_and_nothing_else(
            self, monkeypatch, how):
        gw._note_peer_load("apu-box-1", 2, 0)

        async def _get(self, url, **kw):
            if how == "refused":
                raise httpx.ConnectError("refused")
            if how == "slow-timeout":
                raise httpx.ReadTimeout("slow")
            if how == "500":
                return httpx.Response(500, request=httpx.Request("GET", url))
            return httpx.Response(200, request=httpx.Request("GET", url), text="<html>")
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1")])
        await gw.peer_load_poll_once()                       # never raises
        assert gw.peer_load("apu-box-1") is None

    async def test_one_dead_box_does_not_delay_the_others(self, monkeypatch, tmp_path):
        import json
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({"mac-desktop-1": {"lane_reserve_slots": 1}}))
        gw._specs_cache["specs"] = None

        async def _get(self, url, **kw):
            if "apu-box-1" in url:
                await asyncio.sleep(0.3)
                raise httpx.ReadTimeout("slow")
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "inflight": 1, "inflight_background": 0})
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1"), peer("mac-desktop-1")])
        t0 = time.monotonic()
        await gw.peer_load_poll_once()
        assert time.monotonic() - t0 < 0.6                   # concurrent: one wait, not two
        assert gw.peer_load("mac-desktop-1")["inflight"] == 1

    async def test_the_loop_never_stacks_cycles_and_never_stalls_the_event_loop(
            self, monkeypatch):
        monkeypatch.setattr(gw, "PEER_LOAD_CYCLE_BUDGET", 0.15)
        monkeypatch.setattr(gw, "PEER_LOAD_POLL_S", 0.0)     # the loop floors this at 0.5 s
        concurrent = 0
        peak = 0
        started = 0

        async def _get(self, url, **kw):
            nonlocal concurrent, peak, started
            if not str(url).endswith("/health"):          # a routes refresh, say
                return httpx.Response(200, request=httpx.Request("GET", url), json={})
            started += 1
            concurrent += 1
            peak = max(peak, concurrent)
            try:
                await asyncio.sleep(30)                      # a wedged peer
            finally:
                concurrent -= 1
        monkeypatch.setattr(httpx.AsyncClient, "get", _get)
        monkeypatch.setattr(gw, "load_peers", lambda: [peer("apu-box-1")])
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1
        tick = asyncio.create_task(ticker())
        loop_task = asyncio.create_task(gw._peer_load_loop())
        await asyncio.sleep(1.4)
        loop_task.cancel()
        tick.cancel()
        await asyncio.gather(loop_task, tick, return_exceptions=True)
        assert started >= 2                  # the budget cut a cycle, the next began
        assert peak == 1                     # ... and never two at once
        assert concurrent == 0               # ... and nothing was left hanging
        assert ticks >= 15                   # the event loop kept turning throughout
                                             # (1.4 s / 20 ms = 70 on a quiet box;
                                             # a blocked loop would manage a handful)

    async def test_the_loop_survives_whatever_a_cycle_raises(self, monkeypatch):
        monkeypatch.setattr(gw, "PEER_LOAD_POLL_S", 0.0)
        runs = 0

        async def boom():
            nonlocal runs
            runs += 1
            raise RuntimeError("peers.json unreadable")
        monkeypatch.setattr(gw, "peer_load_poll_once", boom)
        real_sleep = asyncio.sleep

        async def fast(t, *a, **kw):
            await real_sleep(0.001)
        monkeypatch.setattr(gw.asyncio, "sleep", fast)
        task = asyncio.create_task(gw._peer_load_loop())
        await real_sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert runs >= 3

    async def test_the_suite_runs_without_the_background_poll_and_a_real_process_with_it(self):
        assert gw.PEER_LOAD_POLL_S == 0           # conftest: tests poll by hand
        src = open(gw.__file__, encoding="utf-8").read()
        i = src.index("peer_load_task = (")
        assert "PEER_LOAD_POLL_S > 0" in src[i:i + 200]
        assert "peer_load_task.cancel()" in src
        assert gw.PEER_LOAD_TTL > 2 * 3.0          # a missed poll or two is not "idle"
