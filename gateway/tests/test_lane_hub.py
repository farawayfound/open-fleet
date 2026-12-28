"""The hub's side of the lanes: scoring, a soft busy, the bounded hold.

For a background request the scorer treats a box as full at
max(1, slots - lane_reserve_slots) requests, so background work prefers the
boxes that keep no reserve. A peer's 409 lane_yield means "busy right now": the
hub asks the next box WITHOUT cooling this one (a host-wide cooldown would also
close it to the agents the reserve exists for). If every box yields, the hub
holds the request for up to lane_queue_wait_s, asking again every few seconds,
then answers 503 lane_busy with a Retry-After. A caller that hangs up, or a
drain, ends the hold at once and leaves nothing behind.

Run with: cd gateway && python -m pytest tests/test_lane_hub.py -q
"""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

import app as gw
from test_lane_reserve import CHAT_OK, Engine, FLASH, agent_row, background_key
from test_resident_guard import (  # noqa: F401 -- _isolate is an autouse fixture
    NINE_B, _isolate, build, hosts_for, peers_of, served)

pytestmark = pytest.mark.asyncio


def two_homes() -> dict[str, dict]:
    """Flash-Next on apu-box-1 (two slots, the reserve box) and on a second box
    with the same two slots and no reserve."""
    return {
        "apu-box-1": {"models": {FLASH}, "running": {FLASH}, "fit": "vram",
                   "engine": "llama-swap", "warm": {FLASH}, "slots": {FLASH: 2}},
        "server-1": {"models": {FLASH}, "running": {FLASH}, "fit": "vram",
                     "engine": "llama-swap", "slots": {FLASH: 2}},
    }


async def lane_hosts(lane: str, model: str = FLASH) -> list[str]:
    token = gw._REQUEST_LANE.set(lane)
    try:
        return await hosts_for(model)
    finally:
        gw._REQUEST_LANE.reset(token)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    gw._peer_load.clear()
    gw._serving.clear()
    saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
    gw._host_cooldown.clear()
    gw._stall_streak.clear()
    yield
    gw._peer_load.clear()
    gw._serving.clear()
    gw._inflight.clear()
    gw._host_cooldown.clear()
    gw._host_cooldown.update(saved[0])
    gw._stall_streak.clear()
    gw._stall_streak.update(saved[1])


# ---------------------------------------------------------------------------
# the scorer
# ---------------------------------------------------------------------------

class TestScoring:
    async def test_an_idle_fleet_ranks_the_same_for_both_lanes(self, monkeypatch):
        await build(monkeypatch, two_homes())
        assert await lane_hosts("") == await lane_hosts("background")
        assert (await lane_hosts("background"))[0] == "apu-box-1"

    async def test_one_request_in_makes_ai_max_full_for_background_work_only(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        gw._inflight["apu-box-1"] = 1                  # one of its two slots is busy
        assert (await lane_hosts("interactive"))[0] == "apu-box-1"
        assert await lane_hosts("background") == ["server-1", "apu-box-1"]
        assert gw._host_saturated("apu-box-1", FLASH, lane="") is False
        assert gw._host_saturated("apu-box-1", FLASH, lane="background") is True

    async def test_both_slots_busy_is_full_for_everyone(self, monkeypatch):
        await build(monkeypatch, two_homes())
        gw._inflight["apu-box-1"] = 2
        assert await lane_hosts("interactive") == ["server-1", "apu-box-1"]
        assert await lane_hosts("background") == ["server-1", "apu-box-1"]

    async def test_a_box_without_a_reserve_is_judged_the_same_in_both_lanes(
            self, monkeypatch):
        gw.set_public_settings({"overflow_max_slowdown": 0})    # no slow-box demotion
        await build(monkeypatch, two_homes())
        gw._inflight["server-1"] = 1
        gw._inflight["apu-box-1"] = 2                  # apu-box-1 out of the way
        assert await lane_hosts("background") == await lane_hosts("interactive")
        assert (await lane_hosts("background"))[0] == "server-1"

    async def test_the_reserve_is_the_specs_not_a_constant(self, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({"apu-box-1": {"lane_reserve_slots": 0}}))
        gw._specs_cache["specs"] = None
        await build(monkeypatch, two_homes())
        gw._inflight["apu-box-1"] = 1
        assert (await lane_hosts("background"))[0] == "apu-box-1"

    async def test_load_a_peer_reports_counts_even_when_this_hub_sent_nothing(
            self, monkeypatch):
        """Direct callers on apu-box-1 are invisible to _inflight; the box's own
        report is what makes the hub see them."""
        await build(monkeypatch, two_homes())
        assert (await lane_hosts("background"))[0] == "apu-box-1"
        gw._note_peer_load("apu-box-1", 1, 0)
        assert (await lane_hosts("interactive"))[0] == "apu-box-1"
        assert await lane_hosts("background") == ["server-1", "apu-box-1"]
        gw._note_peer_load("apu-box-1", 2, 0)
        assert await lane_hosts("interactive") == ["server-1", "apu-box-1"]

    async def test_the_larger_of_the_two_counts_is_used_never_the_sum(self, monkeypatch):
        await build(monkeypatch, two_homes())
        gw._inflight["apu-box-1"] = 1
        gw._note_peer_load("apu-box-1", 1, 0)          # the same request, seen from both ends
        assert gw._host_inflight("apu-box-1") == 1
        assert (await lane_hosts("interactive"))[0] == "apu-box-1"

    async def test_pressure_is_plain_saturation_whatever_the_lane(self, monkeypatch):
        """A box keeping a slot back from background work is not a box with
        more demand than it can serve: pressure-warm must not read it so."""
        await build(monkeypatch, two_homes())
        gw._inflight["apu-box-1"] = 1
        gw._pressure_events.clear()
        token = gw._REQUEST_LANE.set("background")
        try:
            await gw.resolve_targets(FLASH)
        finally:
            gw._REQUEST_LANE.reset(token)
        assert gw._pressure_events.get(FLASH, []) == []

    async def test_resolve_reports_the_lane_aware_saturation_lane_and_reserve(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(two_homes()))
        monkeypatch.setattr(gw, "_peer_served", served(two_homes()))
        gw._routes_cache["t"] = 0.0
        _r1, bg = gw.mint_key("careerops:lane-writing")
        agent_row(int(bg["id"]), "background")
        _r2, ia = gw.mint_key("athena")
        agent_row(int(ia["id"]), "")
        gw._inflight["apu-box-1"] = 1

        def targets(agent):
            body = client.get("/admin/api/resolve", headers=admin_headers,
                              params={"model": FLASH, "agent": agent}).json()
            return body, {t["host"]: t for t in body["targets"]}

        body, by = targets(bg["id"])
        assert body["lane"] == "background"
        assert by["apu-box-1"]["saturated"] is True and by["apu-box-1"]["lane"] == "background"
        assert by["apu-box-1"]["reserve"] == 1 and by["apu-box-1"]["inflight"] == 1
        assert by["apu-box-1"]["slots"] == 2
        assert by["server-1"]["saturated"] is False and by["server-1"]["reserve"] == 0
        assert [t["host"] for t in body["targets"]] == ["server-1", "apu-box-1"]

        body, by = targets(ia["id"])
        assert body["lane"] == "interactive"
        assert by["apu-box-1"]["saturated"] is False and by["apu-box-1"]["lane"] == "interactive"
        assert by["apu-box-1"]["reserve"] == 1
        assert [t["host"] for t in body["targets"]][0] == "apu-box-1"

        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH}).json()
        assert body["lane"] == "interactive"

    async def test_resolve_counts_what_the_box_says_it_is_doing(
            self, client, admin_headers, monkeypatch):
        fleet = two_homes()
        base = served(fleet)

        async def _served(p):
            out = await base(p)
            if p["name"] == "apu-box-1":       # the box's own word, with the routes sweep
                out["load"] = {"inflight": 2, "background": 0, "by_model": None}
            return out
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", _served)
        gw._routes_cache["t"] = 0.0
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH}).json()
        by = {t["host"]: t for t in body["targets"]}
        assert by["apu-box-1"]["inflight"] == 2 and by["apu-box-1"]["saturated"] is True
        # ... and so does the estimate: est * (1 + inflight/slots), here * 2.
        assert abs(by["apu-box-1"]["loaded_est_s"] - 2 * by["apu-box-1"]["est_s"]) <= 0.2


# ---------------------------------------------------------------------------
# the proxy: a peer yields
# ---------------------------------------------------------------------------

def _peers(names):
    return [{"name": n, "url": "http://%s:8080" % n, "token": "t"} for n in names]


class Fleet:
    """A fixed candidate list and a fake HTTP world: `behave[host]` is a list of
    responses a host gives in turn (the last repeats); a callable is called."""

    def __init__(self, monkeypatch, targets, behave):
        self.targets = targets
        self.behave = behave
        self.sends: list[str] = []
        self.resolves = 0
        self.retry_after_seen: list = []

        async def _resolve(model, **kw):
            self.resolves += 1
            return list(self.targets)

        async def _pk(cand):
            return "k"

        async def _send(client_self, request, stream=False, **kw):
            if request.method != "POST":
                # A probe or routes refresh in the background: not the request
                # under test, and it must not use up a host's planned answers.
                return httpx.Response(200, request=request, json={})
            base = str(client_self.base_url)
            host = base.split("//")[1].split(":")[0] if "//" in base else ""
            if host not in self.behave:
                raise httpx.ConnectError("not part of this test", request=request)
            self.sends.append(host)
            plan = self.behave[host]
            n = self.sends.count(host) - 1
            item = plan[min(n, len(plan) - 1)]
            return item(request) if callable(item) else item

        monkeypatch.setattr(gw, "resolve_targets", _resolve)
        monkeypatch.setattr(gw, "load_peers", lambda: _peers({t[0] for t in targets if t[0]}))
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        monkeypatch.setattr(httpx.AsyncClient, "send", _send)


def yield_409(wait: int = 7):
    def make(request):
        return httpx.Response(
            409, request=request, headers={"Retry-After": str(wait)},
            json={"error": {"message": "lane_yield: ...", "type": "lane_yield",
                            "code": "lane_yield"}})
    return make


def ok_200(request):
    return httpx.Response(200, request=request, json=CHAT_OK)


def post(client, raw: str, **extra):
    return client.post("/v1/chat/completions",
                       headers={"Authorization": "Bearer " + raw,
                                "X-Fleet-No-Fallback": "1"},
                       json={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                             **extra})


def cooling(host: str) -> bool:
    """Is `host` sitting out a cooldown? Read off the dict itself: this module
    imports test_resident_guard's autouse fixture, which replaces
    gw.host_cooling with a constant False."""
    return gw._host_cooldown.get(host, 0.0) > time.time()


def leaks() -> list[str]:
    out = []
    if gw._serving:
        out.append("serving " + str(gw._serving))
    out += ["inflight %s=%d" % (h, n) for h, n in gw._inflight.items() if n]
    out += ["job " + j["id"] for j in gw._active.values() if j.get("kind") == "inference"]
    return out


class TestASoftBusy:
    @pytest.fixture(autouse=True)
    def _frozen(self, frozen_routes):
        yield

    async def test_a_yield_goes_to_the_next_box_and_cools_nobody(self, client, monkeypatch):
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [yield_409()], "p2": [ok_200]})
        r = post(client, background_key("careerops:lane-writing"))
        assert r.status_code == 200, r.text
        assert fleet.sends == ["p1", "p2"]
        assert cooling("p1") is False and cooling("p2") is False
        assert leaks() == []

    async def test_the_peer_is_told_the_lane_and_the_answer_is_its_own(
            self, client, monkeypatch):
        seen: list[str] = []

        def second(request):
            seen.append(request.headers.get(gw.LANE_HEADER))
            return ok_200(request)
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
              {"p1": [yield_409()], "p2": [second]})
        post(client, background_key())
        assert seen == ["background"]

    async def test_a_busy_peer_that_is_itself_a_hub_is_soft_too(self, client, monkeypatch):
        def lane_busy(request):
            return httpx.Response(
                503, request=request, headers={"Retry-After": "9"},
                json={"error": {"message": "x", "type": "lane_busy", "code": "lane_busy"}})
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
              {"p1": [lane_busy], "p2": [ok_200]})
        assert post(client, background_key()).status_code == 200
        assert cooling("p1") is False

    @pytest.mark.parametrize("body", [gw.lane_preempted_body(), gw.lane_busy_body()])
    async def test_a_decline_whose_retry_after_a_hop_dropped_is_soft_too(
            self, client, monkeypatch, body):
        """Every producer sets Retry-After on a 503 lane_preempted / lane_busy,
        but a proxy or an edge between the boxes may drop it; the body says
        what it is, and the box must not be cooled for it."""
        def no_header(request):
            return httpx.Response(503, request=request, json=body)
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [no_header], "p2": [ok_200]})
        assert post(client, background_key()).status_code == 200
        assert fleet.sends == ["p1", "p2"] and cooling("p1") is False
        assert leaks() == []

    async def test_a_503_with_no_header_and_no_lane_body_still_cools_the_box(
            self, client, monkeypatch):
        def plain(request):
            return httpx.Response(503, request=request, json={"error": {"message": "x"}})
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")], {"p1": [plain], "p2": [ok_200]})
        assert post(client, background_key()).status_code == 200
        assert cooling("p1") is True

    async def test_any_other_409_is_passed_through_as_before(self, client, monkeypatch):
        def resident_only(request):
            return httpx.Response(409, request=request,
                                  json={"error": {"message": "x", "type": "resident_only"}})
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [resident_only], "p2": [ok_200]})
        r = post(client, background_key())
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert fleet.sends == ["p1"]

    async def test_an_ordinary_503_still_cools_the_box_down(self, client, monkeypatch):
        """Only the two lane answers are soft: a draining or overloaded box
        says 503 without them and is cooled exactly as before."""
        def busy(request):
            return httpx.Response(503, request=request, headers={"Retry-After": "10"},
                                  json={"error": {"message": "restarting",
                                                  "type": "unavailable"}})
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")], {"p1": [busy], "p2": [ok_200]})
        assert post(client, background_key()).status_code == 200
        assert cooling("p1") is True

    async def test_a_yield_body_that_is_not_json_is_an_ordinary_409(self, client, monkeypatch):
        def junk(request):
            return httpx.Response(409, request=request, content=b"nope")
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")], {"p1": [junk], "p2": [ok_200]})
        r = post(client, background_key())
        assert r.status_code == 409 and r.text == "nope"

    async def test_a_yield_to_an_interactive_request_is_still_soft(self, client, monkeypatch):
        """Cannot happen with a well-behaved peer; if one misbehaves the
        request still gets served elsewhere rather than failing."""
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
              {"p1": [yield_409()], "p2": [ok_200]})
        raw, _meta = gw.mint_key("athena")
        assert post(client, raw).status_code == 200
        assert cooling("p1") is False

    async def test_a_streamed_request_fails_over_the_same_way(self, client, monkeypatch):
        def sse(request):
            return httpx.Response(200, request=request,
                                  headers={"content-type": "text/event-stream"},
                                  content=b"data: [DONE]\n\n")
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [yield_409()], "p2": [sse]})
        r = post(client, background_key(), stream=True)
        assert r.status_code == 200 and "[DONE]" in r.text
        assert fleet.sends == ["p1", "p2"] and leaks() == []


# ---------------------------------------------------------------------------
# every box yields: the hold, then 503 lane_busy
# ---------------------------------------------------------------------------

@pytest.fixture
def quick_hold(monkeypatch):
    monkeypatch.setattr(gw, "LANE_HOLD_POLL_S", 0.05)


class TestTheHold:
    @pytest.fixture(autouse=True)
    def _frozen(self, frozen_routes):
        yield

    async def test_no_hold_at_all_when_the_setting_is_zero(self, client, monkeypatch):
        gw.set_public_settings({"lane_queue_wait_s": 0, "lane_retry_after_s": 11})
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [yield_409(7)], "p2": [yield_409(3)]})
        t0 = time.monotonic()
        r = post(client, background_key())
        assert time.monotonic() - t0 < 2
        assert r.status_code == 503, r.text
        err = r.json()["error"]
        assert err["type"] == "lane_busy" and err["code"] == "lane_busy"
        assert r.headers["retry-after"] == "7"          # the longest a box asked for
        assert fleet.sends == ["p1", "p2"]              # each asked once, no more
        assert cooling("p1") is False and cooling("p2") is False
        assert leaks() == []

    async def test_the_retry_after_falls_back_to_the_setting(self, client, monkeypatch):
        gw.set_public_settings({"lane_queue_wait_s": 0, "lane_retry_after_s": 11})
        def bare(request):
            return httpx.Response(409, request=request, json={"error": {
                "message": "x", "type": "lane_yield", "code": "lane_yield"}})
        Fleet(monkeypatch, [("p1", "m")], {"p1": [bare]})
        r = post(client, background_key())
        assert r.status_code == 503 and r.headers["retry-after"] == "11"

    async def test_a_held_request_is_served_when_a_slot_frees(
            self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 5})
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [yield_409(), yield_409(), yield_409(), ok_200],
                       "p2": [yield_409()]})
        t0 = time.monotonic()
        r = post(client, background_key())
        assert r.status_code == 200, r.text
        assert 0.05 <= time.monotonic() - t0 < 4
        assert fleet.sends.count("p1") == 4             # asked again each round
        assert fleet.resolves >= 4                      # and re-resolved each time
        assert cooling("p1") is False and cooling("p2") is False
        assert leaks() == []

    async def test_the_hold_ends_at_the_setting_with_a_503(
            self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 1})
        Fleet(monkeypatch, [("p1", "m")], {"p1": [yield_409(7)]})
        # Shorten the wait for the test only (the setting is whole seconds).
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 0.4)
        t0 = time.monotonic()
        r = post(client, background_key())
        took = time.monotonic() - t0
        assert r.status_code == 503 and r.json()["error"]["type"] == "lane_busy"
        assert 0.35 <= took < 3, took
        assert r.headers["retry-after"] == "7"
        assert cooling("p1") is False
        assert leaks() == []

    async def test_the_hold_is_metered_once_as_a_503(self, client, monkeypatch, quick_hold):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 0.2)
        Fleet(monkeypatch, [("p1", "m")], {"p1": [yield_409()]})
        raw, meta = gw.mint_key("careerops:metered")
        agent_row(int(meta["id"]), "background")
        post(client, raw)
        rows = gw.db_query("SELECT status FROM usage WHERE key_id=?", (meta["id"],))
        assert [r["status"] for r in rows] == [503]

    async def test_a_refreshed_target_list_is_what_the_next_round_asks(
            self, client, monkeypatch, quick_hold):
        """The hold re-resolves: a box that appears while the request waits is
        asked, and the one that no longer qualifies is not."""
        gw.set_public_settings({"lane_queue_wait_s": 5})
        fleet = Fleet(monkeypatch, [("p1", "m")], {"p1": [yield_409()], "p3": [ok_200]})
        real_resolve = gw.resolve_targets

        async def resolve(model, **kw):
            if fleet.resolves >= 1:
                fleet.targets = [("p3", "m")]
                fleet.resolves += 1
                return [("p3", "m")]
            return await real_resolve(model, **kw)
        monkeypatch.setattr(gw, "resolve_targets", resolve)
        monkeypatch.setattr(gw, "load_peers", lambda: _peers(["p1", "p3"]))
        r = post(client, background_key())
        assert r.status_code == 200, r.text
        assert fleet.sends == ["p1", "p3"]

    async def test_a_refreshed_list_holding_only_an_excluded_box_is_not_asked(
            self, client, monkeypatch, quick_hold):
        """The hold re-resolves with the key's host policy, as the first pass
        did: p9 is on the key's exclude_hosts, and when p1 drops out of the
        refreshed list it is the only box left -- which used to be exempt from
        the policy (it applied only to a list of two or more), so the held
        request was sent to the box its profile excludes. The list the walk
        already has stands instead."""
        gw.set_public_settings({"lane_queue_wait_s": 5})
        raw, meta = gw.mint_key("careerops:lane-writing-hold")
        gw.db_exec("INSERT INTO agents(key_id, name, updated_at, lane, exclude_hosts) "
                   "VALUES (?,?,?,?,?)",
                   (int(meta["id"]), "a", gw.now(), "background", json.dumps(["p9"])))
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p9", "m")],
                      {"p1": [yield_409(), ok_200], "p9": [ok_200]})
        seen: list[list] = []

        async def resolve(model, **kw):
            fleet.resolves += 1
            # first look: both boxes; every look after it: only the excluded one
            out = [("p1", "m"), ("p9", "m")] if fleet.resolves == 1 else [("p9", "m")]
            seen.append(out)
            return out
        monkeypatch.setattr(gw, "resolve_targets", resolve)

        r = post(client, raw)

        assert r.status_code == 200, r.text
        assert fleet.sends == ["p1", "p1"], fleet.sends      # never p9
        assert len(seen) >= 2                                # it did re-resolve
        assert cooling("p1") is False and cooling("p9") is False
        assert leaks() == []

    async def test_a_box_whose_only_refusal_is_its_own_answers_409_at_once(
            self, client, monkeypatch, ai_max):
        """apu-box-1 serving directly (no peers asked): the 409 of the wire
        contract, immediately -- not a held request, and not a 503."""
        gw.set_public_settings({"lane_queue_wait_s": 30})
        engine = Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        t0 = time.monotonic()
        r = client.post("/v1/chat/completions",
                        headers={"Authorization": "Bearer " + background_key(),
                                 "X-Fleet-No-Fallback": "1"},
                        json={"model": FLASH, "messages": [{"role": "user", "content": "x"}]})
        assert time.monotonic() - t0 < 2
        assert r.status_code == 409 and r.json()["error"]["type"] == "lane_yield"
        agent()
        assert engine.sent == []

    async def test_this_boxes_yield_and_a_peers_make_it_a_hub_hold(
            self, client, monkeypatch, ai_max, quick_hold):
        """A hub that also has a local engine: both the local box and the peer
        decline -> hold, then 503 lane_busy (not the box's 409)."""
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 0.3)
        Fleet(monkeypatch, [("p1", FLASH), ("", FLASH)], {"p1": [yield_409()]})
        agent = gw.lane_admit(FLASH, "interactive")
        t0 = time.monotonic()
        r = client.post("/v1/chat/completions",
                        headers={"Authorization": "Bearer " + background_key(),
                                 "X-Fleet-No-Fallback": "1"},
                        json={"model": FLASH, "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code == 503 and r.json()["error"]["type"] == "lane_busy"
        assert time.monotonic() - t0 >= 0.25
        agent()

    async def test_an_interactive_request_is_never_held(self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 30})
        fleet = Fleet(monkeypatch, [("p1", "m")],
                      {"p1": [lambda req: httpx.Response(
                          503, request=req, json={"error": {"message": "busy"}})]})
        raw, _meta = gw.mint_key("athena")
        t0 = time.monotonic()
        r = post(client, raw)
        assert time.monotonic() - t0 < 3
        assert r.status_code == 503 and fleet.sends == ["p1"]       # as before

    async def test_a_failure_with_no_yield_is_still_a_502_and_never_held(
            self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 30})

        def dead(request):
            raise httpx.ConnectError("refused", request=request)
        fleet = Fleet(monkeypatch, [("p1", "m")], {"p1": [dead]})
        t0 = time.monotonic()
        r = post(client, background_key())
        assert time.monotonic() - t0 < 3
        assert r.status_code == 502 and fleet.sends == ["p1"]


class TestTheHoldEndsEarly:
    @pytest.fixture(autouse=True)
    def _frozen(self, frozen_routes):
        yield

    async def test_a_caller_who_hangs_up_ends_it_at_once_and_leaks_nothing(
            self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 60})
        Fleet(monkeypatch, [("p1", "m")], {"p1": [yield_409()]})

        def watcher(request, job):
            async def go():
                await asyncio.sleep(0.2)
                gw.job_abort(job)
            return asyncio.create_task(go())
        monkeypatch.setattr(gw, "_watch_disconnect", watcher)
        t0 = time.monotonic()
        r = post(client, background_key())
        assert time.monotonic() - t0 < 5
        assert r.status_code == 499
        assert leaks() == []

    async def test_a_drain_ends_it_with_the_restart_503_not_lane_busy(
            self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 60})
        Fleet(monkeypatch, [("p1", "m")], {"p1": [yield_409()]})

        def watcher(request, job):
            async def go():
                await asyncio.sleep(0.2)
                gw.drain_in_flight()
            return asyncio.create_task(go())
        monkeypatch.setattr(gw, "_watch_disconnect", watcher)
        t0 = time.monotonic()
        r = post(client, background_key())
        assert time.monotonic() - t0 < 5
        assert r.status_code == 503 and r.json()["error"]["code"] == "gateway_restarting"
        assert r.headers["retry-after"] == gw.DRAIN_RETRY_AFTER
        assert leaks() == []

    async def test_a_drain_under_way_stops_a_hold_from_starting(self, monkeypatch):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 60)
        monkeypatch.setattr(gw, "draining", lambda: True)
        yields = gw.LaneYields()
        job = {"stop": asyncio.Event(), "aborted": False}
        walked: list = []

        async def go():
            async for more, cand, fid in gw.walk_targets([("p1", "m")], yields, job):
                walked.append(cand)
                yields.note(peer=True)
        await asyncio.wait_for(go(), 2)             # returns, rather than waiting a minute
        assert walked == ["p1"]

    async def test_the_held_request_is_not_charged_as_load_on_the_box_it_waits_for(
            self, client, monkeypatch, quick_hold):
        gw.set_public_settings({"lane_queue_wait_s": 5})
        during: list[int] = []

        def sample(request):
            during.append(gw._inflight.get("p1", 0))
            return yield_409()(request)
        fleet = Fleet(monkeypatch, [("p1", "m")], {"p1": [sample, sample, ok_200]})
        r = post(client, background_key())
        assert r.status_code == 200 and fleet.sends == ["p1"] * 3
        assert during == [1, 1]          # charged only while it is actually being asked
        assert gw._inflight.get("p1", 0) == 0


# ---------------------------------------------------------------------------
# the walk itself
# ---------------------------------------------------------------------------

class TestWalkTargets:
    @staticmethod
    async def _walk(targets, yields, job=None, reresolve=None, settle=None):
        job = job if job is not None else {"stop": asyncio.Event(), "aborted": False}
        out = []
        async for item in gw.walk_targets(targets, yields, job, reresolve, settle):
            out.append(item)
        return out

    async def test_it_is_enumerate_when_nothing_yields(self):
        got = await self._walk([("a", "m"), ("b", "m"), ("c", "m")], gw.LaneYields())
        assert got == [(True, "a", "m"), (True, "b", "m"), (False, "c", "m")]

    async def test_a_local_only_yield_never_holds(self, monkeypatch):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 30)
        y = gw.LaneYields()

        async def go():
            out = []
            async for item in gw.walk_targets([("", "m")], y, {"aborted": False}):
                out.append(item)
                y.note(peer=False)
            return out
        assert await asyncio.wait_for(go(), 2) == [(False, "", "m")]

    async def test_a_peer_yield_walks_again_after_a_wait_and_settles_first(
            self, monkeypatch):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 0.3)
        monkeypatch.setattr(gw, "LANE_HOLD_POLL_S", 0.05)
        y = gw.LaneYields()
        order: list[str] = []
        rounds: list = []

        async def reresolve():
            order.append("resolve")
            return [("z", "m")]

        def settle():
            order.append("settle")
        job = {"stop": asyncio.Event(), "aborted": False}
        async for more, cand, fid in gw.walk_targets(
                [("a", "m")], y, job, reresolve, settle):
            rounds.append(cand)
            y.note(peer=True, retry_after=4)
        assert rounds[0] == "a" and set(rounds[1:]) == {"z"} and len(rounds) >= 3
        assert order[:2] == ["settle", "resolve"]
        assert y.waited_s >= 0.25 and y.retry_after == 4 and y.peer_total == len(rounds)

    async def test_an_empty_re_resolution_keeps_the_last_list(self, monkeypatch):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 0.2)
        monkeypatch.setattr(gw, "LANE_HOLD_POLL_S", 0.05)
        y = gw.LaneYields()
        seen: list[str] = []

        async def nothing():
            return None
        async for more, cand, fid in gw.walk_targets(
                [("a", "m")], y, {"stop": asyncio.Event(), "aborted": False}, nothing):
            seen.append(cand)
            y.note(peer=True)
        assert len(seen) >= 2 and set(seen) == {"a"}

    async def test_an_abort_during_the_wait_ends_it_immediately(self, monkeypatch):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 60)
        job = {"stop": asyncio.Event(), "aborted": False}
        y = gw.LaneYields()

        async def go():
            async for _ in gw.walk_targets([("a", "m")], y, job):
                y.note(peer=True)
        task = asyncio.create_task(go())
        await asyncio.sleep(0.1)
        assert not task.done()
        job["aborted"] = True
        job["stop"].set()                           # what job_abort does to the wait
        await asyncio.wait_for(task, 1)

    async def test_the_consumer_may_break_out_of_the_walk_and_close_it(self, monkeypatch):
        monkeypatch.setattr(gw, "lane_queue_wait_s", lambda: 60)
        y = gw.LaneYields()
        gen = gw.walk_targets([("a", "m"), ("b", "m")], y,
                              {"stop": asyncio.Event(), "aborted": False})
        async for more, cand, fid in gen:
            assert (more, cand) == (True, "a")
            break
        await gen.aclose()
        assert gen.ag_running is False


# ---------------------------------------------------------------------------
# the other callers: fleet_chat and the batch dispatcher
# ---------------------------------------------------------------------------

class TestFleetChat:
    async def _key(self):
        raw, meta = gw.mint_key("team-key")
        return gw.db_query("SELECT * FROM api_keys WHERE id=?", (meta["id"],))[0]

    async def test_a_yield_goes_to_the_next_box_without_a_cooldown(self, monkeypatch):
        async def fake_post_chat(cand, payload, read_timeout=None):
            if cand == "p1":
                return httpx.Response(409, request=httpx.Request("POST", "http://x"),
                                      json={"error": {"type": "lane_yield", "message": "x"}})
            return httpx.Response(200, request=httpx.Request("POST", "http://x"), json=CHAT_OK)

        async def fake_resolve(model, **kw):
            return [("p1", "m"), ("p2", "m")]
        monkeypatch.setattr(gw, "_post_chat", fake_post_chat)
        monkeypatch.setattr(gw, "resolve_targets", fake_resolve)
        status, body, host, _g = await gw.fleet_chat(
            await self._key(), {"model": "m", "messages": []}, "/v1/team-primary")
        assert (status, host) == (200, "p2")
        assert cooling("p1") is False and gw._inflight.get("p1", 0) == 0

    async def test_all_yielding_is_a_503_lane_busy_and_nobody_is_cooled(self, monkeypatch):
        async def fake_post_chat(cand, payload, read_timeout=None):
            return httpx.Response(409, request=httpx.Request("POST", "http://x"),
                                  json={"error": {"type": "lane_yield", "message": "x"}})

        async def fake_resolve(model, **kw):
            return [("p1", "m"), ("p2", "m")]
        monkeypatch.setattr(gw, "_post_chat", fake_post_chat)
        monkeypatch.setattr(gw, "resolve_targets", fake_resolve)
        status, body, host, _g = await gw.fleet_chat(
            await self._key(), {"model": "m", "messages": []}, "/v1/team-primary")
        assert status == 503 and body["error"]["type"] == "lane_busy"
        assert cooling("p1") is False and cooling("p2") is False
        assert gw._inflight.get("p1", 0) == 0 and gw._inflight.get("p2", 0) == 0


class TestBatches:
    @pytest.fixture(autouse=True)
    def _spool(self, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "BATCHES_DIR", tmp_path)
        gw.db_exec("DELETE FROM batches")
        real_sleep = asyncio.sleep

        async def fast(t, *a, **kw):
            await real_sleep(min(t, 0.01))
        monkeypatch.setattr(gw.asyncio, "sleep", fast)
        self.dir = tmp_path

    def _spool_one(self, bid=7):
        (self.dir / (str(bid) + ".in.ndjson")).write_text(json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}]}) + "\n")

    async def test_a_yielded_item_goes_back_on_the_queue_uncounted_and_nothing_cools(
            self, monkeypatch):
        self._spool_one()
        calls: list[str] = []

        async def _targets(models, no_fallback=False, need_ctx=0, key=None):
            return [{"cand": "p1", "host": "p1", "model": "m", "workers": 1, "tps": 1}]

        async def _post(cand, payload, read_timeout=None):
            calls.append(cand)
            if len(calls) <= 4:                  # more than the 3 attempts a failure gets
                return httpx.Response(
                    409, headers={"Retry-After": "2"},
                    json={"error": {"type": "lane_yield", "code": "lane_yield",
                                    "message": "x"}})
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw, "_batch_targets", _targets)
        monkeypatch.setattr(gw, "_post_chat", _post)
        _raw, meta = gw.mint_key("careerops:batch")
        await gw._batch_run(7, ["m"], {"id": meta["id"]})
        out = [json.loads(line) for line in (self.dir / "7.out.ndjson").read_text().splitlines()]
        assert len(calls) == 5
        assert [(o["ok"], o["status"]) for o in out] == [(True, 200)]
        assert cooling("p1") is False
        assert gw._inflight.get("p1", 0) == 0

    async def test_a_cancel_still_ends_a_batch_that_keeps_being_told_to_wait(
            self, monkeypatch):
        self._spool_one(8)
        calls: list[int] = []

        async def _targets(models, no_fallback=False, need_ctx=0, key=None):
            return [{"cand": "p1", "host": "p1", "model": "m", "workers": 1, "tps": 1}]

        async def _post(cand, payload, read_timeout=None):
            calls.append(1)
            if len(calls) == 3:
                gw._batch_cancel.add(8)
            return httpx.Response(409, json={"error": {"type": "lane_yield", "message": "x"}})
        monkeypatch.setattr(gw, "_batch_targets", _targets)
        monkeypatch.setattr(gw, "_post_chat", _post)
        _raw, meta = gw.mint_key("careerops:batch")
        await asyncio.wait_for(gw._batch_run(8, ["m"], {"id": meta["id"]}), 5)
        assert 3 <= len(calls) <= 6

    async def test_a_batch_claims_only_the_slots_a_box_keeps_for_background_work(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        targets = {t["host"]: t["workers"] for t in await gw._batch_targets([FLASH])}
        assert targets == {"apu-box-1": 1, "server-1": 2}      # 2 slots - reserve 1; 2 - 0

    async def test_and_fewer_when_the_box_says_it_is_busy_with_someone_elses_work(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        gw._note_peer_load("server-1", 1, 0)
        targets = {t["host"]: t["workers"] for t in await gw._batch_targets([FLASH])}
        assert targets["server-1"] == 1
