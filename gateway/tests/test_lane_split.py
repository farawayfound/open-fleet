"""The hub's side of preemption: what an interactive request waits behind.

A background job on a box that preempts (a lane reserve, public setting
lane_preempt on) gives its slot up the moment interactive work needs it, so an
INTERACTIVE request counts such a box as full only when its slots are all held
by interactive work. That needs the box's own word on the split -- it reports
`inflight` (everything) and `inflight_background` -- and without it (a peer on
an older gateway, a reading that went stale, preemption off) nothing is assumed
and the plain count applies. A background request, and a box with no reserve,
are judged on the plain count as before.

Also here: what /admin/api/resolve and /admin/api/routes say about it.

Run with: cd gateway && python -m pytest tests/test_lane_split.py -q
"""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

import app as gw
from test_busy_fallbacks import ask, athena, core, swapped
from test_lane_hub import Fleet, cooling, lane_hosts, leaks, ok_200, post, two_homes
from test_lane_reserve import CHAT_OK, FLASH, agent_row, background_key
from test_resident_guard import (  # noqa: F401 -- _isolate is an autouse fixture
    _isolate, build, peers_of, served)

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _clean():
    def wipe():
        gw._peer_load.clear()
        gw._inflight.clear()
        gw._inflight_bg.clear()
        gw._serving.clear()
        gw._serving_claims.clear()
        gw._host_cooldown.clear()
        gw._stall_streak.clear()
    saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
    wipe()
    yield
    wipe()
    gw._host_cooldown.update(saved[0])
    gw._stall_streak.update(saved[1])


def load(host: str, *, sent: int = 0, sent_bg: int = 0, reported=None) -> None:
    """What the hub knows of `host`: what it sent (`sent`, `sent_bg` of it
    background) and, with `reported=(inflight, background)`, what the box says.
    A third item is the box's own word on whether it stops background work for
    interactive requests (`lane_preempt`): True unless given."""
    gw._inflight[host] = sent
    gw._inflight_bg[host] = sent_bg
    if reported is not None:
        gw._note_peer_load(host, reported[0], reported[1],
                           preempt=reported[2] if len(reported) > 2 else True)


# ---------------------------------------------------------------------------
# the count
# ---------------------------------------------------------------------------

class TestTheCounts:
    async def test_track_counts_background_work_twice(self):
        token = gw._REQUEST_LANE.set("background")
        try:
            done = gw._track("apu-box-1")
        finally:
            gw._REQUEST_LANE.reset(token)
        done2 = gw._track("apu-box-1")                       # this task's own lane: none
        assert (gw._inflight["apu-box-1"], gw._inflight_bg["apu-box-1"]) == (2, 1)
        done()
        done()                                            # idempotent
        assert (gw._inflight["apu-box-1"], gw._inflight_bg["apu-box-1"]) == (1, 0)
        done2()
        assert (gw._inflight["apu-box-1"], gw._inflight_bg["apu-box-1"]) == (0, 0)

    async def test_an_interactive_lane_is_not_counted_as_background(self):
        token = gw._REQUEST_LANE.set("interactive")
        try:
            done = gw._track("apu-box-1")
        finally:
            gw._REQUEST_LANE.reset(token)
        assert gw._inflight_bg.get("apu-box-1", 0) == 0
        done()

    async def test_the_interactive_part_of_this_boxs_own_load(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        load("apu-box-1", sent=3, sent_bg=1)
        assert gw._host_interactive_inflight("apu-box-1") == 2

    async def test_the_interactive_part_of_a_peers_load_is_its_own_report(self):
        load("apu-box-1", reported=(3, 1))
        assert gw._host_interactive_inflight("apu-box-1") == 2

    async def test_it_is_never_below_what_this_hub_sent_that_was_not_background(self):
        """A request sent a moment ago may not be in the peer's last reading."""
        load("apu-box-1", sent=2, sent_bg=0, reported=(1, 1))
        assert gw._host_interactive_inflight("apu-box-1") == 2

    async def test_a_peer_that_reports_no_split_gives_none(self):
        load("apu-box-1", sent=2, sent_bg=0)                  # nothing reported at all
        assert gw._host_interactive_inflight("apu-box-1") is None

    async def test_a_stale_reading_gives_none(self, monkeypatch):
        load("apu-box-1", reported=(2, 0))
        monkeypatch.setattr(gw, "PEER_LOAD_TTL", 1.0)
        gw._peer_load["apu-box-1"]["at"] = time.time() - 5
        assert gw._host_interactive_inflight("apu-box-1") is None


# ---------------------------------------------------------------------------
# what a request waits behind
# ---------------------------------------------------------------------------

class TestWhatARequestWaitsBehind:
    async def test_an_interactive_request_waits_behind_interactive_work_only(self):
        load("apu-box-1", reported=(2, 1))                    # one background, one interactive
        assert gw._host_inflight("apu-box-1") == 2
        assert gw._host_busy_for("apu-box-1", "interactive") == 1

    async def test_a_background_request_waits_behind_everything(self):
        load("apu-box-1", reported=(2, 1))
        assert gw._host_busy_for("apu-box-1", "background") == 2

    async def test_an_unlaned_path_waits_behind_everything(self):
        load("apu-box-1", reported=(2, 1))
        assert gw._host_busy_for("apu-box-1", "") == 2

    async def test_with_no_split_reported_nothing_is_assumed(self):
        load("apu-box-1", sent=2, sent_bg=0)
        assert gw._host_busy_for("apu-box-1", "interactive") == 2

    async def test_a_box_with_no_reserve_does_not_preempt_so_the_plain_count_applies(self):
        load("server-1", reported=(2, 1))
        assert gw.lane_reserve_slots("server-1") == 0
        assert gw._host_busy_for("server-1", "interactive") == 2

    async def test_with_preemption_off_on_the_box_the_plain_count_applies(self):
        load("apu-box-1", reported=(2, 1, False))
        assert gw._host_busy_for("apu-box-1", "interactive") == 2

    async def test_a_box_that_does_not_say_is_taken_not_to_preempt(self):
        """An older gateway reports no flag (it reports no split either); a new
        one that says nothing is not assumed to."""
        load("apu-box-1", reported=(2, 1, None))
        assert gw._host_busy_for("apu-box-1", "interactive") == 2

    async def test_the_hubs_own_setting_is_not_the_boxs(self):
        """Review finding: public settings are per box. An operator who turns
        lane_preempt off on apu-box-1 must not find the hub still scoring it as
        free for agents (they would queue in llama.cpp behind the generation),
        and one who turns it off only on the hub must not hide a box that does
        preempt."""
        load("apu-box-1", reported=(2, 1, False))               # apu-box-1 itself: off
        assert gw.lane_preempt_enabled() is True              # the hub's: on
        assert gw._host_busy_for("apu-box-1", "interactive") == 2
        gw.set_public_settings({"lane_preempt": False})       # now the hub's: off
        load("apu-box-1", reported=(2, 1, True))                 # apu-box-1's: on
        assert gw._host_busy_for("apu-box-1", "interactive") == 1

    async def test_it_is_never_more_than_the_plain_count(self):
        load("apu-box-1", sent=1, sent_bg=0, reported=(0, 0))
        assert gw._host_busy_for("apu-box-1", "interactive") <= gw._host_inflight("apu-box-1")


class TestSaturation:
    async def _build(self, monkeypatch):
        await build(monkeypatch, two_homes())

    @pytest.mark.parametrize("reported,interactive_full,background_full", [
        ((0, 0), False, False),
        ((1, 1), False, True),     # one background job: a request of its own kind is full, an agent is not
        ((1, 0), False, True),     # one interactive request: full only for background work (the reserve)
        ((2, 2), False, True),     # two background jobs: an agent takes a slot, so not full
        ((2, 1), False, True),     # one of each: the agent preempts the background one
        ((2, 0), True, True),      # two interactive: full for everyone
    ])
    async def test_what_is_full_for_which_lane(self, monkeypatch, reported,
                                               interactive_full, background_full):
        await self._build(monkeypatch)
        load("apu-box-1", reported=reported)
        assert gw._host_saturated("apu-box-1", FLASH, lane="interactive") is interactive_full
        assert gw._host_saturated("apu-box-1", FLASH, lane="background") is background_full

    async def test_without_the_split_two_background_jobs_still_fill_it_for_an_agent(
            self, monkeypatch):
        await self._build(monkeypatch)
        load("apu-box-1", sent=2, sent_bg=0)                  # no report: nothing assumed
        assert gw._host_saturated("apu-box-1", FLASH, lane="interactive") is True

    async def test_preemption_off_on_the_box_the_agent_waits_like_everyone(self, monkeypatch):
        await self._build(monkeypatch)
        load("apu-box-1", reported=(2, 1, False))
        assert gw._host_saturated("apu-box-1", FLASH, lane="interactive") is True

    async def test_plain_saturation_for_pressure_is_untouched(self, monkeypatch):
        """lane='' is plain slot saturation, which pressure-warm reads."""
        await self._build(monkeypatch)
        load("apu-box-1", reported=(2, 1))
        assert gw._host_saturated("apu-box-1", FLASH, lane="") is True


class TestTheScorer:
    async def test_an_agent_still_goes_to_the_box_whose_slots_are_held_by_background_work(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        load("apu-box-1", reported=(2, 1))                    # one background job, one agent
        assert (await lane_hosts("interactive"))[0] == "apu-box-1"
        load("apu-box-1", reported=(2, 2))                    # nothing but background work
        assert (await lane_hosts("interactive"))[0] == "apu-box-1"

    async def test_an_agent_goes_elsewhere_when_interactive_work_holds_every_slot(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        load("apu-box-1", reported=(2, 0))
        assert await lane_hosts("interactive") == ["server-1", "apu-box-1"]

    async def test_a_background_request_gets_no_such_credit(self, monkeypatch):
        await build(monkeypatch, two_homes())
        load("apu-box-1", reported=(2, 2))
        assert await lane_hosts("background") == ["server-1", "apu-box-1"]

    async def test_with_preemption_off_on_the_box_the_agent_is_steered_away_like_anyone(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        load("apu-box-1", reported=(2, 1, False))
        assert await lane_hosts("interactive") == ["server-1", "apu-box-1"]

    async def test_an_old_peer_that_reports_no_split_is_judged_on_the_plain_count(
            self, monkeypatch):
        await build(monkeypatch, two_homes())
        load("apu-box-1", sent=2, sent_bg=0)
        assert await lane_hosts("interactive") == ["server-1", "apu-box-1"]


class TestBusyFallbacksSeeTheSplit:
    """An agent is not sent to a stand-in because background work holds the
    slots: that work gives them up. Only interactive work filling them counts."""

    async def test_background_work_holding_the_slots_is_no_reason_to_substitute(
            self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        load("apu-box-1", reported=(2, 1))                    # one of each
        r = ask(client, raw)
        assert not swapped(r) and w.hosts == ["apu-box-1"]
        load("apu-box-1", reported=(2, 2))
        assert not swapped(ask(client, raw)) and w.hosts[-1] == "apu-box-1"

    async def test_interactive_work_holding_every_slot_is(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        load("apu-box-1", reported=(2, 0))
        r = ask(client, raw)
        assert swapped(r) and w.hosts == ["mac-desktop-1"]

    async def test_without_the_split_the_plain_count_decides(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        load("apu-box-1", sent=2, sent_bg=0)
        assert swapped(ask(client, raw)) and w.hosts == ["mac-desktop-1"]

    async def test_with_preemption_off_on_the_box_the_plain_count_decides(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        load("apu-box-1", reported=(2, 1, False))
        assert swapped(ask(client, raw)) and w.hosts == ["mac-desktop-1"]

    async def test_a_background_key_is_judged_on_everything_and_still_waits(
            self, client, monkeypatch):
        """The split spares only an interactive caller: one background request in
        fills apu-box-1 for a background key. That is 'full for this lane', and a
        background request is not handed a stand-in for it (see
        test_busy_fallbacks.test_a_background_key_is_never_given_a_stand_in): it
        waits for the model it asked for."""
        w = core(monkeypatch)
        raw, meta = gw.mint_key("careerops:pool@apu-box-1")
        agent_row(int(meta["id"]), "background")
        load("apu-box-1", reported=(1, 1))
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]
        row = gw.db_query("SELECT * FROM api_keys WHERE id=?", (int(meta["id"]),))[0]
        bf = await gw.busy_fallback_decide(
            row, None, FLASH, [("apu-box-1", FLASH)], 100, 256, lane="background", explain=True)
        assert bf["all_saturated"] is True                # judged on everything
        assert bf["substitute"] == "" and "waits" in bf["reason"]
        assert bf["would_substitute"]                     # what an interactive key would get


# ---------------------------------------------------------------------------
# what an operator sees
# ---------------------------------------------------------------------------

class TestResolveSaysWhatWouldHappen:
    def _targets(self, client, admin_headers, key=None):
        params = {"model": FLASH}
        if key is not None:
            params["agent"] = key
        body = client.get("/admin/api/resolve", headers=admin_headers, params=params).json()
        return body, {t["host"]: t for t in body["targets"]}

    async def _setup(self, monkeypatch, reports=None):
        """The fleet as the routes sweep sees it, each box's own word on its load
        arriving with the sweep (a reading noted by hand would be dropped by it)."""
        fleet = two_homes()
        base = served(fleet)

        async def _served(p):
            out = await base(p)
            if p["name"] in (reports or {}):
                inflight, background = reports[p["name"]][:2]
                preempt = reports[p["name"]][2] if len(reports[p["name"]]) > 2 else True
                out["load"] = {"inflight": inflight, "background": background,
                               "by_model": None, "preempt": preempt}
            return out
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", _served)
        gw._routes_cache["t"] = 0.0

    async def test_an_agent_that_would_stop_a_background_job_is_told_so(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (2, 1)})
        _r, meta = gw.mint_key("athena")
        body, by = self._targets(client, admin_headers, meta["id"])
        t = by["apu-box-1"]
        assert body["lane"] == "interactive" and body["lane_preempt"] is True
        assert t["inflight"] == 2 and t["inflight_background"] == 1
        assert t["inflight_interactive"] == 1 and t["would_preempt"] is True
        assert t["saturated"] is False and t["busy"] == 1 and t["slots"] == 2
        assert t["reserve"] == 1

    async def test_the_loaded_estimate_is_scaled_by_what_it_waits_behind(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (2, 1)})
        _r, meta = gw.mint_key("athena")
        _b, by = self._targets(client, admin_headers, meta["id"])
        t = by["apu-box-1"]
        assert abs(t["loaded_est_s"] - t["est_s"] * (1 + 1 / 2)) <= 0.2     # busy 1 of 2, not 2 of 2

    async def test_a_background_key_is_not_told_it_would_preempt(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (2, 1)})
        _r, meta = gw.mint_key("careerops:x")
        agent_row(int(meta["id"]), "background")
        body, by = self._targets(client, admin_headers, meta["id"])
        assert body["lane"] == "background"
        assert by["apu-box-1"]["would_preempt"] is False and by["apu-box-1"]["busy"] == 2

    async def test_every_slot_held_by_interactive_work_there_is_nothing_to_preempt(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (2, 0)})
        _r, meta = gw.mint_key("athena")
        _b, by = self._targets(client, admin_headers, meta["id"])
        assert by["apu-box-1"]["would_preempt"] is False and by["apu-box-1"]["saturated"] is True

    async def test_a_free_slot_means_nothing_would_be_stopped(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (1, 1)})
        _r, meta = gw.mint_key("athena")
        _b, by = self._targets(client, admin_headers, meta["id"])
        assert by["apu-box-1"]["would_preempt"] is False

    async def test_a_box_that_reports_no_split_says_so_and_would_not_preempt(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch)
        _r, meta = gw.mint_key("athena")
        load("apu-box-1", sent=2, sent_bg=0)
        _b, by = self._targets(client, admin_headers, meta["id"])
        assert by["apu-box-1"]["inflight_interactive"] is None
        assert by["apu-box-1"]["inflight_background"] is None
        assert by["apu-box-1"]["would_preempt"] is False

    async def test_a_box_with_no_reserve_never_would(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"server-1": (2, 1)})
        _r, meta = gw.mint_key("athena")
        _b, by = self._targets(client, admin_headers, meta["id"])
        assert by["server-1"]["would_preempt"] is False and by["server-1"]["reserve"] == 0

    async def test_with_the_setting_off_nobody_would_be_stopped(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (2, 1, False)})
        gw.set_public_settings({"lane_preempt": False})
        _r, meta = gw.mint_key("athena")
        body, by = self._targets(client, admin_headers, meta["id"])
        assert body["lane_preempt"] is False
        assert by["apu-box-1"]["would_preempt"] is False and by["apu-box-1"]["saturated"] is True

    async def test_the_boxs_word_decides_what_would_be_stopped_not_the_hubs_setting(
            self, client, admin_headers, monkeypatch):
        await self._setup(monkeypatch, {"apu-box-1": (2, 1, False)})      # the box: off
        _r, meta = gw.mint_key("athena")
        body, by = self._targets(client, admin_headers, meta["id"])
        assert body["lane_preempt"] is True                            # the hub's own: on
        assert by["apu-box-1"]["would_preempt"] is False and by["apu-box-1"]["saturated"] is True

    async def test_this_boxs_own_load_is_split_from_what_it_has_sent(
            self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        gw._routes_cache.update(
            cap={("", FLASH): 2}, ctx={("", FLASH): 131072}, running={"apu-box-1": {FLASH}},
            cands={FLASH: [""]}, map={FLASH: ""}, reachable={"apu-box-1"}, t=time.time())

        async def _resolve(model, **kw):
            return [("", FLASH)]
        monkeypatch.setattr(gw, "resolve_targets", _resolve)
        _r, meta = gw.mint_key("athena")
        load("apu-box-1", sent=2, sent_bg=1)
        _b, by = self._targets(client, admin_headers, meta["id"])
        t = by["apu-box-1"]
        assert t["inflight_background"] == 1 and t["inflight_interactive"] == 1
        assert t["would_preempt"] is True


class TestRoutesSaysWhatIsHappening:
    async def test_the_lanes_block_reports_settings_loads_and_this_boxs_claims(
            self, client, admin_headers, monkeypatch, frozen_routes):
        fleet = two_homes()
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served(fleet))
        gw.set_public_settings({"lane_retry_after_s": 21, "lane_queue_wait_s": 33,
                                "fleet_key_lane": "background"})
        load("apu-box-1", sent=1, sent_bg=1, reported=(2, 1))
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt"] is True and lanes["fleet_key_lane"] == "background"
        assert lanes["retry_after_s"] == 21 and lanes["queue_wait_s"] == 33
        row = lanes["hosts"]["apu-box-1"]
        assert row["reserve"] == 1 and row["inflight"] == 2
        assert row["sent_by_this_gateway"] == 1 and row["sent_background"] == 1
        assert row["inflight_interactive"] == 1 and row["preempts"] is True
        assert row["reported"]["inflight"] == 2 and row["reported"]["background"] == 1
        assert row["reported"]["age_s"] >= 0
        assert "serving" not in row                       # that is the box's own, not a peer's
        assert lanes["hosts"]["server-1"]["reserve"] == 0
        assert lanes["hosts"]["server-1"]["reported"] is None
        assert lanes["hosts"]["server-1"]["inflight_interactive"] is None

    async def test_preemption_off_is_reported_off(self, client, admin_headers, frozen_routes):
        gw.set_public_settings({"lane_preempt": False})
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt"] is False
        assert lanes["preemptions"]["total"] >= 0


# ---------------------------------------------------------------------------
# a peer stopped this request for interactive work
# ---------------------------------------------------------------------------

def preempted_503(request):
    return httpx.Response(
        503, request=request, headers={"Retry-After": "15"},
        json=gw.lane_preempted_body())


class TestAPeerPreemptedTheRequest:
    """The box the hub asked stopped a background job for an agent. The answer is
    the wire contract's: 503 + Retry-After + lane_preempted before a byte, a
    framed SSE error and [DONE] once the stream has begun."""

    @pytest.fixture(autouse=True)
    def _frozen(self, frozen_routes):
        yield

    async def test_before_a_byte_it_is_a_soft_busy_the_next_box_is_asked_and_nobody_is_cooled(
            self, client, monkeypatch):
        fleet = Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
                      {"p1": [preempted_503], "p2": [ok_200]})
        r = post(client, background_key("careerops:lane-writing"))
        assert r.status_code == 200, r.text
        assert fleet.sends == ["p1", "p2"]
        assert cooling("p1") is False and cooling("p2") is False      # a cooldown would close
        assert leaks() == []                                          # it to the agents it was for

    async def test_a_503_with_a_retry_after_but_no_lane_type_still_cools_the_box(
            self, client, monkeypatch):
        def plain(request):
            return httpx.Response(503, request=request, headers={"Retry-After": "10"},
                                  json={"error": {"message": "x", "type": "unavailable"}})
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")], {"p1": [plain], "p2": [ok_200]})
        assert post(client, background_key()).status_code == 200
        assert cooling("p1") is True

    async def test_when_every_box_preempted_it_the_request_is_held_then_503_lane_busy(
            self, client, monkeypatch):
        gw.set_public_settings({"lane_queue_wait_s": 0})
        Fleet(monkeypatch, [("p1", "m"), ("p2", "m")],
              {"p1": [preempted_503], "p2": [preempted_503]})
        r = post(client, background_key())
        assert r.status_code == 503 and r.json()["error"]["type"] == "lane_busy"
        assert r.headers["retry-after"] == "15"
        assert cooling("p1") is False and cooling("p2") is False and leaks() == []

    async def test_a_stream_the_box_cut_reaches_the_caller_untouched_and_is_metered_503(
            self, client, monkeypatch):
        frame = ("data: " + json.dumps(gw.lane_preempted_body()) + "\n\n").encode()

        def cut(request):
            return httpx.Response(
                200, request=request, headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n' + frame
                + b"data: [DONE]\n\n")
        noted: list[str] = []
        real = gw.record_usage

        def spy(*a, **kw):
            noted.append(kw.get("note", ""))
            return real(*a, **kw)
        monkeypatch.setattr(gw, "record_usage", spy)
        Fleet(monkeypatch, [("p1", "m")], {"p1": [cut]})
        r = post(client, background_key(), stream=True)
        assert r.status_code == 200                       # it had begun
        assert frame.decode() in r.text and r.text.rstrip().endswith("data: [DONE]")
        rows = gw.db_query("SELECT status, stream FROM usage ORDER BY id DESC LIMIT 1")
        assert (rows[0]["status"], rows[0]["stream"]) == (503, 1)
        assert "lane_preempted" in noted
        assert cooling("p1") is False and leaks() == []

    async def test_generated_text_that_mentions_it_is_not_mistaken_for_the_frame(
            self, client, monkeypatch):
        """A quote inside generated text is escaped in JSON, so the exact bytes
        of the frame cannot occur in it."""
        text = 'the type is \\"lane_preempted\\" and \\"code\\": \\"lane_preempted\\"'

        def talk(request):
            return httpx.Response(
                200, request=request, headers={"content-type": "text/event-stream"},
                content=('data: {"choices":[{"delta":{"content":"%s"}}]}\n\n' % text).encode()
                + b"data: [DONE]\n\n")
        Fleet(monkeypatch, [("p1", "m")], {"p1": [talk]})
        post(client, background_key(), stream=True)
        rows = gw.db_query("SELECT status FROM usage ORDER BY id DESC LIMIT 1")
        assert rows[0]["status"] == 200


class TestTheOtherCallersTreatItTheSameWay:
    """fleet_chat (team rounds) and the batch dispatcher reach a box through
    _post_chat. A background item stopped there comes back as a 503
    lane_preempted: put back, or failed over, never counted against the item
    and never a reason to cool the box down."""

    @staticmethod
    def _preempted(request=None):
        return httpx.Response(503, headers={"Retry-After": "2"}, json=gw.lane_preempted_body())

    async def test_fleet_chat_fails_over_without_a_cooldown(self, monkeypatch):
        async def fake_post_chat(cand, payload, read_timeout=None):
            if cand == "p1":
                return self._preempted()
            return httpx.Response(200, request=httpx.Request("POST", "http://x"), json=CHAT_OK)

        async def fake_resolve(model, **kw):
            return [("p1", "m"), ("p2", "m")]
        monkeypatch.setattr(gw, "_post_chat", fake_post_chat)
        monkeypatch.setattr(gw, "resolve_targets", fake_resolve)
        raw, meta = gw.mint_key("team-key")
        key = gw.db_query("SELECT * FROM api_keys WHERE id=?", (meta["id"],))[0]
        status, body, host, _g = await gw.fleet_chat(
            key, {"model": "m", "messages": []}, "/v1/team-primary")
        assert (status, host) == (200, "p2")
        assert cooling("p1") is False and gw._inflight.get("p1", 0) == 0

    async def test_a_batch_puts_the_item_back_uncounted(self, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "BATCHES_DIR", tmp_path)
        gw.db_exec("DELETE FROM batches")
        real_sleep = asyncio.sleep

        async def fast(t, *a, **kw):
            await real_sleep(min(t, 0.01))
        monkeypatch.setattr(gw.asyncio, "sleep", fast)
        (tmp_path / "9.in.ndjson").write_text(json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}]}) + "\n")
        calls: list[str] = []

        async def _targets(models, no_fallback=False, need_ctx=0, key=None):
            return [{"cand": "p1", "host": "p1", "model": "m", "workers": 1, "tps": 1}]

        async def _post(cand, payload, read_timeout=None):
            calls.append(cand)
            if len(calls) <= 4:                  # more than the 3 attempts a failure gets
                return self._preempted()
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw, "_batch_targets", _targets)
        monkeypatch.setattr(gw, "_post_chat", _post)
        _raw, meta = gw.mint_key("careerops:batch")
        await gw._batch_run(9, ["m"], {"id": meta["id"]})
        out = [json.loads(line) for line in (tmp_path / "9.out.ndjson").read_text().splitlines()]
        assert len(calls) == 5 and [(o["ok"], o["status"]) for o in out] == [(True, 200)]
        assert cooling("p1") is False and gw._inflight.get("p1", 0) == 0
