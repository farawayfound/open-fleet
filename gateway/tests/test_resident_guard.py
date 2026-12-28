"""The resident-only guard: a box that holds one model at a time is offered
only what it is already holding.

apu-box-1 serves Flash-Next out of an EXCLUSIVE llama-swap group (one model
loaded at a time, preloaded, ttl 0) and has a dozen other big models
registered. With the GPU laptops retired (2026-11-21) it outranks every
remaining box for any of them, so a single request for gemma4-31b-qat would
make llama-swap swap Flash-Next out -- the one home of the model the rest of
the fleet depends on -- for a multi-minute reload.

The spec flag `resident_only` (with an allow-list, `cold_ok_models`) takes
such a (box, model) pair out of the routing table when the routing table is
built, so every path that reads it agrees: the proxy and its failover walk,
pick_fallback, the demo and its preload loop, /admin/api/routes and
/admin/api/resolve. These tests build the table the way the hub does
(_refresh_routes over faked peers) from a fixture of today's core.

Run with: cd gateway && python -m pytest tests/test_resident_guard.py -q
"""
from __future__ import annotations

import json
import time

import pytest

import app as gw

FLASH = "qwen3.8-flash-next"
NINE_B = "qwen3.8-9b-distill"
BIG_REGISTERED = ["gemma4-31b-qat", "qwen3.8-27b", "qwopus3.6-35b",
                  "nemotron3-super-120b", "qwen3-vl-30b"]


def core_fleet() -> dict[str, dict]:
    """Today's core as each peer's /admin/api/served-models would report it:
    apu-box-1 with Flash-Next running and five other big models registered,
    blackbox the CPU reserve holding standby copies, the small 9B boxes."""
    return {
        "apu-box-1": {"models": {FLASH, *BIG_REGISTERED}, "running": {FLASH},
                   "fit": "vram", "engine": "llama-swap", "warm": {FLASH},
                   "slots": {FLASH: 2}},
        "blackbox": {"models": {NINE_B, "qwen3.8-27b", "gemma4-31b-qat",
                                "nemotron3.5-lightning-30b", "Hemmingway-1"},
                     "running": set(), "fit": "ram", "engine": "llama-swap"},
        "mac-desktop-1": {"models": {NINE_B}, "running": {NINE_B}, "fit": "unified",
                    "engine": "ollama"},
        "mini-pc-1": {"models": {NINE_B}, "running": {NINE_B}, "fit": "ram",
                   "engine": "ollama"},
        "server-1": {"models": {NINE_B, "nomic-embed-text-v1.5"}, "running": set(),
                     "fit": "ram", "engine": "llama-swap"},
        "cpu-box-1": {"models": {NINE_B}, "running": {NINE_B}, "fit": "ram",
                    "engine": "ollama"},
    }


def peers_of(fleet: dict) -> list[dict]:
    # Port 9 on loopback: nothing listens, so a stray real request fails fast.
    return [{"name": n, "url": "http://127.0.0.1:9", "token": "t"} for n in fleet]


def served(fleet: dict):
    async def _served(p: dict) -> dict:
        b = fleet[p["name"]]
        return {"models": set(b["models"]), "running": set(b["running"]),
                "warm": set(b.get("warm") or set()),
                "capacity": dict(b.get("slots") or {}), "ctx": {},
                "meta": {m: {"fit": b["fit"], "bytes": 20 << 30,
                             "source": {"repo": "example/" + m, "file": m + ".gguf"}}
                         for m in b["models"]},
                "engine": b["engine"], "online": True,
                "leaving": set(b.get("leaving") or set()),
                "canonical": dict(b.get("canonical") or {})}
    return _served


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """A specs.json of the test's own, no local models, no usage history,
    and a routing cache that never leaks into the next test."""
    monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
    monkeypatch.setattr(gw, "PEERS_PATH", tmp_path / "peers.json")
    gw._specs_cache["specs"] = None
    snapshot = dict(gw._routes_cache)

    async def _empty_set():
        return set()

    async def _empty_dict():
        return {}

    monkeypatch.setattr(gw, "served_model_ids", _empty_set)
    monkeypatch.setattr(gw, "upstream_running_ids", _empty_set)
    monkeypatch.setattr(gw, "served_model_ctx", _empty_dict)
    monkeypatch.setattr(gw, "served_model_meta", _empty_dict)
    monkeypatch.setattr(gw, "local_capacity", dict)
    monkeypatch.setattr(gw, "local_warm_ids", set)
    monkeypatch.setattr(gw, "local_alias_map", dict)
    monkeypatch.setattr(gw, "engine_info", lambda: {"kind": "llama-swap"})
    monkeypatch.setattr(gw, "remember_model_ctx", lambda ctx: None)
    monkeypatch.setattr(gw, "measured_tps", lambda mid: {})
    monkeypatch.setattr(gw, "measured_pp", lambda mid: {})
    monkeypatch.setattr(gw, "host_cooling", lambda h: False)
    gw._inflight.clear()
    gw._overflow_demoted.clear()
    yield
    gw._routes_cache.clear()
    gw._routes_cache.update(snapshot)
    gw._specs_cache["specs"] = None
    gw._inflight.clear()
    gw._overflow_demoted.clear()


def write_specs(monkeypatch, override: dict) -> None:
    gw.SPECS_PATH.write_text(json.dumps(override))
    gw._specs_cache["specs"] = None


async def build(monkeypatch, fleet: dict) -> None:
    """The hub's own rebuild, over the faked peers; then freeze it so the
    calls below read exactly this table."""
    monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
    monkeypatch.setattr(gw, "_peer_served", served(fleet))
    gw._routes_cache["t"] = 0.0
    await gw._refresh_routes()

    async def _frozen(force: bool = False):
        return gw._routes_cache["map"]
    monkeypatch.setattr(gw, "model_routes", _frozen)


async def hosts_for(model: str) -> list[str]:
    return [c or gw.HOST_NAME for c, _ in await gw.resolve_targets(model)]


pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

class TestTheGuard:
    async def test_it_is_on_for_ai_max_by_default_and_nowhere_else(self):
        on, allow = gw.resident_only_policy("apu-box-1")
        assert on is True and allow == {FLASH}
        for box in ("blackbox", "mac-desktop-1", "mini-pc-1", "server-1", "cpu-box-1",
                    "hub", "npu-box-1", "some-unlisted-box"):
            assert gw.resident_only_policy(box) == (False, frozenset()), box

    async def test_a_resident_model_routes_to_the_guarded_box_as_before(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        assert (await hosts_for(FLASH))[0] == "apu-box-1"

    async def test_a_registered_but_not_running_model_skips_it_for_the_next_box(
            self, monkeypatch):
        await build(monkeypatch, core_fleet())
        assert await hosts_for("gemma4-31b-qat") == ["blackbox"]
        assert await hosts_for("qwen3.8-27b") == ["blackbox"]
        assert "apu-box-1" not in gw._routes_cache["cands"].get("gemma4-31b-qat", [])

    async def test_a_model_only_the_guarded_box_has_is_served_by_nobody(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        assert await hosts_for("qwen3-vl-30b") == []
        assert "qwen3-vl-30b" not in gw._routes_cache["map"]
        listed = {m["id"] for m in await gw.fleet_model_list()}
        assert "qwen3-vl-30b" not in listed and FLASH in listed

    async def test_an_allow_listed_model_may_cold_load_after_an_engine_restart(
            self, monkeypatch):
        """The engine restarted and reports nothing running yet. Flash-Next
        must still route home (that request is what brings it back); nothing
        else may slip in while the running set is empty."""
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = set()
        await build(monkeypatch, fleet)
        assert (await hosts_for(FLASH))[0] == "apu-box-1"
        assert "apu-box-1" not in await hosts_for("gemma4-31b-qat")

    async def test_mid_swap_the_model_loading_is_routable_and_flash_next_can_come_back(
            self, monkeypatch):
        """An operator loaded gemma from apu-box-1's own Models tab: /running
        lists it (starting or ready) and Flash-Next is gone. Requests for
        gemma may follow it there; Flash-Next is still allowed home; the
        other registered models are still held back."""
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = {"gemma4-31b-qat"}
        await build(monkeypatch, fleet)
        assert (await hosts_for("gemma4-31b-qat"))[0] == "apu-box-1"
        assert (await hosts_for(FLASH))[0] == "apu-box-1"
        assert "apu-box-1" not in await hosts_for("qwen3.8-27b")

    async def test_an_alias_counts_as_resident_through_its_canonical_id(self, monkeypatch):
        fleet = core_fleet()
        fleet["apu-box-1"]["models"].add("fast-big")
        fleet["apu-box-1"]["canonical"] = {"fast-big": FLASH}
        await build(monkeypatch, fleet)
        assert "apu-box-1" in gw._routes_cache["cands"]["fast-big"]

    async def test_a_guarded_box_is_never_the_routing_maps_first_seen(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        assert gw._routes_cache["map"]["gemma4-31b-qat"] == "blackbox"


# ---------------------------------------------------------------------------
# off means exactly as before
# ---------------------------------------------------------------------------

class TestOffIsUnchanged:
    @staticmethod
    async def _table(monkeypatch, fleet: dict) -> dict:
        await build(monkeypatch, fleet)
        out = {"map": dict(gw._routes_cache["map"]),
               "cands": {m: list(h) for m, h in gw._routes_cache["cands"].items()},
               "targets": {}}
        for m in sorted(gw._routes_cache["cands"]):
            out["targets"][m] = await gw.resolve_targets(m, prompt_tokens=2000)
        return out

    async def test_flag_off_equals_the_table_built_with_no_guard_at_all(self, monkeypatch):
        """The before/after pin: apu-box-1 with the flag switched off in
        specs.json builds exactly the table the gateway built before the
        guard existed (the guard step replaced by a no-op)."""
        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        after = await self._table(monkeypatch, core_fleet())
        assert gw._routes_cache["guarded"] == {}
        monkeypatch.setattr(gw, "_apply_resident_guard", lambda *a: {})
        before = await self._table(monkeypatch, core_fleet())
        assert after == before
        # And the change it would otherwise make is real in this fixture.
        assert after["targets"]["gemma4-31b-qat"][0][0] == "apu-box-1"

    async def test_a_fleet_with_no_opted_in_box_is_untouched(self, monkeypatch):
        fleet = core_fleet()
        fleet["big-box"] = fleet.pop("apu-box-1")   # same box, not opted in
        after = await self._table(monkeypatch, fleet)
        monkeypatch.setattr(gw, "_apply_resident_guard", lambda *a: {})
        before = await self._table(monkeypatch, fleet)
        assert after == before
        assert gw.resident_guard_report() == []

    async def test_a_non_boolean_override_never_turns_it_on(self, monkeypatch):
        write_specs(monkeypatch, {"mac-desktop-1": {"resident_only": "yes"}})
        assert gw.resident_only_policy("mac-desktop-1")[0] is False


class TestSpecsJsonOverride:
    async def test_specs_json_turns_it_off_for_ai_max(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        await build(monkeypatch, core_fleet())
        assert (await hosts_for("gemma4-31b-qat"))[0] == "apu-box-1"

    async def test_specs_json_turns_it_on_for_another_box(self, monkeypatch):
        fleet = core_fleet()
        fleet["mac-desktop-1"]["models"].add("qwen3.5-4b")
        write_specs(monkeypatch, {"mac-desktop-1": {"resident_only": True,
                                              "cold_ok_models": []}})
        await build(monkeypatch, fleet)
        assert "mac-desktop-1" in await hosts_for(NINE_B)            # running there
        assert await hosts_for("qwen3.5-4b") == []              # not running

    async def test_the_allow_list_is_overridable(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"cold_ok_models": [FLASH, "qwen3-vl-30b"]}})
        await build(monkeypatch, core_fleet())
        assert await hosts_for("qwen3-vl-30b") == ["apu-box-1"]

    async def test_the_configurations_tab_shows_it(self, monkeypatch):
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(core_fleet()))
        hosts = gw._fleet_config_state()["hosts"]
        assert hosts["apu-box-1"]["resident_only"] is True
        assert hosts["apu-box-1"]["cold_ok_models"] == [FLASH]
        assert hosts["blackbox"]["resident_only"] is False


# ---------------------------------------------------------------------------
# every path that picks a box honours it
# ---------------------------------------------------------------------------

class TestEveryPath:
    async def test_pick_fallback_sees_a_guarded_only_home_as_unreachable(self, monkeypatch):
        """gemma4-26b-a4b (fleet ids gemma-4-26b / gemma4:26b) registered only
        on apu-box-1, which is mid-restart with nothing running; qwen3.6-35b-a3b
        resident on mac-desktop-1 (a small box, so not a "well" home). Without the
        guard the gemma row is "online" and, no substitute being resident
        well, the caller is sent on to apu-box-1's cold load; with it the row has
        no home at all and the substitute serves."""
        fleet = {k: v for k, v in core_fleet().items() if k != "blackbox"}
        fleet["apu-box-1"]["models"] = {"gemma-4-26b", "gemma4:26b"}
        fleet["apu-box-1"]["running"] = set()
        fleet["mac-desktop-1"]["models"].add("qwen3.6-35b")
        fleet["mac-desktop-1"]["running"].add("qwen3.6-35b")
        cat = gw.public_catalogue(force=True)["by_public"]
        req = cat["gemma4-26b-a4b"]
        settings = dict(gw.get_public_settings(), fallback_when="not_resident",
                        substitute_when_busy=True)

        await build(monkeypatch, fleet)
        sub = await gw.pick_fallback(req, "primary", settings)
        assert sub is not None and sub["public_id"] == "qwen3.6-35b-a3b"
        assert [c for c, _ in await gw.resolve_targets(sub["public_id"])] == ["mac-desktop-1"]

        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        await build(monkeypatch, fleet)
        assert await gw.pick_fallback(req, "primary", settings) is None

    async def test_the_demo_cannot_prefer_its_way_onto_a_guarded_box(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        targets = await gw.resolve_targets("gemma4-31b-qat")
        policy = gw.demo_host_policy(targets, {"demo_prefer_hosts": ["apu-box-1"],
                                               "demo_exclude_hosts": []})
        assert [c for c, _ in policy] == ["blackbox"]

    async def test_the_demo_preload_loop_does_not_warm_it_there(self, monkeypatch):
        fleet = core_fleet()
        fleet["apu-box-1"]["warm"] = set()   # even a box declaring no job of its own
        settings = {"preload_featured": True, "demo_enabled": True,
                    "demo_model": "gemma4-31b-qat",
                    "demo_prefer_hosts": ["apu-box-1", "blackbox"]}
        monkeypatch.setattr(gw, "get_public_settings", lambda: settings)
        monkeypatch.setattr(gw, "featured_public_id", lambda s=None: None)
        monkeypatch.setattr(gw, "eclipsed_hosts", lambda: set())
        gw._host_last_used.clear()
        gw._preload_state.clear()

        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        await build(monkeypatch, fleet)
        assert "apu-box-1" in {p["host"] for p in gw.preload_plan()}

        gw._preload_state.clear()
        write_specs(monkeypatch, {})
        await build(monkeypatch, fleet)
        assert "apu-box-1" not in {p["host"] for p in gw.preload_plan()}

    async def test_the_warm_up_planner_will_not_register_a_model_onto_it(self, monkeypatch):
        """_warm_better_host looks for a box that does NOT serve a model yet
        to download and register it on. apu-box-1 not serving it is exactly the
        state the guard produces, so it must not read as an invitation."""
        fleet = core_fleet()
        fleet["apu-box-1"]["models"] = {FLASH}
        await build(monkeypatch, fleet)
        monkeypatch.setattr(gw, "eclipsed_hosts", lambda: set())
        better = gw._warm_better_host(4, ["Hemmingway-1"], "primary", set())
        assert better is None or better["host"] != "apu-box-1"
        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        await build(monkeypatch, fleet)
        better = gw._warm_better_host(4, ["Hemmingway-1"], "primary", set())
        assert better is not None and better["host"] == "apu-box-1"

    async def test_name_diagnostics_still_see_the_guarded_box(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        assert "apu-box-1" in gw._cands_by_name()["gemma4-31b-qat"]
        assert "apu-box-1" not in gw._routes_cache["cands"]["gemma4-31b-qat"]

    async def test_a_hand_built_table_reports_nothing_guarded(self, monkeypatch):
        """A caller (or a test) that sets `cands` itself never inherits a
        stale guard report from the last real rebuild."""
        await build(monkeypatch, core_fleet())
        assert gw.resident_guard_report() != []
        gw._routes_cache["cands"] = {"m": ["x"]}
        assert gw.resident_guard_report() == []
        assert gw._cands_by_name() == {"m": ["x"]}


# ---------------------------------------------------------------------------
# what the planning routes and the proxy say
# ---------------------------------------------------------------------------

class TestReported:
    def _sync_build(self, monkeypatch, fleet):
        """For the TestClient tests: the routes rebuild the table themselves
        (force=True), so the fakes stay in place rather than a frozen copy."""
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served(fleet))
        gw._routes_cache["t"] = 0.0

    def test_resolve_names_the_guarded_box_and_why(self, client, admin_headers, monkeypatch):
        self._sync_build(monkeypatch, core_fleet())
        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": "gemma4-31b-qat"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert [t["host"] for t in body["targets"]] == ["blackbox"]
        assert body["served"] is True
        assert [(g["host"], g["model"]) for g in body["guarded"]] == [
            ("apu-box-1", "gemma4-31b-qat")]
        assert "resident_only" in body["guarded"][0]["reason"]
        # Existing row fields unchanged.
        assert {"resident", "saturated", "cooling", "reserved", "tier", "rank",
                "fit", "est_s", "loaded_est_s", "demoted", "stalls"} <= set(body["targets"][0])

    def test_resolve_for_a_model_with_no_other_home_is_unserved(
            self, client, admin_headers, monkeypatch):
        self._sync_build(monkeypatch, core_fleet())
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": "qwen3-vl-30b"}).json()
        assert body["served"] is False and body["targets"] == []
        assert body["guarded"][0]["host"] == "apu-box-1"

    def test_resolve_for_the_resident_model_reports_nothing_guarded(
            self, client, admin_headers, monkeypatch):
        self._sync_build(monkeypatch, core_fleet())
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH}).json()
        assert body["targets"][0]["host"] == "apu-box-1"
        assert body["guarded"] == []

    def test_routes_lists_what_is_held_back(self, client, admin_headers, monkeypatch):
        self._sync_build(monkeypatch, core_fleet())
        body = client.get("/admin/api/routes", headers=admin_headers).json()
        held = {(g["host"], g["model"]) for g in body["resident_guard"]}
        assert held == {("apu-box-1", m) for m in BIG_REGISTERED}
        assert {"self", "models", "alias_conflicts", "split_models"} <= set(body)
        hosts = {m["model"]: m["host"] for m in body["models"]}
        assert hosts[FLASH] == "apu-box-1" and hosts["gemma4-31b-qat"] == "blackbox"

    def test_a_request_whose_only_home_is_guarded_is_a_404_not_a_hang(
            self, client, monkeypatch):
        self._sync_build(monkeypatch, core_fleet())
        raw, _meta = gw.mint_key("resident-guard")
        started = time.time()
        r = client.post("/v1/chat/completions",
                        headers={"Authorization": "Bearer " + raw,
                                 "X-Fleet-No-Fallback": "1"},
                        json={"model": "qwen3-vl-30b",
                              "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 404, r.text
        assert "no host in the fleet serves model 'qwen3-vl-30b'" in r.json()["error"]["message"]
        assert time.time() - started < 10


# ---------------------------------------------------------------------------
# review findings (2026-11-22): a malformed allow-list, roles, the swap window
# ---------------------------------------------------------------------------

_REAL_UPSTREAM_RUNNING_IDS = gw.upstream_running_ids  # before _isolate's fake


class TestMalformedAllowList:
    """specs.json is hand-edited. A `cold_ok_models` that is not a list of
    names used to raise TypeError inside every routing rebuild (and in the
    Configurations tab): the table froze, or on a fresh hub never existed."""

    @pytest.mark.parametrize("bad", [True, 5, 1.5, {"qwen3.8-flash-next": 1}, None])
    async def test_it_reads_as_an_empty_allow_list_and_the_box_stays_guarded(
            self, monkeypatch, bad):
        write_specs(monkeypatch, {"apu-box-1": {"cold_ok_models": bad}})
        assert gw.resident_only_policy("apu-box-1") == (True, frozenset())
        await build(monkeypatch, core_fleet())          # must not raise
        assert (await hosts_for(FLASH))[0] == "apu-box-1"  # resident: still routed
        assert "apu-box-1" not in await hosts_for("gemma4-31b-qat")
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(core_fleet()))
        hosts = gw._fleet_config_state()["hosts"]       # must not raise
        assert hosts["apu-box-1"]["resident_only"] is True
        assert hosts["apu-box-1"]["cold_ok_models"] == []

    async def test_with_an_empty_allow_list_nothing_cold_loads_there(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"cold_ok_models": 5}})
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = set()
        await build(monkeypatch, fleet)
        assert "apu-box-1" not in await hosts_for(FLASH)

    async def test_non_string_members_are_dropped_not_fatal(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"cold_ok_models": [FLASH, 3, None, " "]}})
        assert gw.resident_only_policy("apu-box-1") == (True, frozenset({FLASH}))


class TestRolesAreExplained:
    """A role is answered with each box's best ladder member, so the guard
    changes a role's targets while the role's name is never in the table."""

    async def test_the_report_for_a_role_names_its_guarded_members(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        vision = {(g["host"], g["model"]) for g in gw.resident_guard_report("vision")}
        assert vision == {("apu-box-1", "qwen3-vl-30b"), ("apu-box-1", "qwen3.8-27b"),
                          ("apu-box-1", "gemma4-31b-qat")}
        deep = {(g["host"], g["model"]) for g in gw.resident_guard_report("deep")}
        assert ("apu-box-1", "nemotron3-super-120b") in deep
        # ...and a role whose members the guard did not touch reports nothing.
        assert gw.resident_guard_report("small") == []

    def test_resolve_for_a_role_carries_it(self, client, admin_headers, monkeypatch):
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(core_fleet()))
        monkeypatch.setattr(gw, "_peer_served", served(core_fleet()))
        gw._routes_cache["t"] = 0.0
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": "vision"}).json()
        assert "apu-box-1" not in [t["host"] for t in body["targets"]]
        assert {g["model"] for g in body["guarded"] if g["host"] == "apu-box-1"} == {
            "qwen3-vl-30b", "qwen3.8-27b", "gemma4-31b-qat"}


class TestTheSwapWindow:
    """An operator loaded gemma on apu-box-1 by hand; then a routed Flash-Next
    request (allow-listed) evicts it. Until the table catches up, gemma must
    not stay offered there, or each request for it swaps Flash-Next out again
    and the two thrash."""

    @staticmethod
    def _operator_loaded_gemma() -> dict:
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = {"gemma4-31b-qat"}
        return fleet

    async def test_a_model_llama_swap_is_stopping_is_not_resident(self, monkeypatch):
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = {FLASH, "gemma4-31b-qat"}
        fleet["apu-box-1"]["leaving"] = {"gemma4-31b-qat"}
        await build(monkeypatch, fleet)
        assert "apu-box-1" not in await hosts_for("gemma4-31b-qat")
        assert (await hosts_for(FLASH))[0] == "apu-box-1"
        # Everything else that reads `running` sees it exactly as before.
        assert "gemma4-31b-qat" in gw._routes_cache["running"]["apu-box-1"]

    async def test_leaving_means_nothing_for_a_box_without_the_flag(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = {FLASH, "gemma4-31b-qat"}
        fleet["apu-box-1"]["leaving"] = {"gemma4-31b-qat"}
        await build(monkeypatch, fleet)
        assert (await hosts_for("gemma4-31b-qat"))[0] == "apu-box-1"

    async def test_a_cold_route_of_the_allow_listed_model_re_guards_at_once(
            self, monkeypatch):
        await build(monkeypatch, self._operator_loaded_gemma())
        assert (await hosts_for("gemma4-31b-qat"))[0] == "apu-box-1"
        gw.note_resident_cold_route("apu-box-1", FLASH)
        assert await hosts_for("gemma4-31b-qat") == ["blackbox"]
        assert (await hosts_for(FLASH))[0] == "apu-box-1"
        held = {(g["host"], g["model"]) for g in gw.resident_guard_report()}
        assert ("apu-box-1", "gemma4-31b-qat") in held
        # The next rebuild replaces the guess with what the box reports.
        fleet = core_fleet()
        fleet["apu-box-1"]["running"] = {FLASH}
        await build(monkeypatch, fleet)
        assert await hosts_for("gemma4-31b-qat") == ["blackbox"]

    async def test_the_note_is_a_no_op_where_it_has_nothing_to_do(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        before = {m: list(h) for m, h in gw._routes_cache["cands"].items()}
        gw.note_resident_cold_route("apu-box-1", FLASH)       # already resident
        gw.note_resident_cold_route("blackbox", "qwen3.8-27b")  # not opted in
        gw.note_resident_cold_route("", FLASH)             # this box itself
        assert gw._routes_cache["cands"] == before
        gw._routes_cache["cands"] = {"m": ["apu-box-1"]}      # hand-built table
        gw.note_resident_cold_route("apu-box-1", "m")
        assert gw._routes_cache["cands"] == {"m": ["apu-box-1"]}

    def test_the_proxy_takes_the_note(self, client, monkeypatch):
        """Through /v1: the Flash-Next request is sent to apu-box-1 cold (here
        it fails to connect -- nothing listens -- which does not matter: the
        eviction is decided when the request is sent)."""
        fleet = self._operator_loaded_gemma()
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served(fleet))

        async def _pk(name):
            return "peer-key"
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        gw._routes_cache["t"] = 0.0
        raw, _meta = gw.mint_key("resident-guard-note")
        client.post("/v1/chat/completions",
                    headers={"Authorization": "Bearer " + raw,
                             "X-Fleet-No-Fallback": "1"},
                    json={"model": FLASH,
                          "messages": [{"role": "user", "content": "hi"}]})
        assert "apu-box-1" not in gw._routes_cache["cands"].get("gemma4-31b-qat", [])


class TestThePeerReportsLeaving:
    """The box's half: /running states, and a fresh read on a box that has
    the flag itself (the hub judges it by this answer)."""

    class _FakeUpstream:
        def __init__(self, running: list[dict]):
            self.running = running
            self.calls: list[str] = []

        async def get(self, path, **kw):
            self.calls.append(path)
            outer = self

            class R:
                status_code = 200 if path == "/running" else 404

                def json(self):
                    return {"running": outer.running}
            return R()

    @pytest.fixture
    def upstream(self, monkeypatch):
        snap = dict(gw._running_cache)
        fake = self._FakeUpstream([{"model": FLASH, "state": "ready"},
                                   {"model": "gemma4-31b-qat", "state": "stopping"}])
        monkeypatch.setattr(gw, "client", fake)
        monkeypatch.setattr(gw, "upstream_running_ids", _REAL_UPSTREAM_RUNNING_IDS)
        gw._running_cache["t"] = 0.0
        yield fake
        gw._running_cache.clear()
        gw._running_cache.update(snap)

    async def test_running_still_lists_both_and_leaving_names_the_stopping_one(
            self, upstream):
        ids = await gw.upstream_running_ids()
        assert ids == {FLASH, "gemma4-31b-qat"}   # unchanged for every reader
        assert gw._running_cache["leaving"] == {"gemma4-31b-qat"}

    def test_served_models_reports_it_and_reads_fresh_on_a_guarded_box(
            self, client, admin_headers, monkeypatch, upstream):
        async def _no_alias():
            return {}
        monkeypatch.setattr(gw, "upstream_alias_pairs", _no_alias)
        write_specs(monkeypatch, {gw.HOST_NAME: {"resident_only": True}})
        # A cached answer from a moment ago that still had gemma ready.
        gw._running_cache.update(t=time.time(), ids={"gemma4-31b-qat"}, leaving=set())
        body = client.get("/admin/api/served-models", headers=admin_headers).json()
        assert upstream.calls.count("/running") == 1
        assert body["running"] == sorted([FLASH, "gemma4-31b-qat"])
        assert body["leaving"] == ["gemma4-31b-qat"]

    def test_a_box_without_the_flag_keeps_its_15_s_cache(
            self, client, admin_headers, monkeypatch, upstream):
        async def _no_alias():
            return {}
        monkeypatch.setattr(gw, "upstream_alias_pairs", _no_alias)
        gw._running_cache.update(t=time.time(), ids={"gemma4-31b-qat"}, leaving=set())
        body = client.get("/admin/api/served-models", headers=admin_headers).json()
        assert upstream.calls == []
        assert body["running"] == ["gemma4-31b-qat"] and body["leaving"] == []


class TestThePublicTab:
    async def test_the_catalogue_row_says_what_is_held_back(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        row = {"fleet_ids": json.dumps(["gemma4-31b-qat", FLASH])}
        live = await gw._fleet_live_for_row(row)
        assert live["gemma4-31b-qat"]["hosts"] == ["blackbox"]
        assert [g["host"] for g in live["gemma4-31b-qat"]["guarded"]] == ["apu-box-1"]
        assert live[FLASH]["guarded"] == []
        assert set(live[FLASH]) == {"hosts", "resident", "n_ctx", "guarded"}
