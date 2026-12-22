"""The 27B on apu-box-1, on demand, for fleet keys only (user, 2026-11-22).

apu-box-1 is resident-only (test_resident_guard.py): the hub offers it only the
model it is holding -- Flash-Next -- plus its `cold_ok_models`. Its spec now
carries a second list, `fleet_key_cold_ok_models: [qwen3.8-27b]`: a request
made with a FLEET KEY (a bearer key with a live Fleet Pass / public_keys row,
public_key_for()) may cold-load the 27B there, swapping Flash-Next out until
the next Flash-Next request swaps it back. Nobody else may cause that swap:
not an agent key, not a downstream-app lane key, not an admin preview, not the
tour demo. Once the 27B IS resident, the box is offered for it to everyone,
like any resident model.

The fixture is the core after the deploy runbook: the small boxes' 27B
copies withdrawn, so apu-box-1 is the 27B's one home.

Run with: cd gateway && python -m pytest tests/test_fleet_key_cold.py -q
"""
from __future__ import annotations

import json

import pytest

import app as gw
from test_resident_guard import (  # noqa: F401 -- _isolate is an autouse fixture
    FLASH, NINE_B, _isolate, build, peers_of, served, write_specs)

TWENTY_SEVEN = "qwen3.8-27b"

pytestmark = pytest.mark.asyncio


def withdrawn_core() -> dict[str, dict]:
    """apu-box-1 holding Flash-Next with the 27B (and a few others) registered;
    blackbox and server-1 narrowed to the 9B and the embedder."""
    return {
        "apu-box-1": {"models": {FLASH, TWENTY_SEVEN, "gemma4-31b-qat", "qwen3-vl-30b"},
                   "running": {FLASH}, "fit": "vram", "engine": "llama-swap",
                   "warm": {FLASH}, "slots": {FLASH: 2}},
        "blackbox": {"models": {NINE_B, "nomic-embed-text-v1.5"}, "running": set(),
                     "fit": "ram", "engine": "llama-swap"},
        "mac-desktop-1": {"models": {NINE_B}, "running": {NINE_B}, "fit": "unified",
                    "engine": "ollama"},
        "server-1": {"models": {NINE_B, "nomic-embed-text-v1.5"}, "running": set(),
                     "fit": "ram", "engine": "llama-swap"},
        "cpu-box-1": {"models": {NINE_B}, "running": {NINE_B}, "fit": "ram",
                    "engine": "ollama"},
    }


def link_public(key_id: int, status: str = "issued") -> None:
    """The public_keys row that makes a bearer key a Fleet Pass key."""
    gw.db_exec(
        "INSERT INTO public_keys(created_at,email,domain,company,source,kind,"
        "models,ctx,key_id,status) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (gw.now(), "jane@example.com", "example.com", "", "manual", "single",
         json.dumps({"model": TWENTY_SEVEN}), 32768, key_id, status))
    gw._public_key_cache.pop(key_id, None)


def fleet_key() -> tuple[str, int]:
    raw, meta = gw.mint_key("fleet-pass-jane")
    link_public(int(meta["id"]))
    return raw, int(meta["id"])


async def hosts_for(model: str, *, as_fleet_key: bool = False) -> list[str]:
    token = gw._FLEET_KEY_ROUTING.set(as_fleet_key)
    try:
        return [c or gw.HOST_NAME for c, _ in await gw.resolve_targets(model)]
    finally:
        gw._FLEET_KEY_ROUTING.reset(token)


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

class TestTheRule:
    async def test_shipped_on_ai_max_only_and_only_the_27b(self):
        assert gw.fleet_key_cold_policy("apu-box-1") == {TWENTY_SEVEN}
        for box in ("blackbox", "mac-desktop-1", "mini-pc-1", "server-1", "cpu-box-1",
                    "hub", "npu-box-1", "gpu-desktop-1", "some-unlisted-box"):
            assert gw.fleet_key_cold_policy(box) == frozenset(), box

    async def test_a_fleet_key_is_routed_to_ai_max_cold(self, monkeypatch):
        await build(monkeypatch, withdrawn_core())
        assert await hosts_for(TWENTY_SEVEN, as_fleet_key=True) == ["apu-box-1"]

    async def test_any_other_caller_finds_no_box(self, monkeypatch):
        await build(monkeypatch, withdrawn_core())
        assert await hosts_for(TWENTY_SEVEN) == []
        assert TWENTY_SEVEN not in gw._routes_cache["cands"]
        listed = {m["id"] for m in await gw.fleet_model_list()}
        assert TWENTY_SEVEN not in listed

    async def test_only_the_listed_model_and_only_the_guarded_box(self, monkeypatch):
        """A fleet key gains the 27B on apu-box-1 and nothing else: the other
        models apu-box-1 holds back stay held back for it too."""
        await build(monkeypatch, withdrawn_core())
        for m in ("gemma4-31b-qat", "qwen3-vl-30b"):
            assert await hosts_for(m, as_fleet_key=True) == [], m
        assert (await hosts_for(FLASH, as_fleet_key=True))[0] == "apu-box-1"
        assert "apu-box-1" not in await hosts_for(NINE_B, as_fleet_key=True)

    async def test_once_resident_everyone_routes_there_normally(self, monkeypatch):
        fleet = withdrawn_core()
        fleet["apu-box-1"]["running"] = {TWENTY_SEVEN}
        await build(monkeypatch, fleet)
        assert await hosts_for(TWENTY_SEVEN) == ["apu-box-1"]
        assert await hosts_for(TWENTY_SEVEN, as_fleet_key=True) == ["apu-box-1"]
        # ... and Flash-Next can still come home (cold_ok_models).
        assert (await hosts_for(FLASH))[0] == "apu-box-1"

    async def test_with_another_home_the_fleet_key_may_still_pick_ai_max(self, monkeypatch):
        """Before the small boxes' copies are withdrawn: everyone else gets
        blackbox's CPU copy; a fleet key also sees apu-box-1, and the scorer
        ranks the GPU box first."""
        fleet = withdrawn_core()
        fleet["blackbox"]["models"].add(TWENTY_SEVEN)
        await build(monkeypatch, fleet)
        assert await hosts_for(TWENTY_SEVEN) == ["blackbox"]
        assert set(await hosts_for(TWENTY_SEVEN, as_fleet_key=True)) == {"apu-box-1", "blackbox"}

    async def test_the_cold_route_keeps_flash_next_able_to_swap_back(self, monkeypatch):
        await build(monkeypatch, withdrawn_core())
        gw.note_resident_cold_route("apu-box-1", TWENTY_SEVEN)
        assert (await hosts_for(FLASH))[0] == "apu-box-1"
        assert await hosts_for(TWENTY_SEVEN) == []            # still nobody else's
        assert await hosts_for(TWENTY_SEVEN, as_fleet_key=True) == ["apu-box-1"]

    async def test_nothing_happens_while_ai_max_does_not_serve_the_27b(self, monkeypatch):
        """Its registry record is disabled by hand until the runbook enables
        it: a box that does not serve a model is never a candidate."""
        fleet = withdrawn_core()
        fleet["apu-box-1"]["models"].discard(TWENTY_SEVEN)
        await build(monkeypatch, fleet)
        assert await hosts_for(TWENTY_SEVEN, as_fleet_key=True) == []


# ---------------------------------------------------------------------------
# off means exactly the merged commit
# ---------------------------------------------------------------------------

class TestOffIsUnchanged:
    @staticmethod
    async def _targets(monkeypatch, fleet: dict, as_fleet_key: bool) -> dict:
        await build(monkeypatch, fleet)
        names = sorted(set(gw._routes_cache["cands"]) | {TWENTY_SEVEN, "gemma4-31b-qat"})
        token = gw._FLEET_KEY_ROUTING.set(as_fleet_key)
        try:
            return {m: await gw.resolve_targets(m, prompt_tokens=2000) for m in names}
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)

    async def test_non_fleet_routing_is_the_merged_commits_exactly(self, monkeypatch):
        """The before/after pin: with the request-path accessor replaced by
        the merged commit's plain read of `cands`, every non-fleet route is
        identical -- the change exists only for a fleet key."""
        fleet = withdrawn_core()
        fleet["blackbox"]["models"].add(TWENTY_SEVEN)
        after = await self._targets(monkeypatch, fleet, False)
        monkeypatch.setattr(gw, "_route_cands", lambda: gw._routes_cache.get("cands", {}))
        before = await self._targets(monkeypatch, fleet, False)
        assert after == before
        assert after[TWENTY_SEVEN] == [("blackbox", TWENTY_SEVEN)]

    async def test_list_absent_a_fleet_key_routes_like_everyone(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"fleet_key_cold_ok_models": []}})
        fleet_view = await self._targets(monkeypatch, withdrawn_core(), True)
        plain = await self._targets(monkeypatch, withdrawn_core(), False)
        assert fleet_view == plain
        assert fleet_view[TWENTY_SEVEN] == []

    async def test_box_not_resident_only_the_list_means_nothing(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"resident_only": False}})
        assert gw.fleet_key_cold_policy("apu-box-1") == frozenset()
        fleet_view = await self._targets(monkeypatch, withdrawn_core(), True)
        plain = await self._targets(monkeypatch, withdrawn_core(), False)
        assert fleet_view == plain
        assert plain[TWENTY_SEVEN][0][0] == "apu-box-1"          # unguarded: everyone

    async def test_another_box_opting_into_only_the_list_is_not_guarded(self, monkeypatch):
        write_specs(monkeypatch, {"mac-desktop-1": {"fleet_key_cold_ok_models": [TWENTY_SEVEN]}})
        assert gw.resident_only_policy("mac-desktop-1") == (False, frozenset())
        assert gw.fleet_key_cold_policy("mac-desktop-1") == frozenset()


class TestMalformedList:
    @pytest.mark.parametrize("raw", [5, {"x": 1}, None, True, 3.5, [None, 3, {}]])
    async def test_never_raises_and_never_widens(self, monkeypatch, raw):
        write_specs(monkeypatch, {"apu-box-1": {"fleet_key_cold_ok_models": raw}})
        assert gw.fleet_key_cold_policy("apu-box-1") == frozenset()
        await build(monkeypatch, withdrawn_core())
        for m in (TWENTY_SEVEN, "gemma4-31b-qat", "qwen3-vl-30b"):
            assert await hosts_for(m, as_fleet_key=True) == [], (raw, m)

    async def test_a_bare_string_and_padding_name_exactly_that_model(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"fleet_key_cold_ok_models": " gemma4-31b-qat "}})
        await build(monkeypatch, withdrawn_core())
        assert await hosts_for("gemma4-31b-qat", as_fleet_key=True) == ["apu-box-1"]
        assert await hosts_for(TWENTY_SEVEN, as_fleet_key=True) == []

    async def test_a_spec_sheet_that_throws_reads_as_empty(self, monkeypatch):
        def boom():
            raise RuntimeError("specs.json unreadable")
        monkeypatch.setattr(gw, "load_specs", boom)
        assert gw.fleet_key_cold_policy("apu-box-1") == frozenset()


# ---------------------------------------------------------------------------
# every path agrees
# ---------------------------------------------------------------------------

class TestEveryPath:
    async def test_pick_fallback_sees_the_row_online_only_for_a_fleet_key(self, monkeypatch):
        await build(monkeypatch, withdrawn_core())
        fids = gw._row_fleet_ids(gw.public_catalogue(force=True)["by_public"][TWENTY_SEVEN])
        assert gw._catalogue_row_online(fids) is False
        token = gw._FLEET_KEY_ROUTING.set(True)
        try:
            assert gw._catalogue_row_online(fids) is True
            assert gw._catalogue_row_resident(fids) is False      # cold, not resident
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)

    async def test_the_demo_is_never_a_fleet_key(self, monkeypatch):
        """The demo's candidates are resolved in no fleet-key context, and its
        own entry point resets the flag (public_demo)."""
        await build(monkeypatch, withdrawn_core())
        settings = {"demo_model": TWENTY_SEVEN, "demo_prefer_hosts": ["apu-box-1"],
                    "demo_exclude_hosts": []}
        assert await gw.demo_candidates(settings) == []
        src = open(gw.__file__, encoding="utf-8").read()
        i = src.index("async def public_demo(request: Request):")
        assert "_FLEET_KEY_ROUTING.set(False)" in src[i:i + 400]

    async def test_a_role_never_causes_the_cold_load(self, monkeypatch):
        """A role is the fleet picking a model for the caller; the swap is
        only for a request that NAMED the 27B. So a role whose ladder holds the
        27B is played on apu-box-1 by nobody while it is cold, fleet key or not,
        and by everyone once it is resident."""
        await build(monkeypatch, withdrawn_core())
        roles = {"bigdense": (TWENTY_SEVEN,)}
        monkeypatch.setattr(gw, "fleet_roles", lambda: roles)
        assert gw.role_pairs("bigdense") == []
        token = gw._FLEET_KEY_ROUTING.set(True)
        try:
            assert gw.role_pairs("bigdense") == []
            assert [c or gw.HOST_NAME for c, _ in await gw.resolve_targets("bigdense")] == []
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)
        fleet = withdrawn_core()
        fleet["apu-box-1"]["running"] = {TWENTY_SEVEN}
        await build(monkeypatch, fleet)
        assert gw.role_pairs("bigdense") == [("apu-box-1", TWENTY_SEVEN)]


# ---------------------------------------------------------------------------
# through the proxy and the planning routes
# ---------------------------------------------------------------------------

class TestThroughTheHub:
    @pytest.fixture(autouse=True)
    def _no_cooldown_left_behind(self):
        """A request sent to apu-box-1 here fails to connect (nothing listens) and
        the proxy puts apu-box-1 on a cooldown and a stall streak: process-wide
        state that would re-rank every scorer test collected after this file."""
        saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
        yield
        gw._host_cooldown.clear()
        gw._host_cooldown.update(saved[0])
        gw._stall_streak.clear()
        gw._stall_streak.update(saved[1])

    @staticmethod
    def _sync_build(monkeypatch, fleet: dict) -> list[str]:
        """The TestClient routes rebuild the table themselves. Returns the
        list of boxes the proxy asked for a peer key -- the box it is about to
        send the request to (nothing listens, so each attempt fails fast)."""
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(fleet))
        monkeypatch.setattr(gw, "_peer_served", served(fleet))
        gw._routes_cache["t"] = 0.0
        asked: list[str] = []

        async def _pk(name):
            asked.append(name)
            return "peer-key"
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        return asked

    @staticmethod
    def _chat(client, raw: str, model: str = TWENTY_SEVEN):
        return client.post("/v1/chat/completions",
                           headers={"Authorization": "Bearer " + raw,
                                    "X-Fleet-No-Fallback": "1"},
                           json={"model": model,
                                 "messages": [{"role": "user", "content": "hi"}]})

    def test_a_fleet_keys_request_is_sent_to_ai_max(self, client, monkeypatch):
        asked = self._sync_build(monkeypatch, withdrawn_core())
        raw, _kid = fleet_key()
        r = self._chat(client, raw)
        assert asked == ["apu-box-1"], (r.status_code, r.text)
        assert r.status_code != 404

    def test_an_agent_key_is_not(self, client, monkeypatch):
        asked = self._sync_build(monkeypatch, withdrawn_core())
        raw, meta = gw.mint_key("athena-hub")
        gw.db_exec("INSERT INTO agents(key_id, name, updated_at) VALUES (?, ?, ?)",
                   (int(meta["id"]), "athena", gw.now()))
        assert gw.get_agent(int(meta["id"])) is not None
        r = self._chat(client, raw)
        assert r.status_code == 404, r.text
        assert "no host in the fleet serves model 'qwen3.8-27b'" in r.json()["error"]["message"]
        assert asked == []

    def test_a_career_ops_lane_key_is_not(self, client, monkeypatch):
        asked = self._sync_build(monkeypatch, withdrawn_core())
        raw, _meta = gw.mint_key("downstream-app:lane-triage")
        assert self._chat(client, raw).status_code == 404
        assert asked == []

    def test_a_revoked_fleet_key_is_not(self, client, monkeypatch):
        """public_key_for() counts only an ISSUED row: a key whose Fleet Pass
        was revoked keeps its surface limits but loses this."""
        asked = self._sync_build(monkeypatch, withdrawn_core())
        raw, meta = gw.mint_key("fleet-pass-revoked")
        link_public(int(meta["id"]), status="revoked")
        assert self._chat(client, raw).status_code == 404
        assert asked == []

    def test_one_fleet_request_does_not_open_the_box_to_the_next_caller(
            self, client, monkeypatch):
        asked = self._sync_build(monkeypatch, withdrawn_core())
        raw, _kid = fleet_key()
        self._chat(client, raw)
        other, _meta = gw.mint_key("plain-after")
        assert self._chat(client, other).status_code == 404
        assert asked == ["apu-box-1"]

    def test_resolve_previews_the_cold_route_for_a_fleet_key_only(
            self, client, admin_headers, monkeypatch):
        self._sync_build(monkeypatch, withdrawn_core())
        _raw, kid = fleet_key()
        _other, meta = gw.mint_key("not-fleet")
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": TWENTY_SEVEN, "agent": kid}).json()
        assert body["fleet_key"] is True and body["served"] is True
        assert [(t["host"], t["fleet_key_cold"]) for t in body["targets"]] == [("apu-box-1", True)]
        assert "evicts" in body["targets"][0]["cost"]
        for params in ({"model": TWENTY_SEVEN}, {"model": TWENTY_SEVEN, "agent": meta["id"]}):
            body = client.get("/admin/api/resolve", headers=admin_headers, params=params).json()
            assert body["fleet_key"] is False and body["targets"] == [], params
            assert [(g["host"], g["fleet_key_cold_ok"]) for g in body["guarded"]] == [("apu-box-1", True)]
        # A resident model's targets carry the flag, false.
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH, "agent": kid}).json()
        assert body["targets"][0]["host"] == "apu-box-1"
        assert body["targets"][0]["fleet_key_cold"] is False

    def test_routes_and_the_spec_display_say_what_it_costs(
            self, client, admin_headers, monkeypatch):
        self._sync_build(monkeypatch, withdrawn_core())
        body = client.get("/admin/api/routes", headers=admin_headers).json()
        rows = {(g["host"], g["model"]): g for g in body["resident_guard"]}
        assert rows[("apu-box-1", TWENTY_SEVEN)]["fleet_key_cold_ok"] is True
        assert "reload" in rows[("apu-box-1", TWENTY_SEVEN)]["cost"]
        assert rows[("apu-box-1", "gemma4-31b-qat")]["fleet_key_cold_ok"] is False
        assert "cost" not in rows[("apu-box-1", "gemma4-31b-qat")]
        hosts = gw._fleet_config_state()["hosts"]
        assert hosts["apu-box-1"]["fleet_key_cold_ok_models"] == [TWENTY_SEVEN]
        assert "evicts" in hosts["apu-box-1"]["fleet_key_cold_cost"]
        assert hosts["blackbox"]["fleet_key_cold_ok_models"] == []
        assert hosts["blackbox"]["fleet_key_cold_cost"] == ""

    def test_the_fleet_pass_catalogue_reads_on_demand_not_offline(self, client, monkeypatch):
        self._sync_build(monkeypatch, withdrawn_core())
        models = {m["public_id"]: m for m in client.get("/public/api/models").json()["models"]}
        row = models[TWENTY_SEVEN]
        assert row["availability"] == "available" and row["on_demand"] is True
        resident = [m for m in models.values() if m["availability"] == "resident"]
        assert resident and all(m["on_demand"] is False for m in resident)
        # Every field the catalogue had before is still there.
        assert {"public_id", "name", "vendor", "family", "featured", "description", "arch",
                "params_b", "active_b", "allow_primary", "allow_worker", "ctx_max",
                "ctx_max_online", "ctx_default", "ctx_ceiling", "ctx_hosts",
                "availability", "hosts"} <= set(row)


# ---------------------------------------------------------------------------
# the listing and the batch dispatcher (added by the integration pass)
# ---------------------------------------------------------------------------

class TestListingAndBatches:
    async def test_v1_models_lists_the_cold_model_for_a_fleet_key_only(self, monkeypatch):
        await build(monkeypatch, withdrawn_core())
        plain = {m["id"] for m in await gw.fleet_model_list()}
        token = gw._FLEET_KEY_ROUTING.set(True)
        try:
            fleet = {m["id"]: m for m in await gw.fleet_model_list()}
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)
        assert TWENTY_SEVEN not in plain
        assert fleet[TWENTY_SEVEN]["owned_by"] == "apu-box-1"
        # Nothing else is added: not the other models apu-box-1 holds back, and
        # not a role the 27B could play (a role never causes the cold load).
        assert set(fleet) - plain == {TWENTY_SEVEN}

    async def test_a_batch_decides_from_its_own_key_not_its_context(self, monkeypatch):
        """A batch resumed at boot has no request context: it must route as
        its submitting key does, and a plain key's batch never inherits a
        fleet key's view from whatever task started it."""
        seen: list[bool] = []

        def _paths(bid):
            seen.append(gw.fleet_key_request())
            raise RuntimeError("stop here")
        monkeypatch.setattr(gw, "_batch_paths", _paths)
        _raw, kid = fleet_key()
        _other, meta = gw.mint_key("plain-batch")
        for key in ({"id": kid}, {"id": meta["id"]}, {"id": None}):
            token = gw._FLEET_KEY_ROUTING.set(True)  # a stale fleet-key view around it
            try:
                with pytest.raises(RuntimeError):
                    await gw._batch_run(999, [TWENTY_SEVEN], key)
            finally:
                gw._FLEET_KEY_ROUTING.reset(token)
        assert seen == [True, False, False]

    async def test_a_substitute_is_never_a_fleet_keys_cold_load(self, monkeypatch):
        """pick_fallback may swap an unreachable dense ~30B for the 27B (same
        arch, inside the tolerance). For a fleet key the 27B is reachable ONLY
        as a cold load on apu-box-1, and that swap is for a request that asked
        for the 27B, never one the hub chose instead."""
        fleet = withdrawn_core()
        fleet["apu-box-1"]["models"].discard("gemma4-31b-qat")   # unreachable everywhere
        await build(monkeypatch, fleet)
        cat = gw.public_catalogue(force=True)["by_public"]
        settings = dict(gw.get_public_settings(), fallback_when="not_resident")
        token = gw._FLEET_KEY_ROUTING.set(True)
        try:
            sub = await gw.pick_fallback(cat["gemma4-31b-qat"], "primary", settings)
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)
        assert sub is None or sub.get("public_id") != TWENTY_SEVEN, sub
        # ... while the 27B, once resident there, is an ordinary substitute again.
        fleet["apu-box-1"]["running"] = {TWENTY_SEVEN}
        await build(monkeypatch, fleet)
        cat = gw.public_catalogue(force=True)["by_public"]
        sub = await gw.pick_fallback(cat["gemma4-31b-qat"], "primary", settings)
        assert sub is not None and sub["public_id"] == TWENTY_SEVEN


# ---------------------------------------------------------------------------
# the box enforces it for itself (verification pass, 2026-11-23)
#
# The hub's routing cannot stop a caller that talks to apu-box-1's own gateway
# with a key minted there (the research service on cpu-box-1, the downstream app's direct
# pool entry), an admin pressing load on apu-box-1's dashboard, or a hub whose
# table still believes the 27B is resident after a direct Flash-Next call
# swapped it out. So apu-box-1 checks a fresh /running itself, and lets a fleet
# key cause the swap at most once per fleet_key_cold_min_interval_s.
# ---------------------------------------------------------------------------

class _OnAiMax:
    """Run as apu-box-1 itself, holding `running` (a fresh /running read)."""

    running: set[str] = {FLASH}
    leaving: set[str] = set()

    @pytest.fixture(autouse=True)
    def _as_ai_max(self, monkeypatch):
        probes: list[int] = []

        async def _running():
            probes.append(1)
            gw._running_cache["leaving"] = set(self.leaving)
            return set(self.running)
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
        monkeypatch.setattr(gw, "upstream_running_ids", _running)
        gw._fleet_key_cold_loaded_at.clear()
        self.probes = probes
        yield
        gw._fleet_key_cold_loaded_at.clear()
        gw._running_cache["leaving"] = set()

    @staticmethod
    async def refusal(model: str, *, as_fleet_key: bool) -> tuple[str, float]:
        token = gw._FLEET_KEY_ROUTING.set(as_fleet_key)
        try:
            return await gw.local_fleet_key_cold_refusal(model)
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)


class TestTheBoxItself(_OnAiMax):
    async def test_any_other_model_costs_nothing_and_is_never_refused(self):
        for m in (FLASH, NINE_B, "gemma4-31b-qat", ""):
            assert await self.refusal(m, as_fleet_key=False) == ("", 0.0), m
        assert self.probes == []                 # no /running read for them

    async def test_a_caller_without_a_fleet_key_is_refused_while_cold(self):
        why, wait = await self.refusal(TWENTY_SEVEN, as_fleet_key=False)
        assert "fleet key" in why and wait == 0.0
        assert self.probes == [1]
        assert gw._fleet_key_cold_loaded_at == {}

    async def test_a_fleet_key_may_load_it_once_per_interval(self):
        assert await self.refusal(TWENTY_SEVEN, as_fleet_key=True) == ("", 0.0)
        why, wait = await self.refusal(TWENTY_SEVEN, as_fleet_key=True)
        assert "at most once every 1800 s" in why
        assert 1790 < wait <= 1800
        # ... the interval runs out:
        gw._fleet_key_cold_loaded_at["apu-box-1"] -= 1801
        assert await self.refusal(TWENTY_SEVEN, as_fleet_key=True) == ("", 0.0)

    async def test_an_explicit_zero_lifts_the_interval(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"fleet_key_cold_min_interval_s": 0}})
        for _ in range(3):
            assert await self.refusal(TWENTY_SEVEN, as_fleet_key=True) == ("", 0.0)

    @pytest.mark.parametrize("raw", ["soon", -5, True, None, [], {"s": 1}])
    async def test_a_malformed_interval_keeps_the_default(self, monkeypatch, raw):
        write_specs(monkeypatch, {"apu-box-1": {"fleet_key_cold_min_interval_s": raw}})
        assert gw.fleet_key_cold_min_interval("apu-box-1") == gw.FLEET_KEY_COLD_MIN_INTERVAL_S

    async def test_resident_it_is_everyones_and_leaving_is_not_resident(self):
        self.running = {TWENTY_SEVEN}
        assert await self.refusal(TWENTY_SEVEN, as_fleet_key=False) == ("", 0.0)
        self.leaving = {TWENTY_SEVEN}
        why, _ = await self.refusal(TWENTY_SEVEN, as_fleet_key=False)
        assert why

    async def test_a_box_that_does_not_opt_in_never_refuses(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        assert await self.refusal(TWENTY_SEVEN, as_fleet_key=False) == ("", 0.0)
        assert self.probes == []

    async def test_the_list_off_means_the_box_is_unchanged(self, monkeypatch):
        write_specs(monkeypatch, {"apu-box-1": {"fleet_key_cold_ok_models": []}})
        assert await self.refusal(TWENTY_SEVEN, as_fleet_key=False) == ("", 0.0)


class _Req:
    def __init__(self, headers: dict):
        self.headers = {k.lower(): v for k, v in headers.items()}


class TestOnlyTheHubMayVouch:
    @pytest.mark.parametrize("name,headers,ok", [
        ("hub-hub", {gw.FLEET_KEY_HOP_HEADER: "1"}, True),
        ("hub-hub", {}, False),
        ("hub-hub", {gw.FLEET_KEY_HOP_HEADER: "yes"}, False),
        ("research@cpu-box-1", {gw.FLEET_KEY_HOP_HEADER: "1"}, False),
        ("careerops:pool@apu-box-1", {gw.FLEET_KEY_HOP_HEADER: "1"}, False),
        ("hub-apu-box-1", {gw.FLEET_KEY_HOP_HEADER: "1"}, False),   # not role: hub
        ("hub-", {gw.FLEET_KEY_HOP_HEADER: "1"}, False),
        ("", {gw.FLEET_KEY_HOP_HEADER: "1"}, False),
    ])
    async def test_cases(self, name, headers, ok):
        assert gw.hub_vouches_fleet_key(_Req(headers), {"name": name}) is ok


class TestAiMaxsOwnDoors(_OnAiMax):
    @pytest.fixture(autouse=True)
    def _local_world(self, monkeypatch, client):
        async def _served():
            return {FLASH, TWENTY_SEVEN}
        monkeypatch.setattr(gw, "served_model_ids", _served)
        monkeypatch.setattr(gw, "load_peers", lambda: [])
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True}, {"id": TWENTY_SEVEN, "enabled": True}])
        gw._routes_cache["t"] = 0.0
        sent: list[dict] = []

        async def _send(request, **kw):
            sent.append(json.loads(request.content or b"{}"))
            raise gw.httpx.ConnectError("nothing listens in a test", request=request)
        monkeypatch.setattr(gw.client, "send", _send)
        self.sent = sent
        saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
        yield
        gw._routes_cache["t"] = 0.0
        gw._host_cooldown.clear()
        gw._host_cooldown.update(saved[0])
        gw._stall_streak.clear()
        gw._stall_streak.update(saved[1])

    @staticmethod
    def _chat(client, raw: str, model: str = TWENTY_SEVEN, extra: dict | None = None):
        return client.post("/v1/chat/completions",
                           headers={"Authorization": "Bearer " + raw, **(extra or {})},
                           json={"model": model,
                                 "messages": [{"role": "user", "content": "hi"}]})

    async def test_a_direct_callers_key_is_refused_with_a_409(self, client):
        raw, _meta = gw.mint_key("research@cpu-box-1")
        r = self._chat(client, raw)
        assert r.status_code == 409, r.text
        assert r.json()["error"]["type"] == "resident_only"
        assert self.sent == []
        # ... and the header means nothing on such a key.
        r = self._chat(client, raw, extra={gw.FLEET_KEY_HOP_HEADER: "1"})
        assert r.status_code == 409 and self.sent == []

    async def test_flash_next_is_untouched(self, client):
        raw, _meta = gw.mint_key("careerops:pool@apu-box-1")
        r = self._chat(client, raw, model=FLASH)
        assert r.status_code != 409
        assert [b["model"] for b in self.sent] == [FLASH]

    async def test_the_hubs_hop_for_a_fleet_key_may_load_it(self, client):
        raw, _meta = gw.mint_key("hub-hub")
        r = self._chat(client, raw, extra={gw.FLEET_KEY_HOP_HEADER: "1"})
        assert r.status_code != 409, r.text
        assert [b["model"] for b in self.sent] == [TWENTY_SEVEN]
        # The same hub key without the header (a non-fleet request the hub
        # routed on a stale table) is refused: the box read /running itself.
        self.sent.clear()
        r = self._chat(client, raw)
        assert r.status_code == 409 and self.sent == []

    async def test_a_second_fleet_key_swap_inside_the_interval_waits(self, client):
        raw, _meta = gw.mint_key("hub-hub")
        self._chat(client, raw, extra={gw.FLEET_KEY_HOP_HEADER: "1"})
        r = self._chat(client, raw, extra={gw.FLEET_KEY_HOP_HEADER: "1"})
        assert r.status_code == 409
        assert int(r.headers["retry-after"]) > 1700
        assert len(self.sent) == 1

    async def test_an_admin_load_or_touch_is_refused_while_cold(self, client, admin_headers):
        for path in ("/admin/api/models/load", "/admin/api/models/touch"):
            r = client.post(path, headers=admin_headers, json={"model": TWENTY_SEVEN})
            assert r.status_code == 409, (path, r.text)
            assert "fleet key" in r.json()["detail"]

    async def test_the_batch_team_and_warm_door_refuses_too(self):
        r = await gw._post_chat("", json.dumps({"model": TWENTY_SEVEN}).encode())
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert self.sent == []


class TestTheHubVouchesOnlyForAFleetKey:
    """The hub side: FLEET_KEY_HOP_HEADER goes to a peer only on a fleet key's
    request, and a header a client sends is never passed on."""

    @pytest.fixture(autouse=True)
    def _capture(self, monkeypatch):
        captured: list[dict] = []
        real = gw.httpx.AsyncClient

        class _Rec(real):
            async def send(self, request, **kw):
                captured.append({k.lower(): v for k, v in request.headers.items()})
                raise gw.httpx.ConnectError("nothing listens", request=request)

            async def post(self, url, **kw):
                captured.append({k.lower(): v for k, v in (kw.get("headers") or {}).items()})
                raise gw.httpx.ConnectError("nothing listens")
        monkeypatch.setattr(gw.httpx, "AsyncClient", _Rec)
        self.captured = captured
        saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
        yield
        gw._host_cooldown.clear()
        gw._host_cooldown.update(saved[0])
        gw._stall_streak.clear()
        gw._stall_streak.update(saved[1])

    def _go(self, client, monkeypatch, raw, model, extra=None):
        TestThroughTheHub._sync_build(monkeypatch, withdrawn_core())
        return client.post("/v1/chat/completions",
                           headers={"Authorization": "Bearer " + raw,
                                    "X-Fleet-No-Fallback": "1", **(extra or {})},
                           json={"model": model,
                                 "messages": [{"role": "user", "content": "hi"}]})

    async def test_a_fleet_keys_hop_carries_it(self, client, monkeypatch):
        raw, _kid = fleet_key()
        self._go(client, monkeypatch, raw, TWENTY_SEVEN)
        assert self.captured and self.captured[0].get(gw.FLEET_KEY_HOP_HEADER) == "1"

    async def test_a_plain_keys_hop_does_not_even_if_it_sent_one(self, client, monkeypatch):
        raw, _meta = gw.mint_key("downstream-app:lane-writing")
        self._go(client, monkeypatch, raw, FLASH, extra={gw.FLEET_KEY_HOP_HEADER: "1"})
        assert self.captured
        assert all(gw.FLEET_KEY_HOP_HEADER not in h for h in self.captured)

    async def test_a_fleet_keys_role_request_does_not(self, client, monkeypatch):
        """A role is the hub choosing the model: the peer is never told a fleet
        key may cold-load for it (a stale table could otherwise make the role's
        27B member a swap on apu-box-1)."""
        monkeypatch.setattr(gw, "fleet_roles", lambda: {"bigdense": (FLASH,)})
        raw, _kid = fleet_key()
        self._go(client, monkeypatch, raw, "bigdense")
        assert self.captured
        assert all(gw.FLEET_KEY_HOP_HEADER not in h for h in self.captured)

    async def test_post_chat_carries_it_for_batches_and_warm_ups(self, monkeypatch):
        monkeypatch.setattr(gw, "load_peers", lambda: peers_of(withdrawn_core()))

        async def _pk(name):
            return "peer-key"
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        for flag in (True, False):
            token = gw._FLEET_KEY_ROUTING.set(flag)
            try:
                with pytest.raises(gw.httpx.ConnectError):
                    await gw._post_chat("apu-box-1", b'{"model": "qwen3.8-27b"}')
            finally:
                gw._FLEET_KEY_ROUTING.reset(token)
        assert [h.get(gw.FLEET_KEY_HOP_HEADER) for h in self.captured] == ["1", None]


class TestTheWarmUp:
    async def test_a_fleet_keys_warm_up_plans_ai_max_cold(self, monkeypatch):
        await build(monkeypatch, withdrawn_core())
        row = {"kind": "single", "models": json.dumps({"model": TWENTY_SEVEN})}
        token = gw._FLEET_KEY_ROUTING.set(True)
        try:
            items = await gw.plan_warm(row)
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)
        assert [(i["action"], i["host"]) for i in items] == [("load", "apu-box-1")]
        # Without the flag it is the merged commit's answer: served by nobody.
        assert (await gw.plan_warm(row))[0]["phase"] == "failed"

    async def test_the_warm_route_plans_and_runs_as_the_fleet_key(self, client, monkeypatch):
        _raw, kid = fleet_key()
        tok = "warmtoken-0123456789"
        gw.db_exec("UPDATE public_keys SET warm_token=? WHERE key_id=?", (tok, kid))
        seen: list[bool] = []

        async def _plan(row):
            seen.append(gw.fleet_key_request())
            return []

        async def _run(token):
            seen.append(gw.fleet_key_request())
        monkeypatch.setattr(gw, "plan_warm", _plan)
        monkeypatch.setattr(gw, "_warm_run", _run)
        gw._warm_jobs.pop(tok, None)
        try:
            r = client.post("/public/warm/" + tok + "/start")
        finally:
            gw._warm_jobs.pop(tok, None)
        assert r.status_code == 200, r.text
        assert seen and all(seen), seen
