"""Priority lanes: which lane a request runs in, and how that travels.

A request is INTERACTIVE or BACKGROUND, and that is a property of the API KEY
(agents.lane, or the public setting fleet_key_lane for a Fleet Pass key that
has no lane of its own), never of anything a client sends. The hub tells a peer
with x-fleet-lane, derived only from the key the caller presented to the hub,
stripped from whatever a client sends, and honoured by a peer only on the hub's
own key -- the same vouching rule as x-fleet-key-cold (test_fleet_key_cold.py).

The reserve itself (lane_reserve_slots, the 409 lane_yield) is in
test_lane_reserve.py, the hub's side of it in test_lane_hub.py.

Run with: cd gateway && python -m pytest tests/test_lanes.py -q
"""
from __future__ import annotations

import json
from contextlib import closing

import pytest

import app as gw

pytestmark = pytest.mark.asyncio


def link_public(key_id: int) -> None:
    """The public_keys row that makes a bearer key a Fleet Pass key."""
    gw.db_exec(
        "INSERT INTO public_keys(created_at,email,domain,company,source,kind,"
        "models,ctx,key_id,status) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (gw.now(), "jane@example.com", "example.com", "", "manual", "single",
         json.dumps({"model": "m"}), 32768, key_id, "issued"))
    gw._public_key_cache.pop(key_id, None)


def agent_row(key_id: int, lane: str = "", enabled: int = 1) -> None:
    gw.db_exec("INSERT INTO agents(key_id, name, updated_at, enabled, lane) "
               "VALUES (?,?,?,?,?)", (key_id, "a", gw.now(), enabled, lane))


def set_public(**kw) -> None:
    gw.set_public_settings(kw)


class _Req:
    def __init__(self, headers: dict):
        self.headers = {k.lower(): v for k, v in headers.items()}


# ---------------------------------------------------------------------------
# the lane of a key
# ---------------------------------------------------------------------------

class TestTheLaneOfAKey:
    async def test_a_key_with_no_profile_is_interactive(self):
        _raw, meta = gw.mint_key("plain")
        assert gw.key_lane({"id": meta["id"]}) == gw.LANE_INTERACTIVE

    @pytest.mark.parametrize("lane,want", [
        ("", "interactive"), ("interactive", "interactive"),
        ("background", "background"), ("BACKGROUND", "background"),
        ("urgent", "interactive"), ("  ", "interactive")])
    async def test_the_profiles_lane_decides(self, lane, want):
        _raw, meta = gw.mint_key("agent")
        agent_row(int(meta["id"]), lane)
        assert gw.key_lane({"id": meta["id"]}) == want

    async def test_a_switched_off_profile_applies_nothing_but_its_lane_still_holds(self):
        """The prompt, the rules and the model pin of a profile that is off are
        applied to nothing; its lane is a statement about priority and is not
        (review finding: switching a downstream-app profile off to test it made the
        key interactive, silently)."""
        _raw, meta = gw.mint_key("off")
        agent_row(int(meta["id"]), "background", enabled=0)
        assert gw.get_agent(int(meta["id"])) is None
        assert gw.key_lane({"id": meta["id"]}) == "background"

    async def test_a_key_without_an_id_is_interactive_not_an_error(self):
        assert gw.key_lane({}) == "interactive"
        assert gw.key_lane({"id": "x"}) == "interactive"

    async def test_the_agent_the_caller_already_has_is_used_as_given(self, monkeypatch):
        monkeypatch.setattr(gw, "get_agent", lambda kid: pytest.fail("looked it up"))
        assert gw.key_lane({"id": 1}, {"lane": "background"}) == "background"
        assert gw.key_lane({"id": 1}, None) == "interactive"

    async def test_fleet_key_lane_makes_a_fleet_pass_key_background(self):
        _raw, meta = gw.mint_key("fleet-pass-jane")
        link_public(int(meta["id"]))
        key = {"id": meta["id"]}
        assert gw.key_lane(key) == "interactive"             # the default: ''
        set_public(fleet_key_lane="background")
        assert gw.key_lane(key) == "background"
        set_public(fleet_key_lane="")
        assert gw.key_lane(key) == "interactive"

    async def test_fleet_key_lane_leaves_every_other_key_alone(self):
        _raw, meta = gw.mint_key("downstream-app:lane-writing")
        set_public(fleet_key_lane="background")
        assert gw.key_lane({"id": meta["id"]}) == "interactive"

    async def test_a_fleet_keys_own_profile_wins_over_the_setting(self):
        _raw, meta = gw.mint_key("fleet-pass-bob")
        link_public(int(meta["id"]))
        set_public(fleet_key_lane="background")
        agent_row(int(meta["id"]), "interactive")
        assert gw.key_lane({"id": meta["id"]}) == "interactive"
        gw.db_exec("UPDATE agents SET lane='' WHERE key_id=?", (meta["id"],))
        assert gw.key_lane({"id": meta["id"]}) == "background"     # '' = unset

    async def test_a_revoked_fleet_key_is_not_a_fleet_key_for_this(self):
        _raw, meta = gw.mint_key("fleet-pass-revoked")
        link_public(int(meta["id"]))
        gw.db_exec("UPDATE public_keys SET status='revoked' WHERE key_id=?", (meta["id"],))
        gw._public_key_cache.pop(int(meta["id"]), None)
        set_public(fleet_key_lane="background")
        assert gw.key_lane({"id": meta["id"]}) == "interactive"


# ---------------------------------------------------------------------------
# the column, and the settings
# ---------------------------------------------------------------------------

class TestTheColumn:
    async def test_the_column_is_not_null_and_defaults_to_empty(self):
        with closing(gw.db()) as conn:
            col = next(r for r in conn.execute("PRAGMA table_info(agents)")
                       if r["name"] == "lane")
        assert col["notnull"] == 1 and col["dflt_value"] == "''"

    async def test_a_row_written_without_it_reads_empty(self):
        _raw, meta = gw.mint_key("old-writer")
        gw.db_exec("INSERT INTO agents(key_id, name, updated_at) VALUES (?,?,?)",
                   (meta["id"], "a", gw.now()))
        assert gw.get_agent(int(meta["id"]))["lane"] == ""

    async def test_an_existing_database_gains_it_and_every_row_reads_interactive(
            self, monkeypatch, tmp_path):
        """The upgrade path: a database from before this shipped has agents
        rows and no lane column. db_init() adds it, the old rows read '', and
        running it again is harmless."""
        path = tmp_path / "old.db"
        monkeypatch.setattr(gw, "DB_PATH", path)
        gw.db_init()
        with closing(gw.db()) as conn:
            conn.execute("ALTER TABLE agents DROP COLUMN lane")
            conn.execute("INSERT INTO agents(key_id, name, updated_at) VALUES (1,'old','t')")
            conn.commit()
            assert "lane" not in {r["name"] for r in conn.execute("PRAGMA table_info(agents)")}
        gw.db_init()
        gw.db_init()
        with closing(gw.db()) as conn:
            rows = conn.execute("SELECT key_id, lane FROM agents").fetchall()
        assert [(r["key_id"], r["lane"]) for r in rows] == [(1, "")]
        assert gw.key_lane({"id": 1}) == "interactive"


class TestTheSettings:
    async def test_the_shipped_defaults_change_nothing(self):
        s = gw.get_public_settings()
        assert s["fleet_key_lane"] == ""
        assert s["lane_retry_after_s"] == 15
        assert s["lane_queue_wait_s"] == 90         # under Cloudflare's ~100 s edge timeout

    async def test_they_round_trip_and_are_clamped(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers, json={
            "fleet_key_lane": "background", "lane_retry_after_s": 99999,
            "lane_queue_wait_s": -4})
        assert r.status_code == 200, r.text
        got = client.get("/admin/api/public/settings", headers=admin_headers).json()
        assert got["fleet_key_lane"] == "background"
        assert got["lane_retry_after_s"] == 3600
        assert got["lane_queue_wait_s"] == 0
        assert gw.lane_retry_after_s() == 3600 and gw.lane_queue_wait_s() == 0

    @pytest.mark.parametrize("raw,want", [
        ("interactive", ""), ("BACKGROUND", "background"), ("urgent", ""),
        (None, ""), (3, ""), (True, "")])
    async def test_fleet_key_lane_only_ever_reads_as_two_values(self, raw, want):
        set_public(fleet_key_lane=raw)
        assert gw.get_public_settings()["fleet_key_lane"] == want

    async def test_a_zero_wait_is_a_real_off_not_the_default(self):
        set_public(lane_queue_wait_s=0)
        assert gw.lane_queue_wait_s() == 0


# ---------------------------------------------------------------------------
# GET / PUT /admin/api/agents/{key_id}
# ---------------------------------------------------------------------------

class TestAdminApi:
    @staticmethod
    def _put(client, headers, kid, **body):
        return client.put("/admin/api/agents/%d" % kid, headers=headers, json=body)

    async def test_a_new_profile_can_be_created_in_a_lane(self, client, admin_headers):
        _raw, meta = gw.mint_key("careerops:lane-triage")
        r = self._put(client, admin_headers, meta["id"], name="t", lane="background")
        assert r.status_code == 200, r.text
        assert r.json()["lane"] == "background"
        got = client.get("/admin/api/agents/%d" % meta["id"], headers=admin_headers).json()
        assert got["lane"] == "background"
        assert gw.key_lane({"id": meta["id"]}) == "background"

    async def test_a_new_profile_without_one_is_interactive(self, client, admin_headers):
        _raw, meta = gw.mint_key("hub-agent")
        r = self._put(client, admin_headers, meta["id"], name="h")
        assert r.json()["lane"] == ""

    async def test_a_save_that_never_mentions_it_leaves_it_alone(self, client, admin_headers):
        """A key rotation or an Agents-tab save PUTs a fixed body with no
        lane: it must not move the key between lanes (same rule as
        prefer_hosts / exclude_hosts / ctx_limit)."""
        _raw, meta = gw.mint_key("careerops:scan")
        self._put(client, admin_headers, meta["id"], name="t", lane="background",
                  prefer_hosts=["server-1"])
        r = self._put(client, admin_headers, meta["id"], name="renamed",
                      system_prompt="be brief")
        assert r.status_code == 200
        assert r.json()["lane"] == "background" and r.json()["name"] == "renamed"
        assert json.loads(r.json()["prefer_hosts"]) == ["server-1"]

    async def test_it_changes_only_when_sent_and_null_clears_it(self, client, admin_headers):
        _raw, meta = gw.mint_key("flip")
        self._put(client, admin_headers, meta["id"], name="t", lane="background")
        assert self._put(client, admin_headers, meta["id"], name="t",
                         lane="interactive").json()["lane"] == "interactive"
        assert self._put(client, admin_headers, meta["id"], name="t",
                         lane="background").json()["lane"] == "background"
        assert self._put(client, admin_headers, meta["id"], name="t",
                         lane=None).json()["lane"] == ""
        assert self._put(client, admin_headers, meta["id"], name="t",
                         lane="").json()["lane"] == ""

    @pytest.mark.parametrize("bad", ["urgent", 5, ["background"], True])
    async def test_a_value_that_is_not_a_lane_is_a_400_and_changes_nothing(
            self, client, admin_headers, bad):
        _raw, meta = gw.mint_key("typo")
        self._put(client, admin_headers, meta["id"], name="t", lane="background")
        r = self._put(client, admin_headers, meta["id"], name="t", lane=bad)
        assert r.status_code == 400, r.text
        assert gw.key_lane({"id": meta["id"]}) == "background"

    async def test_the_listings_carry_it(self, client, admin_headers):
        _raw, meta = gw.mint_key("listed")
        self._put(client, admin_headers, meta["id"], name="t", lane="background")
        live = client.get("/admin/api/agents", headers=admin_headers,
                          params={"limit": 200}).json()
        row = next(i for i in live["items"] if i["key_id"] == meta["id"])
        assert row["profile"]["lane"] == "background"
        client.delete("/admin/api/agents/%d" % meta["id"], headers=admin_headers)
        arch = client.get("/admin/api/agents", headers=admin_headers,
                          params={"archived": 1, "limit": 200}).json()
        row = next(i for i in arch["items"] if i["key_id"] == meta["id"])
        assert row["profile"]["lane"] == "background"
        # ... and a restore brings the lane back with the profile.
        client.post("/admin/api/agents/%d/restore" % meta["id"], headers=admin_headers)
        assert gw.key_lane({"id": meta["id"]}) == "background"


# ---------------------------------------------------------------------------
# only the hub may name a lane
# ---------------------------------------------------------------------------

class TestOnlyTheHubMayVouch:
    @pytest.mark.parametrize("name,headers,want", [
        ("hub-hub", {gw.LANE_HEADER: "background"}, "background"),
        ("hub-hub", {gw.LANE_HEADER: "interactive"}, "interactive"),
        ("hub-hub", {gw.LANE_HEADER: "BACKGROUND"}, "background"),
        ("hub-hub", {}, ""),
        ("hub-hub", {gw.LANE_HEADER: "urgent"}, ""),
        ("hub-hub", {gw.LANE_HEADER: ""}, ""),
        ("research@cpu-box-1", {gw.LANE_HEADER: "interactive"}, ""),
        ("careerops:pool@apu-box-1", {gw.LANE_HEADER: "interactive"}, ""),
        ("hub-apu-box-1", {gw.LANE_HEADER: "interactive"}, ""),    # not role: hub
        ("hub-", {gw.LANE_HEADER: "interactive"}, ""),
        ("", {gw.LANE_HEADER: "interactive"}, ""),
    ])
    async def test_cases(self, name, headers, want):
        assert gw.hub_vouched_lane(_Req(headers), {"name": name}) == want

    async def test_a_spec_sheet_that_throws_vouches_for_nothing(self, monkeypatch):
        def boom():
            raise RuntimeError("specs.json unreadable")
        monkeypatch.setattr(gw, "load_specs", boom)
        assert gw.hub_vouched_lane(
            _Req({gw.LANE_HEADER: "interactive"}), {"name": "hub-hub"}) == ""

    async def test_the_hubs_word_beats_the_local_key_and_nobody_elses_does(self):
        _raw, meta = gw.mint_key("hub-hub")
        agent_row(int(meta["id"]), "")
        hub_key = {"id": meta["id"], "name": "hub-hub"}
        assert gw.request_lane(_Req({gw.LANE_HEADER: "background"}), hub_key) == "background"
        assert gw.request_lane(_Req({}), hub_key) == "interactive"
        # A client on a background key claiming interactive stays background.
        _raw2, meta2 = gw.mint_key("careerops:lane-writing")
        agent_row(int(meta2["id"]), "background")
        key = {"id": meta2["id"], "name": "careerops:lane-writing"}
        assert gw.request_lane(_Req({gw.LANE_HEADER: "interactive"}), key) == "background"


# ---------------------------------------------------------------------------
# what the hub sends a peer
# ---------------------------------------------------------------------------

class TestWhatThePeerIsTold:
    @pytest.fixture(autouse=True)
    def _capture(self, monkeypatch, frozen_routes):
        captured: list[dict] = []
        real = gw.httpx.AsyncClient

        class _Rec(real):
            # Only the inference hops: a background routes refresh may dial
            # the fake peer at any moment, and is not what is under test.
            async def send(self, request, **kw):
                if str(request.url).endswith("/chat/completions"):
                    captured.append({k.lower(): v for k, v in request.headers.items()})
                raise gw.httpx.ConnectError("nothing listens", request=request)

            async def post(self, url, **kw):
                if str(url).endswith("/chat/completions"):
                    captured.append({k.lower(): v
                                     for k, v in (kw.get("headers") or {}).items()})
                raise gw.httpx.ConnectError("nothing listens")
        monkeypatch.setattr(gw.httpx, "AsyncClient", _Rec)

        async def _resolve(model, **kw):
            return [("p1", model)]

        async def _pk(name):
            return "peer-key"
        monkeypatch.setattr(gw, "resolve_targets", _resolve)
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        monkeypatch.setattr(gw, "load_peers", lambda: [
            {"name": "p1", "url": "http://p1:8080", "token": "t"}])
        self.captured = captured
        saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
        yield
        gw._host_cooldown.clear()
        gw._host_cooldown.update(saved[0])
        gw._stall_streak.clear()
        gw._stall_streak.update(saved[1])
        gw._inflight.clear()

    def _chat(self, client, raw, extra=None):
        return client.post("/v1/chat/completions",
                           headers={"Authorization": "Bearer " + raw,
                                    "X-Fleet-No-Fallback": "1", **(extra or {})},
                           json={"model": "m",
                                 "messages": [{"role": "user", "content": "hi"}]})

    async def test_an_interactive_key_is_sent_as_interactive(self, client):
        raw, _meta = gw.mint_key("athena")
        self._chat(client, raw)
        assert [h.get(gw.LANE_HEADER) for h in self.captured] == ["interactive"]

    async def test_a_background_key_is_sent_as_background(self, client):
        raw, meta = gw.mint_key("careerops:lane-writing")
        agent_row(int(meta["id"]), "background")
        self._chat(client, raw)
        assert [h.get(gw.LANE_HEADER) for h in self.captured] == ["background"]

    async def test_a_fleet_key_follows_the_setting(self, client):
        raw, meta = gw.mint_key("fleet-pass-jane")
        link_public(int(meta["id"]))
        self._chat(client, raw)
        set_public(fleet_key_lane="background")
        self._chat(client, raw)
        assert [h.get(gw.LANE_HEADER) for h in self.captured] == ["interactive", "background"]

    async def test_what_a_client_sends_is_never_passed_on(self, client):
        """A background key claiming interactive goes out background; an
        interactive key claiming background goes out interactive; and the
        client's copy is not what reaches the wire either way."""
        raw, meta = gw.mint_key("careerops:lane-triage")
        agent_row(int(meta["id"]), "background")
        self._chat(client, raw, extra={gw.LANE_HEADER: "interactive"})
        raw2, _meta2 = gw.mint_key("athena")
        self._chat(client, raw2, extra={gw.LANE_HEADER: "background"})
        assert [h.get(gw.LANE_HEADER) for h in self.captured] == ["background", "interactive"]

    async def test_a_hub_chained_to_a_hub_passes_the_vouched_lane_on(self, client):
        """This gateway as the peer of an upstream hub that sent background:
        it routes on to ITS peers in that lane, not in its own key's."""
        raw, meta = gw.mint_key("hub-hub")
        agent_row(int(meta["id"]), "")
        self._chat(client, raw, extra={gw.LANE_HEADER: "background"})
        assert [h.get(gw.LANE_HEADER) for h in self.captured] == ["background"]

    async def test_post_chat_tells_the_peer_the_lane_of_the_task_making_it(self):
        for lane, want in (("background", "background"), ("", "interactive"),
                           ("interactive", "interactive")):
            token = gw._REQUEST_LANE.set(lane)
            try:
                with pytest.raises(gw.httpx.ConnectError):
                    await gw._post_chat("p1", b'{"model": "m"}')
            finally:
                gw._REQUEST_LANE.reset(token)
            assert self.captured[-1].get(gw.LANE_HEADER) == want

    async def test_the_native_proxy_strips_it_too(self, client, monkeypatch):
        """The native API is never fleet-routed, but a client's copy must not
        reach this box's own engine either."""
        seen: list[dict] = []

        async def _send(self, request, **kw):
            seen.append({k.lower(): v for k, v in request.headers.items()})
            return gw.httpx.Response(200, request=request, json={"done": True})
        monkeypatch.setattr(gw.httpx.AsyncClient, "send", _send, raising=False)
        monkeypatch.setattr(gw, "client", gw.httpx.AsyncClient(base_url="http://local"))
        raw, _meta = gw.mint_key("native")
        r = client.get("/api/tags", headers={"Authorization": "Bearer " + raw,
                                             gw.LANE_HEADER: "background"})
        assert r.status_code == 200
        assert seen and all(gw.LANE_HEADER not in h for h in seen)


# ---------------------------------------------------------------------------
# a batch is always background
# ---------------------------------------------------------------------------

class TestBatchesAreAlwaysBackground:
    async def test_whatever_the_key_and_whatever_task_started_it(self, monkeypatch):
        seen: list[str] = []

        def _paths(bid):
            seen.append(gw._REQUEST_LANE.get())
            raise RuntimeError("stop here")
        monkeypatch.setattr(gw, "_batch_paths", _paths)
        _raw, meta = gw.mint_key("athena-batch")                 # an interactive key
        for lane in ("", "interactive", "background"):
            token = gw._REQUEST_LANE.set(lane)
            try:
                with pytest.raises(RuntimeError):
                    await gw._batch_run(999, ["m"], {"id": meta["id"]})
            finally:
                gw._REQUEST_LANE.reset(token)
        assert seen == ["background"] * 3

    async def test_a_worker_inherits_it(self, monkeypatch, tmp_path):
        """The dispatcher's worker tasks are created inside _batch_run, so
        they carry its context: what _post_chat sees is background."""
        monkeypatch.setattr(gw, "BATCHES_DIR", tmp_path)
        gw.BATCHES_DIR.mkdir(exist_ok=True)
        (tmp_path / "7.in.ndjson").write_text(json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}]}) + "\n")
        lanes: list[str] = []

        async def _targets(models, no_fallback=False, need_ctx=0, key=None):
            return [{"cand": "", "host": "test-hub", "model": "m", "workers": 1, "tps": 1}]

        async def _post(cand, payload, read_timeout=None):
            lanes.append(gw._REQUEST_LANE.get())
            return gw.httpx.Response(200, json={"choices": [], "usage": {}})
        monkeypatch.setattr(gw, "_batch_targets", _targets)
        monkeypatch.setattr(gw, "_post_chat", _post)
        gw.db_exec("DELETE FROM batches")
        _raw, meta = gw.mint_key("athena-batch")
        await gw._batch_run(7, ["m"], {"id": meta["id"]})
        assert lanes == ["background"]
