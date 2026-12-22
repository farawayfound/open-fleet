"""Fixes from the review of the lane branch (feat/gateway-lanes): one class per
finding, each failing on the code as it was.

Run with: cd gateway && python -m pytest tests/test_lane_review.py -q
"""
from __future__ import annotations

import json
import time

import httpx
import pytest

import app as gw
from test_lanes import agent_row, link_public, set_public

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# a Fleet Pass warm link and the public demo are not interactive work
# ---------------------------------------------------------------------------

class TestAWarmUpRunsInItsKeysLane:
    """public_warm_start made its _warm_run task without a lane, so the one-token
    completion went to the peer as `x-fleet-lane: interactive` and, on a box
    with background jobs, could stop them. It now takes the key's lane and is
    never a preemptor."""

    def _issued(self, kid: int, tok: str) -> None:
        gw.db_exec(
            "UPDATE public_keys SET warm_token=? WHERE key_id=?", (tok, kid))

    async def _start(self, client, monkeypatch, tok: str) -> list[tuple[str, bool]]:
        seen: list[tuple[str, bool]] = []

        async def _plan(row):
            seen.append((gw._REQUEST_LANE.get(), gw._NO_PREEMPT.get()))
            return []

        async def _run(token):
            seen.append((gw._REQUEST_LANE.get(), gw._NO_PREEMPT.get()))
            gw._warm_jobs[token].update(done=True, finished=time.time())
        monkeypatch.setattr(gw, "plan_warm", _plan)
        monkeypatch.setattr(gw, "_warm_run", _run)
        gw._warm_jobs.pop(tok, None)
        try:
            r = client.post("/public/warm/" + tok + "/start")
            client.get("/public/warm/" + tok + "/status")
        finally:
            gw._warm_jobs.pop(tok, None)
        assert r.status_code == 200, r.text
        return seen

    async def test_a_background_fleet_pass_warms_in_the_background_lane(self, client, monkeypatch):
        _raw, meta = gw.mint_key("fleet-pass-jane")
        link_public(int(meta["id"]))
        self._issued(int(meta["id"]), "warm-token-aaaaaaaaaaaa")
        set_public(fleet_key_lane="background")
        seen = await self._start(client, monkeypatch, "warm-token-aaaaaaaaaaaa")
        assert seen and all(s == ("background", True) for s in seen), seen

    async def test_an_interactive_fleet_pass_warms_in_its_lane_but_never_preempts(
            self, client, monkeypatch):
        _raw, meta = gw.mint_key("fleet-pass-john")
        link_public(int(meta["id"]))
        self._issued(int(meta["id"]), "warm-token-bbbbbbbbbbbb")
        seen = await self._start(client, monkeypatch, "warm-token-bbbbbbbbbbbb")
        assert seen and all(s == ("interactive", True) for s in seen), seen

    async def test_the_keys_own_profile_lane_wins(self, client, monkeypatch):
        _raw, meta = gw.mint_key("fleet-pass-jim")
        link_public(int(meta["id"]))
        agent_row(int(meta["id"]), "background")
        self._issued(int(meta["id"]), "warm-token-cccccccccccc")
        seen = await self._start(client, monkeypatch, "warm-token-cccccccccccc")
        assert seen and all(s[0] == "background" for s in seen), seen


class TestAWarmUpTheBoxDeclinesDoesNotCoolTheBox:
    """_warm_load cooled the box for 5 s on a 409 lane_yield and for 45 s on a
    503 lane_preempted or lane_busy, though every other path that asks a box
    treats a lane decline as busy and never cools it ('a lane decline must never
    cool a box'). It still reports that it could not warm; a real failure still
    cools."""

    @staticmethod
    def _cooling(host: str) -> bool:
        return gw._host_cooldown.get(host, 0.0) > time.time()

    async def _warm(self, monkeypatch, answer) -> str:
        gw._host_cooldown.clear()
        _raw, meta = gw.mint_key("fleet-pass:jane")
        key_row = {"id": int(meta["id"]), "name": "fleet-pass:jane"}

        async def _post(cand, payload, timeout=None):
            return answer(httpx.Request("POST", "http://p1/v1/chat/completions"))
        monkeypatch.setattr(gw, "_post_chat", _post)
        monkeypatch.setitem(gw._routes_cache, "engine", {"apu-box-1": "llama-swap"})
        item = {"cand": "apu-box-1", "host": "apu-box-1", "fleet_id": "m", "box": "Box 1",
                "public_id": "m"}
        try:
            await gw._warm_load(item, key_row)
            return "ok"
        except RuntimeError as exc:
            return str(exc)
        finally:
            usage = gw.db_query("SELECT status FROM usage WHERE endpoint='/v1/warm' "
                                "AND key_id=?", (int(meta["id"]),))
            assert [u["status"] for u in usage], "the attempt is still metered"

    @pytest.mark.parametrize("status,body", [
        (409, {"error": {"type": "lane_yield", "code": "lane_yield", "message": "x"}}),
        (503, None),                                  # lane_preempted_body()
        (503, "busy")])                               # lane_busy_body()
    async def test_a_lane_decline_is_busy_not_broken(self, monkeypatch, status, body):
        body = (gw.lane_preempted_body() if body is None
                else gw.lane_busy_body() if body == "busy" else body)
        out = await self._warm(monkeypatch, lambda rq: httpx.Response(
            status, request=rq, headers={"Retry-After": "15"}, json=body))
        assert out == "the machine answered HTTP " + str(status)
        assert self._cooling("apu-box-1") is False

    @pytest.mark.parametrize("status,body", [
        (503, {"error": {"message": "model failed to load", "type": "upstream"}}),
        (500, {"error": {"message": "boom"}}),
        (409, {"error": {"type": "resident_only", "message": "x"}}),
        (503, None)])
    async def test_a_real_failure_still_cools_it(self, monkeypatch, status, body):
        out = await self._warm(monkeypatch, lambda rq: httpx.Response(
            status, request=rq, json=body) if body is not None else httpx.Response(
                status, request=rq, content=b"not json"))
        assert out == "the machine answered HTTP " + str(status)
        assert self._cooling("apu-box-1") is True


# ---------------------------------------------------------------------------
# a key's lane survives its profile being switched off or archived
# ---------------------------------------------------------------------------

class TestALaneIsNotLostWithTheProfile:
    async def test_an_archived_profile_keeps_the_lane(self):
        _raw, meta = gw.mint_key("careerops:pool@apu-box-1")
        kid = int(meta["id"])
        agent_row(kid, "background")
        gw.db_exec("UPDATE agents SET archived_at=? WHERE key_id=?", (gw.now(), kid))
        assert gw.key_lane({"id": kid}) == "background"

    async def test_a_profile_off_through_the_api_keeps_the_lane_and_the_request_is_background(
            self, client, admin_headers):
        raw, meta = gw.mint_key("careerops:pool@apu-box-1")
        kid = int(meta["id"])
        r = client.put("/admin/api/agents/%d" % kid, headers=admin_headers,
                       json={"enabled": True, "lane": "background"})
        assert r.status_code == 200
        r = client.put("/admin/api/agents/%d" % kid, headers=admin_headers, json={"enabled": False})
        assert r.status_code == 200 and r.json()["lane"] == "background"
        req = _Request({})
        assert gw.request_lane(req, {"id": kid, "name": "careerops:pool@apu-box-1"}) == "background"

    async def test_an_explicit_lane_change_still_moves_it(self, client, admin_headers):
        _raw, meta = gw.mint_key("careerops:pool@apu-box-1")
        kid = int(meta["id"])
        agent_row(kid, "background", enabled=0)
        r = client.put("/admin/api/agents/%d" % kid, headers=admin_headers,
                       json={"enabled": False, "lane": "interactive"})
        assert r.status_code == 200
        assert gw.key_lane({"id": kid}) == "interactive"

    async def test_a_key_that_never_had_a_profile_is_interactive(self):
        _raw, meta = gw.mint_key("plain")
        assert gw.key_lane({"id": int(meta["id"])}) == "interactive"

    async def test_a_profile_with_no_lane_says_nothing(self):
        _raw, meta = gw.mint_key("agent")
        agent_row(int(meta["id"]), "", enabled=0)
        assert gw.key_lane({"id": int(meta["id"])}) == "interactive"


class _Request:
    def __init__(self, headers: dict):
        self.headers = {k.lower(): v for k, v in headers.items()}


# ---------------------------------------------------------------------------
# a rotated key cannot become interactive by being new
# ---------------------------------------------------------------------------

class TestARotatedKeyKeepsItsLane:
    """downstream-app mints a NEW key and PUTs its profile with prefer_hosts and
    exclude_hosts only, so the new profile row was inserted with lane '' and the
    key ran interactive: no lane_yield, a reserved slot, and the right to stop
    the agents' work. The public setting background_key_prefixes is the net
    under it, for every key whose name says whose it is."""

    def _rotate(self, client, admin_headers, name="careerops:pool@apu-box-1") -> int:
        r = client.post("/admin/api/keys", headers=admin_headers, json={"name": name})
        assert r.status_code == 200, r.text
        kid = int(r.json()["id"])
        # the carry-forward PUT: hosts only, no lane
        r = client.put("/admin/api/agents/%d" % kid, headers=admin_headers,
                       json={"enabled": True, "prefer_hosts": ["apu-box-1"], "exclude_hosts": []})
        assert r.status_code == 200 and r.json()["lane"] == ""
        return kid

    async def test_without_the_setting_a_rotated_key_is_interactive_which_is_the_gap(
            self, client, admin_headers):
        kid = self._rotate(client, admin_headers)
        assert gw.key_lane({"id": kid, "name": "careerops:pool@apu-box-1"}) == "interactive"

    async def test_with_the_setting_it_is_background(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"background_key_prefixes": ["careerops:"]})
        assert r.status_code == 200 and r.json()["background_key_prefixes"] == ["careerops:"]
        kid = self._rotate(client, admin_headers)
        assert gw.key_lane({"id": kid, "name": "careerops:pool@apu-box-1"}) == "background"
        # ... found by id when the caller has no name to give
        assert gw.key_lane({"id": kid}) == "background"

    async def test_a_key_with_no_profile_at_all_is_covered_too(self):
        set_public(background_key_prefixes=["careerops:"])
        _raw, meta = gw.mint_key("careerops:new@apu-box-1")
        assert gw.key_lane({"id": int(meta["id"])}) == "background"

    async def test_the_match_is_a_prefix_and_ignores_case(self):
        set_public(background_key_prefixes=["CareerOps:"])
        for name, want in (("careerops:pool", "background"), ("CAREEROPS:x", "background"),
                           ("my-careerops:pool", "interactive"), ("athena", "interactive")):
            _raw, meta = gw.mint_key(name)
            assert gw.key_lane({"id": int(meta["id"])}) == want, name

    async def test_the_keys_own_lane_wins_over_the_prefix(self):
        set_public(background_key_prefixes=["careerops:"])
        _raw, meta = gw.mint_key("careerops:interactive-one")
        agent_row(int(meta["id"]), "interactive")
        assert gw.key_lane({"id": int(meta["id"])}) == "interactive"

    async def test_the_prefix_beats_fleet_key_lane_and_neither_needs_the_other(self):
        _raw, meta = gw.mint_key("careerops:fp")
        link_public(int(meta["id"]))
        assert gw.key_lane({"id": int(meta["id"])}) == "interactive"
        set_public(background_key_prefixes=["careerops:"])
        assert gw.key_lane({"id": int(meta["id"])}) == "background"

    @pytest.mark.parametrize("bad,needle", [
        ("careerops:", "must be a list"),
        ({"a": 1}, "must be a list"),
        ([""], "non-empty string"),
        ([7], "non-empty string"),
        (["x" * 65], "at most 64"),
        (["a:", "A:"], "twice"),
        (["p%d:" % i for i in range(17)], "more than 16"),
    ])
    async def test_the_put_refuses_a_malformed_list_and_stores_nothing(
            self, client, admin_headers, bad, needle):
        set_public(background_key_prefixes=["keep:"])
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"background_key_prefixes": bad})
        assert r.status_code == 400 and needle in r.json()["detail"], r.text
        assert gw.get_public_settings()["background_key_prefixes"] == ["keep:"]

    async def test_a_hand_edited_row_reads_leniently(self):
        set_public(background_key_prefixes=["ok:", "", 7, None, "ok:", "x" * 99])
        assert gw.get_public_settings()["background_key_prefixes"] == ["ok:"]
        set_public(background_key_prefixes="careerops:")
        assert gw.get_public_settings()["background_key_prefixes"] == []

    async def test_it_is_off_by_default_and_listed_with_the_defaults(self, client, admin_headers):
        assert gw.get_public_settings()["background_key_prefixes"] == []
        got = client.get("/admin/api/public/settings", headers=admin_headers).json()
        assert got["background_key_prefixes"] == []

    async def test_through_the_proxy_a_rotated_key_yields_the_reserved_slot(
            self, client, admin_headers, ai_max, monkeypatch):
        from test_lane_reserve import Engine, FLASH, chat
        Engine(monkeypatch)
        set_public(background_key_prefixes=["careerops:"])
        r = client.post("/admin/api/keys", headers=admin_headers,
                        json={"name": "careerops:rotated@apu-box-1"})
        raw, kid = r.json()["key"], int(r.json()["id"])
        client.put("/admin/api/agents/%d" % kid, headers=admin_headers,
                   json={"enabled": True, "prefer_hosts": ["apu-box-1"]})
        held = gw.lane_admit(FLASH, "interactive")           # one of the two slots
        r = chat(client, raw)
        assert r.status_code == 409 and r.json()["error"]["type"] == "lane_yield"
        held()


# ---------------------------------------------------------------------------
# the lane settings are checked on write
# ---------------------------------------------------------------------------

class TestTheLaneSettingsAreCheckedOnWrite:
    """fleet_key_lane 'backgound' was accepted (200) and stored as '', quietly
    putting every Fleet Pass key back in the interactive lane."""

    async def test_a_typo_is_a_400_and_the_working_value_stays(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"fleet_key_lane": "background"})
        assert r.status_code == 200 and r.json()["fleet_key_lane"] == "background"
        for bad in ("backgound", "banana", True, 1, [], {}):
            r = client.put("/admin/api/public/settings", headers=admin_headers,
                           json={"fleet_key_lane": bad})
            assert r.status_code == 400, bad
            assert "fleet_key_lane" in r.json()["detail"]
            assert gw.get_public_settings()["fleet_key_lane"] == "background", bad

    @pytest.mark.parametrize("sent,stored", [
        ("background", "background"), ("Background ", "background"),
        ("interactive", ""), ("", ""), (None, "")])
    async def test_the_valid_spellings_are_stored_canonically(
            self, client, admin_headers, sent, stored):
        set_public(fleet_key_lane="background")
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"fleet_key_lane": sent})
        assert r.status_code == 200 and r.json()["fleet_key_lane"] == stored

    @pytest.mark.parametrize("knob", ["lane_retry_after_s", "lane_queue_wait_s",
                                      "busy_cooldown_seconds"])
    @pytest.mark.parametrize("stored", ["Infinity", "-Infinity", "1e999", "NaN"])
    async def test_a_hand_edited_row_that_is_not_finite_reads_as_the_default_and_never_raises(
            self, knob, stored):
        """The PUT refuses these (below), and set_public_settings is the only
        writer; but a row edited by hand held int(inf), which is an
        OverflowError, not a ValueError, and made every reader of the settings
        raise."""
        gw.db_exec("DELETE FROM settings WHERE key='public'")
        gw.db_exec("INSERT INTO settings(key, value) VALUES('public', ?)",
                   ('{"%s": %s}' % (knob, stored),))
        got = gw.get_public_settings()                # raised OverflowError for the int knobs
        assert got[knob] == gw.DEFAULT_PUBLIC_SETTINGS[knob] or (
            isinstance(gw.DEFAULT_PUBLIC_SETTINGS[knob], float)
            and gw._PUBLIC_SETTING_BOUNDS[knob][0] <= got[knob] <= gw._PUBLIC_SETTING_BOUNDS[knob][1])

    @pytest.mark.parametrize("knob", ["lane_retry_after_s", "lane_queue_wait_s"])
    @pytest.mark.parametrize("bad", [True, False, "15", None, [], {}, float("nan")])
    async def test_a_number_of_seconds_is_a_number(self, client, admin_headers, knob, bad):
        before = gw.get_public_settings()[knob]
        content = json.dumps({knob: bad}, allow_nan=True)
        r = client.put("/admin/api/public/settings",
                       headers={**admin_headers, "Content-Type": "application/json"},
                       content=content)
        assert r.status_code == 400 and knob in r.json()["detail"], (bad, r.text)
        assert gw.get_public_settings()[knob] == before

    @pytest.mark.parametrize("knob,val,want", [
        ("lane_retry_after_s", 30, 30), ("lane_retry_after_s", 2.5, 2),
        ("lane_queue_wait_s", 0, 0), ("lane_queue_wait_s", 45.0, 45),
        ("lane_queue_wait_s", 99999, 3600)])             # still clamped, as before
    async def test_a_number_is_stored_and_clamped_as_before(
            self, client, admin_headers, knob, val, want):
        r = client.put("/admin/api/public/settings", headers=admin_headers, json={knob: val})
        assert r.status_code == 200 and r.json()[knob] == want


# ---------------------------------------------------------------------------
# a Fleet Pass caller is told "Box N", never a host name
# ---------------------------------------------------------------------------

class TestTheLaneMessagesNameNoBox:
    """lane_preempted_message and lane_yield_message embedded HOST_NAME. The
    hub passes a peer's framed lane_preempted error through to the caller
    untouched, so an employer-facing Fleet Pass stream preempted on apu-box-1 read
    the string 'apu-box-1' -- which public_alias exists to keep from them."""

    @pytest.mark.parametrize("host", ["apu-box-1", "server-1", "blackbox", "mac-desktop-1"])
    async def test_no_message_names_the_box(self, monkeypatch, host):
        monkeypatch.setattr(gw, "HOST_NAME", host)
        texts = [gw.lane_preempted_message(), gw.lane_yield_message("qwen3.8-flash-next"),
                 json.dumps(gw.lane_preempted_body()), gw.lane_busy_body()["error"]["message"],
                 gw.lane_yield_response("m").body.decode(),
                 gw.lane_preempted_response().body.decode()]
        for text in texts:
            assert host not in text, text

    async def test_the_wire_contract_fields_are_what_clients_parse(self):
        body = gw.lane_preempted_body()["error"]
        assert body["type"] == "lane_preempted" and body["code"] == "lane_preempted"
        assert body["message"].startswith("lane_preempted:")
        resp = gw.lane_yield_response("m")
        assert resp.status_code == 409 and resp.headers["retry-after"]
        assert json.loads(resp.body)["error"]["type"] == "lane_yield"

    async def test_a_fleet_pass_stream_cut_on_a_peer_reaches_the_caller_with_no_host_in_it(
            self, client, monkeypatch, frozen_routes):
        from test_lane_split import Fleet, post
        monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")        # the box that cut it
        frame = ("data: " + json.dumps(gw.lane_preempted_body()) + "\n\n").encode()

        def cut(request):
            return httpx.Response(
                200, request=request, headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n' + frame
                + b"data: [DONE]\n\n")
        Fleet(monkeypatch, [("apu-box-1", "m")], {"apu-box-1": [cut]})
        raw, meta = gw.mint_key("fleet-pass-jane")
        link_public(int(meta["id"]))
        set_public(fleet_key_lane="background")
        r = post(client, raw, stream=True)
        assert "lane_preempted" in r.text and "apu-box-1" not in r.text


class TestTheHoldEndsBeforeCloudflareGivesUp:
    """A request held with no byte sent for 120 s (the old default) reached a
    client of the public hostname as Cloudflare's 524 after about 100 s, not as
    the 503 lane_busy and Retry-After it is owed."""

    CLOUDFLARE_EDGE_TIMEOUT_S = 100

    async def test_the_default_hold_is_shorter_than_the_edge_timeout(self):
        assert gw.lane_queue_wait_s() < self.CLOUDFLARE_EDGE_TIMEOUT_S
        assert gw.get_public_settings()["lane_queue_wait_s"] == gw.lane_queue_wait_s()
        assert gw.DEFAULT_PUBLIC_SETTINGS["lane_queue_wait_s"] == gw.LANE_QUEUE_WAIT_DEFAULT

    @pytest.mark.parametrize("junk", ["soon", None, [], {}, float("nan"), -1])
    async def test_a_hand_edited_value_falls_back_to_a_default_that_is_also_shorter(self, junk):
        set_public(lane_queue_wait_s=junk)
        assert gw.lane_queue_wait_s() < self.CLOUDFLARE_EDGE_TIMEOUT_S

    async def test_an_operator_may_still_raise_it_for_tailnet_only_callers(
            self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"lane_queue_wait_s": 300})
        assert r.status_code == 200 and gw.lane_queue_wait_s() == 300
