"""busy_fallbacks: when every box that serves a model is full for the request's
lane, the operator's own list of stand-ins answers instead.

Flash-Next lives on one box (apu-box-1, two decode slots). An agent whose turn
arrives while both slots are held by other interactive work used to queue in
llama.cpp behind them. The public setting busy_fallbacks names, per model, the
substitutes to try -- {"qwen3.8-flash-next": ["qwen3.8-9b-distill"]} -- and the
hub, with substitute_when_busy on and no X-Fleet-No-Fallback from the caller,
sends the request to the first one that qualifies: the key may use it, it is
not a private model, one of its boxes is free for this lane and not cooling,
and that box's KNOWN context window holds the prompt and the reply. The swap is
disclosed exactly as pick_fallback's are (X-Fleet-Fallback, x_fleet, the usage
row's fallback_from). Nothing qualifying leaves the request exactly as it was.

Run with: cd gateway && python -m pytest tests/test_busy_fallbacks.py -q
"""
from __future__ import annotations

import json
import time

import httpx
import pytest

import app as gw
from test_lane_reserve import CHAT_OK, FLASH, agent_row

NINE_B = "qwen3.8-9b-distill"
ALT = "qwen3.5-4b"
pytestmark = pytest.mark.asyncio

BIG = 40_000      # characters of prompt: roughly 14k estimated tokens


def sized(n_chars: int) -> list[dict]:
    return [{"role": "user", "content": "x" * n_chars}]


class World:
    """A hub with a fixed routing table and a fake HTTP world behind it.

    `serves` is {model name: [(host, fleet id), ...]}; what a name resolves to is
    exactly that, nothing is looked up. `slots` and `ctx` are keyed (host, fleet
    id). Every POST to a peer is recorded and answered with CHAT_OK."""

    def __init__(self, monkeypatch, serves, slots=None, ctx=None, plans=None):
        self.serves = serves
        self.plans = plans or {}        # host -> answers in turn (the last repeats); callables get the request
        self.resolved: list[tuple[str, object]] = []      # (model, ladder) of every resolve
        self.sent: list[dict] = []
        pairs = {p for ps in serves.values() for p in ps}
        cap = {p: (slots or {}).get(p, 1) for p in pairs}
        gw._routes_cache.update(
            cap=cap, ctx=dict(ctx or {}),
            running={h: {f for hh, f in pairs if hh == h} for h, _ in pairs},
            reachable={h or gw.HOST_NAME for h, _ in pairs})
        gw._inflight.clear()
        gw._inflight_bg.clear()
        gw._peer_load.clear()
        gw._host_cooldown.clear()
        gw._busy_fallback_log.clear()
        gw._busy_fallback_total = 0

        async def _resolve(model, **kw):
            self.resolved.append((model, kw.get("ladder")))
            return list(self.serves.get(model, []))

        async def _pk(cand):
            return "k"

        async def _no_swap(*a, **kw):          # pick_fallback has its own tests
            return None

        async def _send(client_self, request, stream=False, **kw):
            if request.method != "POST":
                return httpx.Response(200, request=request, json={})
            base = str(client_self.base_url)
            host = base.split("//")[1].split(":")[0] if "//" in base else ""
            body = json.loads(request.content or b"{}")
            self.sent.append({"host": host, "model": body.get("model"),
                              "headers": dict(request.headers), "stream": body.get("stream")})
            if host in self.plans:
                plan = self.plans[host]
                item = plan[min(self.hosts.count(host) - 1, len(plan) - 1)]
                return item(request) if callable(item) else item
            if body.get("stream"):
                resp = httpx.Response(200, request=request,
                                      headers={"content-type": "text/event-stream"},
                                      content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                                              b"data: [DONE]\n\n")
                return resp
            return httpx.Response(200, request=request, json=dict(CHAT_OK, model=body.get("model")))

        monkeypatch.setattr(gw, "resolve_targets", _resolve)
        monkeypatch.setattr(gw, "pick_fallback", _no_swap)
        monkeypatch.setattr(gw, "load_peers", lambda: [
            {"name": h, "url": "http://%s:8080" % h, "token": "t"}
            for h in sorted({h for h, _ in pairs if h})])
        monkeypatch.setattr(gw, "peer_inference_key", _pk)
        monkeypatch.setattr(httpx.AsyncClient, "send", _send)

    @property
    def hosts(self) -> list[str]:
        return [s["host"] for s in self.sent]


@pytest.fixture(autouse=True)
def _tidy(frozen_routes):
    yield
    gw._inflight.clear()
    gw._inflight_bg.clear()
    gw._peer_load.clear()
    gw._host_cooldown.clear()
    gw._busy_fallback_log.clear()
    gw._busy_fallback_total = 0


def core(monkeypatch, **kw) -> World:
    """Flash-Next on apu-box-1 (two slots, a lane reserve of one), the 9B on
    mac-desktop-1 with 32k of context; busy_fallbacks as the live fleet will have it."""
    gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
    serves = {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)]}
    return World(monkeypatch, serves,
                 slots={("apu-box-1", FLASH): 2, ("mac-desktop-1", NINE_B): 1},
                 ctx={("apu-box-1", FLASH): 131072, ("mac-desktop-1", NINE_B): 32768, **kw.pop("ctx", {})},
                 **kw)


def fill_ai_max(n: int = 2, background: int = 0) -> None:
    """apu-box-1 is serving `n` requests, `background` of them background work, as
    the box itself reports it (the hub sees direct callers that way)."""
    gw._inflight["apu-box-1"] = n
    gw._note_peer_load("apu-box-1", n, background)


def ask(client, raw: str, model: str = FLASH, headers=None, stream=False, content="hi", **extra):
    return client.post("/v1/chat/completions",
                       headers={"Authorization": "Bearer " + raw, **(headers or {})},
                       json={"model": model, "stream": stream,
                             "messages": [{"role": "user", "content": content}], **extra})


def athena(allowed=None):
    raw, meta = gw.mint_key("athena", allowed_models=allowed)
    return raw, int(meta["id"])


def swapped(r) -> bool:
    return "reason=busy" in r.headers.get("x-fleet-fallback", "")


# ---------------------------------------------------------------------------
# the setting
# ---------------------------------------------------------------------------

class TestTheSetting:
    async def test_it_is_empty_by_default(self):
        assert gw.get_public_settings()["busy_fallbacks"] == {}
        assert gw.DEFAULT_PUBLIC_SETTINGS["busy_fallbacks"] == {}

    async def test_it_round_trips_through_the_settings_api(self, client, admin_headers):
        want = {FLASH: [NINE_B, ALT], "qwen3.8-27b": [NINE_B]}
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"busy_fallbacks": want})
        assert r.status_code == 200, r.text
        assert r.json()["busy_fallbacks"] == want
        got = client.get("/admin/api/public/settings", headers=admin_headers).json()
        assert got["busy_fallbacks"] == want
        assert gw.get_public_settings()["busy_fallbacks"] == want
        # the order of the substitutes is the order of preference
        assert list(got["busy_fallbacks"][FLASH]) == [NINE_B, ALT]

    async def test_it_is_cleared_by_an_empty_object(self, client, admin_headers):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"busy_fallbacks": {}})
        assert r.status_code == 200 and r.json()["busy_fallbacks"] == {}

    async def test_another_setting_leaves_it_alone(self, client, admin_headers):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        client.put("/admin/api/public/settings", headers=admin_headers,
                   json={"lane_retry_after_s": 20})
        assert gw.get_public_settings()["busy_fallbacks"] == {FLASH: [NINE_B]}

    async def test_names_are_trimmed(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"busy_fallbacks": {"  " + FLASH + " ": [" " + NINE_B + "  "]}})
        assert r.json()["busy_fallbacks"] == {FLASH: [NINE_B]}

    @pytest.mark.parametrize("bad,needle", [
        (["a"], "must be an object"),
        ("flash", "must be an object"),
        (7, "must be an object"),
        ({"": [NINE_B]}, "non-empty string"),
        ({"x" * 201: [NINE_B]}, "at most 200"),
        ({FLASH: NINE_B}, "must be a list"),
        ({FLASH: [7]}, "non-empty model id string"),
        ({FLASH: [""]}, "non-empty model id string"),
        ({FLASH: [NINE_B, NINE_B]}, "twice"),
        ({FLASH: [FLASH]}, "lists itself"),
        ({FLASH: ["y" * 201]}, "non-empty model id string"),
        ({FLASH: ["s%d" % i for i in range(9)]}, "more than 8 substitutes"),
        ({"m%d" % i: [NINE_B] for i in range(33)}, "more than 32 models"),
    ])
    async def test_the_put_refuses_a_malformed_map_and_stores_nothing(
            self, client, admin_headers, bad, needle):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [ALT]}})
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"busy_fallbacks": bad})
        assert r.status_code == 400, r.text
        assert needle in r.json()["detail"], r.json()
        assert gw.get_public_settings()["busy_fallbacks"] == {FLASH: [ALT]}   # untouched

    async def test_a_hand_edited_row_is_read_leniently_and_never_breaks_routing(self):
        gw.set_public_settings({"busy_fallbacks": {
            FLASH: [NINE_B, "", 5, NINE_B, FLASH, ALT], "": [NINE_B], "bad": "text",
            "empty": []}})
        # the junk is dropped, the good entries kept in order
        assert gw.get_public_settings()["busy_fallbacks"] == {FLASH: [NINE_B, ALT]}
        gw.db_exec("UPDATE settings SET value=? WHERE key='public'",
                   (json.dumps({"busy_fallbacks": "not even an object"}),))
        assert gw.get_public_settings()["busy_fallbacks"] == {}
        gw.db_exec("UPDATE settings SET value=? WHERE key='public'",
                   (json.dumps({"busy_fallbacks": None}),))
        assert gw.get_public_settings()["busy_fallbacks"] == {}

    async def test_lenient_and_strict_agree_on_a_good_map(self):
        good = {FLASH: [NINE_B, ALT]}
        assert gw.clean_busy_fallbacks(good) == good
        assert gw.clean_busy_fallbacks(good, strict=True) == good
        assert gw.clean_busy_fallbacks(None, strict=True) == {}
        assert gw.clean_busy_fallbacks("", strict=True) == {}

    async def test_more_than_the_caps_is_cut_when_lenient(self):
        subs = ["s%d" % i for i in range(12)]
        assert len(gw.clean_busy_fallbacks({FLASH: subs})[FLASH]) == gw.BUSY_FALLBACK_MAX_SUBS
        many = {"m%d" % i: [NINE_B] for i in range(40)}
        assert len(gw.clean_busy_fallbacks(many)) == gw.BUSY_FALLBACK_MAX_MODELS


# ---------------------------------------------------------------------------
# on the wire
# ---------------------------------------------------------------------------

class TestTheSubstitutionOnTheWire:
    async def test_both_slots_held_the_substitute_answers_and_says_so(
            self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert r.status_code == 200, r.text
        assert w.hosts == ["mac-desktop-1"] and w.sent[0]["model"] == NINE_B      # the body's model is rewritten
        hdr = r.headers["x-fleet-fallback"]
        assert "requested=" + FLASH in hdr and "served=" + NINE_B in hdr
        assert "host=mac-desktop-1" in hdr and "reason=busy" in hdr
        xf = r.json()["x_fleet"]
        assert xf["requested"] == FLASH and xf["served"] == NINE_B
        assert xf["reason"] == "busy" and xf["host"] == "mac-desktop-1"
        rows = gw.db_query("SELECT fallback_from, status FROM usage ORDER BY id DESC LIMIT 1")
        assert rows[0]["fallback_from"] == FLASH and rows[0]["status"] == 200
        assert gw._busy_fallback_total == 1
        rec = gw._busy_fallback_log[-1]
        assert rec["requested"] == FLASH and rec["served"] == NINE_B
        assert rec["lane"] == "interactive" and rec["hosts"] == ["mac-desktop-1"]
        assert gw._inflight.get("mac-desktop-1", 0) == 0                     # released

    async def test_the_reply_carries_the_notice_when_that_is_on(self, client, monkeypatch):
        core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        text = r.json()["choices"][0]["message"]["content"]
        assert gw.get_public_settings()["fallback_notice"] is True
        assert text.startswith("[Fleet notice: " + FLASH + " was not available")
        assert NINE_B in text.split("]")[0]
        gw.set_public_settings({"fallback_notice": False})
        r = ask(client, raw)
        assert r.json()["choices"][0]["message"]["content"] == "hi"
        assert swapped(r)                                              # still disclosed in the headers

    async def test_a_streamed_request_is_substituted_too(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, stream=True)
        assert r.status_code == 200
        assert w.hosts == ["mac-desktop-1"] and swapped(r)
        assert "data: [DONE]" in r.text
        rows = gw.db_query("SELECT fallback_from, stream FROM usage ORDER BY id DESC LIMIT 1")
        assert rows[0]["fallback_from"] == FLASH and rows[0]["stream"] == 1

    async def test_a_free_slot_means_nothing_is_substituted(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(1)
        r = ask(client, raw)
        assert r.status_code == 200 and w.hosts == ["apu-box-1"]
        assert "x-fleet-fallback" not in r.headers and "x_fleet" not in r.json()
        assert gw._busy_fallback_total == 0

    async def test_every_box_has_to_be_full_not_just_one(self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        # (the real resolver lists a free box before a full one)
        w = World(monkeypatch, {FLASH: [("server-1", FLASH), ("apu-box-1", FLASH)],
                                NINE_B: [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2, ("server-1", FLASH): 2, ("mac-desktop-1", NINE_B): 1},
                  ctx={("mac-desktop-1", NINE_B): 32768})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert w.hosts == ["server-1"] and not swapped(r)
        gw._inflight["server-1"] = 2                                   # now both are full
        r = ask(client, raw)
        assert w.hosts[-1] == "mac-desktop-1" and swapped(r)

    async def test_no_fallback_header_opts_out(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(2)
        for value in ("1", "true", "yes"):
            r = ask(client, raw, headers={"X-Fleet-No-Fallback": value})
            assert r.status_code == 200 and not swapped(r)
        assert set(w.hosts) == {"apu-box-1"}
        for off in ("0", "false", "no", ""):                           # these do NOT opt out
            r = ask(client, raw, headers={"X-Fleet-No-Fallback": off})
            assert swapped(r), off

    async def test_the_body_field_opts_out_for_a_caller_with_no_headers(
            self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, fleet_no_fallback=True)
        assert not swapped(r) and w.hosts == ["apu-box-1"]

    async def test_substitute_when_busy_off_switches_it_off(self, client, monkeypatch):
        w = core(monkeypatch)
        gw.set_public_settings({"substitute_when_busy": False})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert not swapped(r) and w.hosts == ["apu-box-1"]

    async def test_an_empty_map_is_inert(self, client, monkeypatch):
        w = core(monkeypatch)
        gw.set_public_settings({"busy_fallbacks": {}})
        raw, _ = athena()
        fill_ai_max(2)
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]

    async def test_a_model_with_no_entry_is_inert(self, client, monkeypatch):
        w = World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], "other": [("apu-box-1", "other")],
                                NINE_B: [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2, ("apu-box-1", "other"): 1},
                  ctx={("mac-desktop-1", NINE_B): 32768})
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, model="other")
        assert not swapped(r) and w.hosts == ["apu-box-1"]

    async def test_pick_fallback_having_swapped_it_already_the_busy_list_is_not_asked(
            self, client, monkeypatch):
        core(monkeypatch)
        calls: list = []
        real = gw.busy_fallback_decide

        async def spy(*a, **kw):
            calls.append(1)
            return await real(*a, **kw)
        monkeypatch.setattr(gw, "busy_fallback_decide", spy)
        row = gw.public_catalogue()["by_public"][NINE_B]

        async def swap(*a, **kw):
            return row
        monkeypatch.setattr(gw, "pick_fallback", swap)
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert r.status_code == 200 and calls == []
        assert "x-fleet-fallback" in r.headers and "reason=busy" not in r.headers["x-fleet-fallback"]

    async def test_no_qualifying_substitute_the_request_goes_where_it_always_did(
            self, client, monkeypatch):
        w = core(monkeypatch)
        gw._routes_cache["ctx"][("mac-desktop-1", NINE_B)] = 1024            # too small for anything
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, content="x" * 8000)
        assert r.status_code == 200 and w.hosts == ["apu-box-1"] and not swapped(r)
        assert gw._busy_fallback_total == 0

    async def test_a_background_key_is_never_given_a_stand_in(self, client, monkeypatch):
        """One request in makes apu-box-1 full for background work (the reserve),
        and that is exactly when a downstream-app request would be handed to the 9B
        with a [Fleet notice] written into its text. Background work waits (the
        hold, then lane_busy); the list is the agents' relief valve. Whether or
        not it sends X-Fleet-No-Fallback, it goes to the box it asked for."""
        w = core(monkeypatch)
        raw, meta = gw.mint_key("careerops:pool@apu-box-1")
        agent_row(int(meta["id"]), "background")
        fill_ai_max(1)
        r = ask(client, raw)
        assert not swapped(r) and w.hosts == ["apu-box-1"]
        assert gw._busy_fallback_total == 0
        r = ask(client, raw, headers={"X-Fleet-No-Fallback": "1"})
        assert not swapped(r) and w.hosts[-1] == "apu-box-1"
        athena_raw, _ = athena()                                       # the same load, interactive
        r = ask(client, athena_raw)
        assert not swapped(r) and w.hosts[-1] == "apu-box-1"              # one in is not full for it
        fill_ai_max(2)
        r = ask(client, athena_raw)                                    # two in is
        assert swapped(r) and w.hosts[-1] == "mac-desktop-1"
        assert gw._busy_fallback_log[-1]["lane"] == "interactive"

    async def test_a_key_in_the_background_by_prefix_is_never_given_one_either(
            self, client, monkeypatch):
        """The lane is what decides, wherever the lane came from."""
        w = core(monkeypatch)
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]},
                                "background_key_prefixes": ["careerops:"]})
        raw, _meta = gw.mint_key("careerops:scan-evaluate@mini-pc-1")      # no agent row at all
        fill_ai_max(2)
        r = ask(client, raw)
        assert not swapped(r) and w.hosts == ["apu-box-1"] and gw._busy_fallback_total == 0


# ---------------------------------------------------------------------------
# which substitute
# ---------------------------------------------------------------------------

class TestWhichSubstitute:
    @pytest.fixture
    def three(self, monkeypatch):
        """Flash-Next full; the 9B and the 4B both on their own boxes."""
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B, ALT]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)],
                   ALT: [("mini-pc-1", ALT)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 32768, ("mini-pc-1", ALT): 8192})
        fill_ai_max(2)
        return w

    async def test_the_first_listed_that_qualifies_wins(self, client, three):
        raw, _ = athena()
        r = ask(client, raw)
        assert three.hosts == ["mac-desktop-1"] and "served=" + NINE_B in r.headers["x-fleet-fallback"]

    async def test_the_next_one_is_tried_when_the_first_is_full(self, client, three):
        gw._inflight["mac-desktop-1"] = 1
        raw, _ = athena()
        r = ask(client, raw)
        assert three.hosts == ["mini-pc-1"] and "served=" + ALT in r.headers["x-fleet-fallback"]

    async def test_a_cooling_box_is_skipped(self, client, three):
        gw._host_cooldown["mac-desktop-1"] = time.time() + 60
        raw, _ = athena()
        r = ask(client, raw)
        assert three.hosts == ["mini-pc-1"] and swapped(r)

    async def test_everything_listed_is_full_the_request_stays_put(self, client, three):
        gw._inflight["mac-desktop-1"] = 1
        gw._inflight["mini-pc-1"] = 1
        raw, _ = athena()
        r = ask(client, raw)
        assert three.hosts == ["apu-box-1"] and not swapped(r)

    async def test_a_substitute_is_judged_for_the_lane_it_is_asked_in(self, client, monkeypatch):
        """The substitute is on the SAME box, full just the same: no stand-in. (A
        background request is never given one, whatever the load: see
        test_a_background_key_is_never_given_a_stand_in.)"""
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        w = World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], NINE_B: [("apu-box-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2, ("apu-box-1", NINE_B): 2},
                  ctx={("apu-box-1", NINE_B): 32768})
        raw, _kid = athena()
        fill_ai_max(2)
        # two in: full for the interactive key on BOTH models (same box): no stand-in
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]

    async def test_a_substitute_is_never_chained(self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B], NINE_B: [ALT]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)],
                   ALT: [("mini-pc-1", ALT)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 32768, ("mini-pc-1", ALT): 32768})
        raw, _ = athena()
        fill_ai_max(2)
        gw._inflight["mac-desktop-1"] = 1                                    # the 9B is full too
        r = ask(client, raw)
        assert w.hosts == ["apu-box-1"] and not swapped(r)               # not on to the 4B

    async def test_the_substitute_must_not_be_the_model_asked_for(self, client, monkeypatch):
        w = core(monkeypatch)
        gw.db_exec("UPDATE settings SET value=? WHERE key='public'",
                   (json.dumps({"busy_fallbacks": {FLASH: [FLASH]}}),))   # a hand edit
        # lenient reading drops the self entry, leaving no substitute at all
        assert gw.get_public_settings()["busy_fallbacks"] == {}
        raw, _ = athena()
        fill_ai_max(2)
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]

    async def test_a_target_in_the_substitute_that_is_the_same_weights_does_not_count(
            self, monkeypatch):
        """An alias of the requested model is the requested model."""
        gw.set_public_settings({"busy_fallbacks": {FLASH: ["flash"]}})
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "aliases": ["flash"]}])
        World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], "flash": [("apu-box-1", FLASH)]},
              slots={("apu-box-1", FLASH): 2}, ctx={("apu-box-1", FLASH): 131072})
        fill_ai_max(2)
        raw, _ = athena()
        row = gw.db_query("SELECT * FROM api_keys WHERE id=?", (athena_id(raw),))[0]
        dec = await gw.busy_fallback_decide(row, None, FLASH, [("apu-box-1", FLASH)], 10, 256,
                                            explain=True)
        assert dec["substitute"] == "" and "asked for" in dec["candidates"][0]["why"]


def athena_id(raw: str) -> int:
    return int(gw.db_query("SELECT id FROM api_keys WHERE key_hash=?", (gw.hash_key(raw),))[0]["id"])


# ---------------------------------------------------------------------------
# who may be offered what
# ---------------------------------------------------------------------------

class TestWhoMayBeOffered:
    async def test_the_key_must_be_allowed_the_substitute(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, _ = athena(allowed=[FLASH])               # the list the key bought
        fill_ai_max(2)
        r = ask(client, raw)
        assert r.status_code == 200 and w.hosts == ["apu-box-1"] and not swapped(r)
        raw2, _ = athena(allowed=[FLASH, NINE_B])
        assert swapped(ask(client, raw2)) and w.hosts[-1] == "mac-desktop-1"

    async def test_a_listed_role_word_covers_the_substitutes_it_stands_for(
            self, client, monkeypatch):
        """allowed_models may name a class ('small' = the 9B and friends)."""
        w = core(monkeypatch)
        raw, _ = athena(allowed=[FLASH, "small"])
        fill_ai_max(2)
        assert swapped(ask(client, raw)) and w.hosts == ["mac-desktop-1"]

    async def test_the_agent_profile_list_is_held_to_as_well(self, client, monkeypatch):
        w = core(monkeypatch)
        raw, kid = athena()
        agent_row(kid, "")
        gw.db_exec("UPDATE agents SET allowed_models=? WHERE key_id=?",
                   (json.dumps([FLASH]), kid))
        fill_ai_max(2)
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]
        gw.db_exec("UPDATE agents SET allowed_models=? WHERE key_id=?",
                   (json.dumps([FLASH, NINE_B]), kid))
        assert swapped(ask(client, raw))

    async def test_the_next_listed_substitute_is_tried_when_the_first_is_not_allowed(
            self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B, ALT]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)],
                   ALT: [("mini-pc-1", ALT)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 32768, ("mini-pc-1", ALT): 32768})
        raw, _ = athena(allowed=[FLASH, ALT])
        fill_ai_max(2)
        r = ask(client, raw)
        assert w.hosts == ["mini-pc-1"] and "served=" + ALT in r.headers["x-fleet-fallback"]

    async def test_a_private_model_is_never_offered(self, client, monkeypatch):
        w = core(monkeypatch)
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": NINE_B, "enabled": True, "private": True}])
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert not swapped(r) and w.hosts == ["apu-box-1"]

    async def test_a_private_alias_is_private_too(self, client, monkeypatch):
        w = core(monkeypatch)
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": "persona-x", "enabled": True, "private": True, "aliases": [NINE_B]}])
        raw, _ = athena()
        fill_ai_max(2)
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]

    async def test_a_private_model_on_this_box_is_cut_from_the_targets(self, monkeypatch):
        """A substitute whose only box is this one, serving it privately."""
        gw.set_public_settings({"busy_fallbacks": {FLASH: [ALT]}})
        World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], ALT: [("", "persona-x")]},
              slots={("apu-box-1", FLASH): 2}, ctx={("", "persona-x"): 32768})
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": "persona-x", "enabled": True, "private": True}])
        fill_ai_max(2)
        raw, _ = athena()
        row = gw.db_query("SELECT * FROM api_keys WHERE id=?", (athena_id(raw),))[0]
        dec = await gw.busy_fallback_decide(row, None, FLASH, [("apu-box-1", FLASH)], 10, 256,
                                            explain=True)
        assert dec["substitute"] == "" and dec["candidates"][0]["why"] == "no box serves it for this key"

    async def test_a_disabled_private_record_does_not_hide_a_public_model(
            self, client, monkeypatch):
        w = core(monkeypatch)
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": NINE_B, "enabled": False, "private": True}])
        raw, _ = athena()
        fill_ai_max(2)
        assert swapped(ask(client, raw)) and w.hosts == ["mac-desktop-1"]


class TestTheAgentsExcludedHostsHoldForTheSubstituteToo:
    """Review finding: the exclusion was applied to the qualifying list only
    when it had more than one entry, so with the 9B on hosta (excluded) and hostb
    (full), the one qualifying box was hosta and the request was sent there."""

    def _world(self, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        return World(monkeypatch,
                     {FLASH: [("apu-box-1", FLASH)],
                      NINE_B: [("hosta", NINE_B), ("hostb", NINE_B)]},
                     slots={("apu-box-1", FLASH): 2},
                     ctx={("hosta", NINE_B): 32768, ("hostb", NINE_B): 32768})

    def _profile(self, kid: int, **cols) -> dict:
        agent_row(kid, "")
        for col, val in cols.items():
            gw.db_exec("UPDATE agents SET " + col + "=? WHERE key_id=?", (json.dumps(val), kid))
        return gw.get_agent(kid)

    async def _decide(self, kid, agent, explain=False):
        row = gw.db_query("SELECT * FROM api_keys WHERE id=?", (kid,))[0]
        return await gw.busy_fallback_decide(
            row, agent, FLASH, [("apu-box-1", FLASH)], 100, 256, explain=explain)

    async def test_an_excluded_box_is_never_the_substitutes_target_even_when_it_is_the_only_free_one(
            self, monkeypatch):
        self._world(monkeypatch)
        _raw, kid = athena()
        agent = self._profile(kid, exclude_hosts=["hosta"])
        gw._inflight["hostb"] = 1                      # the only other box is full
        fill_ai_max(2)
        dec = await self._decide(kid, agent)
        assert dec["substitute"] == "" and dec["_targets"] == []
        assert "no box that is free" in dec["candidates"][0]["why"]

    async def test_with_a_free_box_that_is_not_excluded_the_substitute_goes_there(
            self, monkeypatch):
        self._world(monkeypatch)
        _raw, kid = athena()
        agent = self._profile(kid, exclude_hosts=["hosta"])
        fill_ai_max(2)
        dec = await self._decide(kid, agent)
        assert dec["substitute"] == NINE_B and dec["_targets"] == [("hostb", NINE_B)]

    async def test_every_box_excluded_says_so(self, monkeypatch):
        self._world(monkeypatch)
        _raw, kid = athena()
        agent = self._profile(kid, exclude_hosts=["hosta", "hostb"])
        fill_ai_max(2)
        dec = await self._decide(kid, agent, explain=True)
        assert dec["substitute"] == "" and dec["would_substitute"] == ""
        assert "exclude_hosts" in dec["candidates"][0]["why"]

    async def test_through_the_proxy_the_request_stays_where_it_was_asked_for(
            self, client, monkeypatch):
        w = self._world(monkeypatch)
        raw, kid = athena()
        self._profile(kid, exclude_hosts=["hosta"])
        gw._inflight["hostb"] = 1
        fill_ai_max(2)
        r = ask(client, raw)
        assert r.status_code == 200 and not swapped(r)
        assert w.hosts == ["apu-box-1"]                   # never the excluded hosta

    async def test_no_profile_no_exclusion(self, monkeypatch):
        self._world(monkeypatch)
        _raw, kid = athena()
        fill_ai_max(2)
        gw._inflight["hostb"] = 1
        dec = await self._decide(kid, None)
        assert dec["_targets"] == [("hosta", NINE_B)]


# ---------------------------------------------------------------------------
# does the prompt fit
# ---------------------------------------------------------------------------

class TestDoesThePromptFit:
    PAYLOAD = {"model": FLASH, "max_tokens": 300,
               "messages": [{"role": "user", "content": "x" * 3000}]}

    def need(self) -> int:
        return gw.estimate_prompt_tokens(self.PAYLOAD) + 300

    async def _go(self, client, monkeypatch, ctx):
        World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)]},
              slots={("apu-box-1", FLASH): 2},
              ctx={("mac-desktop-1", NINE_B): ctx} if ctx is not None else {})
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        raw, _ = athena()
        fill_ai_max(2)
        return ask(client, raw, content=self.PAYLOAD["messages"][0]["content"], max_tokens=300)

    async def test_it_fits_when_the_known_window_holds_the_prompt_and_the_reply(
            self, client, monkeypatch):
        r = await self._go(client, monkeypatch, self.need())          # exactly
        assert swapped(r)

    async def test_one_token_short_is_too_small(self, client, monkeypatch):
        r = await self._go(client, monkeypatch, self.need() - 1)
        assert not swapped(r) and r.status_code == 200

    async def test_an_unreported_window_does_not_count(self, client, monkeypatch):
        """A wrong guess there is a silent truncation."""
        r = await self._go(client, monkeypatch, None)
        assert not swapped(r)

    async def test_a_zero_window_is_unreported(self, client, monkeypatch):
        r = await self._go(client, monkeypatch, 0)
        assert not swapped(r)

    async def test_the_window_remembered_from_before_counts(self, client, monkeypatch):
        """host_model_ctx: the live table first, then what the hub remembered
        from earlier sweeps."""
        World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)]},
              slots={("apu-box-1", FLASH): 2}, ctx={})
        monkeypatch.setattr(gw, "known_model_ctx", lambda: {NINE_B: {"mac-desktop-1": 32768}})
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        raw, _ = athena()
        fill_ai_max(2)
        assert swapped(ask(client, raw))

    async def test_a_big_prompt_skips_the_small_window_for_the_next_substitute(
            self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [ALT, NINE_B]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)],
                   ALT: [("mini-pc-1", ALT)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 65536, ("mini-pc-1", ALT): 4096})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, content="x" * BIG)
        assert w.hosts == ["mac-desktop-1"] and "served=" + NINE_B in r.headers["x-fleet-fallback"]
        r = ask(client, raw, content="short")                         # the small one fits this
        assert w.hosts[-1] == "mini-pc-1"

    async def test_it_is_the_target_the_decision_would_use_whose_window_counts(
            self, client, monkeypatch):
        """A substitute on two boxes: the free one with room answers, not the
        free one without."""
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)],
                   NINE_B: [("mac-desktop-1", NINE_B), ("mini-pc-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 2048, ("mini-pc-1", NINE_B): 65536})
        raw, _ = athena()
        fill_ai_max(2)
        ask(client, raw, content="x" * 9000)
        assert w.hosts == ["mini-pc-1"]


# ---------------------------------------------------------------------------
# the names a model is known by
# ---------------------------------------------------------------------------

class TestTheNamesAModelGoesBy:
    async def test_the_request_may_use_a_public_id_where_the_entry_has_a_fleet_id(
            self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {"gemma-4-26b": [NINE_B]}})
        w = World(monkeypatch,
                  {"gemma4-26b-a4b": [("apu-box-1", "gemma-4-26b")],
                   NINE_B: [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", "gemma-4-26b"): 1}, ctx={("mac-desktop-1", NINE_B): 32768})
        raw, _ = athena()
        gw._inflight["apu-box-1"] = 1
        r = ask(client, raw, model="gemma4-26b-a4b")                  # the catalogue's public id
        assert swapped(r) and w.hosts == ["mac-desktop-1"]

    async def test_the_request_may_use_a_fleet_id_where_the_entry_has_a_public_id(
            self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {"gemma4-26b-a4b": [NINE_B]}})
        World(monkeypatch,
                  {"gemma4:26b": [("apu-box-1", "gemma4:26b")], NINE_B: [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", "gemma4:26b"): 1}, ctx={("mac-desktop-1", NINE_B): 32768})
        raw, _ = athena()
        gw._inflight["apu-box-1"] = 1
        assert swapped(ask(client, raw, model="gemma4:26b"))

    async def test_a_substitute_may_be_named_by_a_public_id_or_a_fleet_spelling(
            self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: ["qwen3.8-9B"]}})  # a fleet spelling of the 9B
        World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], "qwen3.8-9B": [("mac-desktop-1", "qwen3.8-9B")]},
                  slots={("apu-box-1", FLASH): 2}, ctx={("mac-desktop-1", "qwen3.8-9B"): 32768})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert swapped(r) and "served=qwen3.8-9B" in r.headers["x-fleet-fallback"]

    async def test_a_local_alias_of_the_asked_model_matches_its_entry(
            self, client, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "aliases": ["flash"]}])
        w = core(monkeypatch)
        w.serves["flash"] = [("apu-box-1", FLASH)]
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, model="flash")
        assert swapped(r) and w.hosts == ["mac-desktop-1"]

    async def test_a_role_word_asked_for_is_matched_by_its_own_entry(
            self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {"deep": [NINE_B]}})
        w = World(monkeypatch,
                  {"deep": [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2}, ctx={("mac-desktop-1", NINE_B): 32768})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw, model="deep")
        assert swapped(r) and w.hosts == ["mac-desktop-1"]
        assert "requested=deep" in r.headers["x-fleet-fallback"]

    async def test_a_role_word_may_be_the_substitute(self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: ["small"]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], "small": [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2}, ctx={("mac-desktop-1", NINE_B): 32768})
        raw, _ = athena()
        fill_ai_max(2)
        r = ask(client, raw)
        assert swapped(r) and w.hosts == ["mac-desktop-1"] and w.sent[0]["model"] == NINE_B
        assert "served=small" in r.headers["x-fleet-fallback"]

    async def test_a_substitute_keeps_the_ladder_it_was_judged_by_when_the_request_is_held(
            self, client, monkeypatch):
        """A key allowed some members of a class (not the word itself) is served
        only by those members; the decision found boxes within that ladder, and a
        request that is then held and resolved again must stay inside it."""
        monkeypatch.setattr(gw, "LANE_HOLD_POLL_S", 0.05)
        gw.set_public_settings({"busy_fallbacks": {FLASH: ["small"]}, "lane_queue_wait_s": 5})

        def yield_409(request):
            return httpx.Response(409, request=request, headers={"Retry-After": "1"},
                                  json={"error": {"message": "x", "type": "lane_yield",
                                                  "code": "lane_yield"}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], "small": [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2}, ctx={("mac-desktop-1", NINE_B): 32768},
                  plans={"mac-desktop-1": [yield_409, yield_409,
                                     lambda r: httpx.Response(200, request=r, json=CHAT_OK)]})
        raw, _kid = athena(allowed=[FLASH, NINE_B])
        fill_ai_max(2)                                  # full for an interactive key
        r = ask(client, raw)
        assert r.status_code == 200 and swapped(r) and w.hosts == ["mac-desktop-1"] * 3
        asked = [lad for model, lad in w.resolved if model == "small"]
        assert len(asked) >= 2                          # the decision, then the re-resolves
        assert all(lad == (NINE_B,) for lad in asked), asked

    async def test_a_role_word_the_key_may_not_use_is_not_offered(self, client, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: ["small"]}})
        w = World(monkeypatch,
                  {FLASH: [("apu-box-1", FLASH)], "small": [("mac-desktop-1", NINE_B)]},
                  slots={("apu-box-1", FLASH): 2}, ctx={("mac-desktop-1", NINE_B): 32768})
        raw, _ = athena(allowed=[FLASH])
        fill_ai_max(2)
        assert not swapped(ask(client, raw)) and w.hosts == ["apu-box-1"]


# ---------------------------------------------------------------------------
# the decision itself, and what an operator sees of it
# ---------------------------------------------------------------------------

class TestTheDecision:
    async def _decide(self, w, monkeypatch, **kw):
        raw, kid = athena()
        row = gw.db_query("SELECT * FROM api_keys WHERE id=?", (kid,))[0]
        return await gw.busy_fallback_decide(
            row, None, FLASH, [("apu-box-1", FLASH)], 100, 256, **kw)

    async def test_it_says_why_not_when_nothing_is_configured(self, monkeypatch):
        w = core(monkeypatch)
        gw.set_public_settings({"busy_fallbacks": {}})
        dec = await self._decide(w, monkeypatch)
        assert dec["configured"] is False and dec["substitute"] == ""
        assert dec["reason"] == "busy_fallbacks is empty"

    async def test_it_says_why_not_for_a_model_with_no_entry(self, monkeypatch):
        w = core(monkeypatch)
        gw.set_public_settings({"busy_fallbacks": {"other": [NINE_B]}})
        dec = await self._decide(w, monkeypatch)
        assert dec["configured"] is True and dec["matched"] == ""
        assert dec["reason"] == "busy_fallbacks has no entry for this model"

    async def test_a_free_box_is_the_reason(self, monkeypatch):
        w = core(monkeypatch)
        fill_ai_max(1)
        dec = await self._decide(w, monkeypatch)
        assert dec["all_saturated"] is False and dec["substitute"] == ""
        assert "free slot" in dec["reason"]

    async def test_explain_judges_the_substitutes_even_when_a_request_would_not_swap(
            self, monkeypatch):
        w = core(monkeypatch)
        fill_ai_max(1)                                  # a free slot: no swap...
        dec = await self._decide(w, monkeypatch, explain=True)
        assert dec["substitute"] == ""                  # ... so nothing is chosen ...
        assert dec["would_substitute"] == NINE_B        # ... but the preview says who would
        assert dec["candidates"][0]["model"] == NINE_B and dec["candidates"][0]["qualifies"]

    async def test_a_real_request_stops_at_the_first_that_qualifies(self, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B, ALT]}})
        w = World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)],
                                ALT: [("mini-pc-1", ALT)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 32768, ("mini-pc-1", ALT): 32768})
        fill_ai_max(2)
        dec = await self._decide(w, monkeypatch)
        assert dec["substitute"] == NINE_B and len(dec["candidates"]) == 1
        assert dec["_targets"] == [("mac-desktop-1", NINE_B)]
        full = await self._decide(w, monkeypatch, explain=True)
        assert [c["model"] for c in full["candidates"]] == [NINE_B, ALT]

    async def test_the_verdict_for_each_substitute_names_the_fact_that_decided_it(
            self, monkeypatch):
        gw.set_public_settings({"busy_fallbacks": {FLASH: [NINE_B, ALT, "nope"]}})
        w = World(monkeypatch, {FLASH: [("apu-box-1", FLASH)], NINE_B: [("mac-desktop-1", NINE_B)],
                                ALT: [("mini-pc-1", ALT)]},
                  slots={("apu-box-1", FLASH): 2},
                  ctx={("mac-desktop-1", NINE_B): 32768, ("mini-pc-1", ALT): 128})
        gw._inflight["mac-desktop-1"] = 1
        fill_ai_max(2)
        dec = await self._decide(w, monkeypatch, explain=True)
        by = {c["model"]: c for c in dec["candidates"]}
        assert by[NINE_B]["qualifies"] is False and "1 full" in by[NINE_B]["why"]
        assert by[NINE_B]["targets"][0]["saturated"] is True
        assert by[ALT]["qualifies"] is False and "1 too small or unreported" in by[ALT]["why"]
        assert by[ALT]["targets"][0]["fits"] is False and by[ALT]["targets"][0]["ctx"] == 128
        assert by["nope"]["why"] == "no box serves it for this key"
        assert dec["substitute"] == "" and "no substitute qualifies" in dec["reason"]


class TestWhatAnOperatorSees:
    async def test_resolve_shows_the_decision_for_a_key(self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        raw, kid = athena()
        fill_ai_max(2)
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH, "agent": kid}).json()
        bf = body["busy_fallback"]
        assert bf["configured"] is True and bf["matched"] == FLASH
        assert bf["substitutes"] == [NINE_B] and bf["enabled"] is True
        assert bf["opted_out"] is False and bf["lane"] == "interactive"
        assert bf["all_saturated"] is True
        assert bf["substitute"] == NINE_B and bf["would_substitute"] == NINE_B
        assert "every box is full for this lane" in bf["reason"]
        cand = bf["candidates"][0]
        assert cand["model"] == NINE_B and cand["qualifies"] is True and cand["why"] == "ok"
        assert cand["targets"][0] == {"host": "mac-desktop-1", "fleet_id": NINE_B, "saturated": False,
                                      "cooling": False, "ctx": 32768, "fits": True}
        assert not [k for k in bf if k.startswith("_")]                # no internals leak

    async def test_resolve_agrees_with_the_proxy(self, client, admin_headers, monkeypatch):
        """The preview and the request are the same decision."""
        core(monkeypatch)
        raw, kid = athena()
        for load, expect in ((1, False), (2, True)):
            fill_ai_max(load)
            bf = client.get("/admin/api/resolve", headers=admin_headers,
                            params={"model": FLASH, "agent": kid}).json()["busy_fallback"]
            assert bool(bf["substitute"]) is expect
            assert swapped(ask(client, raw)) is expect

    async def test_resolve_previews_a_request_that_opts_out(self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        raw, kid = athena()
        fill_ai_max(2)
        bf = client.get("/admin/api/resolve", headers=admin_headers,
                        params={"model": FLASH, "agent": kid, "no_fallback": 1}).json()["busy_fallback"]
        assert bf["opted_out"] is True and bf["substitute"] == ""
        assert bf["would_substitute"] == NINE_B                        # what it would have done
        assert "X-Fleet-No-Fallback" in bf["reason"]

    async def test_resolve_shows_a_switched_off_toggle(self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        gw.set_public_settings({"substitute_when_busy": False})
        raw, kid = athena()
        fill_ai_max(2)
        bf = client.get("/admin/api/resolve", headers=admin_headers,
                        params={"model": FLASH, "agent": kid}).json()["busy_fallback"]
        assert bf["enabled"] is False and bf["substitute"] == ""
        assert "substitute_when_busy is off" in bf["reason"]

    async def test_resolve_judges_the_keys_own_model_list(self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        raw, kid = athena(allowed=[FLASH])
        fill_ai_max(2)
        bf = client.get("/admin/api/resolve", headers=admin_headers,
                        params={"model": FLASH, "agent": kid}).json()["busy_fallback"]
        assert bf["substitute"] == ""
        assert "allowed_models" in bf["candidates"][0]["why"]

    async def test_resolve_without_a_key_says_it_needs_one(self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH}).json()
        assert body["busy_fallback"]["configured"] is True
        assert "agent=<key id>" in body["busy_fallback"]["reason"]

    async def test_resolve_with_nothing_configured_says_only_that(
            self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        gw.set_public_settings({"busy_fallbacks": {}})
        raw, kid = athena()
        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": FLASH, "agent": kid}).json()
        assert body["busy_fallback"] == {"configured": False}

    async def test_resolve_for_a_background_key_is_judged_in_that_lane_and_says_it_waits(
            self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        raw, meta = gw.mint_key("careerops:x")
        agent_row(int(meta["id"]), "background")
        fill_ai_max(1)
        bf = client.get("/admin/api/resolve", headers=admin_headers,
                        params={"model": FLASH, "agent": meta["id"]}).json()["busy_fallback"]
        assert bf["lane"] == "background" and bf["all_saturated"] is True
        assert bf["substitute"] == "" and "waits" in bf["reason"]
        assert bf["would_substitute"] == NINE_B     # what an interactive key would get

    async def test_routes_reports_the_setting_and_what_was_done(
            self, client, admin_headers, monkeypatch):
        core(monkeypatch)
        raw, _ = athena()
        fill_ai_max(2)
        ask(client, raw)
        ask(client, raw, headers={"X-Fleet-No-Fallback": "1"})
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        bf = lanes["busy_fallbacks"]
        assert bf["enabled"] is True and bf["map"] == {FLASH: [NINE_B]}
        assert bf["substituted_total"] == 1 and len(bf["recent"]) == 1
        rec = bf["recent"][0]
        assert rec["requested"] == FLASH and rec["served"] == NINE_B
        assert rec["lane"] == "interactive" and rec["hosts"] == ["mac-desktop-1"]
        assert rec["key"] == "athena" and rec["at"]
        gw.set_public_settings({"substitute_when_busy": False})
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["busy_fallbacks"]["enabled"] is False

    async def test_the_recent_list_keeps_the_last_fifty(self):
        for i in range(gw.BUSY_FALLBACK_LOG_MAX + 3):
            gw._note_busy_fallback({"id": i, "name": "k"}, FLASH, NINE_B, "interactive",
                                   [("mac-desktop-1", NINE_B)])
        assert len(gw._busy_fallback_log) == gw.BUSY_FALLBACK_LOG_MAX
        assert gw._busy_fallback_total == gw.BUSY_FALLBACK_LOG_MAX + 3
