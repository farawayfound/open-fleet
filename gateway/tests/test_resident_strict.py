"""resident_only_strict: no caller of apu-box-1 may evict Flash-Next.

resident_only (test_resident_guard.py) is the HUB's routing rule, and the
fleet-key rule (test_fleet_key_cold.py) covers the one list apu-box-1 opted into.
Neither stops a caller that talks to apu-box-1's own gateway with a key minted
there and names some OTHER model the box has registered: llama-swap then swaps
Flash-Next out for a multi-minute reload, and Flash-Next has no other home.
Spec `resident_only_strict: true` (apu-box-1 ships it on) refuses every such
request with the existing 409 resident_only -- direct keys included -- unless
the model is resident, in cold_ok_models, or allowed by the fleet-key rule.
An admin loading or touching a model from the box's own admin page is not a
request and stays allowed.

Run with: cd gateway && python -m pytest tests/test_resident_strict.py -q
"""
from __future__ import annotations

import json

import httpx
import pytest

import app as gw
from test_lane_reserve import CHAT_OK, Engine, FLASH, OTHER, chat

TWENTY_SEVEN = "qwen3.8-27b"

pytestmark = pytest.mark.asyncio


@pytest.fixture
def box(client, monkeypatch, frozen_routes):
    """This process as apu-box-1 with Flash-Next resident, a /running probe that
    records how often it was asked, and five models registered."""
    state = {"running": {FLASH}, "leaving": set(), "probes": 0, "raise": False}

    async def _running():
        state["probes"] += 1
        if state["raise"]:
            raise RuntimeError("llama-swap is down")
        gw._running_cache["leaving"] = set(state["leaving"])
        return set(state["running"])

    async def _resolve(model, **kw):
        return [("", model)]
    monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
    monkeypatch.setattr(gw, "load_models", lambda: [
        {"id": FLASH, "enabled": True, "parallel": 2, "aliases": ["flash"]},
        {"id": OTHER, "enabled": True, "aliases": ["coder"]},
        {"id": TWENTY_SEVEN, "enabled": True},
        {"id": "retired-thing", "enabled": False}])
    monkeypatch.setattr(gw, "upstream_running_ids", _running)
    monkeypatch.setattr(gw, "resolve_targets", _resolve)
    monkeypatch.setattr(gw, "load_peers", lambda: [])
    saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
    gw._host_cooldown.clear()
    gw._stall_streak.clear()
    gw._serving.clear()
    gw._fleet_key_cold_loaded_at.clear()
    yield state
    gw._serving.clear()
    gw._fleet_key_cold_loaded_at.clear()
    gw._running_cache["leaving"] = set()
    gw._host_cooldown.clear()
    gw._host_cooldown.update(saved[0])
    gw._stall_streak.clear()
    gw._stall_streak.update(saved[1])


def write_specs(monkeypatch, tmp_path, override: dict) -> None:
    monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
    (tmp_path / "specs.json").write_text(json.dumps(override))
    gw._specs_cache["specs"] = None


async def refusal(model: str, fleet: bool = False) -> tuple[str, float]:
    token = gw._FLEET_KEY_ROUTING.set(fleet)
    try:
        return await gw.local_strict_resident_refusal(model)
    finally:
        gw._FLEET_KEY_ROUTING.reset(token)


# ---------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------

class TestTheSpec:
    async def test_it_ships_on_ai_max_only(self):
        assert gw.resident_only_strict("apu-box-1") is True
        for box in ("hub", "blackbox", "mac-desktop-1", "mini-pc-1", "server-1", "cpu-box-1",
                    "some-unlisted-box"):
            assert gw.resident_only_strict(box) is False, box

    @pytest.mark.parametrize("raw", ["true", 1, "yes", None, [], {"a": 1}, 0.5, "True"])
    async def test_only_a_literal_true_turns_it_on(self, monkeypatch, tmp_path, raw):
        write_specs(monkeypatch, tmp_path, {"apu-box-1": {"resident_only_strict": raw}})
        assert gw.resident_only_strict("apu-box-1") is False

    async def test_it_means_nothing_on_a_box_that_is_not_resident_only(
            self, monkeypatch, tmp_path):
        write_specs(monkeypatch, tmp_path, {"apu-box-1": {"resident_only": False}})
        assert gw.resident_only_strict("apu-box-1") is False
        write_specs(monkeypatch, tmp_path, {"mac-desktop-1": {"resident_only_strict": True}})
        assert gw.resident_only_strict("mac-desktop-1") is False

    async def test_a_spec_sheet_that_throws_turns_it_off(self, monkeypatch):
        def boom():
            raise RuntimeError("specs.json unreadable")
        monkeypatch.setattr(gw, "load_specs", boom)
        assert gw.resident_only_strict("apu-box-1") is False


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

class TestTheRule:
    async def test_the_resident_model_and_its_alias_cost_nothing_and_ask_nothing(self, box):
        for m in (FLASH, "flash"):
            assert await refusal(m) == ("", 0.0)
        assert box["probes"] == 0                 # cold_ok_models: no /running read at all

    async def test_another_registered_model_is_refused_for_anyone(self, box):
        why, wait = await refusal(OTHER)
        assert why.startswith("resident_only:") and OTHER in why and wait == 0.0
        assert FLASH in why                       # says what to ask for instead
        assert await refusal(OTHER, fleet=True) == (why, 0.0)   # a fleet key too
        assert box["probes"] == 2                 # a fresh read each time

    async def test_an_alias_of_a_model_that_is_not_resident_is_refused_too(self, box):
        why, _ = await refusal("coder")
        assert why and "coder" in why

    async def test_a_model_that_is_resident_is_everyones_whatever_its_name(self, box):
        box["running"] = {OTHER}
        assert await refusal(OTHER) == ("", 0.0)
        assert await refusal("coder") == ("", 0.0)

    async def test_a_model_on_its_way_out_is_not_resident(self, box):
        box["running"] = {OTHER}
        box["leaving"] = {OTHER}
        assert (await refusal(OTHER))[0]

    async def test_a_name_no_record_answers_to_is_left_for_the_engine_to_404(self, box):
        assert await refusal("typo-model") == ("", 0.0)
        assert await refusal("retired-thing") == ("", 0.0)        # disabled: cannot load
        assert await refusal("") == ("", 0.0)
        assert box["probes"] == 0

    async def test_the_fleet_key_list_is_the_other_rules_to_decide(self, box):
        """The 27B is on fleet_key_cold_ok_models: strict adds nothing for it,
        whatever the caller -- local_fleet_key_cold_refusal decides."""
        assert await refusal(TWENTY_SEVEN) == ("", 0.0)
        assert await refusal(TWENTY_SEVEN, fleet=True) == ("", 0.0)
        # ... and together they still keep a plain caller out and let a fleet key in.
        token = gw._FLEET_KEY_ROUTING.set(False)
        try:
            assert (await gw.local_resident_refusal(TWENTY_SEVEN))[0]
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)
        token = gw._FLEET_KEY_ROUTING.set(True)
        try:
            assert await gw.local_resident_refusal(TWENTY_SEVEN) == ("", 0.0)
        finally:
            gw._FLEET_KEY_ROUTING.reset(token)

    async def test_the_combined_rule_asks_the_fleet_key_rule_first(self, box):
        why, wait = await gw.local_resident_refusal(OTHER)
        assert why and "resident_only_strict" in why and wait == 0.0

    async def test_cold_ok_models_is_honoured_when_the_box_is_not_holding_it(
            self, box):
        """Flash-Next can be brought back after an engine restart: it is the
        one model a request may load."""
        box["running"] = {OTHER}
        assert await refusal(FLASH) == ("", 0.0)

    async def test_with_no_cold_ok_list_even_the_default_model_must_be_resident(
            self, box, monkeypatch, tmp_path):
        write_specs(monkeypatch, tmp_path, {"apu-box-1": {"cold_ok_models": []}})
        assert await refusal(FLASH) == ("", 0.0)           # resident
        box["running"] = {OTHER}
        assert (await refusal(FLASH))[0]

    async def test_off_it_is_the_merged_commits_behaviour_with_no_io(
            self, box, monkeypatch, tmp_path):
        write_specs(monkeypatch, tmp_path, {"apu-box-1": {"resident_only_strict": False}})
        assert await refusal(OTHER) == ("", 0.0)
        assert box["probes"] == 0

    async def test_another_box_is_never_refused(self, box, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        assert await refusal(OTHER) == ("", 0.0)
        assert box["probes"] == 0

    async def test_when_it_cannot_tell_what_is_loaded_it_refuses_rather_than_risk_a_swap(
            self, box):
        box["raise"] = True
        why, wait = await refusal(OTHER)
        assert "could not check" in why and wait == 0.0
        # ... but never for the model the box exists to serve.
        assert await refusal(FLASH) == ("", 0.0)


# ---------------------------------------------------------------------------
# every door
# ---------------------------------------------------------------------------

class TestEveryDoor:
    async def test_a_direct_key_naming_another_model_gets_the_409_and_the_engine_is_never_asked(
            self, client, box, monkeypatch):
        engine = Engine(monkeypatch)
        raw, _meta = gw.mint_key("careerops:pool@apu-box-1")
        r = chat(client, raw, model=OTHER)
        assert r.status_code == 409, r.text
        assert r.json()["error"]["type"] == "resident_only"
        assert "resident_only_strict" in r.json()["error"]["message"]
        assert "retry-after" not in r.headers          # waiting will not help
        r = chat(client, raw, model="coder")
        assert r.status_code == 409
        assert engine.sent == []
        assert gw._serving == {}
        assert gw.host_cooling("apu-box-1") is False       # a 409, never a cooldown

    async def test_flash_next_is_untouched_for_every_kind_of_caller(
            self, client, box, monkeypatch):
        engine = Engine(monkeypatch)
        for name in ("careerops:pool@apu-box-1", "research@cpu-box-1", "cline-laptop"):
            raw, _meta = gw.mint_key(name)
            assert chat(client, raw, model=FLASH).status_code == 200, name
        hub, _m = gw.mint_key("hub-hub")
        assert chat(client, hub, model=FLASH).status_code == 200
        assert [b["model"] for b in engine.sent] == [FLASH] * 4

    async def test_the_hubs_own_key_is_refused_too_for_a_stale_table(
            self, client, box, monkeypatch):
        engine = Engine(monkeypatch)
        hub, _m = gw.mint_key("hub-hub")
        r = chat(client, hub, model=OTHER)
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.sent == []

    async def test_a_fleet_key_gets_no_more_than_its_own_list(self, client, box, monkeypatch):
        engine = Engine(monkeypatch)
        raw, meta = gw.mint_key("fleet-pass-jane")
        gw.db_exec(
            "INSERT INTO public_keys(created_at,email,domain,company,source,kind,"
            "models,ctx,key_id,status) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (gw.now(), "j@example.com", "example.com", "", "manual", "single",
             json.dumps({"model": OTHER}), 32768, meta["id"], "issued"))
        gw._public_key_cache.pop(int(meta["id"]), None)
        r = chat(client, raw, model=OTHER)
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.sent == []

    async def test_once_the_model_is_resident_it_is_served_to_everyone(
            self, client, box, monkeypatch):
        engine = Engine(monkeypatch)
        box["running"] = {OTHER}
        raw, _meta = gw.mint_key("cline-laptop")
        assert chat(client, raw, model=OTHER).status_code == 200
        assert [b["model"] for b in engine.sent] == [OTHER]

    async def test_the_batch_team_and_warm_door_refuses_too(self, box):
        r = await gw._post_chat("", json.dumps({"model": OTHER}).encode())
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"

    async def test_and_serves_what_is_resident(self, box, monkeypatch):
        async def post(url, **kw):
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)
        r = await gw._post_chat("", json.dumps({"model": FLASH}).encode())
        assert r.status_code == 200

    async def test_the_native_door_refuses_too(self, client, box, monkeypatch):
        engine = Engine(monkeypatch)
        raw, _meta = gw.mint_key("native-caller")
        r = client.post("/api/chat", headers={"Authorization": "Bearer " + raw},
                        json={"model": OTHER, "stream": False,
                              "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.sent == []

    async def test_an_admin_loading_by_hand_is_not_a_request_and_is_not_refused(
            self, client, box, admin_headers, monkeypatch):
        started: list[str] = []

        async def _load(mid):
            started.append(mid)
        monkeypatch.setattr(gw, "_manual_load_task", _load)
        gw._manual_load.clear()
        r = client.post("/admin/api/models/load", headers=admin_headers,
                        json={"model": OTHER})
        assert r.status_code == 200, r.text
        assert r.json()["started"] == OTHER
        gw._manual_load.clear()
        # The fleet-key rule that was already there still applies to the admin.
        r = client.post("/admin/api/models/load", headers=admin_headers,
                        json={"model": TWENTY_SEVEN})
        assert r.status_code == 409 and "fleet key" in r.json()["detail"]
        gw._manual_load.clear()

    async def test_the_admin_doors_do_not_call_the_strict_rule(self):
        """The load and touch routes keep calling the fleet-key rule alone:
        an operator on the box's own admin page may load anything."""
        src = open(gw.__file__, encoding="utf-8").read()
        for route in ("async def api_model_load(", "async def api_model_touch("):
            i = src.index(route)
            body = src[i:src.index("\n@app.", i)]
            assert "local_fleet_key_cold_refusal(mid)" in body
            assert "local_resident_refusal" not in body
            assert "local_strict_resident_refusal" not in body

    async def test_the_request_paths_use_the_combined_rule(self):
        src = open(gw.__file__, encoding="utf-8").read()
        for marker in ("async def openai_proxy(", "async def native_proxy(",
                       "async def _post_chat("):
            i = src.index(marker)
            body = src[i:src.index("\n@app.", i) if marker != "async def _post_chat(" else i + 4000]
            assert "local_resident_refusal(" in body, marker


# ---------------------------------------------------------------------------
# review finding: the engine must read the model the gateway judged
# ---------------------------------------------------------------------------

class RawEngine:
    """The fake llama-swap, keeping the exact bytes (and content type) it was
    sent: Engine decodes them, which hides a repeated key."""

    def __init__(self, monkeypatch):
        self.raw: list[bytes] = []
        self.types: list[str] = []

        async def _send(request, **kw):
            if request.method != "POST":
                return httpx.Response(200, request=request, json={})
            self.raw.append(bytes(request.content or b""))
            self.types.append(request.headers.get("content-type", ""))
            return httpx.Response(200, request=request, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "send", _send)


def post_raw(client, raw_key: str, content: bytes, content_type: str = "application/json",
             path: str = "/v1/chat/completions"):
    return client.post(path, headers={"Authorization": "Bearer " + raw_key,
                                      "Content-Type": content_type,
                                      "X-Fleet-No-Fallback": "1"}, content=content)


class TestTheEngineReadsWhatTheGatewayRead:
    """A plain key (no model list) was sent to llama-swap byte for byte. Python's
    json keeps the LAST of a repeated "model"; llama-swap's gjson takes the FIRST;
    so {"model":"gemma4-31b-qat","model":"qwen3.8-flash-next"} passed the strict
    rule here and was served as gemma there -- evicting Flash-Next. Multipart and
    JSON that does not parse named no model at all and were let through as 'no
    model'. On a strict box neither gets through now."""

    async def test_a_repeated_model_reaches_the_engine_once_and_as_the_one_judged(
            self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        body = (b'{"model":"gemma4-31b-qat","model":"qwen3.8-flash-next",'
                b'"messages":[{"role":"user","content":"hi"}]}')
        r = post_raw(client, raw, body)
        assert r.status_code == 200, r.text
        sent = engine.raw[0]
        assert sent.count(b'"model"') == 1 and b"gemma" not in sent, sent
        assert json.loads(sent)["model"] == FLASH

    async def test_a_case_variant_model_key_is_dropped(self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        body = (b'{"model":"qwen3.8-flash-next","Model":"gemma4-31b-qat",'
                b'"messages":[{"role":"user","content":"hi"}]}')
        assert post_raw(client, raw, body).status_code == 200
        assert [k for k in json.loads(engine.raw[0]) if k.lower() == "model"] == ["model"]

    async def test_the_other_way_round_is_refused_as_what_was_read(
            self, client, box, monkeypatch):
        """The gateway reads the LAST one: gemma. That is refused, whatever
        the engine would have made of the first."""
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        body = b'{"model":"qwen3.8-flash-next","model":"gemma4-31b-qat","messages":[]}'
        r = post_raw(client, raw, body)
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.raw == []

    @pytest.mark.parametrize("content,ctype", [
        (b'{"model":"gemma4-31b-qat","messages":[],}', "application/json"),      # trailing comma
        (b'["gemma4-31b-qat"]', "application/json"),                              # not an object
        (b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\ngemma4-31b-qat\r\n--b--\r\n',
         "multipart/form-data; boundary=b"),
    ])
    async def test_a_body_no_model_can_be_read_from_is_refused_and_never_sent(
            self, client, box, monkeypatch, content, ctype):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        r = post_raw(client, raw, content, ctype)
        assert r.status_code == 409, r.text
        assert r.json()["error"]["type"] == "resident_only"
        assert "could not read a model" in r.json()["error"]["message"]
        assert engine.raw == []
        assert gw._serving == {} and gw.host_cooling("apu-box-1") is False

    async def test_a_byte_order_mark_is_read_as_json_does_and_judged_as_read(
            self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        r = post_raw(client, raw, b'\xef\xbb\xbf{"model":"gemma4-31b-qat","messages":[]}')
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.raw == []
        r = post_raw(client, raw, b'\xef\xbb\xbf{"model":"qwen3.8-flash-next","messages":[]}')
        assert r.status_code == 200 and engine.raw[0][:3] != b"\xef\xbb\xbf"

    async def test_a_multipart_upload_is_refused_on_its_own_path_too(
            self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        r = post_raw(client, raw, b'--b\r\n\r\nx\r\n--b--\r\n',
                     "multipart/form-data; boundary=b", "/v1/audio/transcriptions")
        assert r.status_code == 409 and engine.raw == []

    async def test_a_listing_and_a_bodyless_request_are_not_a_body_nobody_can_read(
            self, client, box, monkeypatch):
        RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        assert client.get("/v1/models", headers={"Authorization": "Bearer " + raw}).status_code == 200
        r = post_raw(client, raw, b"")                       # no body: the engine's own 400
        assert r.status_code != 409

    async def test_the_native_door_refuses_a_body_it_cannot_read(self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("native-caller")
        r = post_raw(client, raw, b'{"model":"gemma4-31b-qat",}', path="/api/chat")
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.raw == []

    async def test_a_repeated_model_is_collapsed_on_the_native_door(self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("native-caller")
        body = b'{"model":"gemma4-31b-qat","model":"qwen3.8-flash-next","stream":false,"messages":[]}'
        r = post_raw(client, raw, body, path="/api/chat")
        assert r.status_code == 200, r.text
        assert engine.raw[0].count(b'"model"') == 1 and b"gemma" not in engine.raw[0]

    async def test_a_box_that_is_not_strict_sends_the_bytes_it_was_given(
            self, client, box, monkeypatch):
        """Every other box is unchanged: byte-identical, and a body it cannot
        read is not its business."""
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@server-1")
        body = b'{"model":"a","model":"b","messages":[],}'
        post_raw(client, raw, body)
        assert engine.raw == [body]
        post_raw(client, raw, b"--b--", "multipart/form-data; boundary=b")
        assert engine.raw[-1] == b"--b--"

    async def test_a_background_key_cannot_escape_the_reserve_with_an_unparseable_body(
            self, client, box, monkeypatch):
        """lane_admit counts a claim with no model under no model, which the
        reserve never looks at; the refusal comes first."""
        engine = RawEngine(monkeypatch)
        from test_lane_reserve import background_key
        key = background_key()
        a = gw.lane_admit(FLASH, "interactive")              # one of the two slots held
        r = post_raw(client, key, b'{"model":"qwen3.8-flash-next",}')
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.raw == [] and gw.serving_counts(FLASH) == (1, 0)
        a()


# ---------------------------------------------------------------------------
# review finding: the engine reads the model from more places than the body
# ---------------------------------------------------------------------------

class SwapEngine:
    """The fake llama-swap, choosing its model the way llama-swap v250 does
    (internal/swaputil/http.go, extractContext): a GET reads `model` from the
    query; any other request reads the JSON body when the Content-Type CONTAINS
    application/json, and otherwise Go's FormValue("model"), which is the
    urlencoded BODY (split on "&", whatever the text holds) first and the URL
    query after it. Records the model each request would have loaded, and
    answers its own 404 when there is none."""

    def __init__(self, monkeypatch):
        self.loaded: list[tuple[str, str, str]] = []     # (method, path, model)
        self.seen: list[httpx.Request] = []

        async def _send(request, **kw):
            if request.url.path in ("/running", "/health") or request.url.path == "/v1/models":
                return httpx.Response(200, request=request, json={})
            self.seen.append(request)
            model = self.model_of(request)
            self.loaded.append((request.method, request.url.path, model))
            if not model:
                return httpx.Response(404, request=request, json={
                    "src": "llama-swap", "error": "no model id could be identified"})
            return httpx.Response(200, request=request, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "send", _send)

    @staticmethod
    def model_of(request: httpx.Request) -> str:
        from urllib.parse import parse_qs
        query = parse_qs(request.url.query.decode(), keep_blank_values=True)
        if request.method == "GET":
            return (query.get("model") or [""])[0]
        body = bytes(request.content or b"")
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            try:
                pairs = json.loads(body, object_pairs_hook=list)
            except ValueError:
                return ""
            first = next((v for k, v in pairs if k == "model"), "") if isinstance(pairs, list) else ""
            return first if isinstance(first, str) else json.dumps(first)
        post: dict = {}
        if (request.method in ("POST", "PUT", "PATCH")
                and ctype.split(";")[0].strip().lower() == "application/x-www-form-urlencoded"):
            post = parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True)
        return ((post.get("model") or query.get("model") or [""]))[0]

    def models(self, path: str | None = None) -> list[str]:
        return [m for _meth, p, m in self.loaded if path is None or p == path]


def send(client, raw_key: str, method: str, path: str, content: bytes | None = None,
         content_type: str | None = None, extra: dict | None = None):
    headers = {"Authorization": "Bearer " + raw_key, "X-Fleet-No-Fallback": "1", **(extra or {})}
    if content_type is not None:
        headers["Content-Type"] = content_type
    kw = {} if content is None else {"content": content}
    return client.request(method, path, headers=headers, **kw)


FLASH_BODY = b'{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}'
STRINGY = (b'{"model":"qwen3.8-flash-next","messages":[{"role":"user",'
           b'"content":"see x&model=gemma4-31b-qat&y="}]}')


class TestTheEngineIsShownOnlyTheModelTheGatewayJudged:
    """llama-swap reads the model from the query string (and, for a body whose
    Content-Type is not JSON, from the form), and the gateway judged only the
    JSON body: a plain key could say flash there and gemma, or the 27B, here --
    and the box swapped Flash-Next out for it. Every one of these loaded the
    other model before the fix; none may now."""

    @pytest.fixture(params=["plain", "hub", "background"])
    def key(self, request):
        if request.param == "background":
            from test_lane_reserve import background_key
            return background_key()
        return gw.mint_key({"plain": "careerops:pool@apu-box-1", "hub": "hub-hub"}[request.param])[0]

    @pytest.mark.parametrize("ctype", [
        "text/plain", None, "application/x-www-form-urlencoded", "application/octet-stream",
        "multipart/form-data; boundary=b", "text/plain; charset=utf-8"])
    @pytest.mark.parametrize("query", [
        "?model=gemma4-31b-qat", "?model=%67emma4-31b-qat", "?Model=gemma4-31b-qat",
        "?MODEL=gemma4-31b-qat", "?%6dodel=gemma4-31b-qat", "?x=1&model=gemma4-31b-qat",
        "?model=gemma4-31b-qat&model=qwen3.8-flash-next", "?model=qwen3.8-27b"])
    async def test_a_model_in_the_query_never_reaches_the_engine(
            self, client, box, monkeypatch, key, ctype, query):
        engine = SwapEngine(monkeypatch)
        r = send(client, key, "POST", "/v1/chat/completions" + query, FLASH_BODY, ctype)
        assert r.status_code == 200, r.text
        assert engine.models() == [FLASH], engine.loaded
        assert engine.seen[0].url.params.get("model") is None, engine.seen[0].url
        assert "model" not in {k.lower() for k in engine.seen[0].url.params.keys()}

    @pytest.mark.parametrize("path,body", [
        ("/v1/completions?model=qwen3.8-27b", b'{"model":"qwen3.8-flash-next","prompt":"x"}'),
        ("/v1/embeddings?model=gemma4-31b-qat", b'{"model":"qwen3.8-flash-next","input":"x"}')])
    async def test_on_the_other_inference_routes_too(self, client, box, monkeypatch, key, path, body):
        engine = SwapEngine(monkeypatch)
        r = send(client, key, "POST", path, body, "text/plain")
        assert r.status_code == 200, r.text
        assert engine.models() == [FLASH], engine.loaded

    @pytest.mark.parametrize("path,body", [
        ("/v1/chat/completions", STRINGY),
        ("/v1/completions", b'{"model":"qwen3.8-flash-next","prompt":"x&model=gemma4-31b-qat&y="}'),
        ("/v1/embeddings", b'{"model":"qwen3.8-flash-next","input":"x&model=gemma4-31b-qat&y="}')])
    async def test_a_urlencoded_type_does_not_let_the_engine_split_the_json_on_ampersands(
            self, client, box, monkeypatch, key, path, body):
        """No query string at all: the engine takes the model out of the TEXT
        of a valid JSON body, because the Content-Type said urlencoded."""
        engine = SwapEngine(monkeypatch)
        r = send(client, key, "POST", path, body, "application/x-www-form-urlencoded")
        assert r.status_code == 200, r.text
        assert engine.models() == [FLASH], engine.loaded
        assert engine.seen[0].headers["content-type"] == "application/json"
        assert json.loads(engine.seen[0].content)["model"] == FLASH     # the body is untouched

    @pytest.mark.parametrize("method,path", [
        ("GET", "/v1/audio/voices?model=gemma4-31b-qat"),
        ("GET", "/v1/audio/voices?model=qwen3.8-27b"),
        ("GET", "/v1/audio/voices?Model=gemma4-31b-qat"),
        ("POST", "/v1/audio/voices?model=gemma4-31b-qat"),
        ("GET", "/v1/audio/voices%3Fmodel=gemma4-31b-qat"),          # a '?' smuggled in the path
        ("GET", "/v1/models?model=gemma4-31b-qat")])
    async def test_a_route_that_takes_its_model_from_the_query_loads_nothing(
            self, client, box, monkeypatch, key, method, path):
        engine = SwapEngine(monkeypatch)
        r = send(client, key, method, path)
        assert OTHER not in engine.models() and TWENTY_SEVEN not in engine.models(), engine.loaded
        assert r.status_code != 409 or r.json()["error"]["type"] == "resident_only"
        for seen in engine.seen:
            assert "model" not in {k.lower() for k in seen.url.params.keys()}, seen.url
            assert "model=" not in seen.url.path.lower() and b"?" not in seen.url.raw_path

    async def test_a_json_body_with_the_right_type_is_sent_as_it_always_was(
            self, client, box, monkeypatch, key):
        engine = SwapEngine(monkeypatch)
        r = send(client, key, "POST", "/v1/chat/completions?stream=false", FLASH_BODY,
                 "application/json; charset=utf-8")
        assert r.status_code == 200, r.text
        assert engine.models() == [FLASH]
        sent = engine.seen[0]
        assert sent.headers["content-type"] == "application/json"
        assert sent.url.params.get("stream") == "false"             # only `model` is dropped
        assert json.loads(sent.content) == json.loads(FLASH_BODY)

    async def test_the_ctx_retry_goes_out_the_same_way(self, client, box, monkeypatch, key):
        calls: list[httpx.Request] = []

        async def _send(request, **kw):
            if request.url.path in ("/running", "/health", "/v1/models"):
                return httpx.Response(200, request=request, json={})
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(400, request=request, json={"error": {
                    "code": 400, "message": "the request exceeds the available context size",
                    "type": "exceed_context_size_error", "n_prompt_tokens": 9000, "n_ctx": 8192}})
            return httpx.Response(200, request=request, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "send", _send)
        r = send(client, key, "POST", "/v1/chat/completions?model=gemma4-31b-qat",
                 b'{"model":"qwen3.8-flash-next","max_tokens":256,"messages":'
                 b'[{"role":"user","content":"hi"}]}', "text/plain")
        assert r.status_code == 200, r.text
        assert len(calls) == 2, "the first attempt was not retried"
        for request in calls:
            assert SwapEngine.model_of(request) == FLASH, request.url
            assert request.headers["content-type"] == "application/json"
            assert "model" not in {k.lower() for k in request.url.params.keys()}

    async def test_the_native_door_holds_its_engine_to_the_body_too(
            self, client, box, monkeypatch):
        engine = SwapEngine(monkeypatch)
        raw, _m = gw.mint_key("native-caller")
        r = send(client, raw, "POST", "/api/chat?model=gemma4-31b-qat",
                 b'{"model":"qwen3.8-flash-next","stream":false,"messages":[]}', "text/plain")
        assert r.status_code == 200, r.text
        assert engine.models("/api/chat") == [FLASH], engine.loaded
        r = send(client, raw, "GET", "/api/tags?model=gemma4-31b-qat")
        assert all(m != OTHER for m in engine.models()), engine.loaded

    async def test_a_box_that_is_not_strict_sends_an_unrestricted_key_as_it_was_sent(
            self, client, box, monkeypatch):
        """Every other box is unchanged, query string and Content-Type included."""
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        engine = SwapEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@server-1")
        r = send(client, raw, "POST", "/v1/chat/completions?model=gemma4-31b-qat",
                 FLASH_BODY, "text/plain")
        assert r.status_code == 200, r.text
        sent = engine.seen[0]
        assert sent.headers["content-type"] == "text/plain"
        assert sent.url.params.get("model") == OTHER
        assert bytes(sent.content) == FLASH_BODY

    async def test_a_key_with_a_model_list_is_held_to_its_body_on_any_box(
            self, client, box, monkeypatch):
        """api_keys.allowed_models is judged on the body's model. On server-1, a
        restricted key could still name another model in the query."""
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        engine = SwapEngine(monkeypatch)
        raw, meta = gw.mint_key("restricted@server-1")
        gw.db_exec("UPDATE api_keys SET allowed_models=? WHERE id=?",
                   (json.dumps([FLASH]), int(meta["id"])))
        r = send(client, raw, "POST", "/v1/chat/completions?model=gemma4-31b-qat",
                 FLASH_BODY, "text/plain")
        assert r.status_code == 200, r.text
        assert engine.models() == [FLASH], engine.loaded


UNREADABLE_BY_PYTHON = {
    "nested": b"[" * 20000 + b"]" * 20000,                      # RecursionError
    "huge integer": b'{"model":"qwen3.8-flash-next","n":' + b"9" * 5000 + b"}",   # ValueError
}


class TestABodyPythonCannotReadIsAnAnswerNotAStackTrace:
    """json.loads raises RecursionError for 20000 nested '[' and a plain
    ValueError for an integer of 5000 digits; neither is the JSONDecodeError the
    proxies caught, so a plain key got a 500 and a stack trace -- on a strict box
    instead of its refusal. Nothing reached the engine (no bypass); it is the
    answer that was wrong."""

    @pytest.mark.parametrize("kind", sorted(UNREADABLE_BY_PYTHON))
    async def test_a_strict_box_refuses_it_like_any_body_no_model_can_be_read_from(
            self, client, box, monkeypatch, kind):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@apu-box-1")
        r = post_raw(client, raw, UNREADABLE_BY_PYTHON[kind])
        assert r.status_code == 409, r.text
        assert r.json()["error"]["type"] == "resident_only"
        assert "could not read a model" in r.json()["error"]["message"]
        assert engine.raw == [] and gw._serving == {}

    @pytest.mark.parametrize("kind", sorted(UNREADABLE_BY_PYTHON))
    async def test_any_other_box_passes_it_on_as_it_always_passed_unreadable_bodies(
            self, client, box, monkeypatch, kind):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("careerops:pool@server-1")
        r = post_raw(client, raw, UNREADABLE_BY_PYTHON[kind])
        assert r.status_code == 200, r.text
        assert engine.raw == [UNREADABLE_BY_PYTHON[kind]]

    async def test_the_native_door_answers_the_same_way(self, client, box, monkeypatch):
        engine = RawEngine(monkeypatch)
        raw, _m = gw.mint_key("native-caller")
        r = post_raw(client, raw, UNREADABLE_BY_PYTHON["huge integer"], path="/api/chat")
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert engine.raw == []
