"""Do not ask a box that just stalled again, for the same weights, in one request.

A catalogue row can carry several fleet ids and an Ollama box advertises two of
them (the hf.co tag and the canonical id), so one box can appear as two
adjacent (host, model id) pairs in a request's target list. When a NON-streamed
request got no answer from that box inside its deadline (about 435 s for the
mac mini's 9B), the dispatch loop marked the box down and at once asked the
SAME box again under the second id (a deadline of 510-570 s). Over seven days
that second attempt rescued none of 36 requests and cost each caller about 540
s for nothing; three outran the caller's own 1200 s limit.

With the public setting `stall_skip_same_host` on, a later pair for a box that
has already stalled THIS request, under an id that is the same model, is
skipped -- unless it is the last pair, which is never skipped and keeps its
wait for an answer. The setting is off unless it is stored on: shipping the
code changes nothing. Streamed requests, fleet_chat, the batch loop and the
demo loop are not touched.

No real network I/O: httpx.AsyncClient.send is monkeypatched at the class
level, per the house style in test_stall_backoff.py.
Run with: python -m pytest gateway/tests/test_stall_skip_same_host.py -q
"""
from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

import app as gw

TAG = "hf.co/empero-ai/Qwen3.8-9B-Distill-GGUF:Q4_K_M"
CANON = "qwen3.8-9b-distill"

CHAT_OK_BODY = {
    "id": "chatcmpl-1", "object": "chat.completion", "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}

SETTING = "stall_skip_same_host"


@pytest.fixture(autouse=True)
def _isolate_state(client):
    routes = dict(gw._routes_cache)
    gw._host_cooldown.clear()
    gw._stall_streak.clear()
    gw._inflight.clear()
    gw._host_last_used.clear()
    _forget_setting()
    yield
    _forget_setting()
    gw._routes_cache.clear()
    gw._routes_cache.update(routes)
    gw._host_cooldown.clear()
    gw._stall_streak.clear()
    gw._inflight.clear()
    gw._host_last_used.clear()


def _forget_setting():
    """The stored row without the key: what a hub that never heard of the
    setting looks like (a plain save of False would be a stored value)."""
    raw = gw._public_settings_raw()
    if SETTING in raw:
        raw.pop(SETTING)
        gw.db_exec(
            "INSERT INTO settings(key,value) VALUES ('public',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (gw.json.dumps(raw),),
        )


def _on():
    gw.set_public_settings({SETTING: True})


def _wire_targets(monkeypatch, targets):
    async def _resolve(model, **kw):
        return targets

    async def _pik(cand):
        return "k"

    monkeypatch.setattr(gw, "resolve_targets", _resolve)
    monkeypatch.setattr(gw, "load_peers",
                        lambda: [{"name": t[0], "url": "http://%s:8080" % t[0], "token": "t"}
                                 for t in dict.fromkeys(targets)])
    monkeypatch.setattr(gw, "peer_inference_key", _pik)


def _fast_deadline(monkeypatch, secs=0.05):
    """A non-streamed request's deadline, made small. (A streamed one is
    governed by _ttfb_deadline, patched where a test needs it.)"""
    monkeypatch.setattr(gw, "_answer_deadline", lambda *a, **k: secs)
    monkeypatch.setattr(gw, "_ttfb_deadline", lambda prompt_tokens, resident: secs)


def _post(client, monkeypatch, name, stall_hosts=("p1",), fail_hosts=(), stream=False,
          stall_once=(), yield_once=(), stall_except=None):
    """One chat request through the proxy; returns (response, asked) where
    `asked` lists (host, model id the body named) per attempt, in order. A
    host in `stall_hosts` answers only after 0.4 s (past the small deadline);
    one in `stall_once` does so on its first ask only; one in `yield_once`
    answers its first ask with a 409 lane_yield; one in `fail_hosts` refuses
    the connection. With `stall_except` given, every host NOT in it stalls
    (the hub's own engine has an address of its own)."""
    asked: list[tuple[str, str]] = []
    seen: dict[str, int] = {}

    async def fake_send(self, request, stream=False, **kw):
        host = str(self.base_url).split("//")[1].split(":")[0]
        if request.method != "POST":
            # The app's own background polls (_warm_on_load_loop reads
            # /running) ride the same patched class; they are not attempts.
            return httpx.Response(200, request=request, json={})
        body = gw.json.loads(request.content or b"{}")
        asked.append((host, body.get("model")))
        seen[host] = seen.get(host, 0) + 1
        if host in fail_hosts:
            raise httpx.ConnectError("refused", request=request)
        if host in yield_once and seen[host] == 1:
            return httpx.Response(409, request=request, json={"error": {
                "message": "lane_yield: busy", "type": "lane_yield", "code": "lane_yield"}})
        if (host in stall_hosts or (host in stall_once and seen[host] == 1)
                or (stall_except is not None and host not in stall_except)):
            await asyncio.sleep(0.4)
        return httpx.Response(200, request=request, json=CHAT_OK_BODY)

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)
    raw, _meta = gw.mint_key(name)
    payload = {"model": "m", "max_tokens": 64,
               "messages": [{"role": "user", "content": "hi"}]}
    if stream:
        payload["stream"] = True
    r = client.post("/v1/chat/completions",
                    headers={"Authorization": "Bearer " + raw}, json=payload)
    return r, asked, raw


# --------------------------------------------------------------------------
# the behaviour
# --------------------------------------------------------------------------

class TestSkipSameHost:
    def test_a_stalled_box_is_not_asked_again_for_the_same_model(self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-a")
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p2"]
        # one stall recorded for the request, not two
        assert gw.stall_streak("p1") == 1
        assert gw.host_cooling("p1") is True

    def test_the_502_trail_records_the_skip(self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-trail", fail_hosts=("p2",))
        assert r.status_code == 502, r.text
        assert [h for h, _m in asked] == ["p1", "p2"]
        msg = r.json()["error"]["message"]
        assert "p1 (no answer in 0s)" in msg
        assert "p1 (skipped: stalled this request)" in msg
        assert msg.index("no answer") < msg.index("skipped") < msg.index("p2")

    def test_off_it_is_todays_behaviour_p1_is_asked_twice(self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        _fast_deadline(monkeypatch)
        assert gw.get_public_settings().get(SETTING, False) is False   # absent = off
        r, asked, _ = _post(client, monkeypatch, "skip-off")
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p1", "p2"]
        assert gw.stall_streak("p1") == 2

    def test_stored_false_is_the_same_as_absent(self, client, monkeypatch):
        gw.set_public_settings({SETTING: False})
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-false")
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p1", "p2"]

    def test_the_last_pair_is_never_skipped(self, client, monkeypatch):
        # One box, two ids of one model, nobody else to ask: both are tried,
        # and the second keeps waiting for an answer (no deadline) -- so it
        # answers, 0.4 s later, instead of the request failing.
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON)])
        r, asked, _ = _post(client, monkeypatch, "skip-single")
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p1"]
        assert gw.stall_streak("p1") == 0        # the answer to the second cleared the first's stall

    def test_three_ids_of_one_model_try_the_first_skip_the_middle_try_the_last(
            self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("h1", TAG), ("h1", "Qwen3.8-9B"), ("h1", CANON)])
        r, asked, _ = _post(client, monkeypatch, "skip-three", stall_hosts=("h1",))
        assert r.status_code == 200, r.text
        assert [m for _h, m in asked] == [TAG, CANON]
        # the first stalled once; the last was awaited with no deadline and answered
        assert gw.stall_streak("h1") == 0

    def test_a_different_model_on_the_same_host_is_still_tried(self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", "model-one"), ("p1", "model-two"), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-diff")
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p1", "p2"]
        assert gw.stall_streak("p1") == 2

    def test_a_streamed_request_still_tries_the_second_pair(self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-stream", stream=True)
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p1", "p2"]
        assert gw.stall_streak("p1") == 2

    @pytest.mark.parametrize("on", [False, True])
    def test_a_request_with_no_stall_is_unchanged(self, client, monkeypatch, on):
        if on:
            _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-quiet-%s" % on, stall_hosts=())
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "hi"
        assert asked == [("p1", TAG)]
        assert gw.stall_streak("p1") == 0
        assert gw.host_cooling("p1") is False

    def test_a_refusal_that_is_not_a_stall_does_not_skip(self, client, monkeypatch):
        # A refused connection is a different failure with its own cooldown:
        # the sibling id on that box is asked as it always was.
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-refused",
                            stall_hosts=(), fail_hosts=("p1",))
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p1", "p2"]

    def test_the_skip_is_per_request(self, client, monkeypatch):
        # What one request learned about p1 is not carried to the next.
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-per-req-1")
        r2, asked2, _ = _post(client, monkeypatch, "skip-per-req-2", stall_hosts=())
        assert r.status_code == r2.status_code == 200
        assert [h for h, _m in asked] == ["p1", "p2"]
        assert asked2 == [("p1", TAG)]

    def test_the_setting_is_read_per_request_not_at_import(self, client, monkeypatch):
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        _r, asked_off, _ = _post(client, monkeypatch, "skip-live-1")
        gw._stall_streak.clear()
        gw._host_cooldown.clear()
        _on()
        _r, asked_on, _ = _post(client, monkeypatch, "skip-live-2")
        assert [h for h, _m in asked_off] == ["p1", "p1", "p2"]
        assert [h for h, _m in asked_on] == ["p1", "p2"]


class TestTheSkipNeverCostsTheCallerItsOnlyAttempt:
    """A skip bets that a later box will be asked. When every later box is
    refused before a request is sent, the bet is lost and the passed-over pair
    is asked once, so the caller has no fewer attempts than with the setting off."""

    def _no_key_for_p2(self, monkeypatch):
        async def _pik(cand):
            return None if cand == "p2" else "k"
        monkeypatch.setattr(gw, "peer_inference_key", _pik)

    @pytest.mark.parametrize("on", [False, True])
    def test_the_sibling_is_asked_when_the_only_other_box_has_no_key(
            self, client, monkeypatch, on):
        if on:
            _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        self._no_key_for_p2(monkeypatch)
        r, asked, _ = _post(client, monkeypatch, "skip-nokey-%s" % on,
                            stall_hosts=(), stall_once=("p1",))
        assert r.status_code == 200, r.text
        assert asked == [("p1", TAG), ("p1", CANON)]

    def test_the_502_trail_names_a_box_that_had_no_key(self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        self._no_key_for_p2(monkeypatch)
        r, asked, _ = _post(client, monkeypatch, "skip-nokey-502",
                            stall_hosts=(), fail_hosts=("p1",))
        assert r.status_code == 502
        assert "p2 (not configured)" in r.json()["error"]["message"]

    def test_the_502_trail_is_worded_as_before_with_the_setting_off(self, client, monkeypatch):
        # Off, a box with no key is not named: the error text stays what it was.
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        self._no_key_for_p2(monkeypatch)
        r, asked, _ = _post(client, monkeypatch, "skip-nokey-502-off",
                            stall_hosts=(), fail_hosts=("p1",))
        assert r.status_code == 502
        assert "not configured" not in r.json()["error"]["message"]
        assert "skipped" not in r.json()["error"]["message"]

    def test_the_deferred_ask_is_made_once_and_only_when_nothing_else_was_asked(
            self, client, monkeypatch):
        # p2 IS asked (and refuses the connection): the skip stands, the
        # sibling id is not asked behind it.
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-deferred-not",
                            stall_hosts=("p1",), fail_hosts=("p2",))
        assert r.status_code == 502, r.text
        assert [h for h, _m in asked] == ["p1", "p2"]


class TestTheHubsOwnEngine:
    @pytest.fixture(autouse=True)
    def _own_engine_client(self, monkeypatch):
        # Other test files leave their own stand-in on gw.client; the hub's
        # engine is asked through a fresh one here so the class-level send
        # patch in _post is what answers it.
        monkeypatch.setattr(gw, "client", gw.upstream_client())

    def test_a_stalled_local_engine_is_not_asked_again_for_the_same_model(
            self, client, monkeypatch):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("", TAG), ("", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-local", stall_hosts=(),
                            stall_except=("p2",))
        assert r.status_code == 200, r.text
        assert len(asked) == 2 and asked[1][0] == "p2"
        assert asked[0][0] != "p2"

    def test_off_the_local_engine_is_asked_twice(self, client, monkeypatch):
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("", TAG), ("", CANON), ("p2", "m")])
        r, asked, _ = _post(client, monkeypatch, "skip-local-off", stall_hosts=(),
                            stall_except=("p2",))
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked][2:] == ["p2"] and len(asked) == 3


class TestAfterALaneHold:
    """walk_targets walks the list again after a peer's lane yield. What a box
    did in the first round is not carried into the second: every box is asked
    afresh, exactly as with the setting off."""

    @pytest.mark.parametrize("on", [False, True])
    def test_a_second_round_asks_the_box_that_stalled_in_the_first(
            self, client, monkeypatch, on):
        if on:
            _on()
        gw.set_public_settings({"lane_queue_wait_s": 2})
        monkeypatch.setattr(gw, "LANE_HOLD_POLL_S", 0.05)
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p2", "m")])
        try:
            r, asked, _ = _post(client, monkeypatch, "skip-round-%s" % on,
                                stall_hosts=(), stall_once=("p1",), yield_once=("p2",))
        finally:
            gw.set_public_settings({"lane_queue_wait_s": 0})
        assert r.status_code == 200, r.text
        assert [h for h, _m in asked] == ["p1", "p2", "p1"]


# --------------------------------------------------------------------------
# what counts as the same model
# --------------------------------------------------------------------------

class TestSameModel:
    def test_the_ollama_tag_and_the_canonical_id_are_one_model(self):
        assert gw._stall_model_key(TAG) == gw._stall_model_key(CANON)
        assert gw._stall_model_key(TAG) == CANON.lower()

    def test_every_spelling_of_the_9b_is_one_model(self):
        want = gw._stall_model_key(CANON)
        for spelling in gw.FLEET_MODEL_NAMES[CANON]:
            assert gw._stall_model_key(spelling) == want

    def test_different_models_differ(self):
        assert gw._stall_model_key(CANON) != gw._stall_model_key("Hemmingway-1")
        assert gw._stall_model_key("model-one") != gw._stall_model_key("model-two")

    def test_an_unknown_id_compares_by_its_own_lowercased_string(self):
        assert gw._stall_model_key("Some-Unknown:Q4") == "some-unknown:q4"
        assert gw._stall_model_key("Some-Unknown:Q4") == gw._stall_model_key("some-unknown:q4")

    @pytest.mark.parametrize("odd", [None, "", "   ", 7, [], {}, b"x"])
    def test_it_never_raises(self, odd):
        assert isinstance(gw._stall_model_key(odd), str)


# --------------------------------------------------------------------------
# the setting
# --------------------------------------------------------------------------

class TestTheSetting:
    def test_it_is_off_when_absent(self, client):
        assert gw.get_public_settings()[SETTING] is False
        assert gw.stall_skip_same_host_enabled() is False

    def test_it_round_trips_through_the_save_and_read_routes(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers, json={SETTING: True})
        assert r.status_code == 200 and r.json()[SETTING] is True
        assert gw.stall_skip_same_host_enabled() is True
        r = client.get("/admin/api/public/settings", headers=admin_headers)
        assert r.json()[SETTING] is True
        client.put("/admin/api/public/settings", headers=admin_headers, json={SETTING: False})
        assert gw.stall_skip_same_host_enabled() is False
        r = client.get("/admin/api/public/settings", headers=admin_headers)
        assert r.json()[SETTING] is False

    def test_a_save_that_does_not_mention_it_leaves_it_as_it_was(self, client, admin_headers):
        _on()
        before = gw.get_public_settings()["busy_cooldown_seconds"]
        try:
            r = client.put("/admin/api/public/settings", headers=admin_headers,
                           json={"busy_cooldown_seconds": 7})
            assert r.status_code == 200
            assert r.json()[SETTING] is True
            assert gw.stall_skip_same_host_enabled() is True
        finally:
            gw.set_public_settings({"busy_cooldown_seconds": before})

    @pytest.mark.parametrize("bad", ["yes", "false", 0, 1, None, [], {}])
    def test_the_put_wants_a_real_boolean(self, client, admin_headers, bad):
        r = client.put("/admin/api/public/settings", headers=admin_headers, json={SETTING: bad})
        assert r.status_code == 400
        assert SETTING in r.json()["detail"]
        assert gw.stall_skip_same_host_enabled() is False            # nothing was stored

    @pytest.mark.parametrize("stored,want", [
        (True, True), (False, False), ("true", True), ("on", True), ("yes", True),
        ("false", False), ("off", False), ("0", False), (1, True), (0, False),
        (None, False), ("what", False), ([], False)])
    def test_a_stored_value_is_read_leniently_and_defaults_off(self, client, stored, want):
        gw.set_public_settings({SETTING: stored})
        assert gw.get_public_settings()[SETTING] is want
        assert gw.stall_skip_same_host_enabled() is want

    def test_an_unreadable_setting_is_off(self, monkeypatch):
        def boom():
            raise RuntimeError("db gone")
        monkeypatch.setattr(gw, "get_public_settings", boom)
        assert gw.stall_skip_same_host_enabled() is False


# --------------------------------------------------------------------------
# the log line
# --------------------------------------------------------------------------

class TestTheLogLine:
    def test_one_info_line_per_skip_naming_host_and_model_only(self, client, monkeypatch, caplog):
        _on()
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        with caplog.at_level(logging.INFO, logger=gw.log.name):
            r, _asked, raw = _post(client, monkeypatch, "skip-log")
        assert r.status_code == 200, r.text
        lines = [rec for rec in caplog.records if "skipped" in rec.getMessage()]
        assert len(lines) == 1
        rec = lines[0]
        assert rec.levelno == logging.INFO
        text = rec.getMessage()
        assert text.startswith("routing: ")
        assert "p1" in text and CANON in text
        # no key material, header or body anywhere in the log of this request
        everything = "\n".join(x.getMessage() for x in caplog.records)
        assert raw not in everything
        assert "Bearer" not in everything and "authorization" not in everything.lower()

    def test_nothing_is_logged_when_nothing_is_skipped(self, client, monkeypatch, caplog):
        _fast_deadline(monkeypatch)
        _wire_targets(monkeypatch, [("p1", TAG), ("p1", CANON), ("p2", "m")])
        with caplog.at_level(logging.INFO, logger=gw.log.name):
            _post(client, monkeypatch, "skip-log-off")
        assert [x for x in caplog.records if "skipped" in x.getMessage()] == []
