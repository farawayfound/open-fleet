"""The reserve on the box that serves: lane_reserve_slots.

apu-box-1 holds Flash-Next in two decode slots and is the primary endpoint for the
personal agents. Spec `lane_reserve_slots: 1` keeps one of those slots free of
BACKGROUND work: a background request is taken only while the box is serving
fewer than max(1, parallel - reserve) requests for that model, and is otherwise
answered 409 lane_yield with a Retry-After (never 429/503, which the hub would
read as "this box is failing" and cool down host-wide). Interactive requests
are never refused by it. Every box without a reserve behaves as it did.

The count that rule judges is what THIS box's engine is serving for the model
(gw._serving), kept per lane, and it has to come back down on every way a
request can end -- these tests walk them.

Run with: cd gateway && python -m pytest tests/test_lane_reserve.py -q
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import app as gw

FLASH = "qwen3.8-flash-next"
OTHER = "gemma4-31b-qat"

pytestmark = pytest.mark.asyncio

CHAT_OK = {
    "id": "chatcmpl-1", "object": "chat.completion", "model": FLASH,
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


def agent_row(key_id: int, lane: str) -> None:
    gw.db_exec("INSERT INTO agents(key_id, name, updated_at, lane) VALUES (?,?,?,?)",
               (key_id, "a", gw.now(), lane))


class Engine:
    """The fake llama-swap behind this box's gateway: answers what `handler`
    says and remembers what it was asked and how busy the box looked at the
    time."""

    def __init__(self, monkeypatch, handler=None):
        self.sent: list[dict] = []
        self.counts: list[tuple[int, int]] = []
        self.handler = handler or self.ok

        async def _send(request, **kw):
            if request.method != "POST":
                # A routes refresh or a probe running in the background: not
                # an inference request, and not what is under test.
                return httpx.Response(200, request=request, json={})
            body = json.loads(request.content or b"{}")
            self.sent.append(body)
            self.counts.append(gw.serving_counts(str(body.get("model") or FLASH)))
            return await self.handler(request, body)
        monkeypatch.setattr(gw.client, "send", _send)

    @staticmethod
    async def ok(request, body):
        return httpx.Response(200, request=request, json=CHAT_OK)


def chat(client, raw: str, model: str = FLASH, stream: bool = False, extra=None,
         path: str = "/v1/chat/completions"):
    return client.post(path, headers={"Authorization": "Bearer " + raw,
                                      "X-Fleet-No-Fallback": "1", **(extra or {})},
                       json={"model": model, "stream": stream,
                             "messages": [{"role": "user", "content": "hi"}]})


def background_key(name: str = "careerops:pool@apu-box-1") -> str:
    raw, meta = gw.mint_key(name)
    agent_row(int(meta["id"]), "background")
    return raw


def nothing_left_behind() -> None:
    assert gw._serving == {}, gw._serving
    assert gw._inflight.get("apu-box-1", 0) == 0
    assert not [j for j in gw._active.values() if j.get("kind") == "inference"]


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

class TestTheSpec:
    async def test_only_ai_max_ships_a_reserve(self):
        assert gw.lane_reserve_slots("apu-box-1") == 1
        for box in ("hub", "blackbox", "mac-desktop-1", "mini-pc-1", "server-1", "cpu-box-1",
                    "gpu-desktop-1", "some-unlisted-box", ""):    # "" is this process: test-hub
            assert gw.lane_reserve_slots(box) == 0, box

    @pytest.mark.parametrize("raw,want", [
        (1, 1), (2, 2), (0, 0), (-1, 0), (True, 0), (False, 0), (None, 0),
        ("1", 1), ("two", 0), ([], 0), ({}, 0), (1.9, 1), (float("nan"), 0)])
    async def test_a_malformed_value_means_no_reserve_and_never_raises(
            self, monkeypatch, tmp_path, raw, want):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(
            json.dumps({"apu-box-1": {"lane_reserve_slots": raw}}).replace("NaN", "null"))
        gw._specs_cache["specs"] = None
        assert gw.lane_reserve_slots("apu-box-1") == want

    async def test_a_spec_sheet_that_throws_means_no_reserve(self, monkeypatch):
        def boom():
            raise RuntimeError("specs.json unreadable")
        monkeypatch.setattr(gw, "load_specs", boom)
        assert gw.lane_reserve_slots("apu-box-1") == 0

    @pytest.mark.parametrize("slots,reserve,lane,want", [
        (2, 1, "background", 1), (2, 1, "interactive", 2), (2, 1, "", 2),
        (4, 1, "background", 3), (4, 2, "background", 2),
        (1, 1, "background", 1), (2, 5, "background", 1),   # never below 1
        (2, 0, "background", 2), (0, 1, "background", 1)])
    async def test_the_threshold(self, monkeypatch, slots, reserve, lane, want):
        monkeypatch.setattr(gw, "lane_reserve_slots", lambda host: reserve)
        assert gw.lane_threshold("h", slots, lane) == want


class TestAdmission:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_a_background_request_takes_the_open_slot_and_only_that(self):
        first = gw.lane_admit(FLASH, "background")
        assert first is not None
        assert gw.lane_admit(FLASH, "background") is None          # the reserve
        assert gw.serving_counts(FLASH) == (1, 1)

    async def test_interactive_work_counts_against_a_background_request(self):
        """One agent turn running is enough: the second slot is the agent's."""
        agent = gw.lane_admit(FLASH, "interactive")
        assert gw.lane_admit(FLASH, "background") is None
        agent()
        assert gw.lane_admit(FLASH, "background") is not None

    async def test_interactive_work_is_never_refused(self):
        held = [gw.lane_admit(FLASH, "interactive") for _ in range(6)]
        assert all(h is not None for h in held)                    # past both slots
        assert gw.serving_counts(FLASH) == (6, 0)
        assert gw.lane_admit(FLASH, "background") is None

    async def test_release_is_idempotent_and_returns_the_slot_exactly_once(self):
        a = gw.lane_admit(FLASH, "background")
        a()
        a()
        a()
        assert gw._serving == {}
        b = gw.lane_admit(FLASH, "interactive")
        c = gw.lane_admit(FLASH, "interactive")
        b()
        b()
        assert gw.serving_counts(FLASH) == (1, 0)
        c()
        assert gw._serving == {}

    async def test_models_do_not_borrow_each_others_slots(self):
        held = gw.lane_admit(FLASH, "interactive")
        assert held is not None
        # OTHER has one slot and nobody in it: max(1, 1 - 1) = 1 -> admitted.
        assert gw.lane_admit(OTHER, "background") is not None

    async def test_an_alias_and_the_canonical_id_share_one_count(self):
        held = gw.lane_admit("flash", "interactive")
        assert held is not None
        assert gw.serving_counts(FLASH) == (1, 0)
        assert gw.lane_admit(FLASH, "background") is None

    async def test_more_slots_mean_more_background_room(self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 4}])
        got = [gw.lane_admit(FLASH, "background") for _ in range(4)]
        assert [g is not None for g in got] == [True, True, True, False]

    async def test_a_box_with_no_reserve_counts_but_never_refuses(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        held = [gw.lane_admit(FLASH, "background") for _ in range(5)]
        assert all(h is not None for h in held)
        assert gw.serving_counts(FLASH) == (5, 5)

    async def test_an_unnamed_model_is_counted_and_never_gated(self):
        assert gw.lane_admit("", "background") is not None
        assert gw.lane_admit("", "background") is not None

    async def test_a_gate_decision_is_atomic_two_tasks_cannot_both_take_the_last_slot(self):
        async def one():
            await asyncio.sleep(0)
            return gw.lane_admit(FLASH, "background")
        got = await asyncio.gather(*(one() for _ in range(5)))
        assert sum(g is not None for g in got) == 1

    async def test_the_guard_releases_when_the_task_ends_without_ever_releasing(self):
        """A streaming relay that Starlette never started runs no `finally`; the
        task serving the request ending is the net under it."""
        async def request():
            assert gw.lane_admit(FLASH, "background", guard_task=True) is not None
        await asyncio.create_task(request())
        await asyncio.sleep(0)
        assert gw._serving == {}
        assert gw.lane_admit(FLASH, "background") is not None

    async def test_the_guard_does_not_release_early(self):
        gate = asyncio.Event()
        seen: list[tuple[int, int]] = []

        async def request():
            gw.lane_admit(FLASH, "background", guard_task=True)
            await gate.wait()
            seen.append(gw.serving_counts(FLASH))
        task = asyncio.create_task(request())
        await asyncio.sleep(0.01)
        assert gw.serving_counts(FLASH) == (1, 1)
        gate.set()
        await task
        await asyncio.sleep(0)
        assert seen == [(1, 1)] and gw._serving == {}


# ---------------------------------------------------------------------------
# through the /v1 proxy
# ---------------------------------------------------------------------------

class TestTheV1Door:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_a_background_request_is_taken_when_the_box_is_idle(
            self, client, monkeypatch):
        engine = Engine(monkeypatch)
        r = chat(client, background_key())
        assert r.status_code == 200, r.text
        assert engine.counts == [(1, 1)]          # counted from the moment it was asked
        nothing_left_behind()

    async def test_it_yields_with_a_409_while_an_agent_is_being_served(
            self, client, monkeypatch):
        engine = Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        r = chat(client, background_key())
        assert r.status_code == 409, r.text
        body = r.json()["error"]
        assert body["type"] == "lane_yield" and body["code"] == "lane_yield"
        assert r.headers["retry-after"] == "15"
        assert engine.sent == []                  # the engine was never asked
        assert gw.serving_counts(FLASH) == (1, 0)  # only the agent is counted
        agent()
        # The box is not cooled, not marked down, and leaks nothing.
        assert gw.host_cooling("apu-box-1") is False
        nothing_left_behind()

    async def test_the_retry_after_is_the_setting(self, client, monkeypatch):
        Engine(monkeypatch)
        gw.set_public_settings({"lane_retry_after_s": 42})
        agent = gw.lane_admit(FLASH, "interactive")
        r = chat(client, background_key())
        assert r.status_code == 409 and r.headers["retry-after"] == "42"
        agent()

    async def test_the_yield_is_metered_as_a_409_and_costs_the_key_nothing(
            self, client, monkeypatch):
        Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        raw, meta = gw.mint_key("careerops:metered")
        agent_row(int(meta["id"]), "background")
        chat(client, raw)
        agent()
        rows = gw.db_query("SELECT status, endpoint FROM usage WHERE key_id=?", (meta["id"],))
        assert [(r["status"], r["endpoint"]) for r in rows] == [(409, "/v1/chat/completions")]
        # status >= 400 never counts against a request budget.
        assert gw.BUDGET_REQ_SQL.endswith("status < 400")

    async def test_an_interactive_request_is_taken_however_busy_the_box_is(
            self, client, monkeypatch):
        engine = Engine(monkeypatch)
        held = [gw.lane_admit(FLASH, "interactive") for _ in range(3)]
        raw, _meta = gw.mint_key("athena")
        r = chat(client, raw)
        assert r.status_code == 200, r.text
        assert engine.counts == [(4, 0)]
        for h in held:
            h()
        nothing_left_behind()

    async def test_an_agent_arriving_while_a_background_request_runs_is_taken(
            self, client, monkeypatch):
        seen: list = []

        async def handler(request, body):
            seen.append(gw.lane_admit(FLASH, "interactive") is not None)     # the agent
            seen.append(gw.lane_admit(FLASH, "background") is not None)      # a second bg
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        assert chat(client, background_key()).status_code == 200
        assert seen == [True, False]
        gw._serving.clear()

    async def test_the_hubs_lane_header_decides_on_its_own_key_only(
            self, client, monkeypatch):
        engine = Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        hub, _meta = gw.mint_key("hub-hub")
        r = chat(client, hub, extra={gw.LANE_HEADER: "background"})
        assert r.status_code == 409 and r.json()["error"]["type"] == "lane_yield"
        r = chat(client, hub)                                   # no word: interactive
        assert r.status_code == 200, r.text
        # The same header on a key that is not the hub's changes nothing:
        # a client cannot make itself background, nor an agent's key a victim.
        raw, _m = gw.mint_key("athena")
        assert chat(client, raw, extra={gw.LANE_HEADER: "background"}).status_code == 200
        bg = background_key()
        assert chat(client, bg, extra={gw.LANE_HEADER: "interactive"}).status_code == 409
        agent()
        assert len(engine.sent) == 2
        nothing_left_behind()

    async def test_a_fleet_key_is_background_when_the_setting_says_so(
            self, client, monkeypatch):
        engine = Engine(monkeypatch)
        raw, meta = gw.mint_key("fleet-pass-jane")
        gw.db_exec(
            "INSERT INTO public_keys(created_at,email,domain,company,source,kind,"
            "models,ctx,key_id,status) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (gw.now(), "j@example.com", "example.com", "", "manual", "single",
             json.dumps({"model": FLASH}), 32768, meta["id"], "issued"))
        gw._public_key_cache.pop(int(meta["id"]), None)
        agent = gw.lane_admit(FLASH, "interactive")
        assert chat(client, raw).status_code == 200
        gw.set_public_settings({"fleet_key_lane": "background"})
        assert chat(client, raw).status_code == 409
        agent()
        assert len(engine.sent) == 1

    async def test_a_box_without_a_reserve_never_yields(self, client, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        engine = Engine(monkeypatch)
        held = [gw.lane_admit(FLASH, "interactive") for _ in range(3)]
        assert chat(client, background_key()).status_code == 200
        assert len(engine.sent) == 1
        for h in held:
            h()

    async def test_a_reserve_of_zero_in_the_spec_turns_it_off(
            self, client, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({"apu-box-1": {"lane_reserve_slots": 0}}))
        gw._specs_cache["specs"] = None
        Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        assert chat(client, background_key()).status_code == 200
        agent()

    async def test_an_alias_of_the_model_is_counted_with_it(self, client, monkeypatch):
        engine = Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        assert chat(client, background_key(), model="flash").status_code == 409
        agent()
        assert engine.sent == []


@pytest.fixture(params=["with the task-end net", "explicit release only"])
def _net(request, monkeypatch):
    """Every ending is walked twice: once as shipped, and once with the net
    under the proxies (the release hung on the end of the request's task)
    taken away -- so the net cannot be what makes these pass."""
    if request.param == "explicit release only":
        real = gw.lane_admit
        monkeypatch.setattr(
            gw, "lane_admit", lambda model, lane, guard_task=False: real(model, lane))
    yield request.param


class TestEveryWayARequestEnds:
    """The count the gate judges must come back down however the request
    ends -- a count that leaked would close the background lane for good."""

    @pytest.fixture(autouse=True)
    def _box(self, ai_max, _net):
        yield

    async def test_success(self, client, monkeypatch):
        Engine(monkeypatch)
        assert chat(client, background_key()).status_code == 200
        nothing_left_behind()

    async def test_a_streamed_answer(self, client, monkeypatch):
        async def handler(request, body):
            return httpx.Response(
                200, request=request, headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')
        engine = Engine(monkeypatch, handler)
        r = chat(client, background_key(), stream=True)
        assert r.status_code == 200
        list(r.iter_lines())
        assert engine.counts == [(1, 1)]
        nothing_left_behind()

    async def test_the_engine_refusing_the_connection(self, client, monkeypatch):
        async def handler(request, body):
            raise httpx.ConnectError("refused", request=request)
        Engine(monkeypatch, handler)
        r = chat(client, background_key())
        assert r.status_code == 502
        nothing_left_behind()
        gw._host_cooldown.pop("apu-box-1", None)
        gw._stall_streak.clear()

    async def test_the_engine_answering_500(self, client, monkeypatch):
        async def handler(request, body):
            return httpx.Response(500, request=request, json={"error": {"message": "boom"}})
        Engine(monkeypatch, handler)
        assert chat(client, background_key()).status_code == 500
        nothing_left_behind()
        gw._host_cooldown.pop("apu-box-1", None)

    async def test_the_engine_answering_a_400(self, client, monkeypatch):
        async def handler(request, body):
            return httpx.Response(400, request=request, json={"error": {"message": "no"}})
        Engine(monkeypatch, handler)
        assert chat(client, background_key()).status_code == 400
        nothing_left_behind()

    async def test_an_exception_nobody_planned_for(self, client, monkeypatch):
        async def handler(request, body):
            raise RuntimeError("a bug")
        Engine(monkeypatch, handler)
        with pytest.raises(RuntimeError):
            chat(client, background_key())
        nothing_left_behind()

    async def test_an_abort_while_the_engine_is_still_thinking(self, client, monkeypatch):
        """The caller hanging up (or the dashboard's stop button): the job's
        stop event is what _watch_disconnect sets."""
        async def handler(request, body):
            for job in list(gw._active.values()):
                if job.get("kind") == "inference":
                    gw.job_abort(job)
            await asyncio.sleep(30)
        Engine(monkeypatch, handler)
        r = chat(client, background_key())
        assert r.status_code == 499
        nothing_left_behind()

    async def test_a_drain_while_the_engine_is_still_thinking(self, client, monkeypatch):
        async def handler(request, body):
            gw.drain_in_flight()
            await asyncio.sleep(30)
        Engine(monkeypatch, handler)
        r = chat(client, background_key())
        assert r.status_code == 503 and r.json()["error"]["code"] == "gateway_restarting"
        nothing_left_behind()

    async def test_a_stream_cut_by_a_drain(self, client, monkeypatch):
        async def handler(request, body):
            async def it():
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                gw.drain_in_flight()
                await asyncio.sleep(30)
                yield b"never"
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "text/event-stream"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        r = chat(client, background_key(), stream=True)
        assert "gateway_restarting" in r.text
        nothing_left_behind()

    async def test_the_stream_breaking_mid_answer(self, client, monkeypatch):
        async def handler(request, body):
            async def it():
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                raise httpx.ReadError("the engine died")
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "text/event-stream"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        r = chat(client, background_key(), stream=True)
        assert "upstream stream ended unexpectedly" in r.text
        nothing_left_behind()
        gw._host_cooldown.pop("apu-box-1", None)

    async def test_a_yielded_request_holds_nothing(self, client, monkeypatch):
        Engine(monkeypatch)
        agent = gw.lane_admit(FLASH, "interactive")
        for _ in range(3):
            assert chat(client, background_key()).status_code == 409
        agent()
        nothing_left_behind()

    async def test_many_in_a_row_leave_the_lane_open(self, client, monkeypatch):
        Engine(monkeypatch)
        for _ in range(6):
            assert chat(client, background_key()).status_code == 200
        nothing_left_behind()


# ---------------------------------------------------------------------------
# the native proxy and the batch / team door
# ---------------------------------------------------------------------------

class TestTheNativeDoor:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max, _net):
        yield

    @staticmethod
    def _native(client, raw, model=FLASH, stream=False):
        return client.post("/api/chat", headers={"Authorization": "Bearer " + raw},
                           json={"model": model, "stream": stream,
                                 "messages": [{"role": "user", "content": "hi"}]})

    async def test_a_background_native_call_yields_and_an_interactive_one_does_not(
            self, client, monkeypatch):
        engine = Engine(monkeypatch, handler=None)

        async def native_ok(request, body):
            return httpx.Response(200, request=request,
                                  json={"message": {"role": "assistant", "content": "ok"},
                                        "done": True, "prompt_eval_count": 1, "eval_count": 1})
        engine.handler = native_ok
        agent = gw.lane_admit(FLASH, "interactive")
        r = self._native(client, background_key())
        assert r.status_code == 409 and r.json()["error"]["type"] == "lane_yield"
        assert r.headers["retry-after"] == "15"
        assert engine.sent == []
        raw, _meta = gw.mint_key("athena")
        assert self._native(client, raw).status_code == 200
        agent()
        nothing_left_behind()

    async def test_it_is_counted_while_it_runs_and_released_on_every_ending(
            self, client, monkeypatch):
        outcome: list = []

        async def handler(request, body):
            if outcome and outcome[-1] == "error":
                raise httpx.ReadError("broken", request=request)
            return httpx.Response(200, request=request,
                                  json={"message": {"role": "assistant", "content": "ok"},
                                        "done": True, "prompt_eval_count": 1, "eval_count": 1})
        engine = Engine(monkeypatch, handler)
        raw = background_key()
        assert self._native(client, raw).status_code == 200
        outcome.append("error")
        assert self._native(client, raw).status_code == 502
        assert engine.counts == [(1, 1), (1, 1)]
        nothing_left_behind()


class TestThePostChatDoor:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    @staticmethod
    def _payload(model=FLASH) -> bytes:
        return json.dumps({"model": model, "messages": []}).encode()

    async def test_a_background_task_yields_and_the_answer_has_the_peers_shape(self):
        agent = gw.lane_admit(FLASH, "interactive")
        token = gw._REQUEST_LANE.set("background")
        try:
            r = await gw._post_chat("", self._payload())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert r.status_code == 409
        assert r.json()["error"]["type"] == "lane_yield"
        assert r.headers["retry-after"] == "15"
        agent()

    async def test_an_interactive_task_is_served_and_the_count_returns(self, monkeypatch):
        engine = Engine(monkeypatch)

        async def post(url, **kw):
            engine.counts.append(gw.serving_counts(FLASH))
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)
        agent = gw.lane_admit(FLASH, "interactive")
        for lane in ("", "interactive"):
            token = gw._REQUEST_LANE.set(lane)
            try:
                r = await gw._post_chat("", self._payload())
            finally:
                gw._REQUEST_LANE.reset(token)
            assert r.status_code == 200
        agent()
        assert engine.counts == [(2, 0), (2, 0)]
        assert gw._serving == {}

    async def test_the_count_returns_when_the_engine_raises(self, monkeypatch):
        async def post(url, **kw):
            raise httpx.ReadError("broken")
        monkeypatch.setattr(gw.client, "post", post)
        token = gw._REQUEST_LANE.set("background")
        try:
            with pytest.raises(httpx.ReadError):
                await gw._post_chat("", self._payload())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert gw._serving == {}

    async def test_a_payload_that_does_not_parse_is_counted_under_no_model(self, monkeypatch):
        async def post(url, **kw):
            return httpx.Response(400, json={"error": {"message": "bad"}})
        monkeypatch.setattr(gw.client, "post", post)
        r = await gw._post_chat("", b"not json")
        assert r.status_code == 400 and gw._serving == {}
