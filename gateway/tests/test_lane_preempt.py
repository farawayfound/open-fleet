"""Preemption: interactive work stops a background job to take its slot.

apu-box-1 holds Flash-Next in two decode slots. The lane reserve keeps a
background request out of the last slot when it ARRIVES; it cannot help when
the background job got there first and an agent's turn then finds the other
slot taken too. Then the second agent queues in llama.cpp behind a downstream-app
generation that can run for minutes. With the public setting lane_preempt on
(the default), a box that keeps a lane reserve stops the YOUNGEST background job
instead -- through the same abort the dashboard's stop button pulls -- and that
job's caller is told lane_preempted, a retryable error (503 + Retry-After; a
framed SSE error and [DONE] on a stream that had started).

The rules these tests pin: only when every slot is held and one holder is
background; never more jobs than the arrival needs (a job already told to stop
has not released its slot yet and does not count as holding one); never
interactive work; never a job with no handle; never on a box with no reserve or
with the setting off; and the count the gate judges comes back down.

Run with: cd gateway && python -m pytest tests/test_lane_preempt.py -q
"""
from __future__ import annotations

import asyncio
import json
import threading
import time

import httpx
import pytest

import app as gw
from test_lane_reserve import CHAT_OK, Engine, FLASH, OTHER, background_key

pytestmark = pytest.mark.asyncio


def running(model: str, lane: str, key_id: int = 0):
    """A request that is on this box's engine: a job record, and the claim on a
    decode slot that lane_admit made for it, tied together the way the proxies
    tie them."""
    job = gw._job_open("inference", what=model, stop=asyncio.Event(), lane=lane,
                       key_id=key_id)
    release = gw.lane_admit(model, lane)
    assert release is not None
    gw.bind_claim_job(release, job)
    return job, release


def finish(job, release) -> None:
    release()
    gw._job_close(job)


@pytest.fixture(autouse=True)
def _reset_log():
    del gw._preemptions[:]
    gw._preempt_total = 0
    yield
    del gw._preemptions[:]
    with gw._active_lock:
        for jid in [j for j, r in gw._active.items() if r.get("kind") == "inference"]:
            gw._active.pop(jid, None)


# ---------------------------------------------------------------------------
# the setting
# ---------------------------------------------------------------------------

class TestTheSetting:
    async def test_it_is_on_by_default(self, client):
        assert gw.get_public_settings()["lane_preempt"] is True
        assert gw.lane_preempt_enabled() is True

    async def test_it_can_be_switched_off_and_on(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"lane_preempt": False})
        assert r.status_code == 200 and r.json()["lane_preempt"] is False
        assert gw.lane_preempt_enabled() is False
        r = client.get("/admin/api/public/settings", headers=admin_headers)
        assert r.json()["lane_preempt"] is False
        client.put("/admin/api/public/settings", headers=admin_headers,
                   json={"lane_preempt": True})
        assert gw.lane_preempt_enabled() is True

    @pytest.mark.parametrize("bad", ["yes", "false", 0, 1, None, [], {}])
    async def test_the_put_wants_a_real_boolean(self, client, admin_headers, bad):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"lane_preempt": bad})
        assert r.status_code == 400
        assert "lane_preempt" in r.json()["detail"]
        assert gw.lane_preempt_enabled() is True            # nothing was stored

    @pytest.mark.parametrize("stored,want", [
        (True, True), (False, False), ("false", False), ("off", False), ("0", False),
        ("true", True), (0, False), (1, True), (None, True), ("what", True), ([], True)])
    async def test_a_stored_value_is_read_leniently(self, client, stored, want):
        gw.set_public_settings({"lane_preempt": stored})
        assert gw.get_public_settings()["lane_preempt"] is want

    async def test_an_unreadable_setting_never_cuts_a_job(self, monkeypatch):
        def boom():
            raise RuntimeError("db gone")
        monkeypatch.setattr(gw, "get_public_settings", boom)
        assert gw.lane_preempt_enabled() is False


# ---------------------------------------------------------------------------
# who is stopped
# ---------------------------------------------------------------------------

class TestWhoIsStopped:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_a_free_slot_means_nobody_is_stopped(self):
        bg, rbg = running(FLASH, "background")
        agent, ragent = running(FLASH, "interactive")      # the second slot, free
        assert not bg["aborted"] and not agent["aborted"]
        assert gw._preempt_total == 0
        finish(bg, rbg)
        finish(agent, ragent)

    async def test_with_slots_to_spare_nobody_is_stopped_however_many_background_jobs_there_are(
            self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 4}])
        bgs = [running(FLASH, "background") for _ in range(2)]   # 2 of 4 held
        a, ra = running(FLASH, "interactive")                    # 3 of 4: still room
        assert not any(j.get("preempted") for j, _r in bgs) and gw._preempt_total == 0
        b, rb = running(FLASH, "interactive")                    # 4 of 4: the last slot, free
        assert not any(j.get("preempted") for j, _r in bgs) and gw._preempt_total == 0
        for j, r in (*bgs, (a, ra), (b, rb)):
            finish(j, r)

    async def test_with_every_slot_held_the_background_job_is_stopped(self):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")              # the one that needs room
        assert bg["aborted"] is True and bg["preempted"] is True
        assert bg["stop"].is_set()
        assert not a["aborted"] and not b["aborted"]
        assert "preempted" not in a and "preempted" not in b
        assert gw._preempt_total == 1
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)
        assert gw._serving == {} and gw._serving_claims == {}

    async def test_the_youngest_background_job_goes_first(self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 4}])
        old, r1 = running(FLASH, "background")
        mid, r2 = running(FLASH, "background")
        young, r3 = running(FLASH, "background")
        i1, ri1 = running(FLASH, "interactive")            # 4 of 4 held, none stopped
        assert not (old["aborted"] or mid["aborted"] or young["aborted"])
        i2, ri2 = running(FLASH, "interactive")            # needs one
        assert young["preempted"] is True
        assert not old["aborted"] and not mid["aborted"]
        for j, r in ((old, r1), (mid, r2), (young, r3), (i1, ri1), (i2, ri2)):
            finish(j, r)

    async def test_youngest_means_the_last_one_the_engine_was_asked(self, monkeypatch):
        """Not the one whose job record is newest: the one that has done least
        on the box, which is the one admitted to the engine last."""
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 3}])
        first_started, r_first = running(FLASH, "background")
        second_started, r_second = running(FLASH, "background")
        # the older job record reached the engine later (it was walking targets)
        first_started["started"], second_started["started"] = 2000.0, 1000.0
        filler, rf = running(FLASH, "interactive")
        i, ri = running(FLASH, "interactive")
        assert second_started["preempted"] is True
        assert "preempted" not in first_started
        for j, r in ((first_started, r_first), (second_started, r_second),
                     (filler, rf), (i, ri)):
            finish(j, r)

    async def test_only_as_many_as_the_arrival_needs(self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 4}])
        bgs = [running(FLASH, "background") for _ in range(3)]
        a, ra = running(FLASH, "interactive")              # 4 of 4, nobody stopped
        b, rb = running(FLASH, "interactive")              # needs ONE slot
        stopped = [j for j, _r in bgs if j.get("preempted")]
        assert len(stopped) == 1 and stopped[0] is bgs[2][0]
        for j, r in (*bgs, (a, ra), (b, rb)):
            finish(j, r)

    async def test_a_job_already_told_to_stop_is_not_counted_as_holding_its_slot(self):
        """Two agents arrive before the first victim has let go: the second one
        finds the slot already being freed and stops nobody else."""
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")              # bg + a: full
        b, rb = running(FLASH, "interactive")              # stops bg (still counted)
        assert bg["preempted"] is True and gw._preempt_total == 1
        c_job = gw._job_open("inference", what=FLASH, stop=asyncio.Event(),
                             lane="interactive", key_id=0)
        # b has taken bg's slot: a + b hold both. c needs room and bg is no help.
        rc = gw.lane_admit(FLASH, "interactive")
        gw.bind_claim_job(rc, c_job)
        assert gw._preempt_total == 1                      # nobody else was stoppable
        assert not a["aborted"] and not b["aborted"]
        for j, r in ((bg, rbg), (a, ra), (b, rb), (c_job, rc)):
            finish(j, r)

    async def test_a_stopped_job_is_not_stopped_again(self, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            {"id": FLASH, "enabled": True, "parallel": 4}])
        bgs = [running(FLASH, "background") for _ in range(3)]
        held = [running(FLASH, "interactive") for _ in range(2)]   # 5th arrival
        assert gw._preempt_total == 1
        more = running(FLASH, "interactive")               # needs one more
        assert gw._preempt_total == 2
        assert [j.get("preempted") for j, _r in bgs] == [None, True, True]
        for j, r in (*bgs, *held, more):
            finish(j, r)

    async def test_interactive_work_is_never_stopped(self):
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        c, rc = running(FLASH, "interactive")              # all slots held, nobody to stop
        assert not (a["aborted"] or b["aborted"] or c["aborted"])
        assert gw._preempt_total == 0
        for j, r in ((a, ra), (b, rb), (c, rc)):
            finish(j, r)

    async def test_a_background_arrival_never_stops_anything(self):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        assert gw.lane_admit(FLASH, "background") is None      # the reserve says no
        assert gw._preempt_total == 0 and not bg["aborted"]
        finish(bg, rbg)
        finish(a, ra)

    async def test_work_with_no_handle_is_counted_but_cannot_be_stopped(self):
        """A batch item or a team round: lane_admit counts it, nothing binds a
        job record to it, so there is nothing to abort."""
        batch = gw.lane_admit(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        assert gw._preempt_total == 0
        assert gw.serving_counts(FLASH) == (3, 1)          # past the slots: it waits at the engine
        batch()
        finish(a, ra)
        finish(b, rb)

    async def test_a_handle_that_is_already_aborted_is_skipped(self):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        gw.job_abort(bg)                                   # the stop button got there first
        b, rb = running(FLASH, "interactive")
        assert "preempted" not in bg and gw._preempt_total == 0
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_another_model_is_not_touched(self):
        other_bg, ro = running(OTHER, "background")        # gemma: one slot, full
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        assert bg["preempted"] is True and "preempted" not in other_bg
        for j, r in ((other_bg, ro), (bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_a_one_slot_model_stops_its_background_job_for_an_agent(self):
        bg, rbg = running(OTHER, "background")             # the only slot
        a, ra = running(OTHER, "interactive")
        assert bg["preempted"] is True
        for j, r in ((bg, rbg), (a, ra)):
            finish(j, r)

    async def test_the_alias_and_the_canonical_id_are_the_same_model(self):
        bg, rbg = running("flash", "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running("flash", "interactive")
        assert bg["preempted"] is True
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_off_means_the_interactive_request_just_queues(self):
        gw.set_public_settings({"lane_preempt": False})
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")              # taken, counted, nobody stopped
        assert not bg["aborted"] and gw._preempt_total == 0
        assert gw.serving_counts(FLASH) == (3, 1)
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_a_box_with_no_reserve_never_preempts(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "server-1")
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        assert not bg["aborted"] and gw._preempt_total == 0
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_a_reserve_of_zero_in_the_spec_turns_it_off(self, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({"apu-box-1": {"lane_reserve_slots": 0}}))
        gw._specs_cache["specs"] = None
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        assert not bg["aborted"]
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_stale_claims_after_the_count_was_wiped_stop_nothing(self):
        bg, _rbg = running(FLASH, "background")
        a, _ra = running(FLASH, "interactive")
        gw._serving.clear()                                # as a test (or a bug) might
        b, rb = running(FLASH, "interactive")
        c, rc = running(FLASH, "interactive")
        assert gw._preempt_total == 0 and not bg.get("preempted")
        assert not bg["aborted"]
        finish(b, rb)
        finish(c, rc)

    async def test_a_released_claim_leaves_nothing_in_the_list(self):
        bg, rbg = running(FLASH, "background")
        finish(bg, rbg)
        finish(bg, rbg)                                    # idempotent
        assert gw._serving == {} and gw._serving_claims == {}


class TestWhatIsRecorded:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_it_is_logged_counted_and_listed(self, caplog):
        caplog.set_level("INFO")
        bg, rbg = running(FLASH, "background", key_id=77)
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        assert gw._preempt_total == 1
        rec = gw._preemptions[-1]
        assert rec["model"] == FLASH and rec["job"] == bg["id"] and rec["key_id"] == 77
        assert rec["slots"] == 2 and rec["held"] == 2 and rec["age_s"] >= 0
        assert any("lane preempt" in m and bg["id"] in m for m in caplog.messages)
        view = gw._job_view(bg)
        assert view["lane"] == "background" and view["preempted"] is True
        assert view["aborted"] is True
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_the_active_listing_shows_every_jobs_lane(self, client, admin_headers):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        jobs = {j["id"]: j for j in client.get(
            "/admin/api/active", headers=admin_headers).json()["jobs"]}
        assert jobs[bg["id"]]["lane"] == "background"
        assert jobs[bg["id"]]["preempted"] is False
        assert jobs[a["id"]]["lane"] == "interactive"
        finish(bg, rbg)
        finish(a, ra)

    async def test_the_ring_keeps_the_last_fifty(self):
        for _ in range(gw.PREEMPTION_LOG_MAX + 5):
            job = {"id": "x", "started": time.time(), "stop": None, "aborted": False}
            gw._note_preemption(FLASH, job, 2, 2)
        assert len(gw._preemptions) == gw.PREEMPTION_LOG_MAX
        assert gw._preempt_total == gw.PREEMPTION_LOG_MAX + 5

    async def test_routes_reports_what_was_done(self, client, admin_headers):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt"] is True
        assert lanes["preemptions"]["total"] == 1
        assert lanes["preemptions"]["recent"][-1]["job"] == bg["id"]
        mine = lanes["hosts"]["apu-box-1"]
        assert mine["reserve"] == 1
        assert mine["serving"][FLASH] == {"total": 3, "background": 1}
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)


# ---------------------------------------------------------------------------
# the wire: what the stopped job's caller sees
# ---------------------------------------------------------------------------

def say(client, raw: str, content: str, stream: bool = False):
    return client.post("/v1/chat/completions",
                       headers={"Authorization": "Bearer " + raw,
                                "X-Fleet-No-Fallback": "1"},
                       json={"model": FLASH, "stream": stream,
                             "messages": [{"role": "user", "content": content}]})


def in_a_thread(fn, *a, **kw):
    box: dict = {}

    def run():
        try:
            box["r"] = fn(*a, **kw)
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def nothing_left() -> None:
    assert gw._serving == {} and gw._serving_claims == {}, (gw._serving, gw._serving_claims)
    assert gw._inflight.get("apu-box-1", 0) == 0
    assert gw._inflight_bg.get("apu-box-1", 0) == 0
    assert not [j for j in gw._active.values() if j.get("kind") == "inference"]


class TestOnTheWire:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_a_nonstreamed_job_is_answered_503_lane_preempted(
            self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                await asyncio.sleep(30)                    # a long generation
            return httpx.Response(200, request=request, json=CHAT_OK)
        engine = Engine(monkeypatch, handler)
        bg_key = background_key()
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, bg_key, "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other_agent = gw.lane_admit(FLASH, "interactive")  # the second slot
        r = say(client, athena, "now")                     # needs room: stops bg
        assert r.status_code == 200, r.text
        t.join(10)
        assert not t.is_alive() and "exc" not in box
        bgr = box["r"]
        assert bgr.status_code == 503
        err = bgr.json()["error"]
        assert err["type"] == "lane_preempted" and err["code"] == "lane_preempted"
        assert bgr.headers["retry-after"] == "15"
        assert gw._preempt_total == 1
        assert [b["messages"][0]["content"] for b in engine.sent] == ["bg", "now"]
        other_agent()
        nothing_left()
        rows = gw.db_query("SELECT status FROM usage WHERE key_name=?",
                           ("careerops:pool@apu-box-1",))
        assert [x["status"] for x in rows] == [503]
        # the box is not cooled: the agents the preemption was for need it
        assert gw.host_cooling("apu-box-1") is False

    async def test_the_retry_after_is_the_setting(self, client, monkeypatch):
        gw.set_public_settings({"lane_retry_after_s": 33})

        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                await asyncio.sleep(30)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        say(client, athena, "now")
        t.join(10)
        assert box["r"].headers["retry-after"] == "33"
        other()

    async def test_a_stream_that_has_begun_ends_with_a_framed_error_then_done(
            self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] != "bg":
                return httpx.Response(200, request=request, json=CHAT_OK)

            async def it():
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                await asyncio.sleep(30)
                yield b"never"
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "text/event-stream"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, background_key(), "bg", True)
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        time.sleep(0.3)                                    # the first chunk is out
        other = gw.lane_admit(FLASH, "interactive")
        assert say(client, athena, "now").status_code == 200
        t.join(10)
        text = box["r"].text
        assert box["r"].status_code == 200                 # the stream had started
        frames = [ln[len("data: "):] for ln in text.splitlines() if ln.startswith("data: ")]
        assert frames[0].startswith('{"choices"')
        err = json.loads(frames[-2])["error"]
        assert err["type"] == "lane_preempted" and err["code"] == "lane_preempted"
        assert frames[-1] == "[DONE]"
        other()
        nothing_left()
        row = gw.db_query("SELECT status, stream FROM usage ORDER BY id DESC LIMIT 5")
        assert (503, 1) in [(r["status"], r["stream"]) for r in row]

    async def test_a_stream_with_no_byte_yet_is_answered_like_any_other_request(
            self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                await asyncio.sleep(30)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, background_key(), "bg", True)
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        say(client, athena, "now")
        t.join(10)
        assert box["r"].status_code == 503
        assert box["r"].json()["error"]["type"] == "lane_preempted"
        assert "retry-after" in box["r"].headers
        other()
        nothing_left()

    async def test_an_interactive_job_is_never_the_victim_over_the_wire(
            self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] == "slow":
                await asyncio.sleep(1.0)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        a, _m1 = gw.mint_key("athena")
        b, _m2 = gw.mint_key("iris")
        c, _m3 = gw.mint_key("lobster")
        t1, b1 = in_a_thread(say, client, a, "slow")
        t2, b2 = in_a_thread(say, client, b, "slow")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (2, 0))
        r = say(client, c, "third")                        # all slots held: waits, stops no one
        t1.join(10)
        t2.join(10)
        assert r.status_code == 200
        assert b1["r"].status_code == 200 and b2["r"].status_code == 200
        assert gw._preempt_total == 0
        nothing_left()

    async def test_the_setting_off_lets_the_agent_queue_and_the_job_finish(
            self, client, monkeypatch):
        gw.set_public_settings({"lane_preempt": False})

        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                await asyncio.sleep(0.6)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        assert say(client, athena, "now").status_code == 200
        t.join(10)
        assert box["r"].status_code == 200
        assert gw._preempt_total == 0
        other()
        nothing_left()

    async def test_the_dashboards_stop_button_still_means_499(self, client, monkeypatch):
        """An operator's abort is not a preemption: no retry hint, 499."""
        async def handler(request, body):
            await asyncio.sleep(30)
        Engine(monkeypatch, handler)
        t, box = in_a_thread(say, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        for job in list(gw._active.values()):
            if job.get("kind") == "inference":
                gw.abort_one(job["id"])
        t.join(10)
        assert box["r"].status_code == 499
        assert "preempted" not in str(box["r"].json())
        nothing_left()

    async def test_a_drain_wins_over_a_preemption(self, client, monkeypatch):
        job = gw._job_open("inference", stop=asyncio.Event(), lane="background")
        job["preempted"] = True
        job["drained"] = True
        resp = gw._stopped_response(job)
        assert resp.status_code == 503
        assert json.loads(resp.body)["error"]["code"] == "gateway_restarting"
        assert gw.stopped_status(job) == 503 and gw.stopped_note(job) == ""
        gw._job_close(job)

    async def test_stopped_status_and_note(self):
        stop = {"aborted": True}
        assert gw.stopped_status(stop) == 499 and gw.stopped_note(stop) == ""
        assert gw.stopped_status({"drained": True}) == 503
        assert gw.stopped_status({"preempted": True}) == 503
        assert gw.stopped_note({"preempted": True}) == "lane_preempted"

    async def test_the_access_log_says_why(self, monkeypatch, tmp_path):
        path = tmp_path / "access.ndjson"
        monkeypatch.setattr(gw, "ACCESS_LOG", str(path))
        monkeypatch.setattr(gw, "_access_logger", None)
        monkeypatch.setattr(gw, "_access_failed", False)
        key = {"id": 7, "name": "careerops:pool@apu-box-1"}
        gw.record_usage(key, FLASH, "/v1/chat/completions", False, 503, None, None, 40,
                        note="lane_preempted")
        gw.record_usage(key, FLASH, "/v1/chat/completions", False, 200, None, None, 40)
        first, second = (json.loads(ln) for ln in path.read_text().splitlines())
        assert first["llmstack"]["note"] == "lane_preempted"
        assert first["http"]["response"]["status_code"] == 503
        assert "note" not in second["llmstack"]            # a line without one is unchanged


class TestTheNativeDoor:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    @staticmethod
    def _native(client, raw, content, stream=False):
        return client.post("/api/chat", headers={"Authorization": "Bearer " + raw},
                           json={"model": FLASH, "stream": stream,
                                 "messages": [{"role": "user", "content": content}]})

    async def test_a_native_background_call_is_stopped_the_same_way(
            self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                await asyncio.sleep(30)
            return httpx.Response(200, request=request,
                                  json={"message": {"role": "assistant", "content": "ok"},
                                        "done": True, "prompt_eval_count": 1, "eval_count": 1})
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(self._native, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        assert self._native(client, athena, "now").status_code == 200
        t.join(10)
        assert box["r"].status_code == 503
        assert box["r"].json()["error"]["type"] == "lane_preempted"
        assert box["r"].headers["retry-after"] == "15"
        other()
        nothing_left()


# ---------------------------------------------------------------------------
# the slot is really free before the agent's request reaches the engine
# ---------------------------------------------------------------------------

class TestTheSlotIsFreeBeforeTheEngineIsAsked:
    """Flagging the victim is not freeing its slot: the victim notices its stop
    a few loop turns later and only then drops its connection to the engine.
    An interactive request sent in between sits in llama.cpp's queue behind a
    generation that is already being thrown away. The agent's request waits for
    the victim to let go (preempt_settle) before it is sent."""

    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    @staticmethod
    def _handler(state, hold_other_streams=False):
        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    state["bg_cancelled"] = True
                    raise
            state["at_send"] = (state["bg_cancelled"], gw.serving_counts(FLASH))
            return httpx.Response(200, request=request, json=CHAT_OK)
        return handler

    async def test_a_nonstreamed_victim_is_gone_before_the_agent_is_sent(
            self, client, monkeypatch):
        state = {"bg_cancelled": False, "at_send": None}
        Engine(monkeypatch, self._handler(state))
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        assert say(client, athena, "now").status_code == 200
        t.join(10)
        # at the moment the engine was asked: the victim's request had been
        # cancelled and its claim released -- the engine held one request of
        # the box's two, the agent's, beside the other agent's
        assert state["at_send"] == (True, (2, 0)), state
        assert box["r"].status_code == 503
        other()
        nothing_left()
        rec = gw._preemptions[-1]
        assert rec["settled_ms"] is not None and rec["settled_ms"] < 2000

    async def test_a_streaming_victim_is_gone_before_the_agent_is_sent(
            self, client, monkeypatch):
        state = {"bg_cancelled": False, "at_send": None}

        async def handler(request, body):
            if body["messages"][0]["content"] != "bg":
                state["at_send"] = (state["bg_cancelled"], gw.serving_counts(FLASH))
                return httpx.Response(200, request=request, json=CHAT_OK)

            async def it():
                try:
                    yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                    await asyncio.sleep(30)
                    yield b"never"
                except asyncio.CancelledError:
                    state["bg_cancelled"] = True
                    raise
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "text/event-stream"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(say, client, background_key(), "bg", True)
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        time.sleep(0.3)
        other = gw.lane_admit(FLASH, "interactive")
        assert say(client, athena, "now").status_code == 200
        t.join(10)
        assert state["at_send"] == (True, (2, 0)), state
        other()
        nothing_left()

    async def test_the_native_door_waits_too(self, client, monkeypatch):
        state = {"bg_cancelled": False, "at_send": None}

        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    state["bg_cancelled"] = True
                    raise
            state["at_send"] = (state["bg_cancelled"], gw.serving_counts(FLASH))
            return httpx.Response(200, request=request,
                                  json={"message": {"role": "assistant", "content": "ok"},
                                        "done": True})
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(TestTheNativeDoor._native, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        assert TestTheNativeDoor._native(client, athena, "now").status_code == 200
        t.join(10)
        assert state["at_send"] == (True, (2, 0)), state
        other()
        nothing_left()

    async def test_a_request_that_stopped_nobody_does_not_wait(self):
        release = gw.lane_admit(FLASH, "interactive")
        t0 = time.monotonic()
        assert await gw.preempt_settle(release) is True
        assert await gw.preempt_settle(None) is True
        assert time.monotonic() - t0 < 0.05
        release()

    async def test_it_waits_for_the_victims_release_and_no_longer(self):
        bg, rbg = running(FLASH, "background")
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")
        assert [c["job"] for c in agent.preempted] == [bg]
        asyncio.get_running_loop().call_later(0.1, rbg)             # the victim lets go
        t0 = time.monotonic()
        assert await gw.preempt_settle(agent) is True
        waited = time.monotonic() - t0
        assert 0.08 <= waited < 2.0
        assert gw._preemptions[-1]["settled_ms"] >= 80
        agent()
        finish(bg, rbg)
        finish(other, rother)

    async def test_a_victim_that_never_lets_go_is_waited_for_a_bounded_time(
            self, monkeypatch, caplog):
        monkeypatch.setattr(gw, "PREEMPT_SETTLE_S", 0.2)
        caplog.set_level("WARNING")
        bg, rbg = running(FLASH, "background")
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")
        t0 = time.monotonic()
        assert await gw.preempt_settle(agent) is False
        assert 0.15 <= time.monotonic() - t0 < 2.0
        assert gw._preemptions[-1]["settled_ms"] is None
        assert any("has not let go of its slot" in m and bg["id"] in m for m in caplog.messages)
        agent()
        finish(bg, rbg)
        finish(other, rother)

    async def test_zero_means_do_not_wait(self, monkeypatch):
        monkeypatch.setattr(gw, "PREEMPT_SETTLE_S", 0)
        bg, rbg = running(FLASH, "background")
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")
        t0 = time.monotonic()
        assert await gw.preempt_settle(agent) is False
        assert time.monotonic() - t0 < 0.05
        agent()
        finish(bg, rbg)
        finish(other, rother)

    async def test_a_victim_that_was_already_released_is_not_waited_for(self):
        bg, rbg = running(FLASH, "background")
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")
        rbg()                                       # it let go before anyone looked
        t0 = time.monotonic()
        assert await gw.preempt_settle(agent) is True
        assert time.monotonic() - t0 < 0.05
        agent()
        finish(bg, rbg)
        finish(other, rother)

    async def test_the_wait_ends_when_the_agent_itself_is_stopped(self, client, monkeypatch):
        """A caller that hangs up while it waits is not held for the victim."""
        monkeypatch.setattr(gw, "PREEMPT_SETTLE_S", 30)
        bg, rbg = running(FLASH, "background")
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")
        mine = gw._job_open("inference", stop=asyncio.Event(), lane="interactive")
        asyncio.get_running_loop().call_later(0.1, gw.job_abort, mine)
        t0 = time.monotonic()
        await gw._race_abort(gw.preempt_settle(agent), mine)
        assert time.monotonic() - t0 < 2.0
        agent()
        gw._job_close(mine)
        finish(bg, rbg)
        finish(other, rother)


class TestTheAbortLetsTheReadUnwind:
    """What the wait above relies on: a read that is abandoned has dropped its
    connection by the time _race_abort says so."""

    async def test_the_cancelled_read_has_finished_when_the_abort_is_reported(self):
        done = {"cancelled": False}

        async def read():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)               # closing a socket takes a moment
                done["cancelled"] = True
                raise
        job = {"stop": asyncio.Event(), "aborted": False}
        asyncio.get_running_loop().call_later(0.05, job["stop"].set)
        value, cut = await gw._race_abort(read(), job)
        assert (value, cut) == (None, True)
        assert done["cancelled"] is True

    async def test_a_read_that_will_not_die_cannot_hold_the_abort_hostage(self, monkeypatch):
        monkeypatch.setattr(gw, "ABORT_UNWIND_S", 0.2)

        async def read():
            while True:
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    await asyncio.sleep(5)              # swallows the cancel for a while
                    return
        job = {"stop": asyncio.Event(), "aborted": False}
        job["stop"].set()
        t0 = time.monotonic()
        value, cut = await gw._race_abort(read(), job)
        assert cut is True and time.monotonic() - t0 < 2.0


# ---------------------------------------------------------------------------
# the races
# ---------------------------------------------------------------------------

class TestRaces:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_two_agents_arriving_together_stop_one_job_not_two(
            self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] == "bg":
                await asyncio.sleep(30)
            else:
                await asyncio.sleep(0.2)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        a, _m1 = gw.mint_key("athena")
        b, _m2 = gw.mint_key("iris")
        t, box = in_a_thread(say, client, background_key(), "bg")
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        other = gw.lane_admit(FLASH, "interactive")
        t1, b1 = in_a_thread(say, client, a, "one")
        t2, b2 = in_a_thread(say, client, b, "two")
        for th in (t1, t2, t):
            th.join(15)
        assert b1["r"].status_code == 200 and b2["r"].status_code == 200
        assert box["r"].status_code == 503
        assert gw._preempt_total == 1                   # one job, one stop
        other()
        nothing_left()

    async def test_a_second_agent_does_not_stop_the_job_a_first_one_is_already_displacing(self):
        bg, rbg = running(FLASH, "background")
        first, rfirst = running(FLASH, "interactive")
        second = gw.lane_admit(FLASH, "interactive")       # stops bg (still counted)
        third = gw.lane_admit(FLASH, "interactive")        # bg's slot is already spoken for
        assert gw._preempt_total == 1
        assert second.preempted and not third.preempted
        for r in (third, second, rfirst, rbg):
            r()
        gw._job_close(bg)
        gw._job_close(first)
        assert gw._serving == {} and gw._serving_claims == {}

    async def test_a_victim_that_ends_by_itself_while_being_preempted_keeps_its_answer(
            self, client, monkeypatch):
        """The read finished in the same loop turn as the stop: the answer is
        real and complete, so the caller gets it and nobody redoes it."""
        class Finishing(httpx.Response):
            async def aread(self):
                await asyncio.sleep(0.2)
                state["other"] = gw.lane_admit(FLASH, "interactive")   # the other slot
                state["agent"] = gw.lane_admit(FLASH, "interactive")   # an agent arrives now
                return self.content

        state: dict = {}

        async def handler(request, body):
            return Finishing(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        r = say(client, background_key(), "bg")
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "hi"
        assert gw._preempt_total == 1 and gw._preemptions[-1]["job"].startswith("inference:")
        rows = gw.db_query("SELECT status FROM usage WHERE key_name=?",
                           ("careerops:pool@apu-box-1",))
        assert [x["status"] for x in rows] == [200]                 # metered for what it was
        state["agent"]()
        state["other"]()
        nothing_left()

    async def test_a_stream_that_ends_by_itself_while_being_preempted_is_a_plain_200(
            self, client, monkeypatch):
        noted: list[str] = []
        real = gw.record_usage

        def spy(*a, **kw):
            noted.append(kw.get("note", ""))
            return real(*a, **kw)
        monkeypatch.setattr(gw, "record_usage", spy)
        state: dict = {}

        async def handler(request, body):
            async def it():
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                await asyncio.sleep(0.3)
                state["other"] = gw.lane_admit(FLASH, "interactive")
                state["agent"] = gw.lane_admit(FLASH, "interactive")   # preempts, in the step it ends
                yield b"data: [DONE]\n\n"
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "text/event-stream"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        r = say(client, background_key(), "bg", True)
        assert r.status_code == 200
        assert "lane_preempted" not in r.text and r.text.rstrip().endswith("data: [DONE]")
        assert gw._preempt_total == 1
        # whatever the job was told, a stream that completed is not metered as
        # a preemption: its row is a 200 with no note
        rows = gw.db_query("SELECT status FROM usage WHERE key_name=?",
                           ("careerops:pool@apu-box-1",))
        assert [x["status"] for x in rows] == [200]
        assert "lane_preempted" not in noted
        state["agent"]()
        state["other"]()
        nothing_left()

    async def test_a_job_that_is_released_before_the_agent_arrives_is_not_chosen(self):
        bg, rbg = running(FLASH, "background")
        finish(bg, rbg)                                   # it ended by itself
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")
        assert gw._preempt_total == 0 and not bg.get("preempted")
        finish(a, ra)
        finish(b, rb)

    async def test_a_job_the_stop_button_got_to_first_is_not_counted_as_a_preemption(self):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        gw.job_abort(bg)
        agent = gw.lane_admit(FLASH, "interactive")
        assert gw._preempt_total == 0 and "preempted" not in bg
        assert agent.preempted == []
        agent()
        for j, r in ((bg, rbg), (a, ra)):
            finish(j, r)

    async def test_a_double_release_leaves_the_counts_alone(self):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        b, rb = running(FLASH, "interactive")             # stops bg
        rbg()
        rbg()
        assert gw.serving_counts(FLASH) == (2, 0)
        for j, r in ((a, ra), (b, rb)):
            finish(j, r)
        gw._job_close(bg)
        assert gw._serving == {} and gw._serving_claims == {}


# ---------------------------------------------------------------------------
# work with no request of its own: batch items and team rounds
# ---------------------------------------------------------------------------

class TestAnItemSentByTheGatewayItself:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    @staticmethod
    def _payload() -> bytes:
        return json.dumps({"model": FLASH, "messages": []}).encode()

    async def test_a_background_item_can_be_preempted_and_says_so(self, monkeypatch):
        async def post(url, **kw):
            await asyncio.sleep(30)
        monkeypatch.setattr(gw.client, "post", post)
        token = gw._REQUEST_LANE.set("background")
        try:
            task = asyncio.ensure_future(gw._post_chat("", self._payload()))
        finally:
            gw._REQUEST_LANE.reset(token)
        await asyncio.sleep(0.05)
        assert gw.serving_counts(FLASH) == (1, 1)
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")       # needs a slot
        r = await asyncio.wait_for(task, 5)
        assert r.status_code == 503
        assert r.json()["error"]["type"] == "lane_preempted"
        assert r.headers["retry-after"] == "15"
        # exactly what the batch worker and fleet_chat put back or fail over on
        assert gw.lane_soft_busy(r.status_code, r.content) is True
        assert gw._preempt_total == 1
        agent()
        finish(other, rother)
        assert gw._serving == {} and gw._serving_claims == {}

    async def test_an_interactive_item_is_never_stopped(self, monkeypatch):
        async def post(url, **kw):
            await asyncio.sleep(0.2)
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)
        token = gw._REQUEST_LANE.set("interactive")
        try:
            task = asyncio.ensure_future(gw._post_chat("", self._payload()))
        finally:
            gw._REQUEST_LANE.reset(token)
        await asyncio.sleep(0.05)
        other, rother = running(FLASH, "interactive")
        agent = gw.lane_admit(FLASH, "interactive")
        r = await asyncio.wait_for(task, 5)
        assert r.status_code == 200 and gw._preempt_total == 0
        agent()
        finish(other, rother)

    async def test_an_interactive_item_waits_for_the_background_one_it_displaced(
            self, monkeypatch):
        seen: list[tuple[int, int]] = []

        async def post(url, **kw):
            payload = json.loads(kw["content"])
            if payload.get("tag") == "bg":
                await asyncio.sleep(30)
            seen.append(gw.serving_counts(FLASH))
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)
        token = gw._REQUEST_LANE.set("background")
        try:
            bg = asyncio.ensure_future(gw._post_chat(
                "", json.dumps({"model": FLASH, "tag": "bg"}).encode()))
        finally:
            gw._REQUEST_LANE.reset(token)
        await asyncio.sleep(0.05)
        other, rother = running(FLASH, "interactive")
        token = gw._REQUEST_LANE.set("interactive")
        try:
            r = await gw._post_chat("", json.dumps({"model": FLASH, "tag": "now"}).encode())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert r.status_code == 200
        assert seen == [(2, 0)]                          # the background item was gone when it was sent
        assert (await asyncio.wait_for(bg, 5)).status_code == 503
        finish(other, rother)
        assert gw._serving == {}

    async def test_an_error_from_the_engine_still_reaches_the_caller_and_releases(
            self, monkeypatch):
        async def post(url, **kw):
            raise httpx.ReadError("broken")
        monkeypatch.setattr(gw.client, "post", post)
        token = gw._REQUEST_LANE.set("background")
        try:
            with pytest.raises(httpx.ReadError):
                await gw._post_chat("", self._payload())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert gw._serving == {} and gw._serving_claims == {}


class TestTheNativeStream:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_a_native_stream_ends_with_one_framed_error_line(self, client, monkeypatch):
        async def handler(request, body):
            if body["messages"][0]["content"] != "bg":
                return httpx.Response(200, request=request, json={"done": True})

            async def it():
                yield b'{"message":{"content":"a"},"done":false}\n'
                await asyncio.sleep(30)
                yield b"never"
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "application/x-ndjson"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, box = in_a_thread(TestTheNativeDoor._native, client, background_key(), "bg", True)
        assert wait_for(lambda: gw.serving_counts(FLASH) == (1, 1))
        time.sleep(0.3)
        other = gw.lane_admit(FLASH, "interactive")
        assert TestTheNativeDoor._native(client, athena, "now").status_code == 200
        t.join(10)
        lines = [json.loads(ln) for ln in box["r"].text.splitlines() if ln.strip()]
        assert lines[0]["message"]["content"] == "a"
        assert lines[-1]["error"]["type"] == "lane_preempted"
        assert "[DONE]" not in box["r"].text                  # the native stream has none
        other()
        nothing_left()
        rows = gw.db_query("SELECT status, stream FROM usage ORDER BY id DESC LIMIT 5")
        assert (503, 1) in [(x["status"], x["stream"]) for x in rows]


class TestTheNativeDoorWhenTheJobFinishedFirst:
    @pytest.fixture(autouse=True)
    def _box(self, ai_max):
        yield

    async def test_a_native_call_that_finished_first_keeps_its_answer(self, client, monkeypatch):
        state: dict = {}

        class Finishing(httpx.Response):
            async def aread(self):
                await asyncio.sleep(0.2)
                state["other"] = gw.lane_admit(FLASH, "interactive")
                state["agent"] = gw.lane_admit(FLASH, "interactive")      # stops it, as it ends
                return self.content

        async def handler(request, body):
            return Finishing(200, request=request, json={
                "message": {"role": "assistant", "content": "ok"}, "done": True})
        Engine(monkeypatch, handler)
        r = TestTheNativeDoor._native(client, background_key(), "bg")
        assert r.status_code == 200, r.text
        assert r.json()["message"]["content"] == "ok"
        assert gw._preempt_total == 1
        state["agent"]()
        state["other"]()
        nothing_left()

    async def test_a_native_stream_that_finished_first_is_a_plain_200(self, client, monkeypatch):
        state: dict = {}

        async def handler(request, body):
            async def it():
                yield b'{"message":{"content":"a"},"done":false}\n'
                await asyncio.sleep(0.3)
                state["other"] = gw.lane_admit(FLASH, "interactive")
                state["agent"] = gw.lane_admit(FLASH, "interactive")
                yield b'{"message":{"content":""},"done":true}\n'
            resp = httpx.Response(200, request=request,
                                  headers={"content-type": "application/x-ndjson"})
            resp.aiter_bytes = it
            return resp
        Engine(monkeypatch, handler)
        r = TestTheNativeDoor._native(client, background_key(), "bg", True)
        assert r.status_code == 200 and "lane_preempted" not in r.text
        assert gw._preempt_total == 1
        rows = gw.db_query("SELECT status FROM usage WHERE key_name=?",
                           ("careerops:pool@apu-box-1",))
        assert [x["status"] for x in rows] == [200]
        state["agent"]()
        state["other"]()
        nothing_left()

    async def test_a_batch_item_that_finished_first_keeps_its_answer(self, monkeypatch):
        state: dict = {}

        async def post(url, **kw):
            await asyncio.sleep(0.1)
            state["other"] = gw.lane_admit(FLASH, "interactive")
            state["agent"] = gw.lane_admit(FLASH, "interactive")          # stops it, as it ends
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)
        token = gw._REQUEST_LANE.set("background")
        try:
            r = await gw._post_chat("", json.dumps({"model": FLASH, "messages": []}).encode())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert r.status_code == 200 and gw._preempt_total == 1
        state["agent"]()
        state["other"]()
        assert gw._serving == {} and gw._serving_claims == {}


class TestWorkNoAuthenticatedKeyStandsBehindNeverStopsAJob:
    """Review finding: _post_chat read an unset lane as interactive, and
    interactive is the one lane that may take a slot from a background job. A
    task with no lane -- a Fleet Pass warm-up, anything the gateway starts on its
    own -- is still served as interactive work always was (never refused), but a
    lane an authenticated key vouched for is what it takes to stop a job."""

    @pytest.fixture(autouse=True)
    def _box(self, ai_max, monkeypatch):
        monkeypatch.setattr(gw, "PREEMPT_SETTLE_S", 0.05)
        yield

    @staticmethod
    def _payload() -> bytes:
        return json.dumps({"model": FLASH, "max_tokens": 1, "messages": []}).encode()

    async def _full_box(self, monkeypatch):
        async def post(url, **kw):
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)
        bg, rbg = running(FLASH, "background")
        agent, ragent = running(FLASH, "interactive")      # every slot held
        return bg, rbg, agent, ragent

    async def test_a_task_with_no_lane_is_served_and_stops_nobody(self, monkeypatch):
        bg, rbg, agent, ragent = await self._full_box(monkeypatch)
        assert gw._REQUEST_LANE.get() == ""
        r = await gw._post_chat("", self._payload())
        assert r.status_code == 200
        assert not bg["aborted"] and not bg.get("preempted")
        assert gw._preempt_total == 0 and gw._preemptions == []
        finish(bg, rbg)
        finish(agent, ragent)

    async def test_the_same_request_in_a_vouched_interactive_lane_does_stop_it(self, monkeypatch):
        bg, rbg, agent, ragent = await self._full_box(monkeypatch)
        token = gw._REQUEST_LANE.set("interactive")
        try:
            r = await gw._post_chat("", self._payload())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert r.status_code == 200
        assert bg["aborted"] is True and bg["preempted"] is True
        finish(bg, rbg)
        finish(agent, ragent)

    async def test_a_warm_up_in_an_interactive_lane_stops_nobody_either(self, monkeypatch):
        bg, rbg, agent, ragent = await self._full_box(monkeypatch)
        lane = gw._REQUEST_LANE.set("interactive")
        guard = gw._NO_PREEMPT.set(True)
        try:
            r = await gw._post_chat("", self._payload())
        finally:
            gw._NO_PREEMPT.reset(guard)
            gw._REQUEST_LANE.reset(lane)
        assert r.status_code == 200
        assert not bg["aborted"] and not bg.get("preempted") and gw._preempt_total == 0
        finish(bg, rbg)
        finish(agent, ragent)

    async def test_lane_admit_can_be_told_not_to_preempt(self):
        bg, rbg = running(FLASH, "background")
        a, ra = running(FLASH, "interactive")
        release = gw.lane_admit(FLASH, "interactive", may_preempt=False)
        assert release is not None                           # still admitted, still counted
        assert gw.serving_counts(FLASH) == (3, 1)
        assert not bg["aborted"] and release.preempted == []
        release()
        finish(bg, rbg)
        finish(a, ra)
