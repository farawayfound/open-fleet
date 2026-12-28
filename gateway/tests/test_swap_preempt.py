"""Swap preemption: interactive work does not wait minutes behind a background
job on the model that has to leave.

server-1 runs llama.cpp behind llama-swap with every model in ONE exclusive
group: loading one evicts the other, and llama-swap waits for the requests in
flight on the loaded model before it swaps. Athena's persona model and
the downstream app's writing model take turns there, so an interactive request for the
persona waited as long as a background writing job took -- minutes -- for no
reason a slot reserve could fix: the two are not competing for a slot, one is
standing on the other's GPU.

With lane_preempt and lane_preempt_swap on (both default), when an INTERACTIVE
request is for a local model that is not resident, loading it means swapping
out a model of the same exclusive group, and EVERY job in flight on the model(s)
that must leave is background work this gateway can stop, those jobs are stopped
(lane_preempted, exactly as in item 7) so the swap can proceed. One interactive
job on them -- or one that cannot be stopped -- and nothing is stopped: the
others would lose their work and the swap would still wait. The groups are the
ones render_swap_config writes (persistent models are never swapped, so jobs on
them are never victims). Never for a background requester, never on an Ollama
box, never where a resident_only / strict rule refuses the request first.

Run with: cd gateway && python -m pytest tests/test_swap_preempt.py -q
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

import httpx
import pytest
import yaml

import app as gw
from test_lane_preempt import finish, in_a_thread, running, wait_for
from test_lane_reserve import CHAT_OK, Engine, FLASH, OTHER, background_key, chat

pytestmark = pytest.mark.asyncio

PERSONA = "athena-persona"
WRITER = "careerops-writer"
THIRD = "scorer-3b"
EMBED = "nomic-embed"


def rec(mid: str, **kw) -> dict:
    return {"id": mid, "enabled": True, "path": "/models/" + mid + ".gguf",
            "parallel": 1, **kw}


RECORDS = [rec(PERSONA), rec(WRITER), rec(THIRD), rec(EMBED, persistent=True)]


def _asked_by_swap_prepare() -> bool:
    """Is the /running read being answered the one swap_prepare makes? (The
    process has loops of its own that ask llama-swap the same thing.)"""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "swap_prepare":
            return True
        frame = frame.f_back
    return False


class Llama:
    """The fake llama-swap behind /running: what it holds, and how often
    swap_prepare asked."""

    def __init__(self, monkeypatch):
        self.resident: list[str] = []
        self.status = 200
        self.boom: BaseException | None = None
        self.body = None
        self.reads = 0

        async def _get(path, **kw):
            req = httpx.Request("GET", "http://x" + path)
            if path != "/running":
                return httpx.Response(404, request=req)
            if _asked_by_swap_prepare():
                self.reads += 1
            if self.boom is not None:
                raise self.boom
            body = (self.body if self.body is not None else
                    {"running": [{"model": m, "state": "ready"} for m in self.resident]})
            return httpx.Response(self.status, json=body, request=req)
        monkeypatch.setattr(gw.client, "get", _get)

        async def _running_ids():
            return set(self.resident)
        monkeypatch.setattr(gw, "upstream_running_ids", _running_ids)


def opt_in(monkeypatch, tmp_path, *boxes: str) -> None:
    """specs.json saying these boxes have opted into swap preemption, as an
    operator would write it (re-read on mtime, no restart)."""
    monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
    (tmp_path / "specs.json").write_text(
        json.dumps({b: {"lane_preempt_swap": True} for b in boxes}))
    gw._specs_cache["specs"] = None


@pytest.fixture
def box(client, monkeypatch, frozen_routes, tmp_path):
    """server-1: llama-swap with the persona, the writer and a small scorer in
    the exclusive group and an embedder pinned beside them; no lane reserve.
    It has opted into swap preemption in its specs.json, as the operator will."""
    opt_in(monkeypatch, tmp_path, "server-1", "apu-box-1")
    monkeypatch.setattr(gw, "HOST_NAME", "server-1")
    monkeypatch.setattr(gw, "load_models", lambda: [dict(r) for r in RECORDS])
    monkeypatch.setattr(gw, "load_peers", lambda: [])

    async def _resolve(model, **kw):
        return [("", model)]
    monkeypatch.setattr(gw, "resolve_targets", _resolve)
    llama = Llama(monkeypatch)
    for d in (gw._serving, gw._serving_claims, gw._inflight, gw._inflight_bg):
        d.clear()
    del gw._preemptions[:]
    gw._preempt_total = 0
    gw._swap_view.update(at=0.0, model="", running=frozenset())
    yield llama
    gw._specs_cache["specs"] = None
    for d in (gw._serving, gw._serving_claims, gw._inflight, gw._inflight_bg):
        d.clear()
    del gw._preemptions[:]
    gw._preempt_total = 0
    with gw._active_lock:
        for jid in [j for j, r in gw._active.items() if r.get("kind") == "inference"]:
            gw._active.pop(jid, None)


async def arrive(model: str, lane: str = "interactive"):
    """A request reaching the engine the way a proxy does: the residency read,
    then the admission, with no await between them. (job, release)."""
    await gw.swap_prepare(model, lane)
    return running(model, lane)


def stopped(*jobs) -> list[bool]:
    return [bool(j.get("preempted")) for j in jobs]


def nothing_left() -> None:
    assert gw._serving == {} and gw._serving_claims == {}, (gw._serving, gw._serving_claims)
    assert not [j for j in gw._active.values() if j.get("kind") == "inference"]


# ---------------------------------------------------------------------------
# the setting
# ---------------------------------------------------------------------------

class TestTheSetting:
    async def test_it_is_on_by_default(self, client):
        assert gw.get_public_settings()["lane_preempt_swap"] is True
        assert gw.lane_preempt_swap_enabled() is True

    async def test_it_can_be_switched_off_on_its_own(self, client, admin_headers):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"lane_preempt_swap": False})
        assert r.status_code == 200 and r.json()["lane_preempt_swap"] is False
        assert gw.lane_preempt_swap_enabled() is False
        assert gw.lane_preempt_enabled() is True                # item 7 is untouched
        assert client.get("/admin/api/public/settings",
                          headers=admin_headers).json()["lane_preempt_swap"] is False
        client.put("/admin/api/public/settings", headers=admin_headers,
                   json={"lane_preempt_swap": True})
        assert gw.lane_preempt_swap_enabled() is True

    async def test_it_does_not_switch_item_seven_off(self, client):
        gw.set_public_settings({"lane_preempt_swap": False})
        assert gw.lane_preempt_enabled() is True

    async def test_lane_preempt_off_turns_it_off_too(self, client):
        gw.set_public_settings({"lane_preempt": False})
        assert gw.get_public_settings()["lane_preempt_swap"] is True    # the stored choice
        assert gw.lane_preempt_swap_enabled() is False

    @pytest.mark.parametrize("bad", ["yes", "false", 0, 1, None, [], {}])
    async def test_the_put_wants_a_real_boolean(self, client, admin_headers, bad):
        r = client.put("/admin/api/public/settings", headers=admin_headers,
                       json={"lane_preempt_swap": bad})
        assert r.status_code == 400 and "lane_preempt_swap" in r.json()["detail"]
        assert gw.lane_preempt_swap_enabled() is True

    @pytest.mark.parametrize("stored,want", [
        (True, True), (False, False), ("false", False), ("off", False), ("0", False),
        ("true", True), (0, False), (1, True), (None, True), ("what", True), ([], True)])
    async def test_a_stored_value_is_read_leniently(self, client, stored, want):
        gw.set_public_settings({"lane_preempt_swap": stored})
        assert gw.get_public_settings()["lane_preempt_swap"] is want

    async def test_an_unreadable_setting_never_cuts_a_job(self, monkeypatch):
        def boom():
            raise RuntimeError("db gone")
        monkeypatch.setattr(gw, "get_public_settings", boom)
        assert gw.lane_preempt_swap_enabled() is False

    async def test_the_operator_surface_shows_it(self, client, admin_headers, box):
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt"] is True and lanes["preempt_swap"] is True
        gw.set_public_settings({"lane_preempt_swap": False})
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt"] is True and lanes["preempt_swap"] is False


# ---------------------------------------------------------------------------
# the groups are the ones render_swap_config writes
# ---------------------------------------------------------------------------

class TestTheGroupsAreTheOnesTheConfigWrites:
    @staticmethod
    def written(models):
        groups = (yaml.safe_load(gw.render_swap_config(models)) or {}).get("groups") or {}
        return (frozenset((groups.get("warm") or {}).get("members") or []),
                frozenset((groups.get("main") or {}).get("members") or []))

    CASES = {
        "the plain box": RECORDS,
        "nothing persistent": [rec("a"), rec("b")],
        "everything persistent": [rec("a", persistent=True), rec("b", persistent=True)],
        "a disabled one": [rec("a"), rec("b", enabled=False), rec("c", persistent=True)],
        "a disabled persistent one": [rec("a"), rec("c", persistent=True, enabled=False)],
        "no file": [rec("a"), {"id": "b", "enabled": True, "path": ""},
                    {"id": "c", "enabled": True, "persistent": True}],
        "an id llama-swap cannot take": [rec("a"), rec("a b"), rec("c/d", persistent=True)],
        "an unsafe path": [rec("a"), {**rec("b"), "path": "/m/x.gguf; rm -rf /"},
                           {**rec("c", persistent=True), "mmproj": "-evil"}],
        "a duplicate id": [rec("a"), rec("a", persistent=True), rec("b")],
        "empty": [],
    }

    @pytest.mark.parametrize("name", sorted(CASES))
    async def test_swap_groups_equals_what_render_swap_config_writes(self, name):
        models = self.CASES[name]
        assert gw.swap_groups(models) == self.written(models), name

    async def test_a_persistent_model_is_pinned_and_never_swappable(self):
        pinned, swappable = gw.swap_groups(RECORDS)
        assert pinned == {EMBED} and swappable == {PERSONA, WRITER, THIRD}

    async def test_a_disabled_model_is_in_neither(self):
        pinned, swappable = gw.swap_groups([rec("a", enabled=False), rec("b")])
        assert pinned == frozenset() and swappable == {"b"}

    async def test_it_reads_this_boxs_models_by_default(self, box):
        assert gw.swap_groups() == gw.swap_groups(RECORDS)

    async def test_the_config_still_says_what_it_said(self):
        text = gw.render_swap_config(RECORDS)
        cfg = yaml.safe_load(text)
        assert cfg["groups"]["main"] == {"swap": True, "exclusive": True,
                                         "members": [PERSONA, WRITER, THIRD]}
        assert cfg["groups"]["warm"] == {"swap": False, "exclusive": False,
                                         "persistent": True, "members": [EMBED]}
        assert list(cfg["models"]) == [PERSONA, WRITER, THIRD, EMBED]
        assert cfg["hooks"]["on_startup"]["preload"] == [EMBED]


# ---------------------------------------------------------------------------
# who is stopped
# ---------------------------------------------------------------------------

class TestWhoIsStopped:
    async def test_the_background_job_standing_on_the_model_is_stopped(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background", key_id=44)
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [True] and bg["aborted"] is True and bg["stop"].is_set()
        assert gw._preempt_total == 1
        assert [c["job"] for c in release.preempted] == [bg]
        assert not job["aborted"] and "preempted" not in job
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)
        nothing_left()

    async def test_every_background_job_on_it_is_stopped(self, box):
        box.resident = [WRITER]
        gw_jobs = [running(WRITER, "background") for _ in range(3)]
        job, release = await arrive(PERSONA)
        assert stopped(*(j for j, _r in gw_jobs)) == [True, True, True]
        assert gw._preempt_total == 3 and len(release.preempted) == 3
        for j, r in (*gw_jobs, (job, release)):
            finish(j, r)
        nothing_left()

    async def test_one_interactive_job_on_it_and_nothing_is_stopped(self, box):
        box.resident = [WRITER]
        bg1, r1 = running(WRITER, "background")
        keep, rk = running(WRITER, "interactive")
        bg2, r2 = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg1, bg2, keep) == [False, False, False]
        assert not bg1["aborted"] and not bg2["aborted"] and not keep["aborted"]
        assert release.preempted == [] and gw._preempt_total == 0
        for j, r in ((bg1, r1), (keep, rk), (bg2, r2), (job, release)):
            finish(j, r)

    async def test_work_that_cannot_be_stopped_blocks_it_too(self, box):
        """Counted by lane_admit but with no job record bound: a batch item or a
        team round of an older shape."""
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        batch = gw.lane_admit(WRITER, "background")         # no handle
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False] and not bg["aborted"] and gw._preempt_total == 0
        batch()
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_resident_model_is_just_used(self, box):
        box.resident = [PERSONA]
        bg, rbg = running(WRITER, "background")      # still finishing, model no longer held
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False] and gw._preempt_total == 0
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_model_that_is_already_loading_is_not_asked_for_again(self, box):
        box.body = {"running": [{"model": PERSONA, "state": "starting"},
                                {"model": WRITER, "state": "stopping"}]}
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False]          # the swap is under way: nothing new to ask for
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_the_model_that_is_leaving_is_stopped_for_too(self, box):
        """llama-swap lists it `stopping`: it is still waiting for these jobs."""
        box.body = {"running": [{"model": WRITER, "state": "stopping"}]}
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [True]
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_persistent_model_is_never_swapped_out_so_its_jobs_are_never_victims(
            self, box):
        box.resident = [EMBED, WRITER]
        keep, rk = running(EMBED, "background")
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(keep, bg) == [False, True]
        assert not keep["aborted"]
        for j, r in ((keep, rk), (bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_persistent_model_asked_for_evicts_nobody(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(EMBED)
        assert stopped(bg) == [False] and gw._preempt_total == 0
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_stop_that_loses_the_race_leaves_nothing_marked(self, box):
        """Someone else (the stop button) got to the job between the choice and
        the abort: it is not this request's to count, and nothing stays flagged."""
        job = gw._job_open("inference", what=WRITER, stop=asyncio.Event(), lane="background")
        assert gw.job_abort(job) is True
        claim = {"seq": 1, "lane": "background", "job": job, "preempted": False,
                 "released": False}
        assert gw._stop_claim(claim, WRITER, 1, 0, "swap", PERSONA) is False
        assert claim["preempted"] is False and "preempted" not in job
        assert "record" not in claim and "gone" not in claim
        assert gw._preempt_total == 0 and gw._preemptions == []
        gw._job_close(job)

    async def test_a_persistent_model_is_not_one_a_stale_belief_can_swap_in_either(self, box):
        """Even handed a read that says it is not held, asking for a pinned model
        stops nobody: loading it evicts nothing."""
        bg, rbg = running(WRITER, "background")
        gw._swap_view.update(at=time.monotonic(), model=EMBED, running=frozenset({WRITER}))
        release = gw.lane_admit(EMBED, "interactive")
        assert stopped(bg) == [False] and release.preempted == []
        finish(bg, rbg)
        release()

    async def test_a_model_this_box_does_not_swap_is_left_alone(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        for name in ("unknown-model", FLASH):
            job, release = await arrive(name)
            assert stopped(bg) == [False]
            finish(job, release)
        finish(bg, rbg)
        assert gw._preempt_total == 0

    async def test_a_disabled_model_is_not_one_the_box_swaps(self, box, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            rec(PERSONA, enabled=False), rec(WRITER)])
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False]
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_two_models_must_leave_and_one_is_interactive_stops_nothing(self, box):
        box.resident = [WRITER, THIRD]
        bg, rbg = running(WRITER, "background")
        keep, rk = running(THIRD, "interactive")
        job, release = await arrive(PERSONA)
        assert stopped(bg, keep) == [False, False]
        for j, r in ((bg, rbg), (keep, rk), (job, release)):
            finish(j, r)

    async def test_two_models_must_leave_and_both_are_background(self, box):
        box.resident = [WRITER, THIRD]
        bg1, r1 = running(WRITER, "background")
        bg2, r2 = running(THIRD, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg1, bg2) == [True, True]
        assert {r["model"] for r in gw._preemptions} == {WRITER, THIRD}
        for j, r in ((bg1, r1), (bg2, r2), (job, release)):
            finish(j, r)

    async def test_a_job_on_a_model_the_engine_no_longer_holds_is_not_what_the_swap_waits_for(
            self, box):
        box.resident = [WRITER]                  # THIRD was swapped out already
        bg_elsewhere, rbg = running(THIRD, "background")
        idle_writer, rw = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg_elsewhere, idle_writer) == [False, True]
        for j, r in ((bg_elsewhere, rbg), (idle_writer, rw), (job, release)):
            finish(j, r)

    async def test_jobs_already_on_their_way_out_do_not_block_and_are_not_stopped_again(
            self, box):
        box.resident = [WRITER]
        gone, rg = running(WRITER, "background")
        gw.job_abort(gone)                                    # the stop button got there first
        bg, rbg = running(WRITER, "background")
        keep_out, rk = running(WRITER, "interactive")
        gw.job_abort(keep_out)                                # an interactive one being stopped
        job, release = await arrive(PERSONA)
        assert stopped(gone) == [False] and bg["preempted"] is True
        assert [c["job"] for c in release.preempted] == [bg]
        for j, r in ((gone, rg), (bg, rbg), (keep_out, rk), (job, release)):
            finish(j, r)

    async def test_a_second_arrival_while_the_first_is_displacing_stops_nobody_new(
            self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        first, r1 = await arrive(PERSONA)
        assert stopped(bg) == [True] and gw._preempt_total == 1
        second, r2 = await arrive(PERSONA)
        assert r2.preempted == [] and gw._preempt_total == 1
        for j, r in ((bg, rbg), (first, r1), (second, r2)):
            finish(j, r)

    async def test_the_books_disagreeing_means_do_not_guess(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        gw._serving[WRITER][0] += 1                           # a claim nobody can name
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False] and gw._preempt_total == 0
        gw._serving[WRITER][0] -= 1
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_an_alias_is_the_same_model(self, box, monkeypatch):
        monkeypatch.setattr(gw, "load_models", lambda: [
            rec(PERSONA, aliases=["persona"]), rec(WRITER, aliases=["writer"])])
        box.resident = [WRITER]
        bg, rbg = running("writer", "background")
        job, release = await arrive("persona")
        assert stopped(bg) == [True]
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)


# ---------------------------------------------------------------------------
# when it must not fire
# ---------------------------------------------------------------------------

class TestWhenItMustNotFire:
    async def test_never_for_a_background_requester(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "background")
        other = gw.lane_admit(PERSONA, "background")
        assert stopped(bg) == [False] and box.reads == 0
        # even with a view somebody left lying about
        gw._swap_view.update(at=time.monotonic(), model=PERSONA, running=frozenset({WRITER}))
        other2 = gw.lane_admit(PERSONA, "background")
        assert stopped(bg) == [False] and gw._preempt_total == 0
        other()
        other2()
        finish(bg, rbg)

    async def test_off_means_the_request_waits_as_before(self, box):
        gw.set_public_settings({"lane_preempt_swap": False})
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False] and not bg["aborted"] and box.reads == 0
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_lane_preempt_off_means_off_as_well(self, box):
        gw.set_public_settings({"lane_preempt": False})
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False] and box.reads == 0
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_the_setting_turned_off_between_the_read_and_the_admission(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        gw.set_public_settings({"lane_preempt_swap": False})
        release = gw.lane_admit(PERSONA, "interactive")
        assert stopped(bg) == [False] and release.preempted == []
        finish(bg, rbg)
        release()

    async def test_never_on_an_ollama_box(self, box, monkeypatch):
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        assert box.reads == 0
        gw._swap_view.update(at=time.monotonic(), model=PERSONA, running=frozenset({WRITER}))
        release = gw.lane_admit(PERSONA, "interactive")          # even a forged view
        assert stopped(bg) == [False] and release.preempted == []
        finish(bg, rbg)
        release()

    async def test_no_view_no_preemption(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        release = gw.lane_admit(PERSONA, "interactive")           # nobody read /running
        assert stopped(bg) == [False] and release.preempted == []
        finish(bg, rbg)
        release()

    async def test_a_view_is_for_one_model_and_one_arrival(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        other = gw.lane_admit(THIRD, "interactive")               # another model's arrival
        assert stopped(bg) == [False]
        mine = gw.lane_admit(PERSONA, "interactive")
        assert stopped(bg) == [True] and len(mine.preempted) == 1
        late, rlate = running(WRITER, "background")               # one more arrives later
        again = gw.lane_admit(PERSONA, "interactive")             # the view was used up
        assert again.preempted == [] and stopped(late) == [False]
        for r in (other, mine, again):
            r()
        finish(bg, rbg)
        finish(late, rlate)

    async def test_a_stale_view_is_not_believed(self, box, monkeypatch):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        gw._swap_view["at"] = time.monotonic() - gw.SWAP_VIEW_MAX_AGE_S - 1
        release = gw.lane_admit(PERSONA, "interactive")
        assert stopped(bg) == [False]
        finish(bg, rbg)
        release()

    @pytest.mark.parametrize("how", ["status", "raises", "junk", "none", "timeout"])
    async def test_a_residency_read_that_failed_means_the_request_just_waits(
            self, box, how):
        box.resident = [WRITER]
        if how == "status":
            box.status = 500
        elif how == "raises":
            box.boom = httpx.ConnectError("down")
        elif how == "timeout":
            box.boom = httpx.ReadTimeout("slow")
        elif how == "junk":
            box.body = "not an object"
        else:
            box.body = {"running": None}
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [False] and not bg["aborted"]
        assert release.preempted == [] and box.reads == 1
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_running_list_in_the_bare_shape_is_read_too(self, box):
        box.body = [{"model": WRITER, "state": "ready"}]
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        assert stopped(bg) == [True]
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_the_native_door_never_asks(self, client, box, monkeypatch):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        Engine(monkeypatch, None)
        athena, _m = gw.mint_key("athena")
        r = client.post("/api/chat", headers={"Authorization": "Bearer " + athena},
                        json={"model": PERSONA, "stream": False,
                              "messages": [{"role": "user", "content": "hi"}]})
        assert box.reads == 0 and stopped(bg) == [False]
        assert r.status_code in (200, 502)
        finish(bg, rbg)


class TestWhatItCosts:
    async def test_a_box_with_no_background_work_pays_nothing_at_all(self, box, monkeypatch):
        """The common case, on every box, for every interactive request: not a
        settings read, not a look at models.json, not a request to llama-swap."""
        looked: list[str] = []
        real_settings, real_models = gw.get_public_settings, gw.load_models
        monkeypatch.setattr(gw, "get_public_settings",
                            lambda: looked.append("settings") or real_settings())
        monkeypatch.setattr(gw, "load_models",
                            lambda: looked.append("models") or real_models())
        keep, rk = running(WRITER, "interactive")
        looked.clear()                                        # what running() itself read
        await gw.swap_prepare(PERSONA, "interactive")
        assert looked == [] and box.reads == 0 and gw._swap_view["model"] == ""
        finish(keep, rk)

    async def test_no_read_when_no_background_work_is_in_flight_anywhere(self, box):
        box.resident = [WRITER]
        keep, rk = running(WRITER, "interactive")
        await gw.swap_prepare(PERSONA, "interactive")
        assert box.reads == 0
        finish(keep, rk)

    async def test_no_read_when_the_background_work_is_on_the_model_asked_for(self, box):
        box.resident = [PERSONA]
        bg, rbg = running(PERSONA, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        assert box.reads == 0
        finish(bg, rbg)

    async def test_no_read_when_the_background_work_is_on_a_pinned_model(self, box):
        bg, rbg = running(EMBED, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        assert box.reads == 0
        finish(bg, rbg)

    async def test_no_read_for_a_persistent_model_or_one_not_registered(self, box):
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(EMBED, "interactive")
        await gw.swap_prepare("nope", "interactive")
        await gw.swap_prepare("", "interactive")
        assert box.reads == 0
        finish(bg, rbg)

    async def test_one_read_per_arrival_when_it_could_matter(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        assert box.reads == 1
        assert gw._swap_view["model"] == PERSONA and gw._swap_view["running"] == {WRITER}
        finish(bg, rbg)

    async def test_the_view_is_forgotten_when_the_next_arrival_has_none(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        assert gw._swap_view["model"] == PERSONA
        await gw.swap_prepare(PERSONA, "background")
        assert gw._swap_view["model"] == ""
        finish(bg, rbg)

    async def test_the_read_is_bounded(self, box, monkeypatch):
        seen = {}

        async def _get(path, **kw):
            seen.update(kw)
            raise httpx.ReadTimeout("slow")
        monkeypatch.setattr(gw.client, "get", _get)
        bg, rbg = running(WRITER, "background")
        await gw.swap_prepare(PERSONA, "interactive")
        assert seen["timeout"] == gw.SWAP_VIEW_TIMEOUT_S <= 3.0
        finish(bg, rbg)


# ---------------------------------------------------------------------------
# what is recorded
# ---------------------------------------------------------------------------

class TestWhatIsRecorded:
    async def test_it_is_logged_counted_and_listed_with_its_reason(self, box, caplog):
        caplog.set_level("INFO")
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background", key_id=244)
        job, release = await arrive(PERSONA)
        rec_ = gw._preemptions[-1]
        assert rec_["reason"] == "swap" and rec_["for_model"] == PERSONA
        assert rec_["model"] == WRITER and rec_["job"] == bg["id"] and rec_["key_id"] == 244
        assert rec_["held"] == 1
        assert any("swapped in" in m and PERSONA in m and bg["id"] in m
                   for m in caplog.messages)
        view = gw._job_view(bg)
        assert view["preempted"] is True and view["lane"] == "background"
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)

    async def test_a_slot_preemption_says_so_too(self, box, monkeypatch):
        monkeypatch.setattr(gw, "lane_reserve_slots", lambda host: 1)
        monkeypatch.setattr(gw, "load_models", lambda: [rec(WRITER, parallel=2)])
        bg, rbg = running(WRITER, "background")
        a, ra = running(WRITER, "interactive")
        b, rb = running(WRITER, "interactive")
        rec_ = gw._preemptions[-1]
        assert rec_["reason"] == "slots" and rec_["for_model"] == "" and rec_["model"] == WRITER
        for j, r in ((bg, rbg), (a, ra), (b, rb)):
            finish(j, r)

    async def test_the_operator_surface_lists_it(self, client, admin_headers, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background")
        job, release = await arrive(PERSONA)
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        recent = lanes["preemptions"]["recent"]
        assert lanes["preemptions"]["total"] == 1
        assert recent[-1]["reason"] == "swap" and recent[-1]["for_model"] == PERSONA
        for j, r in ((bg, rbg), (job, release)):
            finish(j, r)


# ---------------------------------------------------------------------------
# a request the box would refuse is never the one that stops anything
# ---------------------------------------------------------------------------

class TestRefusalsComeFirst:
    async def test_a_strict_resident_only_box_refuses_before_it_stops_anything(
            self, client, monkeypatch, ai_max):
        """apu-box-1 holds Flash-Next only: a request for the other model is a 409
        resident_only, and the job it would have displaced is not touched."""
        reads = []

        async def _get(path, **kw):
            req = httpx.Request("GET", "http://x" + path)
            if path == "/running":
                if _asked_by_swap_prepare():
                    reads.append(1)
                return httpx.Response(200, json={"running": [{"model": FLASH,
                                                               "state": "ready"}]}, request=req)
            return httpx.Response(404, request=req)
        monkeypatch.setattr(gw.client, "get", _get)
        Engine(monkeypatch, None)
        bg_job, rbg = running(FLASH, "background")
        athena, _m = gw.mint_key("athena")
        r = chat(client, athena, model=OTHER)
        assert r.status_code == 409
        assert r.json()["error"]["type"] == "resident_only"
        assert stopped(bg_job) == [False] and not bg_job["aborted"]
        assert gw._preempt_total == 0 and reads == []
        finish(bg_job, rbg)

    async def test_the_batch_door_refuses_first_too(self, monkeypatch, ai_max):
        async def _get(path, **kw):
            return httpx.Response(200, json={"running": [{"model": FLASH}]},
                                  request=httpx.Request("GET", "http://x" + path))
        monkeypatch.setattr(gw.client, "get", _get)
        bg_job, rbg = running(FLASH, "background")
        token = gw._REQUEST_LANE.set("interactive")
        try:
            r = await gw._post_chat("", json.dumps({"model": OTHER, "messages": []}).encode())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert r.status_code == 409 and r.json()["error"]["type"] == "resident_only"
        assert stopped(bg_job) == [False] and gw._preempt_total == 0
        finish(bg_job, rbg)


# ---------------------------------------------------------------------------
# on the wire
# ---------------------------------------------------------------------------

class TestOnTheWire:
    @staticmethod
    def _state():
        return {"writer_cancelled": False, "at_send": None}

    def _handler(self, state):
        async def handler(request, body):
            if body["model"] == WRITER:
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    state["writer_cancelled"] = True
                    raise
            state["at_send"] = (state["writer_cancelled"], gw.serving_counts(WRITER),
                                gw.serving_counts(PERSONA))
            return httpx.Response(200, request=request, json=CHAT_OK)
        return handler

    async def test_the_writer_is_stopped_and_the_persona_is_served_after_it_lets_go(
            self, client, box, monkeypatch):
        box.resident = [WRITER]
        state = self._state()
        engine = Engine(monkeypatch, self._handler(state))
        athena, _m = gw.mint_key("athena")
        t, out = in_a_thread(chat, client, background_key("careerops:writer"), WRITER)
        assert wait_for(lambda: gw.serving_counts(WRITER) == (1, 1))
        r = chat(client, athena, model=PERSONA)
        assert r.status_code == 200, r.text
        t.join(10)
        assert not t.is_alive() and "exc" not in out
        bgr = out["r"]
        assert bgr.status_code == 503
        err = bgr.json()["error"]
        assert err["type"] == "lane_preempted" and err["code"] == "lane_preempted"
        assert bgr.headers["retry-after"] == "15"
        # the persona was sent only once the writer's request had been dropped
        # and its count released: llama-swap had nothing left to wait for
        assert state["at_send"] == (True, (0, 0), (1, 0)), state
        assert [b["model"] for b in engine.sent] == [WRITER, PERSONA]
        rec_ = gw._preemptions[-1]
        assert rec_["reason"] == "swap" and rec_["settled_ms"] is not None
        assert rec_["settled_ms"] < 2000
        nothing_left()
        rows = gw.db_query("SELECT status FROM usage WHERE key_name=?",
                           ("careerops:writer",))
        assert [x["status"] for x in rows] == [503]
        assert gw.host_cooling("server-1") is False

    async def test_a_stream_that_has_begun_ends_with_a_framed_error_then_done(
            self, client, box, monkeypatch):
        box.resident = [WRITER]

        async def handler(request, body):
            if body["model"] != WRITER:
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
        t, out = in_a_thread(chat, client, background_key("careerops:writer"), WRITER, True)
        assert wait_for(lambda: gw.serving_counts(WRITER) == (1, 1))
        time.sleep(0.3)
        assert chat(client, athena, model=PERSONA).status_code == 200
        t.join(10)
        frames = [ln[len("data: "):] for ln in out["r"].text.splitlines()
                  if ln.startswith("data: ")]
        assert json.loads(frames[-2])["error"]["type"] == "lane_preempted"
        assert frames[-1] == "[DONE]"
        nothing_left()

    async def test_an_interactive_job_on_the_writer_means_the_persona_waits_and_nothing_is_stopped(
            self, client, box, monkeypatch):
        box.resident = [WRITER]

        async def handler(request, body):
            if body["model"] == WRITER:
                await asyncio.sleep(0.8)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        iris, _m2 = gw.mint_key("iris")
        t1, o1 = in_a_thread(chat, client, background_key("careerops:writer"), WRITER)
        t2, o2 = in_a_thread(chat, client, iris, WRITER)
        assert wait_for(lambda: gw.serving_counts(WRITER) == (2, 1))
        assert chat(client, athena, model=PERSONA).status_code == 200
        t1.join(10)
        t2.join(10)
        assert o1["r"].status_code == 200 and o2["r"].status_code == 200
        assert gw._preempt_total == 0
        nothing_left()

    async def test_off_the_persona_queues_and_the_writer_finishes(
            self, client, box, monkeypatch):
        gw.set_public_settings({"lane_preempt_swap": False})
        box.resident = [WRITER]

        async def handler(request, body):
            if body["model"] == WRITER:
                await asyncio.sleep(0.5)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        athena, _m = gw.mint_key("athena")
        t, out = in_a_thread(chat, client, background_key("careerops:writer"), WRITER)
        assert wait_for(lambda: gw.serving_counts(WRITER) == (1, 1))
        assert chat(client, athena, model=PERSONA).status_code == 200
        t.join(10)
        assert out["r"].status_code == 200 and gw._preempt_total == 0
        nothing_left()

    async def test_a_background_request_for_the_persona_never_stops_the_writer(
            self, client, box, monkeypatch):
        box.resident = [WRITER]

        async def handler(request, body):
            if body["model"] == WRITER:
                await asyncio.sleep(0.5)
            return httpx.Response(200, request=request, json=CHAT_OK)
        Engine(monkeypatch, handler)
        t, out = in_a_thread(chat, client, background_key("careerops:writer"), WRITER)
        assert wait_for(lambda: gw.serving_counts(WRITER) == (1, 1))
        r = chat(client, background_key("careerops:other"), model=PERSONA)
        t.join(10)
        assert r.status_code == 200 and out["r"].status_code == 200
        assert gw._preempt_total == 0 and box.reads == 0
        nothing_left()

    async def test_the_gateways_own_team_round_for_an_agent_stops_the_writer_too(
            self, box, monkeypatch):
        """_post_chat: the door team rounds and warm-ups reach this box's engine
        by. An interactive round displaces a background batch item the same way."""
        box.resident = [WRITER]
        state = self._state()

        async def post(url, content=None, **kw):
            model = json.loads(content)["model"]
            if model == WRITER:
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    state["writer_cancelled"] = True
                    raise
            state["at_send"] = (state["writer_cancelled"], gw.serving_counts(WRITER))
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)

        def payload(m):
            return json.dumps({"model": m, "messages": []}).encode()
        tok = gw._REQUEST_LANE.set("background")
        try:
            item = asyncio.ensure_future(gw._post_chat("", payload(WRITER)))
        finally:
            gw._REQUEST_LANE.reset(tok)
        await asyncio.sleep(0.05)
        assert gw.serving_counts(WRITER) == (1, 1)
        tok = gw._REQUEST_LANE.set("interactive")
        try:
            r = await gw._post_chat("", payload(PERSONA))
        finally:
            gw._REQUEST_LANE.reset(tok)
        victim = await asyncio.wait_for(item, 5)
        assert r.status_code == 200
        assert victim.status_code == 503
        assert victim.json()["error"]["type"] == "lane_preempted"
        assert gw.lane_soft_busy(victim.status_code, victim.content) is True
        assert state["at_send"] == (True, (0, 0))
        assert gw._preemptions[-1]["reason"] == "swap"
        assert gw._serving == {} and gw._serving_claims == {}

    async def test_this_works_where_the_box_keeps_a_reserve_too(
            self, client, monkeypatch, ai_max, tmp_path):
        """The reserve is item 7's gate, not this one's: apu-box-1 (reserve 1) swaps
        for a model it is allowed to cold-load just the same, once it has opted in."""
        opt_in(monkeypatch, tmp_path, "apu-box-1")
        monkeypatch.setattr(gw, "resident_only_policy", lambda host: (False, frozenset()))
        monkeypatch.setattr(gw, "load_models", lambda: [
            rec(FLASH, parallel=2), rec(OTHER)])

        async def _get(path, **kw):
            req = httpx.Request("GET", "http://x" + path)
            if path == "/running":
                return httpx.Response(200, json={"running": [{"model": FLASH}]}, request=req)
            return httpx.Response(404, request=req)
        monkeypatch.setattr(gw.client, "get", _get)
        bg_job, rbg = running(FLASH, "background")
        await gw.swap_prepare(OTHER, "interactive")
        release = gw.lane_admit(OTHER, "interactive")
        assert stopped(bg_job) == [True] and release.preempted
        finish(bg_job, rbg)
        release()
        gw._specs_cache["specs"] = None


# ---------------------------------------------------------------------------
# review finding: work behind no authenticated lane never stops a job
# ---------------------------------------------------------------------------

class TestWorkWithNoLaneNeverSwapsAJobOut:
    """_post_chat read an unset lane as interactive. A Fleet Pass warm-up (a
    one-token completion for a model that is not resident) therefore stopped a
    minutes-long downstream-app generation on server-1 so that its swap could start.
    It is served as before, but only a lane an authenticated key vouched for
    stops anything."""

    @staticmethod
    def _payload() -> bytes:
        return json.dumps({"model": PERSONA, "max_tokens": 1, "messages": []}).encode()

    @pytest.fixture(autouse=True)
    def _fast(self, monkeypatch):
        monkeypatch.setattr(gw, "PREEMPT_SETTLE_S", 0.05)

        async def post(url, **kw):
            return httpx.Response(200, json=CHAT_OK)
        monkeypatch.setattr(gw.client, "post", post)

    async def test_a_task_with_no_lane_leaves_the_writer_running(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background", key_id=44)
        r = await gw._post_chat("", self._payload())
        assert r.status_code == 200
        assert stopped(bg) == [False] and bg["aborted"] is False
        assert gw._preempt_total == 0 and gw._preemptions == []
        assert box.reads == 0                      # it did not even ask llama-swap
        finish(bg, rbg)

    async def test_a_vouched_interactive_lane_does(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background", key_id=44)
        token = gw._REQUEST_LANE.set("interactive")
        try:
            r = await gw._post_chat("", self._payload())
        finally:
            gw._REQUEST_LANE.reset(token)
        assert r.status_code == 200
        assert stopped(bg) == [True]
        assert gw._preemptions and gw._preemptions[-1]["reason"] == "swap"
        finish(bg, rbg)

    async def test_a_warm_up_in_an_interactive_lane_does_not(self, box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background", key_id=44)
        lane = gw._REQUEST_LANE.set("interactive")
        guard = gw._NO_PREEMPT.set(True)
        try:
            r = await gw._post_chat("", self._payload())
        finally:
            gw._NO_PREEMPT.reset(guard)
            gw._REQUEST_LANE.reset(lane)
        assert r.status_code == 200
        assert stopped(bg) == [False] and gw._preempt_total == 0
        finish(bg, rbg)


# ---------------------------------------------------------------------------
# review finding: a box opts in -- a deploy changes nothing on a llama-swap box
# ---------------------------------------------------------------------------

class TestABoxHasToOptIn:
    """swap_prepare and preempt_for_swap read only the public settings (both on
    by default), so on deploy EVERY llama-swap box would have started cutting
    batch work mid-generation for any interactive request for another model --
    before an operator set a lane or a setting anywhere. The spec sheet now says
    which boxes do it (server-1), and none does as shipped."""

    @staticmethod
    async def _arrive_with_the_writer_standing(box):
        box.resident = [WRITER]
        bg, rbg = running(WRITER, "background", key_id=44)
        job, release = await arrive(PERSONA)
        return bg, rbg, job, release

    async def test_as_shipped_no_box_does_it(self):
        for host in ("server-1", "apu-box-1", "blackbox", "gpu-laptop-3", "gpu-desktop-1", "mini-pc-1", "hub"):
            assert gw.DEFAULT_SPECS.get(host, {}).get("lane_preempt_swap") is None, host
            assert gw.lane_swap_opted_in(host) is False, host

    async def test_without_the_opt_in_nothing_is_stopped_and_llama_swap_is_not_asked(
            self, box, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "none.json")
        gw._specs_cache["specs"] = None
        assert gw.lane_swap_opted_in("server-1") is False
        assert gw.lane_preempt_swap_enabled() is True          # both settings are on ...
        bg, rbg, job, release = await self._arrive_with_the_writer_standing(box)
        assert stopped(bg) == [False] and bg["aborted"] is False   # ... and it still waits
        assert gw._preempt_total == 0 and box.reads == 0
        finish(bg, rbg)
        finish(job, release)

    async def test_with_it_the_writer_is_stopped(self, box):
        bg, rbg, job, release = await self._arrive_with_the_writer_standing(box)
        assert stopped(bg) == [True] and gw.lane_swap_opted_in("server-1") is True
        finish(bg, rbg)
        finish(job, release)

    @pytest.mark.parametrize("raw", ["true", 1, "yes", None, [], {"a": 1}, 0.5, "True", False])
    async def test_only_a_literal_true_opts_in(self, box, monkeypatch, tmp_path, raw):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "bad.json")
        (tmp_path / "bad.json").write_text(json.dumps({"server-1": {"lane_preempt_swap": raw}}))
        gw._specs_cache["specs"] = None
        assert gw.lane_swap_opted_in("server-1") is False
        bg, rbg, job, release = await self._arrive_with_the_writer_standing(box)
        assert stopped(bg) == [False]
        finish(bg, rbg)
        finish(job, release)

    async def test_a_spec_sheet_that_throws_does_not_opt_in(self, monkeypatch):
        def boom():
            raise RuntimeError("unreadable")
        monkeypatch.setattr(gw, "load_specs", boom)
        assert gw.lane_swap_opted_in("server-1") is False

    async def test_one_box_opting_in_says_nothing_about_another(self, monkeypatch, tmp_path):
        opt_in(monkeypatch, tmp_path, "server-1")
        assert gw.lane_swap_opted_in("server-1") is True
        assert gw.lane_swap_opted_in("blackbox") is False
        gw._specs_cache["specs"] = None

    async def test_the_settings_still_switch_it_off_on_an_opted_in_box(self, box):
        gw.set_public_settings({"lane_preempt_swap": False})
        assert gw.swap_preemption_active() is False
        bg, rbg, job, release = await self._arrive_with_the_writer_standing(box)
        assert stopped(bg) == [False]
        finish(bg, rbg)
        finish(job, release)

    async def test_the_operator_surface_says_whether_this_box_does_it(
            self, client, admin_headers, box, monkeypatch, tmp_path):
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt_swap"] is True and lanes["preempt_swap_box"] is True
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "none.json")
        gw._specs_cache["specs"] = None
        lanes = client.get("/admin/api/routes", headers=admin_headers).json()["lanes"]
        assert lanes["preempt_swap"] is True and lanes["preempt_swap_box"] is False
