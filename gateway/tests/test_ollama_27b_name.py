"""The 27B on an Ollama box: cpu-box-1 serves qwen3.8-27b for downstream-app.

An Ollama tag cannot be renamed, so the gateway answers to the fleet's
canonical id beside it (upstream_alias_pairs) -- but only for a tag the
spelling map knows. FLEET_MODEL_NAMES had no spelling for the 27B, so a tag for
it was listed under its own name and a request for `qwen3.8-27b` never matched
it: the hub saw one 27B home (blackbox, behind llama-swap) however many Ollama
boxes held the weights. These tests build the table the way the hub does,
from what an Ollama box's own gateway reports for its tags.

Run with: cd gateway && python -m pytest tests/test_ollama_27b_name.py -q
"""
from __future__ import annotations

import json
import time

import pytest

import app as gw
from test_resident_guard import (  # noqa: F401 -- _isolate is an autouse fixture
    NINE_B, _isolate, build, core_fleet, hosts_for)

pytestmark = pytest.mark.asyncio

CANON = "qwen3.8-27b"
LOCAL_TAG = "qwen3.8-27b:latest"                     # `ollama create qwen3.8-27b -f Modelfile`
PULLED_TAG = "hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M"

# The real functions, taken before _isolate replaces them for a test: what an
# Ollama box's gateway tells the hub is built by exactly these.
_served_model_ids = gw.served_model_ids
_served_canonical_map = gw.served_canonical_map


async def what_the_box_reports(monkeypatch, tags: set[str]) -> tuple[set[str], dict]:
    monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
    monkeypatch.setattr(gw, "load_models", lambda: [])
    saved = dict(gw._upstream_cache)
    gw._upstream_cache.update(t=time.time(), ids=set(tags), ctx={})
    try:
        return await _served_model_ids(), await _served_canonical_map()
    finally:
        gw._upstream_cache.clear()
        gw._upstream_cache.update(saved)


def with_nanobot_serving(fleet: dict, ids: set[str], canonical: dict) -> dict:
    fleet["cpu-box-1"] = {"models": {NINE_B} | ids, "running": {NINE_B}, "fit": "ram",
                        "engine": "ollama", "canonical": canonical}
    return fleet


class TestTheHubSeesAnOllamaBoxAsAHostOfTheCanonicalId:
    async def test_the_locally_created_tag_makes_nanobot_a_host_of_the_27b(
            self, monkeypatch):
        ids, canonical = await what_the_box_reports(monkeypatch, {LOCAL_TAG, "gemma4:26b"})
        # the box answers to the canonical id beside the tag, and says it is one model
        assert CANON in ids and LOCAL_TAG in ids
        assert canonical[LOCAL_TAG] == CANON == canonical[CANON]

        await build(monkeypatch, with_nanobot_serving(core_fleet(), ids, canonical))

        hosts = await hosts_for(CANON)
        assert "cpu-box-1" in hosts and "blackbox" in hosts, hosts
        # apu-box-1 is resident-only for Flash-Next, so it is not a home for it
        assert "apu-box-1" not in hosts

    async def test_blackbox_alone_is_what_the_hub_saw_without_the_tag(self, monkeypatch):
        await build(monkeypatch, core_fleet())
        assert await hosts_for(CANON) == ["blackbox"]

    async def test_a_pulled_ggml_org_file_is_the_same_model(self, monkeypatch):
        ids, canonical = await what_the_box_reports(monkeypatch, {PULLED_TAG})
        assert canonical[PULLED_TAG] == CANON
        await build(monkeypatch, with_nanobot_serving(core_fleet(), ids, canonical))
        assert "cpu-box-1" in await hosts_for(CANON)

    async def test_a_tag_built_over_another_quantizers_file_is_still_the_locally_named_one(
            self, monkeypatch):
        # cpu-box-1's Q3-class GGUF comes from whichever quantizer; the tag it is
        # built to is the locally named one, so its own file name never matters.
        other = "hf.co/bartowski/Qwen_Qwen3.8-27B-GGUF:Q3_K_M"
        ids, canonical = await what_the_box_reports(monkeypatch, {LOCAL_TAG, other})
        assert canonical[LOCAL_TAG] == CANON
        assert canonical[other] == other          # the source file is just another tag
        await build(monkeypatch, with_nanobot_serving(core_fleet(), ids, canonical))
        assert "cpu-box-1" in await hosts_for(CANON)

    async def test_the_named_tag_answers_for_the_model_ahead_of_a_pulled_file(
            self, monkeypatch):
        # Both on one box: `hf.co/...` sorts ahead of `qwen3.8-27b:latest`, and
        # the pulled file pins no window -- the tag built over it is the one
        # that has to answer.
        gw._upstream_cache.update(t=time.time(), ids={PULLED_TAG, LOCAL_TAG}, ctx={})
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        monkeypatch.setattr(gw, "load_models", lambda: [])
        try:
            assert await gw.upstream_alias_pairs() == {CANON: LOCAL_TAG}
        finally:
            gw._upstream_cache.update(t=0.0, ids=set())

    async def test_the_writers_pair_still_picks_its_pinned_tag(self, monkeypatch):
        # cpu-box-1's Hemmingway-1: the pulled file and the tag built over it.
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        monkeypatch.setattr(gw, "load_models", lambda: [])
        gw._upstream_cache.update(
            t=time.time(), ctx={},
            ids={"hf.co/bartowski/Altworld_Hemmingway-1-GGUF:Q3_K_M", "hemmingway-1:latest"})
        try:
            assert await gw.upstream_alias_pairs() == {"Hemmingway-1": "hemmingway-1:latest"}
        finally:
            gw._upstream_cache.update(t=0.0, ids=set())


@pytest.fixture
def live_catalogue_row():
    """The row a hub that is already running has: the catalogue is seeded only
    into an empty table (seed_public_models(missing_only=True) never updates a
    row), so a hub keeps the one-id row it was seeded with whatever the seed
    says now. The suite's fresh database has the new three-id one."""
    where = (CANON,)
    saved = gw.db_query("SELECT fleet_ids FROM public_models WHERE public_id=?", where)[0]["fleet_ids"]
    gw.db_exec("UPDATE public_models SET fleet_ids=? WHERE public_id=?",
               (json.dumps([CANON]), CANON))
    gw.public_catalogue(force=True)
    try:
        yield
    finally:
        gw.db_exec("UPDATE public_models SET fleet_ids=? WHERE public_id=?", (saved, CANON))
        gw.public_catalogue(force=True)


class TestTheLiveHubsOneIdRowStillRoutesToNanobot:
    """Finding of the review of PR 125: the tests above run on a freshly seeded
    database, where the row claims all three spellings. The live hub's row is
    the old one, `fleet_ids ["qwen3.8-27b"]`, and must work as it is -- the new
    spellings reach cpu-box-1 through upstream_alias_pairs (the box answers to the
    canonical id beside its tag), not through the row. Do not edit the live row
    to match the seed without reading the second test."""

    async def test_nanobot_and_blackbox_are_each_one_target_under_the_canonical_id(
            self, monkeypatch, live_catalogue_row):
        ids, canonical = await what_the_box_reports(monkeypatch, {LOCAL_TAG, "gemma4:26b"})
        await build(monkeypatch, with_nanobot_serving(core_fleet(), ids, canonical))

        got = await gw.resolve_targets(CANON)

        assert sorted(got) == [("blackbox", CANON), ("cpu-box-1", CANON)], got

    async def test_the_seeded_row_lists_the_same_box_once_per_name_so_a_live_edit_would_change_the_pair(
            self, monkeypatch):
        # What editing the live row to the seed's would do: cpu-box-1 is walked
        # twice, once under each name (as mac-desktop-1 is for the 9B), and the pair
        # a caller reads first may carry the tag's spelling instead of the id.
        # A client that matches fleet ids by exact name (the downstream app's
        # lane-planner has an alias group for the 9B only) would then see a
        # model it does not know.
        ids, canonical = await what_the_box_reports(monkeypatch, {LOCAL_TAG, "gemma4:26b"})
        await build(monkeypatch, with_nanobot_serving(core_fleet(), ids, canonical))

        got = await gw.resolve_targets(CANON)

        assert [h for h, _ in got].count("cpu-box-1") == 2, got
        assert {f for h, f in got if h == "cpu-box-1"} == {CANON, LOCAL_TAG}, got


class TestTheCatalogueAgreesWithTheMap:
    @pytest.mark.parametrize("seed", ["app", "json"])
    async def test_the_27b_row_claims_every_spelling_in_both_copies_of_the_seed(self, seed):
        rows = gw.PUBLIC_MODELS_SEED if seed == "app" else gw.load_public_models_seed()
        row = next(r for r in rows if r["public_id"] == CANON)
        assert {CANON, LOCAL_TAG, PULLED_TAG} <= set(row["fleet_ids"])
        for spelling in gw.FLEET_MODEL_NAMES[CANON]:
            assert spelling in row["fleet_ids"], spelling

    async def test_the_bare_name_needs_no_spelling_it_is_the_canonical_id(self):
        assert CANON not in gw.FLEET_MODEL_NAMES[CANON]
        assert gw.SPELLING_TO_CANONICAL.get(CANON, CANON) == CANON
        assert gw.SPELLING_TO_CANONICAL[LOCAL_TAG] == CANON
        assert gw.SPELLING_TO_CANONICAL[PULLED_TAG] == CANON
