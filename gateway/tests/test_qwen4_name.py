"""qwen4-35b-a3b on the two CPU boxes downstream-app queues for (2026-12-16).

blackbox serves it under the canonical id; cpu-box-1 through a tag built with
`ollama create`, which the hub must see as the same model or downstream-app has one
box for it instead of two. It is a fleet-only model: no public catalogue row may
claim it, so no Fleet Pass key can be issued for a one-slot CPU box.

Run with: cd gateway && python -m pytest tests/test_qwen4_name.py -q
"""
from __future__ import annotations

import time

import pytest

import app as gw
from test_ollama_27b_name import what_the_box_reports
from test_resident_guard import (  # noqa: F401 -- _isolate is an autouse fixture
    NINE_B, _isolate, build, core_fleet, hosts_for)

pytestmark = pytest.mark.asyncio

CANON = "qwen4-35b-a3b"
LOCAL_TAG = "qwen4-35b-a3b:latest"
PULLED_TAG = "hf.co/bartowski/Qwen4-35B-A3B-GGUF:Q3_K_M"


def fleet_with(nanobot_ids: set[str], canonical: dict) -> dict:
    fleet = core_fleet()
    fleet["blackbox"]["models"] = set(fleet["blackbox"]["models"]) | {CANON}
    fleet["cpu-box-1"] = {"models": {NINE_B} | nanobot_ids, "running": {NINE_B}, "fit": "ram",
                        "engine": "ollama", "canonical": canonical}
    return fleet


async def test_the_hub_sees_both_cpu_boxes_under_the_canonical_id(monkeypatch):
    ids, canonical = await what_the_box_reports(monkeypatch, {LOCAL_TAG})
    assert canonical[LOCAL_TAG] == CANON
    await build(monkeypatch, fleet_with(ids, canonical))
    hosts = await hosts_for(CANON)
    assert sorted(hosts) == ["blackbox", "cpu-box-1"], hosts


async def test_the_tag_with_the_pins_answers_ahead_of_the_pulled_file(monkeypatch):
    # The pulled file carries neither num_ctx nor use_mmap: routed to it, a box with
    # no swap would read the whole n-gram table into memory.
    monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
    monkeypatch.setattr(gw, "load_models", lambda: [])
    saved = dict(gw._upstream_cache)
    gw._upstream_cache.update(t=time.time(), ids={PULLED_TAG, LOCAL_TAG}, ctx={})
    try:
        assert await gw.upstream_alias_pairs() == {CANON: LOCAL_TAG}
    finally:
        gw._upstream_cache.clear()
        gw._upstream_cache.update(saved)


async def test_it_is_fleet_only():
    assert CANON in gw.FLEET_ONLY_MODELS
    names = {CANON, *gw.FLEET_MODEL_NAMES[CANON]}
    for seed in (gw.PUBLIC_MODELS_SEED, gw.load_public_models_seed()):
        for row in seed:
            assert not names & {row["public_id"], *row["fleet_ids"]}, row["public_id"]


async def test_no_role_word_resolves_to_it():
    # `default`, `quality`, `fast`... are what a person's chat asks for; the CPU boxes'
    # batch model must not win one of them.
    for role, ladder in gw.FLEET_ROLES.items():
        assert CANON not in ladder, role
