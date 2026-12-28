"""The hub serves the 9B itself (2026-12-20): where that puts it in the routing.

hub used to be klass `hub` -- tier 6, last whatever its rank, and never
more than a name. Serving a model on its own CPU makes it an ordinary (slow)
candidate, so three things have to hold, each pinned here because each one
silently stops holding if a later edit "simplifies" it:

  * klass `small` with role `hub` (the role is read by hop-key trust and the
    preload loops; the klass decides tier and deadline);
  * the dashboard always saves the hub's own row LAST, and that index is its
    rank -- `rank_after` re-seats it behind mac-desktop-1 after every save;
  * its estimate puts it behind the mac mini and ahead of the slow boxes.
"""
from __future__ import annotations

import pytest

import app as gw

SAVED_ORDER = ["apu-box-1", "blackbox", "mac-desktop-1", "mini-pc-1", "server-1", gw.HOST_NAME]


@pytest.fixture(autouse=True)
def _isolate_specs():
    gen_before = gw._fleet_routing_gen
    cache_before = dict(gw._specs_cache)
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.FLEET_ROUTING_KEY,))
    gw._specs_cache["specs"] = None
    yield
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.FLEET_ROUTING_KEY,))
    gw._fleet_routing_gen = gen_before
    gw._specs_cache.clear()
    gw._specs_cache.update(cache_before)


def test_hermes_is_a_hub_that_routes_as_small():
    spec = gw.DEFAULT_SPECS["hub"]
    assert spec["role"] == "hub"
    assert gw.host_class("hub") == "small"
    assert gw.host_tier("hub", "any-model")[0] == 2
    # the slow classes' deadline, not the GPU formula's 900 s cap
    assert "small" in gw.SLOW_CLASSES


def test_a_saved_order_with_the_hub_last_still_seats_it_behind_macmini():
    gw.set_fleet_routing({"order": list(SAVED_ORDER)})
    specs = gw.load_specs()
    assert specs["hub"]["rank"] == specs["mac-desktop-1"]["rank"] + 1
    assert specs["hub"]["rank"] < specs["mini-pc-1"]["rank"]
    assert specs["hub"]["rank"] < specs["server-1"]["rank"]
    # everything that was behind the mac mini moved down exactly one place,
    # and nothing in front of it moved
    assert specs["apu-box-1"]["rank"] == 0 and specs["blackbox"]["rank"] == 1
    assert specs["mac-desktop-1"]["rank"] == 2
    assert specs["mini-pc-1"]["rank"] == 4 and specs["server-1"]["rank"] == 5
    # the order among the others is the saved one
    assert specs["mini-pc-1"]["rank"] < specs["server-1"]["rank"]


def test_the_placement_survives_another_save_by_anyone():
    gw.set_fleet_routing({"order": list(SAVED_ORDER)})
    first = gw.load_specs()["hub"]["rank"]
    # someone drags mini-pc-1 ahead of mac-desktop-1 and saves, hub last as always
    gw.set_fleet_routing({"order": ["mini-pc-1", "mac-desktop-1", "apu-box-1", "server-1",
                                    "blackbox", gw.HOST_NAME]})
    specs = gw.load_specs()
    assert specs["hub"]["rank"] == specs["mac-desktop-1"]["rank"] + 1
    assert first != specs["hub"]["rank"]  # the index moved; the seat did not


def test_no_saved_order_uses_the_spec_sheets_own_always_on_numbers():
    specs = gw.load_specs()
    base = specs["mac-desktop-1"].get("rank", specs["mac-desktop-1"].get("always_on"))
    assert specs["hub"]["rank"] == base + 1
    assert specs["hub"]["rank"] < specs["mini-pc-1"].get("rank", specs["mini-pc-1"].get("always_on"))


def test_an_anchor_with_no_rank_leaves_the_box_alone(monkeypatch):
    specs = {"a": {"rank_after": "ghost", "rank": 7}, "b": {"rank": 1}}
    gw._apply_rank_after(specs)
    assert specs == {"a": {"rank_after": "ghost", "rank": 7}, "b": {"rank": 1}}
    specs = {"a": {"rank_after": "a", "rank": 3}}
    gw._apply_rank_after(specs)
    assert specs["a"]["rank"] == 3


def test_a_cpu_estimate_puts_it_between_the_fast_and_the_slow_boxes():
    """1900 prompt + 400 generated tokens, nothing measured: the numbers the
    spec sheet states read as 7.5 tok/s decode and 50 tok/s prompt after the
    CPU-fit halving, i.e. roughly 90 s on the hub."""
    gw._routes_cache.setdefault("meta", {})
    meta_before = dict(gw._routes_cache["meta"])
    gw._routes_cache["meta"][("hub", "m")] = {"fit": "cpu", "bytes": 5780090176}
    try:
        est = gw._est_wall("hub", "m", True, {}, {}, 1900, 400)
    finally:
        gw._routes_cache["meta"].clear()
        gw._routes_cache["meta"].update(meta_before)
    assert 80 <= est <= 105, est



def test_the_engine_record_renders_the_command_it_is_meant_to():
    """hosts/hub/engine/hub-9b.record.json through the gateway's own
    renderer: CPU only, six threads, one slot, a 32k window, f16 KV (this
    hybrid model's KV is about 1 GiB at that size) and a capped prompt cache."""
    import json
    import pathlib

    rec_path = (pathlib.Path(__file__).resolve().parents[2]
                / "hosts" / "hub" / "engine" / "hub-9b.record.json")
    if not rec_path.is_file():   # the public tree has no hosts/hub; the engine's own tests need the file here
        pytest.skip("no hosts/hub/engine/hub-9b.record.json in this checkout")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    cmd = gw.build_cmd(rec)
    for flag in ("-ngl 0", "-c 32768", "--parallel 1", "-t 6", "-fa on",
                 "--cache-type-k f16", "--cache-type-v f16", "--jinja",
                 "-cram 512", "--ctx-checkpoints 2"):
        assert flag in cmd, (flag, cmd)
    gw.check_name_collisions([rec])
    gw.check_preload_count([rec])
    cfg = gw.render_swap_config([rec])
    assert "ttl: 0" in cfg and "preload" in cfg
