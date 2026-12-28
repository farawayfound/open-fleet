"""What /admin/api/fleet-config really does to the routing table.

Ported from the retired one-box reserve helper's gateway test (hosts/hub
zephyrus_fleet_reserve, deleted with the box on 2026-12-02): the helper is
gone, the gateway behaviour it leaned on is not, so the assertions live on
against neutral box names.

Pinned, because a verdict once got it wrong and a later reader will be
tempted to "simplify" back to it: removing a box from the routing `order`
does NOT make it ineligible (order only sets rank), and neither does
`reserve` (last resort, not never). What does take a box out is `not_in_use`
(peers.json `routed: false`), and that change moves nothing else: every
other box keeps its order and its saved reserve flags, and putting the
saved state back restores it exactly.
"""
from __future__ import annotations

import pytest

import app as gw

URL = "http://127.0.0.1:9"      # discard port, nothing bound: never reached
BOX = "sidebox"
PEERS = [
    {"name": "mac-desktop-1", "url": URL, "token": "t"},
    {"name": BOX, "url": URL, "token": "t"},
    {"name": "server-1", "url": URL, "token": "t"},
    {"name": "gpu-desktop-1", "url": URL, "token": "t", "routed": False},
]
# What each box answers for. BOX is the only one with `glm`, and the only one
# besides server-1 with the embedder.
SERVES = {
    "mac-desktop-1": {"qwen3.8-9b-distill"},
    BOX: {"qwen3.8-9b-distill", "glm", "nomic-embed-text-v1.5"},
    "server-1": {"qwen3.8-9b-distill", "nomic-embed-text-v1.5"},
}


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(gw, "PEERS_PATH", tmp_path / "peers.json")
    gw.save_peers([dict(p) for p in PEERS])
    routes_before = dict(gw._routes_cache)
    gen_before = gw._fleet_routing_gen
    specs_before = dict(gw._specs_cache)
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.FLEET_ROUTING_KEY,))
    # Shaped like the live hub's saved blob: the hub's own row is last in it.
    gw.set_fleet_routing({"order": ["mac-desktop-1", BOX, "server-1", gw.HOST_NAME],
                          "reserve": {BOX: True}})

    async def _empty_set():
        return set()

    async def _empty_dict():
        return {}

    async def _served(p):
        names = SERVES.get(p["name"], set())
        return {"models": set(names), "running": set(), "capacity": {},
                "ctx": {}, "meta": {}, "engine": "llama-swap", "online": True,
                "canonical": {}}

    monkeypatch.setattr(gw, "served_model_ids", _empty_set)
    monkeypatch.setattr(gw, "upstream_running_ids", _empty_set)
    monkeypatch.setattr(gw, "served_model_ctx", _empty_dict)
    monkeypatch.setattr(gw, "served_model_meta", _empty_dict)
    monkeypatch.setattr(gw, "served_canonical_map", _empty_dict)
    monkeypatch.setattr(gw, "local_capacity", dict)
    monkeypatch.setattr(gw, "engine_info", lambda: {"kind": "llama-swap"})
    monkeypatch.setattr(gw, "remember_model_ctx", lambda ctx: None)
    monkeypatch.setattr(gw, "_peer_served", _served)
    gw._routes_cache["t"] = 0.0
    yield
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.FLEET_ROUTING_KEY,))
    gw._fleet_routing_gen = gen_before
    gw._specs_cache.clear()
    gw._specs_cache.update(specs_before)
    gw._routes_cache.clear()
    gw._routes_cache.update(routes_before)
    gw._known_ctx_cache.update(t=0.0, map={}, written=None)


def effective_reserve(cfg):
    """{host: bool} as the gateway currently resolves it: what goes back in a
    PUT's `reserve`. The PUT stores only the entries that differ from the
    spec sheet, so sending the effective map round-trips whatever is saved."""
    return {name: bool(h.get("reserve"))
            for name, h in sorted((cfg.get("hosts") or {}).items())}


def serving(routes, box=BOX):
    return sorted(m["model"] for m in routes.get("models") or []
                  if box in (m.get("serving") or []))


def state(client, admin_headers):
    cfg = client.get("/admin/api/fleet-config", headers=admin_headers).json()
    routes = client.get("/admin/api/routes", headers=admin_headers).json()
    return cfg, routes


def put(client, admin_headers, body):
    r = client.put("/admin/api/fleet-config", headers=admin_headers, json=body)
    assert r.status_code < 400, r.text


def peers_routed():
    return {p["name"]: gw.peer_routed(p) for p in gw.load_peers()}


class TestWhatDoesNotTakeABoxOut:
    def test_dropping_it_from_the_order_leaves_it_routable(self, client, admin_headers):
        cfg, _ = state(client, admin_headers)
        assert BOX in cfg["order"]
        put(client, admin_headers, {
            "order": [h for h in cfg["order"] if h != BOX],
            "not_in_use": cfg["not_in_use"],
            "reserve": effective_reserve(cfg)})
        cfg2, routes = state(client, admin_headers)
        # Still routed, back in the order list unranked, still answering.
        assert BOX in cfg2["order"]
        assert BOX not in cfg2["not_in_use"]
        assert serving(routes), "order only sets rank; the box still serves"

    def test_reserve_is_set_and_does_not_remove_it_either(self, client, admin_headers):
        cfg, routes = state(client, admin_headers)
        assert cfg["hosts"][BOX]["reserve"] is True
        assert serving(routes) == ["glm", "nomic-embed-text-v1.5", "qwen3.8-9b-distill"]


class TestNotInUse:
    def _park(self, client, admin_headers):
        cfg, _ = state(client, admin_headers)
        put(client, admin_headers, {
            "order": [h for h in cfg["order"] if h != BOX],
            "not_in_use": sorted(cfg["not_in_use"] + [BOX]),
            "reserve": effective_reserve(cfg)})
        return cfg

    def test_it_leaves_the_routing_table_and_nothing_else_moves(self, client, admin_headers):
        before_cfg, _ = state(client, admin_headers)
        before_peers = peers_routed()
        self._park(client, admin_headers)

        cfg, routes = state(client, admin_headers)
        assert serving(routes) == []
        assert cfg["not_in_use"] == sorted(before_cfg["not_in_use"] + [BOX])
        assert BOX not in cfg["order"]
        # The others keep their relative order and their reserve flags.
        assert cfg["order"] == [h for h in before_cfg["order"] if h != BOX]
        assert effective_reserve(cfg) == effective_reserve(before_cfg)
        assert cfg["saved"]["reserve"] == {BOX: True}
        # peers.json: only BOX flipped.
        after_peers = peers_routed()
        assert after_peers.pop(BOX) is False
        before_peers.pop(BOX)
        assert after_peers == before_peers
        # The names only BOX served now have no route anywhere.
        names = {m["model"] for m in routes["models"]}
        assert "glm" not in names
        assert "qwen3.8-9b-distill" in names

    def test_putting_the_saved_state_back_restores_it_exactly(self, client, admin_headers):
        before_cfg, before_routes = state(client, admin_headers)
        before_peers = peers_routed()
        self._park(client, admin_headers)
        put(client, admin_headers, {
            "order": before_cfg["order"],
            "not_in_use": before_cfg["not_in_use"],
            "reserve": effective_reserve(before_cfg)})

        cfg, routes = state(client, admin_headers)
        assert cfg["order"] == before_cfg["order"]
        assert cfg["not_in_use"] == before_cfg["not_in_use"]
        assert cfg["saved"] == before_cfg["saved"]
        assert peers_routed() == before_peers
        assert serving(routes) == serving(before_routes)
