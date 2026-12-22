"""Test fixtures for the gateway.

LLMSTACK_* must point at a scratch directory BEFORE `app` is imported --
the module reads them at import time to build its config constants -- so
this file sets them up first and only then imports the app module.
"""
from __future__ import annotations

import asyncio
import functools
import os
import sys
import tempfile
import time
from pathlib import Path

_STATE = tempfile.mkdtemp(prefix="fleetpass-gateway-test-")
os.environ["LLMSTACK_STATE"] = _STATE
os.environ["LLMSTACK_ETC"] = _STATE
os.environ["LLMSTACK_HOME"] = _STATE
os.environ["LLMSTACK_MODELS_DIR"] = str(Path(_STATE) / "models")
os.environ.setdefault("LLMSTACK_ADMIN_TOKEN", "test")
os.environ.setdefault("LLMSTACK_PUBLIC_INTAKE_TOKEN", "intake")
os.environ.setdefault("LLMSTACK_PUBLIC_API_URL", "https://api.example.test/v1")
os.environ.setdefault("LLMSTACK_HOST_NAME", "test-hub")
# The hub's light /health poll of its peers' load runs in the background of a
# real process; in the suite it would only dial the fake peers some tests
# install. Tests that exercise it call peer_load_poll_once() themselves.
os.environ.setdefault("LLMSTACK_PEER_LOAD_POLL_S", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from _hermetic import HermeticGuard  # noqa: E402

# The net under every test (see _hermetic.py): installed before the app is
# imported, so not even import-time code can start sudo/systemctl/nft/a reboot.
GUARD = HermeticGuard()
GUARD.install()

import app as gw  # noqa: E402  -- the module under test


def pytest_configure(config):
    # As a plugin object, not a fixture: it then covers every test of the
    # session -- fleetctl/tests and tools/export/tests as well when they are
    # collected in the same invocation -- and can fail a test that swallowed the
    # SpawnBlocked.
    config.pluginmanager.register(GUARD, "hermetic-guard")


def pytest_unconfigure(config):
    GUARD.uninstall()


@pytest.fixture(autouse=True)
def _hermetic_net():
    """Every test runs under the net, whatever an earlier test did to it."""
    GUARD.install()                 # idempotent
    yield


@pytest.fixture(autouse=True)
def _no_apply_left_running(client, monkeypatch):
    """A saved model list starts a background verification (start_verify) that
    loads each model against the engine and, for one that will not load, rewrites
    the swap config and restarts llama-swap. It lives on the app's event loop, so
    it outlived the test that saved the list -- and ran its restart (for real, on
    the machine running the suite) and its engine probes (into whatever fake the
    next test had installed) during a later one. Stopped here, while the test's
    own fakes are still in place (this fixture asks for monkeypatch, so it is
    torn down before it)."""
    yield

    def stop() -> None:
        task = gw._verify_task
        if task is not None and not task.done():
            task.cancel()
    client.portal.call(stop)


@pytest.fixture
def hermetic_guard():
    """The guard itself, for the tests of the guard."""
    return GUARD


@pytest.fixture
def no_systemd(monkeypatch):
    """This box has no service manager to ask: the dashboard's service states
    come from the process table, the way they do on Windows and macOS. For a
    test that drives a route which lists the box's services (status, standby,
    the hub's poll) and does not care what systemd says -- the real answer is a
    `systemctl show` on whatever machine runs the suite."""
    monkeypatch.setattr(gw, "_systemd_states", lambda units: {})
    yield


@pytest.fixture(scope="session")
def client():
    """One TestClient for the whole session -- its `with` block runs the
    real FastAPI lifespan (db_init, the httpx client, seeding), same as a
    live process would at boot."""
    # The lifespan starts a housekeeping loop that walks the box owner's LM Studio
    # library and, when a pass changed the registry, restarts llama-swap. On a
    # laptop with LM Studio (gpu-laptop-3) that is `schtasks /End /TN llama-swap` against
    # the real task, twenty seconds into any test run. The tests of the sync
    # (test_lmstudio_sync, test_standby) call lmstudio_sync / _lmstudio_sync_turn
    # themselves; only the loop that would run it unasked is idled. Wrapped, so
    # inspect.getsource still shows the real loop's body.
    @functools.wraps(gw._lmstudio_sync_loop)
    async def _idle_sync_loop():
        await asyncio.Event().wait()            # until the lifespan cancels it

    # The same for the loop that rebuilds the public overview every 10 s on the
    # app's event loop, whichever test is running: a test that has patched
    # gw.HOST_NAME (the lane, peer-load, ollama-ctx and resident-strict tests
    # patch it to a box of the fleet) makes public_alias() see the real hub as
    # "another box" and write it a 'Box N' row into public_aliases, and a later
    # alias test then finds items[HOST_NAME] == "Box 14" instead of "Hub". The
    # tests of the overview call public_overview_payload / _public_overview_turn
    # themselves.
    @functools.wraps(gw._public_overview_warm_loop)
    async def _idle_overview_loop():
        await asyncio.Event().wait()

    mp = pytest.MonkeyPatch()
    mp.setattr(gw, "_lmstudio_sync_loop", _idle_sync_loop)
    mp.setattr(gw, "_public_overview_warm_loop", _idle_overview_loop)
    try:
        with TestClient(gw.app) as c:
            yield c
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
def _fresh_public_state(client):
    """Every test starts from a clean Fleet Pass slate: the catalogue and
    domain seed stay (other tests, and the seeded rows themselves, rely on
    them), but requests/keys/events/settings from a previous test must not
    leak into the next one's counts (ip/domain/global caps, one-per-email).

    Depends on `client` (not just imports it) so the DB schema always exists
    before the DELETEs below run, regardless of which test file/class pytest
    happens to collect first -- without this, a class that never touches
    `client` directly would run first and crash on a missing table."""
    gw.db_exec("DELETE FROM public_keys")
    gw.db_exec("DELETE FROM public_events")
    gw.db_exec("DELETE FROM usage")
    gw.db_exec("DELETE FROM agents")
    gw.db_exec("DELETE FROM teams")
    gw.db_exec("DELETE FROM api_keys")
    gw.db_exec("DELETE FROM settings WHERE key='public'")
    # Per-(host, model) context ceilings are remembered across hub restarts on
    # purpose, which means they also survive from one test into the next.
    gw.db_exec("DELETE FROM model_ctx")
    gw._public_key_cache.clear()
    gw._public_key_row_cache.clear()
    gw._public_catalogue_cache.update(t=0.0)
    gw._public_overview_cache.update(t=0.0, data=None)
    gw._known_ctx_cache.update(t=0.0, map={}, written=None)
    # Reachability decides which half of a dual-boot machine is eclipsed, so
    # one test's live twin must not silently eclipse the next test's ceilings.
    gw._routes_cache.update(ctx={}, reachable=set())
    # The Configurations tab's routing policy merges into every load_specs()
    # answer, so a rank or reserve flag one test saved would re-rank every
    # scorer assertion after it. Same for the one-slot manual-load state.
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.FLEET_ROUTING_KEY,))
    gw._specs_cache.update(stamp=None, specs=None, gen=-1)
    # The Routing tab's classes feed role_index() on every scorer call, so a
    # class (or a node list that hides every box) one test saved must not
    # outlive it; the cache is rebuilt from the now-empty row on first use.
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.ROLES_KEY,))
    gw._roles_cache.update(gen=-1, roles={}, nodes={})
    gw._manual_load.clear()
    # "Not in use" is remembered across restarts on purpose. Left behind by
    # one test it would silently switch off the warm-up and sync loops that
    # every later test assumes are running.
    gw.db_exec("DELETE FROM settings WHERE key=?", (gw.STANDBY_KEY,))
    gw._standby.update(loaded=False, standby=False, since="", heard=0.0)
    gw._standby_status.update(t=0.0, payload=None)
    yield


@pytest.fixture
def admin_headers():
    return {"Authorization": "Bearer test"}


@pytest.fixture
def intake_headers():
    return {"X-Intake-Token": "intake"}


@pytest.fixture
def fake_fleet(monkeypatch):
    """A small, fully offline fake fleet: no real HTTP ever leaves the
    process. `gemma4-31b-qat` is resident locally; `gemma-4-26b`/
    `gemma4:26b` (the two fleet ids behind gemma4-26b-a4b) are only
    *available* (present, not resident) locally; `qwen3.8-27b` and
    `qwen3.8-flash-next` are resident on a peer; `nemotron3-super-120b`'s
    fleet id is not served anywhere.

    Flash-Next is here because it is the SHIPPED `auto_issue_model`: a fake
    fleet that could not serve the default would leave the default untested,
    since the mint refuses a model no box in the fleet reports serving.

    Each (host, model) pair also carries the context ceiling that box would
    serve it with -- deliberately uneven, because a flat number is exactly
    what the hardware-aware sizing exists to replace."""
    cands = {
        "gemma4-31b-qat": [""],
        "gemma-4-26b": [""],
        "gemma4:26b": [""],
        "qwen3.6-35b": [""],
        "qwen3.8-27b": ["peer1"],
        "qwen3.8-flash-next": ["peer1"],
    }
    cap = {(c, m): 1 for m, cs in cands.items() for c in cs}
    ctx = {
        ("", "gemma4-31b-qat"): 32768,
        ("", "gemma-4-26b"): 16384,
        ("", "gemma4:26b"): 16384,
        ("", "qwen3.6-35b"): 8192,
        ("peer1", "qwen3.8-27b"): 131072,
        ("peer1", "qwen3.8-flash-next"): 262144,
    }
    running = {gw.HOST_NAME: {"gemma4-31b-qat"},
               "peer1": {"qwen3.8-27b", "qwen3.8-flash-next"}}
    gw._routes_cache.update(t=time.time(), map={m: cs[0] for m, cs in cands.items()},
                            cands=cands, cap=cap, running=running, ctx=ctx,
                            reachable={gw.HOST_NAME, "peer1"})
    gw.remember_model_ctx(ctx)
    # known_model_ctx() only counts hosts that are still in the fleet, so the
    # fake fleet has to have a peer list for its remembered ceilings to exist.
    monkeypatch.setattr(gw, "load_peers", lambda: [
        {"name": "peer1", "url": "http://peer1:8080", "token": "t"},
        {"name": "bigbox", "url": "http://bigbox:8080", "token": "t"},
    ])
    gw._known_ctx_cache.update(t=0.0, map={}, written=None)

    async def _fake_model_routes(force: bool = False):
        return gw._routes_cache["map"]

    monkeypatch.setattr(gw, "model_routes", _fake_model_routes)
    yield gw._routes_cache


@pytest.fixture
def captured_mail(monkeypatch):
    """Replaces send_mail with one that records instead of talking SMTP."""
    sent: list[dict] = []

    async def _fake_send_mail(to, subject, text, html=None):
        sent.append({"to": to, "subject": subject, "text": text, "html": html})
        return True, ""

    monkeypatch.setattr(gw, "send_mail", _fake_send_mail)
    return sent


@pytest.fixture
def frozen_routes(client, monkeypatch):
    """Pin the routing table for the length of a test, and put it back after.

    These tests answer routing themselves (resolve_targets is faked) and some
    pretend to be another box. A routes refresh the process starts in the
    background -- a cooldown zeroes the table's age, and the preload loop is
    always running -- would rebuild the table from the box they pretend to be
    and leave it behind for the next file. A stub model_routes starts none."""
    def stop_refresh() -> None:
        task = gw._routes_refresh_task
        if task is not None and not task.done():
            task.cancel()

    # One begun before this test (the loops never stop) must not land during it
    # or after it either: it runs on the TestClient's loop, so cancel it there.
    client.portal.call(stop_refresh)
    snapshot = dict(gw._routes_cache)

    async def _frozen(force: bool = False):
        return gw._routes_cache["map"]
    monkeypatch.setattr(gw, "model_routes", _frozen)
    yield
    client.portal.call(stop_refresh)
    gw._routes_cache.clear()
    gw._routes_cache.update(snapshot)


@pytest.fixture
def ai_max(client, monkeypatch, frozen_routes):
    """This process as apu-box-1: Flash-Next in two slots and resident, the shipped
    spec (reserve 1, strict), the engine a fake, routing pinned to the local
    box."""
    monkeypatch.setattr(gw, "HOST_NAME", "apu-box-1")
    flash, other = "qwen3.8-flash-next", "gemma4-31b-qat"
    monkeypatch.setattr(gw, "load_models", lambda: [
        {"id": flash, "enabled": True, "parallel": 2, "aliases": ["flash"]},
        {"id": other, "enabled": True, "parallel": 1}])

    async def _running():
        return {flash}

    async def _resolve(model, **kw):
        return [("", model)]
    monkeypatch.setattr(gw, "upstream_running_ids", _running)
    monkeypatch.setattr(gw, "resolve_targets", _resolve)
    monkeypatch.setattr(gw, "load_peers", lambda: [])
    # Cooldowns are process-wide: start clean (a test that asserts "nobody was
    # cooled" must not be answered by an earlier test's), and put back what
    # was there so nothing leaks into the next file.
    saved = (dict(gw._host_cooldown), dict(gw._stall_streak))
    gw._host_cooldown.clear()
    gw._stall_streak.clear()
    gw._serving.clear()
    gw._serving_claims.clear()
    gw._inflight.clear()
    gw._inflight_bg.clear()
    yield
    gw._serving.clear()
    gw._serving_claims.clear()
    gw._inflight.clear()
    gw._inflight_bg.clear()
    gw._host_cooldown.clear()
    gw._host_cooldown.update(saved[0])
    gw._stall_streak.clear()
    gw._stall_streak.update(saved[1])
