"""The window an Ollama box really serves, and one window for every caller.

Two faults on the small Ollama boxes, one cause: the hub believed what a box
COULD hold, not what it would SERVE.

  Item 10 -- advertised context. The gateway sized each tag from its KV
  geometry and the box's memory and advertised 102400 / 202752 / 262144 tokens
  of the 9B on mac-desktop-1 / mini-pc-1 / cpu-box-1, which serve 32768 (a num_ctx baked
  into the tag's manifest), 16384 (OLLAMA_CONTEXT_LENGTH) and, to a /v1 request,
  4096 (cpu-box-1's tags pin nothing; see the specs). A prompt
  that "fit" was sent there, refused with HTTP 400, turned into 413 and cooled
  the box for 60 s (136 times on mac-desktop-1). Now a tag's advertised window is
  capped at what the box states: the manifest's `num_ctx` (/api/show
  `parameters`), else what a loaded runner reports (/api/ps `context_length`),
  else nothing is invented and the estimate stands. Everything downstream (the
  scorer's context check, /admin/api/resolve, the public catalogue's window,
  the busy_fallbacks fit check) reads the one number.

  Item 11 -- the native API's num_ctx. Ollama restarts the runner whenever a
  request's window differs from the loaded one; callers stating 10240, 15360
  and nothing alternated on mac-desktop-1 for 521 runner starts in 30 days. A native
  chat/generate call that states a window SMALLER than its manifest's is raised
  to the manifest's, and the halving retry does not go below it. A larger one
  is left alone; no baked window known, no change.

Run with: cd gateway && python -m pytest tests/test_ollama_ctx_truth.py -q
"""
from __future__ import annotations

import json
import time
import types

import httpx
import pytest

import app as gw

pytestmark = pytest.mark.asyncio

TAG = "hf.co/empero-ai/Qwen3.8-9B-Distill-GGUF:Q4_K_M"
CANON = "qwen3.8-9b-distill"
OTHER = "gemma4:12b-it-qat"
GEOM = {"qwen3.block_count": 32, "qwen3.attention.head_count_kv": 8,
        "qwen3.attention.head_count": 32, "qwen3.embedding_length": 4096,
        "qwen3.context_length": 262144}
MANIFEST = 'num_ctx                        32768\nstop                           "<|im_end|>"'


def tag_row(name: str = TAG, size: int = 6_600_000_000) -> dict:
    return {"model": name, "name": name, "size": size,
            "modified_at": "2026-12-01T10:00:00Z",
            "details": {"parameter_size": "9.2B", "quantization_level": "Q4_K_M",
                        "family": "qwen3"}}


class Ollama:
    """A fake Ollama: a catalogue on /api/tags, each tag's /api/show answer,
    and /api/ps (what is loaded and with what window)."""

    def __init__(self, tags=None, show=None, ps=None, ps_status=200, ps_raises=False):
        self.tags = tags if tags is not None else [tag_row()]
        self.show = show if show is not None else {TAG: {"model_info": GEOM}}
        self.ps = ps if ps is not None else {"models": []}
        self.ps_status, self.ps_raises = ps_status, ps_raises
        self.calls: list[str] = []

    async def get(self, path, **kw):
        self.calls.append("GET " + path)
        req = httpx.Request("GET", "http://x" + path)
        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.tags}, request=req)
        if path == "/api/ps":
            if self.ps_raises:
                raise httpx.ConnectError("ps is down")
            return httpx.Response(self.ps_status, json=self.ps, request=req)
        if path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": t["model"]} for t in self.tags]}, request=req)
        return httpx.Response(404, request=req)

    async def post(self, path, json=None, **kw):
        self.calls.append("POST " + path)
        req = httpx.Request("POST", "http://x" + path)
        if path == "/api/show":
            body = self.show.get((json or {}).get("model"))
            if body is None:
                return httpx.Response(404, request=req)
            return httpx.Response(200, json=body, request=req)
        return httpx.Response(404, request=req)


@pytest.fixture(autouse=True)
def _caches(client, monkeypatch):
    """The upstream caches are module-global; start clean, leave them as found.
    The box is an Ollama one with 64 GiB and no GPU, so the estimate is the
    architecture's (262144), whatever machine runs the suite."""
    names = ("_upstream_tags_cache", "_upstream_ctx_cache", "_upstream_meta_cache",
             "_upstream_cache", "_running_cache")
    saved = {n: dict(getattr(gw, n)) for n in names}
    routes = dict(gw._routes_cache)
    gw._upstream_ctx_cache.clear()
    gw._upstream_ctx_cache.update(t=0.0, ctx={}, baked={})
    gw._upstream_meta_cache.clear()
    gw._upstream_meta_cache["meta"] = {}
    gw._upstream_cache.update(t=0.0, ids=set(), ctx={})
    gw._upstream_tags_cache.update(t=0.0, models=[])
    gw._running_cache.update(t=0.0, ids=set(), openai_only=False, leaving=set())
    monkeypatch.setattr(gw, "vram_total_bytes", lambda: 0)
    monkeypatch.setattr(gw.psutil, "virtual_memory",
                        lambda: types.SimpleNamespace(total=64 * gw.GIB))
    monkeypatch.setattr(gw.platform, "system", lambda: "Linux")
    yield
    for n, v in saved.items():
        getattr(gw, n).clear()
        getattr(gw, n).update(v)
    gw._routes_cache.clear()
    gw._routes_cache.update(routes)


async def refreshed(monkeypatch, ollama: Ollama) -> dict[str, int]:
    monkeypatch.setattr(gw, "client", ollama)
    await gw._refresh_upstream_ctx()
    return dict(gw._upstream_ctx_cache["ctx"])


def meta_cap(tag: str = TAG):
    return gw._upstream_meta_cache["meta"][tag].get("ctx_cap")


# ---------------------------------------------------------------------------
# reading what the box states
# ---------------------------------------------------------------------------

class TestReadingTheBoxsOwnNumbers:
    @pytest.mark.parametrize("params,want", [
        (MANIFEST, 32768),
        ("num_ctx 4096", 4096),
        ("num_ctx\t8192", 8192),
        ("  num_ctx   24576   ", 24576),
        ('stop "<|im_end|>"\nnum_ctx 16384\ntemperature 0.7', 16384),
        ("num_ctx 4096\nnum_ctx 8192", 8192),                  # the last one wins
        ("", 0), ("stop \"x\"", 0), ("temperature 0.7", 0),
        ("num_ctx", 0), ("num_ctx abc", 0), ("num_ctx 0", 0), ("num_ctx -5", 0),
        ("num_ctx_extra 5", 0), ("# num_ctx 4096", 0), ("max_num_ctx 4096", 0),
        ("num_ctx 4096 8192", 0),
    ])
    async def test_the_manifest_parameter(self, params, want):
        assert gw.ollama_baked_num_ctx({"parameters": params}) == want

    @pytest.mark.parametrize("show", [None, [], "num_ctx 4096", 4096, {}, {"parameters": None},
                                      {"parameters": 4096}, {"parameters": {"num_ctx": 4096}},
                                      {"model_info": {"num_ctx": 4096}}])
    async def test_an_answer_of_another_shape_states_nothing(self, show):
        assert gw.ollama_baked_num_ctx(show) == 0

    async def test_runner_windows(self):
        ps = {"models": [
            {"name": "a:latest", "model": "a:latest", "context_length": 16384},
            {"name": "b", "context_length": 8192},                  # only a name
            {"model": "c", "context_length": "24576"},              # a string number
            {"name": "d", "context_length": 0}, {"name": "e"},      # no window stated
            {"name": "f", "context_length": "lots"}, {"name": "g", "context_length": None},
            "junk", None, {"context_length": 4096}]}                # no name at all
        assert gw.ollama_runner_windows(ps) == {
            "a:latest": 16384, "b": 8192, "c": 24576}

    @pytest.mark.parametrize("ps", [None, [], {}, {"models": None}, {"models": "x"}, "x"])
    async def test_a_listing_of_another_shape_states_nothing(self, ps):
        assert gw.ollama_runner_windows(ps) == {}

    @pytest.mark.parametrize("baked,runner,want", [
        (32768, 0, (32768, "manifest")), (32768, 10240, (32768, "manifest")),
        (0, 16384, (16384, "runner")), (0, 0, (0, "")), (-1, -1, (0, ""))])
    async def test_the_manifest_comes_before_the_runner(self, baked, runner, want):
        assert gw.ollama_served_window(baked, runner) == want


# ---------------------------------------------------------------------------
# item 10: the advertised window
# ---------------------------------------------------------------------------

class TestTheAdvertisedWindow:
    async def test_without_any_statement_the_estimate_stands(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama())
        assert got[TAG] == 262144                     # what 64 GiB of KV would hold
        assert meta_cap() is None
        assert gw._upstream_ctx_cache["baked"] == {}

    async def test_the_manifest_window_caps_it(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"model_info": GEOM, "parameters": MANIFEST}}))
        assert got[TAG] == 32768
        assert meta_cap() == {"tokens": 32768, "from": "manifest", "estimate": 262144}
        assert gw._upstream_ctx_cache["baked"] == {TAG: 32768}

    async def test_a_loaded_runners_window_caps_a_tag_with_no_manifest_window(
            self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            ps={"models": [{"name": TAG, "model": TAG, "context_length": 16384}]}))
        assert got[TAG] == 16384
        assert meta_cap() == {"tokens": 16384, "from": "runner", "estimate": 262144}
        # a runner's window is what it was started with, not something the tag
        # promises: it is never the floor a native caller is held to
        assert gw._upstream_ctx_cache["baked"] == {}

    async def test_the_manifest_beats_the_runner(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"model_info": GEOM, "parameters": MANIFEST}},
            ps={"models": [{"name": TAG, "context_length": 10240}]}))
        assert got[TAG] == 32768 and meta_cap()["from"] == "manifest"

    async def test_a_window_above_the_estimate_never_raises_it(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"model_info": GEOM, "parameters": "num_ctx 1048576"}}))
        assert got[TAG] == 262144 and meta_cap() is None

    async def test_each_tag_is_judged_on_its_own(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            tags=[tag_row(), tag_row(OTHER, 8_800_000_000)],
            show={TAG: {"model_info": GEOM, "parameters": MANIFEST},
                  OTHER: {"model_info": GEOM}},
            ps={"models": [{"name": TAG, "context_length": 10240}]}))
        assert got[TAG] == 32768
        assert got[OTHER] == 262144 and meta_cap(OTHER) is None   # the other's runner is not loaded

    async def test_a_model_with_no_kv_geometry_is_capped_too(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"parameters": "num_ctx 16384"}}))
        assert got[TAG] == 16384
        assert meta_cap()["estimate"] == gw.AUTO_CTX_FALLBACK

    async def test_a_tag_whose_show_failed_keeps_its_estimate(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(show={}))
        assert got[TAG] == gw.AUTO_CTX_FALLBACK and meta_cap() is None

    @pytest.mark.parametrize("kind", ["status", "raises", "no_field", "empty"])
    async def test_an_unreadable_runner_listing_changes_nothing(self, monkeypatch, kind):
        fake = {"status": Ollama(ps_status=500,           # an error page that still carries a number
                                 ps={"models": [{"name": TAG, "context_length": 16384}]}),
                "raises": Ollama(ps_raises=True),
                "no_field": Ollama(ps={"models": [{"name": TAG, "model": TAG}]}),    # an older Ollama
                "empty": Ollama(ps={"models": []})}[kind]
        got = await refreshed(monkeypatch, fake)
        assert got[TAG] == 262144 and meta_cap() is None

    async def test_a_manifest_window_does_not_need_the_runner_listing(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"model_info": GEOM, "parameters": MANIFEST}}, ps_raises=True))
        assert got[TAG] == 32768

    async def test_the_runner_listing_is_read_once_per_pass(self, monkeypatch):
        fake = Ollama(tags=[tag_row(), tag_row(OTHER)],
                      show={TAG: {"model_info": GEOM}, OTHER: {"model_info": GEOM}})
        await refreshed(monkeypatch, fake)
        assert fake.calls.count("GET /api/ps") == 1

    async def test_an_empty_catalogue_asks_nothing_more(self, monkeypatch):
        fake = Ollama(tags=[])
        await refreshed(monkeypatch, fake)
        assert "GET /api/ps" not in fake.calls
        assert gw._upstream_ctx_cache["ctx"] == {}

    async def test_a_repinned_manifest_is_followed_on_the_next_pass(self, monkeypatch):
        fake = Ollama(show={TAG: {"model_info": GEOM, "parameters": MANIFEST}})
        assert (await refreshed(monkeypatch, fake))[TAG] == 32768
        fake.show[TAG] = {"model_info": GEOM}                       # `--undo`
        got = await refreshed(monkeypatch, fake)
        assert got[TAG] == 262144 and gw._upstream_ctx_cache["baked"] == {}

    async def test_a_box_that_is_down_keeps_the_windows_it_has_read(self, monkeypatch):
        fake = Ollama(show={TAG: {"model_info": GEOM, "parameters": MANIFEST}})
        await refreshed(monkeypatch, fake)
        down = Ollama(tags=[])
        monkeypatch.setattr(gw, "client", down)
        await gw._refresh_upstream_ctx()
        assert gw.upstream_baked_ctx(TAG) == 32768     # a restart blip must not lift the floor


class TestWhatTheBoxReportsToTheHub:
    @pytest.fixture(autouse=True)
    def _ollama_box(self, monkeypatch):
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        monkeypatch.setattr(gw, "load_models", lambda: [])
        monkeypatch.setattr(gw, "load_peers", lambda: [])
        yield

    async def _box(self, monkeypatch, **kw):
        fake = Ollama(show={TAG: {"model_info": GEOM, "parameters": MANIFEST}}, **kw)
        await refreshed(monkeypatch, fake)
        gw._upstream_tags_cache.update(t=0.0, models=[])
        return fake

    async def test_the_tag_and_the_fleets_name_for_it_carry_the_capped_window(
            self, monkeypatch):
        await self._box(monkeypatch)
        assert gw.SPELLING_TO_CANONICAL.get(TAG) == CANON       # the premise
        got = await gw.served_model_ctx()
        assert got[TAG] == 32768 and got[CANON] == 32768

    async def test_served_models_says_it(self, client, admin_headers, monkeypatch):
        await self._box(monkeypatch)
        r = client.get("/admin/api/served-models", headers=admin_headers)
        assert r.status_code == 200
        assert r.json()["ctx"][TAG] == 32768 and r.json()["ctx"][CANON] == 32768

    async def test_the_dashboards_catalogue_says_it(self, monkeypatch):
        await self._box(monkeypatch)
        out = await gw.upstream_catalogue()
        assert {m["id"]: m["ctx"] for m in out["models"]}[TAG] == 32768

    async def test_the_reason_is_in_the_models_metadata(self, monkeypatch):
        await self._box(monkeypatch)
        meta = await gw.served_model_meta()
        assert meta[TAG]["ctx_cap"] == {"tokens": 32768, "from": "manifest", "estimate": 262144}
        assert meta[CANON]["ctx_cap"]["tokens"] == 32768


class TestEveryConsumerSeesTheSameNumber:
    """The hub builds its table from what each box reports. Here the box IS the
    hub (an Ollama box with no peers), so the whole chain from the refresh to
    the readers runs for real."""

    @pytest.fixture(autouse=True)
    def _the_box(self, client, monkeypatch):
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        monkeypatch.setattr(gw, "load_models", lambda: [])
        monkeypatch.setattr(gw, "load_peers", lambda: [])
        fake = Ollama(show={TAG: {"model_info": GEOM, "parameters": MANIFEST}})
        monkeypatch.setattr(gw, "client", fake)
        yield

    async def _routes(self, monkeypatch):
        await gw._refresh_upstream_ctx()
        gw._upstream_cache.update(t=0.0)
        gw._routes_cache["t"] = 0.0
        await gw._refresh_routes()
        # A frozen table from here on: the readers below must not rebuild it.

        async def _frozen(force=False):
            return gw._routes_cache["map"]
        monkeypatch.setattr(gw, "model_routes", _frozen)

    async def test_the_routing_table_holds_the_capped_window(self, monkeypatch):
        await self._routes(monkeypatch)
        assert gw._routes_cache["ctx"][("", CANON)] == 32768
        assert gw.host_model_ctx("", CANON) == 32768
        assert gw.host_model_ctx("", TAG) == 32768

    async def test_the_scorer_demotes_it_for_a_prompt_it_cannot_hold(self, monkeypatch):
        await self._routes(monkeypatch)
        gw._routes_cache["ctx"][("bigbox", CANON)] = 131072
        gw._routes_cache["cap"][("bigbox", CANON)] = 1
        gw._routes_cache["meta"][("bigbox", CANON)] = {"fit": "cpu"}
        gw._routes_cache["meta"][("", CANON)] = {"fit": "cpu"}
        out = await gw._score_host_model_pairs(
            [("", CANON), ("bigbox", CANON)], role="primary", need_ctx=40000)
        assert out[0] == ("bigbox", CANON)             # 40000 > 32768, <= 131072
        assert ("", CANON) in out                      # demoted, not removed

    async def test_resolve_shows_it(self, client, admin_headers, monkeypatch):
        await self._routes(monkeypatch)
        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": CANON, "prompt_tokens": 1000, "gen_tokens": 100})
        assert r.status_code == 200, r.text
        targets = r.json()["targets"]
        assert targets and {t["ctx"] for t in targets} == {32768}      # the tag and the fleet's name

    async def test_the_public_catalogues_window_is_the_capped_one(self, monkeypatch):
        await self._routes(monkeypatch)
        gw._known_ctx_cache.update(t=0.0, map={}, written=None)
        row = {"public_id": CANON, "fleet_ids": json.dumps([CANON]), "ctx_max": 262144}
        got = gw.catalogue_ctx(row)
        assert got["hosts"] == {gw.HOST_NAME: 32768}
        assert got["best"] == 32768 and got["online"] == 32768

    async def test_the_busy_fallback_fit_check_refuses_a_prompt_it_cannot_hold(
            self, monkeypatch):
        await self._routes(monkeypatch)
        raw, meta = gw.mint_key("athena")
        row = gw.db_query("SELECT * FROM api_keys WHERE id=?", (int(meta["id"]),))[0]
        gw.set_public_settings({"busy_fallbacks": {"qwen3.8-flash-next": [CANON]}})

        async def decide(prompt_est):
            return await gw.busy_fallback_decide(
                row, None, "qwen3.8-flash-next", [("apu-box-1", "qwen3.8-flash-next")],
                prompt_est, 256, explain=True)
        small = (await decide(20000))["candidates"][0]["targets"][0]
        assert small["ctx"] == 32768 and small["fits"] is True
        big = (await decide(40000))["candidates"][0]
        assert big["targets"][0]["ctx"] == 32768 and big["targets"][0]["fits"] is False
        assert big["qualifies"] is False and "too small" in big["why"]


# ---------------------------------------------------------------------------
# item 11: the native API floor
# ---------------------------------------------------------------------------

def say(client, raw, verb="chat", options="absent", model=TAG, stream=False, **extra):
    body = {"model": model, "stream": stream,
            "messages": [{"role": "user", "content": "hi"}], **extra}
    if verb == "generate":
        body.pop("messages")
        body["prompt"] = "hi"
    if options != "absent":
        body["options"] = options
    return client.post("/api/" + verb, headers={"Authorization": "Bearer " + raw}, json=body)


def sent_to_ollama(monkeypatch, status_for=None):
    """Record every body the proxy sends the engine and answer 200 (or what
    `status_for(n)` says for the n-th send)."""
    seen: list[dict] = []

    async def fake_send(self, request, stream=False, **kw):
        seen.append(json.loads(request.content))
        status = status_for(len(seen)) if status_for else 200
        if status >= 400:
            return httpx.Response(status, request=request, json={
                "error": "cuda error: out of memory when allocating the kv cache"})
        return httpx.Response(200, request=request, json={
            "message": {"role": "assistant", "content": "ok"}, "response": "ok",
            "done": True, "prompt_eval_count": 3, "eval_count": 2})
    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)
    return seen


@pytest.fixture
def baked_32k(monkeypatch):
    """This box read its 9B's manifest: a window of 32768."""
    gw._upstream_ctx_cache["baked"] = {TAG: 32768}
    yield


class TestRaisingTheStatedWindow:
    @pytest.mark.parametrize("asked", [10240, 15360, 4096, 1, 32767])
    @pytest.mark.parametrize("verb", ["chat", "generate"])
    async def test_a_smaller_window_is_raised_to_the_manifests(
            self, client, monkeypatch, baked_32k, asked, verb):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        r = say(client, raw, verb, {"num_ctx": asked, "temperature": 0.2}, stream=False)
        assert r.status_code == 200, r.text
        assert seen[0]["options"] == {"num_ctx": 32768, "temperature": 0.2}
        assert seen[0]["model"] == TAG and seen[0]["stream"] is False

    async def test_a_streaming_call_is_raised_too(self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        assert say(client, raw, options={"num_ctx": 10240}, stream=True).status_code == 200
        assert seen[0]["options"]["num_ctx"] == 32768

    @pytest.mark.parametrize("asked", [32768, 32769, 40960, 262144])
    async def test_the_same_or_a_larger_window_is_left_alone(
            self, client, monkeypatch, baked_32k, asked):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": asked})
        assert seen[0]["options"] == {"num_ctx": asked}

    async def test_a_call_that_states_no_window_is_not_given_one(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw)
        say(client, raw, options={"temperature": 0.2})
        say(client, raw, options={})
        assert "options" not in seen[0]
        assert seen[1]["options"] == {"temperature": 0.2}
        assert seen[2]["options"] == {}

    @pytest.mark.parametrize("junk", [None, True, False, 0, -4096, "abc", "", [], {}, 1e400])
    async def test_a_window_that_is_not_a_real_number_is_left_alone(
            self, client, monkeypatch, baked_32k, junk):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        r = client.post("/api/chat", headers={"Authorization": "Bearer " + raw},
                        content=json.dumps({"model": TAG, "stream": False,
                                            "messages": [], "options": {"num_ctx": junk}},
                                           allow_nan=True))
        assert r.status_code == 200, r.text
        got = seen[0]["options"]["num_ctx"]
        assert got == junk or (junk == 1e400 and got == float("inf"))

    @pytest.mark.parametrize("asked,want", [("10240", 32768), (10240.0, 32768), (" 4096 ", 32768)])
    async def test_a_number_written_as_text_or_a_float_is_still_a_number(
            self, client, monkeypatch, baked_32k, asked, want):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": asked})
        assert seen[0]["options"]["num_ctx"] == want

    async def test_options_that_are_not_an_object_are_left_alone(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        for odd in ("big", 5, [1], None):
            say(client, raw, options=odd)
        assert [s["options"] for s in seen] == ["big", 5, [1], None]

    async def test_nothing_else_in_the_request_is_touched(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 10240, "seed": 7}, format="json",
            keep_alive="30m", think=False)
        assert seen[0] == {"model": TAG, "stream": False, "format": "json",
                           "keep_alive": "30m", "think": False,
                           "messages": [{"role": "user", "content": "hi"}],
                           "options": {"num_ctx": 32768, "seed": 7}}

    async def test_a_model_this_box_has_read_no_window_for_is_left_alone(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 10240}, model=OTHER)
        assert seen[0]["options"] == {"num_ctx": 10240}

    async def test_a_box_that_has_read_nothing_yet_changes_nothing(self, client, monkeypatch):
        gw._upstream_ctx_cache["baked"] = {}
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 10240})
        assert seen[0]["options"] == {"num_ctx": 10240}

    async def test_a_cache_without_the_field_changes_nothing(self, client, monkeypatch):
        monkeypatch.setattr(gw, "_upstream_ctx_cache", {"t": 0.0, "ctx": {}})
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 10240})
        assert seen[0]["options"] == {"num_ctx": 10240}

    @pytest.mark.parametrize("verb", ["embed", "embeddings"])
    async def test_embedding_calls_are_not_floored(
            self, client, monkeypatch, baked_32k, verb):
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        client.post("/api/" + verb, headers={"Authorization": "Bearer " + raw},
                    json={"model": TAG, "input": "x", "options": {"num_ctx": 2048}})
        assert seen[0]["options"] == {"num_ctx": 2048}

    async def test_the_fleets_name_for_the_model_is_floored_by_its_tags_window(
            self, client, monkeypatch, baked_32k):
        async def pairs():
            return {CANON: TAG}
        monkeypatch.setattr(gw, "upstream_alias_pairs", pairs)
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 15360}, model=CANON)
        assert seen[0]["model"] == TAG and seen[0]["options"]["num_ctx"] == 32768

    async def test_a_tag_spelled_without_its_tag_part_is_the_latest_one(
            self, client, monkeypatch):
        gw._upstream_ctx_cache["baked"] = {"llama3:latest": 8192}
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 2048}, model="llama3")
        assert seen[0]["options"]["num_ctx"] == 8192
        say(client, raw, options={"num_ctx": 2048}, model="llama3:8b")
        assert seen[1]["options"]["num_ctx"] == 2048

    async def test_the_boxes_first_read_is_started_by_the_call(
            self, client, monkeypatch, baked_32k):
        started: list[int] = []

        async def fake():
            started.append(1)
            return {}
        monkeypatch.setattr(gw, "upstream_model_ctx", fake)
        sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 10240})
        assert started == []                         # not an Ollama-fed box: asked nothing
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        say(client, raw, options={"num_ctx": 10240})
        assert started == [1]
        say(client, raw, "generate")
        assert started == [1, 1]

    async def test_a_second_caller_is_held_to_the_same_window_so_the_runner_stays(
            self, client, monkeypatch, baked_32k):
        """The point of it all: whoever asks, the window on the wire is one."""
        seen = sent_to_ollama(monkeypatch)
        raw, _ = gw.mint_key("careerops")
        for opts in ({"num_ctx": 10240}, {"num_ctx": 15360}, "absent", {"num_ctx": 32768},
                     {"num_ctx": 4096}):
            say(client, raw, options=opts)
        assert [s.get("options", {}).get("num_ctx") for s in seen] == [
            32768, 32768, None, 32768, 32768]


class TestTheRetryDoesNotGoBelowIt:
    @pytest.mark.parametrize("asked,retried_at", [
        (65536, 32768),       # half is the floor itself
        (98304, 49152),       # half stays above it
        (40960, 32768),       # half (20480) would be below it: held at the floor
        (36864, 32768),
    ])
    async def test_a_halved_retry_stops_at_the_manifests_window(
            self, client, monkeypatch, baked_32k, asked, retried_at):
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500 if n == 1 else 200)
        raw, _ = gw.mint_key("careerops")
        r = say(client, raw, options={"num_ctx": asked})
        assert r.status_code == 200, r.text
        assert [s["options"]["num_ctx"] for s in seen] == [asked, retried_at]
        row = gw.db_query("SELECT ctx FROM model_ctx WHERE model=?", (TAG,))
        assert row and row[0]["ctx"] == retried_at

    async def test_a_call_that_asked_for_the_window_has_nothing_smaller_to_try(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500)
        raw, _ = gw.mint_key("careerops")
        r = say(client, raw, options={"num_ctx": 32768})
        assert r.status_code == 500                  # the honest answer, once
        assert [s["options"]["num_ctx"] for s in seen] == [32768]
        assert not gw.db_query("SELECT * FROM model_ctx WHERE model=?", (TAG,))

    async def test_a_call_the_floor_raised_falls_back_to_its_own_window_when_the_manifests_does_not_fit(
            self, client, monkeypatch, baked_32k):
        """Review finding: the caller chose 10240 because more does not fit
        beside whatever else is loaded; the floor made it 32768, which ran out of
        memory, and with halving held at the floor there was nothing to retry:
        a call that used to succeed now returned the engine's error. The caller's
        own window is the one it said fits."""
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500 if n == 1 else 200)
        raw, _ = gw.mint_key("careerops")
        r = say(client, raw, options={"num_ctx": 10240, "temperature": 0.2})
        assert r.status_code == 200, r.text
        assert [s["options"]["num_ctx"] for s in seen] == [32768, 10240]
        assert seen[1]["options"]["temperature"] == 0.2
        row = gw.db_query("SELECT ctx FROM model_ctx WHERE model=?", (TAG,))
        assert row and row[0]["ctx"] == 10240

    async def test_and_when_its_own_window_fails_too_the_error_is_returned(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500)
        raw, _ = gw.mint_key("careerops")
        r = say(client, raw, options={"num_ctx": 10240})
        assert r.status_code == 500
        assert [s["options"]["num_ctx"] for s in seen] == [32768, 10240]    # one try at it, no more

    async def test_a_call_that_stated_none_has_no_window_of_its_own_to_fall_back_to(
            self, client, monkeypatch, baked_32k):
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500)
        raw, _ = gw.mint_key("careerops")
        r = say(client, raw)
        assert r.status_code == 500 and len(seen) == 1

    async def test_with_no_baked_window_the_retry_is_the_old_one(self, client, monkeypatch):
        gw._upstream_ctx_cache["baked"] = {}
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500 if n == 1 else 200)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 40960})
        assert [s["options"]["num_ctx"] for s in seen] == [40960, 20480]

    async def test_a_small_manifest_window_does_not_lift_the_retry_floor(
            self, client, monkeypatch):
        gw._upstream_ctx_cache["baked"] = {TAG: 2048}
        seen = sent_to_ollama(monkeypatch, status_for=lambda n: 500 if n == 1 else 200)
        raw, _ = gw.mint_key("careerops")
        say(client, raw, options={"num_ctx": 8192})
        assert [s["options"]["num_ctx"] for s in seen] == [8192, 4096]    # the old floor


# ---------------------------------------------------------------------------
# review findings: the box's default window, and a show that fails
# ---------------------------------------------------------------------------

class TestTheBoxsDefaultWindow:
    """Review finding: the cap came only from a manifest `num_ctx` or from a
    runner that happened to be loaded at the sweep. mini-pc-1 (OLLAMA_CONTEXT_LENGTH
    =16384, no manifest pin) and cpu-box-1 (4096) therefore advertised the estimate
    (177152) whenever the runner was idle -- the 400 and the 60 s ctx_too_long
    cooldown came back -- and a caller's smaller num_ctx on a loaded runner then
    LOWERED the advertisement below the box's real window. The spec sheet says
    what the box's own default is (the gateway cannot read the Ollama service's
    environment); it is the cap when the manifest says nothing, and the runner
    is only asked on a box that states none."""

    @pytest.mark.parametrize("host,want", [
        ("mini-pc-1", 16384), ("cpu-box-1", 4096), ("mac-desktop-1", 4096),
        ("server-1", 0), ("blackbox", 0), ("apu-box-1", 0), ("some-unlisted-box", 0)])
    async def test_the_shipped_defaults(self, host, want):
        assert gw.ollama_default_ctx(host) == want

    @pytest.mark.parametrize("raw", ["16384", 16384.5, True, None, [], {}, -5, 0, 10 ** 9])
    async def test_a_malformed_value_is_no_opinion(self, monkeypatch, tmp_path, raw):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({"x": {"ollama_default_ctx": raw}}))
        gw._specs_cache["specs"] = None
        want = 16384 if raw == "16384" else (16384 if raw == 16384.5 else 0)
        assert gw.ollama_default_ctx("x") == want

    async def test_specs_json_overrides_it_and_a_throwing_sheet_is_no_opinion(
            self, monkeypatch, tmp_path):
        monkeypatch.setattr(gw, "SPECS_PATH", tmp_path / "specs.json")
        (tmp_path / "specs.json").write_text(json.dumps({"mini-pc-1": {"ollama_default_ctx": 8192}}))
        gw._specs_cache["specs"] = None
        assert gw.ollama_default_ctx("mini-pc-1") == 8192

        def boom():
            raise RuntimeError("unreadable")
        monkeypatch.setattr(gw, "load_specs", boom)
        assert gw.ollama_default_ctx("mini-pc-1") == 0

    @pytest.mark.parametrize("baked,runner,default,want", [
        (32768, 10240, 16384, (32768, "manifest")),
        (0, 10240, 16384, (16384, "default")),
        (0, 0, 16384, (16384, "default")),
        (0, 10240, 0, (10240, "runner")),
        (0, 0, 0, (0, "")), (0, 0, -3, (0, ""))])
    async def test_the_order_is_manifest_default_runner(self, baked, runner, default, want):
        assert gw.ollama_served_window(baked, runner, default) == want

    async def test_an_idle_nucbox_advertises_its_real_window_not_the_estimate(
            self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "mini-pc-1")
        got = await refreshed(monkeypatch, Ollama())            # no manifest pin, nothing loaded
        assert got[TAG] == 16384
        assert meta_cap() == {"tokens": 16384, "from": "default", "estimate": 262144}
        assert gw._upstream_ctx_cache["baked"] == {}            # a default is never a floor

    async def test_a_callers_smaller_runner_window_does_not_lower_it(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "mini-pc-1")
        fake = Ollama()
        assert (await refreshed(monkeypatch, fake))[TAG] == 16384
        fake.ps = {"models": [{"name": TAG, "model": TAG, "context_length": 10240}]}
        assert (await refreshed(monkeypatch, fake))[TAG] == 16384        # loaded by a caller at 10240
        fake.ps = {"models": []}                                          # idle again
        assert (await refreshed(monkeypatch, fake))[TAG] == 16384        # no flapping

    async def test_a_manifest_window_beats_the_default(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "mac-desktop-1")
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"model_info": GEOM, "parameters": MANIFEST}}))
        assert got[TAG] == 32768 and meta_cap()["from"] == "manifest"
        got = await refreshed(monkeypatch, Ollama())               # the pin undone: Ollama's 4096
        assert got[TAG] == 4096 and meta_cap()["from"] == "default"

    async def test_a_default_above_the_estimate_never_raises_it(self, monkeypatch):
        monkeypatch.setattr(gw, "HOST_NAME", "mini-pc-1")
        got = await refreshed(monkeypatch, Ollama(
            show={TAG: {"parameters": ""}}))                       # no geometry: the 32768 fallback
        assert got[TAG] == 16384
        monkeypatch.setattr(gw, "ollama_default_ctx", lambda h: 1_000_000)
        got = await refreshed(monkeypatch, Ollama())
        assert got[TAG] == 262144 and meta_cap() is None

    async def test_a_box_that_states_no_default_is_judged_as_before(self, monkeypatch):
        got = await refreshed(monkeypatch, Ollama(
            ps={"models": [{"name": TAG, "context_length": 16384}]}))
        assert got[TAG] == 16384 and meta_cap()["from"] == "runner"

    async def test_the_reported_window_and_the_hubs_view_follow(self, monkeypatch):
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)         # an Ollama box, as the class above
        monkeypatch.setattr(gw, "load_models", lambda: [])
        monkeypatch.setattr(gw, "load_peers", lambda: [])
        monkeypatch.setattr(gw, "HOST_NAME", "mini-pc-1")
        await refreshed(monkeypatch, Ollama())
        assert (await gw.served_model_ctx())[TAG] == 16384


class TestTheCanonical27BTagOnNanobot:
    """cpu-box-1 serves qwen3.8-27b from a tag it builds itself
    (`ollama create qwen3.8-27b`, listed as qwen3.8-27b:latest). The window the
    hub is told is the Modelfile's `num_ctx`; a tag built without one is a 4096
    window (cpu-box-1's Ollama sets no OLLAMA_CONTEXT_LENGTH), under which career-
    ops' 6000-token prompts are refused -- so the pin is not optional."""

    LOCAL = "qwen3.8-27b:latest"
    CANON27 = "qwen3.8-27b"

    @pytest.fixture(autouse=True)
    def _nanobot(self, monkeypatch):
        monkeypatch.setattr(gw, "UPSTREAM_MODELS", True)
        monkeypatch.setattr(gw, "load_models", lambda: [])
        monkeypatch.setattr(gw, "load_peers", lambda: [])
        monkeypatch.setattr(gw, "HOST_NAME", "cpu-box-1")
        yield

    async def _box(self, monkeypatch, parameters: str | None):
        show = {"model_info": GEOM}
        if parameters is not None:
            show["parameters"] = parameters
        await refreshed(monkeypatch, Ollama(
            tags=[tag_row(self.LOCAL, 13_400_000_000)], show={self.LOCAL: show}))
        gw._upstream_tags_cache.update(t=0.0, models=[])

    async def test_a_modelfile_num_ctx_is_the_window_under_both_names(self, monkeypatch):
        await self._box(monkeypatch, "num_ctx                        24576")
        got = await gw.served_model_ctx()
        assert got[self.LOCAL] == 24576 and got[self.CANON27] == 24576
        meta = await gw.served_model_meta()
        assert meta[self.CANON27]["ctx_cap"]["from"] == "manifest"
        # and a native caller is held to it too (no runner restart loop)
        assert gw.upstream_baked_ctx(self.LOCAL) == 24576

    async def test_a_tag_built_without_one_is_nanobots_4096(self, monkeypatch):
        await self._box(monkeypatch, None)
        got = await gw.served_model_ctx()
        assert got[self.LOCAL] == 4096 and got[self.CANON27] == 4096
        assert (await gw.served_model_meta())[self.CANON27]["ctx_cap"]["from"] == "default"


class TestAShowThatFailsKeepsWhatWasRead:
    """Review finding: a pass in which /api/show failed for a tag (an 8 s
    timeout while a runner loads, a non-200, a malformed answer) replaced the
    cache wholesale, which lifted that tag's cap and its native floor for the
    next ten minutes: the hub again routed prompts the box cannot hold and a
    caller's smaller num_ctx was no longer raised (the runner restart loop)."""

    PINNED = {TAG: {"model_info": GEOM, "parameters": MANIFEST}}

    class Flaky(Ollama):
        def __init__(self, how, **kw):
            super().__init__(**kw)
            self.how = how

        async def post(self, path, json=None, **kw):
            if path == "/api/show" and self.how:
                if self.how == "raises":
                    raise httpx.ReadTimeout("slow")
                req = httpx.Request("POST", "http://x" + path)
                if self.how == "500":
                    return httpx.Response(500, request=req)
                if self.how == "list":
                    return httpx.Response(200, json=["not", "an", "object"], request=req)
                if self.how == "html":
                    return httpx.Response(200, content=b"<html>", request=req)
            return await super().post(path, json=json, **kw)

    @pytest.mark.parametrize("how", ["raises", "500", "list", "html"])
    async def test_the_cap_and_the_floor_survive_a_pass_whose_show_failed(
            self, monkeypatch, how):
        good = self.Flaky("", show=self.PINNED)
        assert (await refreshed(monkeypatch, good))[TAG] == 32768
        bad = self.Flaky(how, show=self.PINNED)
        got = await refreshed(monkeypatch, bad)
        assert got[TAG] == 32768                                   # still capped
        assert gw.upstream_baked_ctx(TAG) == 32768                 # and the floor holds

    async def test_a_show_that_succeeds_with_no_pin_still_drops_it(self, monkeypatch):
        """`pin-ollama-ctx.sh --undo`: the tag really pins nothing now."""
        await refreshed(monkeypatch, self.Flaky("", show=self.PINNED))
        got = await refreshed(monkeypatch, self.Flaky("", show={TAG: {"model_info": GEOM}}))
        assert got[TAG] == 262144 and gw.upstream_baked_ctx(TAG) == 0

    async def test_a_tag_never_read_has_nothing_to_carry(self, monkeypatch):
        got = await refreshed(monkeypatch, self.Flaky("500", show=self.PINNED))
        assert got[TAG] == gw.AUTO_CTX_FALLBACK and gw.upstream_baked_ctx(TAG) == 0

    @pytest.mark.parametrize("how", ["raises", "500", "list"])
    async def test_a_first_pass_whose_show_failed_is_read_again_in_a_minute_not_ten(
            self, monkeypatch, how):
        """After a restart nothing is carried, so the tag is served the box
        default until the next pass -- ten minutes, when the pin may be more."""
        monkeypatch.setattr(gw, "ollama_default_ctx", lambda h: 4096)
        gw._upstream_ctx_cache.update(t=0.0, ctx={}, baked={})
        got = await refreshed(monkeypatch, self.Flaky(how, show=self.PINNED))
        assert got[TAG] == 4096 and gw.upstream_baked_ctx(TAG) == 0     # fails safe
        age = time.time() - gw._upstream_ctx_cache["t"]
        assert gw.UPSTREAM_CTX_TTL - age <= gw.UPSTREAM_CTX_RETRY + 1, age
        # ... and the next look finds the manifest's own, larger window.
        gw._upstream_ctx_cache["t"] = time.time() - (gw.UPSTREAM_CTX_TTL - gw.UPSTREAM_CTX_RETRY)
        got = await refreshed(monkeypatch, self.Flaky("", show=self.PINNED))
        assert got[TAG] == 32768 and gw.upstream_baked_ctx(TAG) == 32768
        assert time.time() - gw._upstream_ctx_cache["t"] < 5          # a clean pass: the full TTL

    async def test_a_pass_whose_show_failed_but_had_a_value_to_carry_keeps_the_full_ttl(
            self, monkeypatch):
        await refreshed(monkeypatch, self.Flaky("", show=self.PINNED))
        await refreshed(monkeypatch, self.Flaky("raises", show=self.PINNED))
        assert gw.upstream_baked_ctx(TAG) == 32768
        assert time.time() - gw._upstream_ctx_cache["t"] < 5

    async def test_a_tag_that_left_the_catalogue_is_not_carried(self, monkeypatch):
        await refreshed(monkeypatch, self.Flaky("", show=self.PINNED))
        await refreshed(monkeypatch, self.Flaky("500", tags=[tag_row(OTHER)],
                                                show={OTHER: {"model_info": GEOM}}))
        assert gw.upstream_baked_ctx(TAG) == 0
