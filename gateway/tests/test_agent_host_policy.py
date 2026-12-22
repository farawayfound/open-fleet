"""Manual host routing (feat/manual-host-routing): a per-agent
prefer_hosts/exclude_hosts policy, live.

test_public_demo.py's TestAgentHostPolicy covers agent_host_policy() as a
pure function; test_public.py's TestAgentHostPolicyApi/
TestAgentHostPolicyMigration cover the PUT/GET round-trip and the schema
migration. This file is the third leg: does the box the /v1 proxy actually
asks change when an agent profile carries a policy, does GET
/admin/api/resolve's preview agree with it, and does the pre-existing
ctx_limit resort still have the final say over ctx-fit correctness.

No real network I/O: httpx.AsyncClient.send is monkeypatched at the class
level and resolve_targets()/load_peers()/peer_inference_key() are wired to a
fixed candidate list, per the house style in test_proxy_failover.py.

Run with: $SP/venv/bin/python -m pytest gateway/tests -q
"""
from __future__ import annotations

import json

import httpx
import pytest

import app as gw

pytestmark = pytest.mark.asyncio

CHAT_OK_BODY = {
    "id": "chatcmpl-1", "object": "chat.completion", "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


@pytest.fixture(autouse=True)
def _isolate_routing():
    """Every test here pokes _routes_cache (ctx/cap) directly or via a wired
    resolve_targets(), so the next test -- in this file or elsewhere in the
    session, since _routes_cache is a module singleton -- must not see what
    one left behind."""
    snapshot = dict(gw._routes_cache)
    gw._inflight.clear()
    gw._host_cooldown.clear()
    yield
    gw._routes_cache.clear()
    gw._routes_cache.update(snapshot)
    gw._inflight.clear()
    gw._host_cooldown.clear()


def _peers(names):
    return [{"name": n, "url": "http://%s:8080" % n, "token": "t"} for n in names]


def _wire_targets(monkeypatch, targets, peer_names=None):
    """Point both the /v1 proxy's routing AND GET /admin/api/resolve's own
    resolve_targets() call at a fixed candidate list -- both read the same
    module-level name at call time, so one patch covers both surfaces."""
    async def _resolve(model, **kw):
        return targets

    async def _pik(cand):
        return "peer-key"

    monkeypatch.setattr(gw, "resolve_targets", _resolve)
    monkeypatch.setattr(gw, "load_peers",
                        lambda: _peers(peer_names or [t[0] for t in targets]))
    monkeypatch.setattr(gw, "peer_inference_key", _pik)


def _agent(key_id: int, *, prefer=None, exclude=None, ctx_limit=None) -> None:
    gw.db_exec(
        "INSERT INTO agents(key_id,enabled,name,allowed_models,force_model,"
        "param_overrides,prefer_hosts,exclude_hosts,ctx_limit,updated_at) "
        "VALUES (?,1,'','[]','','{}',?,?,?,?)",
        (key_id, json.dumps(prefer or []), json.dumps(exclude or []),
         ctx_limit, gw.now()),
    )


def _fake_send_recording(calls: list[str]):
    """200s on whichever host is asked, recording call order -- enough to
    prove which box was tried FIRST without needing a failover scenario."""
    async def fake_send(self, request, stream=False, **kw):
        calls.append(request.url.host)
        return httpx.Response(200, request=request, json=CHAT_OK_BODY)
    return fake_send


# ---------------------------------------------------------------------------
# the /v1 proxy: agent_host_policy actually changes which box is asked first
# ---------------------------------------------------------------------------

class TestV1ProxyAppliesAgentHostPolicy:
    def test_lands_on_the_preferred_unsaturated_box(self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("host-policy-live-1")
        _agent(int(meta["id"]), prefer=["p2"])

        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_recording(calls))
        r = client.post(
            "/v1/chat/completions", headers={"Authorization": "Bearer " + raw},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        assert calls[0] == "p2", \
            "the preferred host must be tried first when neither is saturated"

    def test_excluded_host_is_never_tried(self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("host-policy-live-2")
        _agent(int(meta["id"]), exclude=["p1"])

        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_recording(calls))
        r = client.post(
            "/v1/chat/completions", headers={"Authorization": "Bearer " + raw},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        assert calls == ["p2"], "an excluded host must never be tried at all"

    def test_ctx_limit_resort_still_dominates_agent_preference(
            self, client, monkeypatch):
        # p1 is preferred but proven too small for this key's promised
        # window; p2 is unpreferred but proven to hold the whole thing.
        # ctx-fit must win -- the exact ordering risk the inline comment on
        # the step-4 insertion point exists to guard.
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("host-policy-live-3")
        _agent(int(meta["id"]), prefer=["p1"], ctx_limit=8192)
        gw._routes_cache["ctx"] = {("p1", "m"): 2048, ("p2", "m"): 100000}

        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_recording(calls))
        r = client.post(
            "/v1/chat/completions", headers={"Authorization": "Bearer " + raw},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        assert calls[0] == "p2", \
            ("a box proven to hold the whole promised window beats a "
             "preferred box proven too small for it")


# ---------------------------------------------------------------------------
# exclude_hosts holds when the excluded box is the ONLY one serving the model
# ---------------------------------------------------------------------------
#
# 2026-12-10: the policy was applied only `if agent and len(targets) > 1`, so a
# key that excluded apu-box-1 and asked for the one model only apu-box-1 serves was
# sent to apu-box-1. exclude_hosts is a promise; prefer_hosts stays ordering only.

def _fake_send_peers(calls: list[str]):
    """_fake_send_recording, minus whatever else in the process happens to use
    httpx while a test runs (a background refresh talking to this box's own
    engine): only the boxes a test names are recorded, so `calls == []` means
    that none of THEM was asked."""
    inner = _fake_send_recording(calls)

    async def fake_send(self, request, stream=False, **kw):
        if request.url.host.startswith("p") and request.url.host[1:].isdigit():
            return await inner(self, request, stream=stream, **kw)
        return httpx.Response(200, request=request, json={})
    return fake_send


def _chat(client, raw, model="m", **extra):
    return client.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer " + raw},
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], **extra})


def _usage(kid):
    return gw.db_query(
        "SELECT status, host, model FROM usage WHERE key_id=?", (kid,))


class TestExcludeHostsHoldsForTheOnlyHost:
    def test_the_only_box_being_excluded_is_refused_and_never_asked(
            self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("sole-excluded-1")
        _agent(int(meta["id"]), exclude=["p1"])

        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))
        r = _chat(client, raw)

        assert calls == [], "an excluded box must not be asked, even when it is the only one"
        assert r.status_code == 403, r.text
        err = r.json()["error"]
        assert err["type"] == "permission_error"
        assert err["code"] == "host_excluded" and err["param"] == "model"
        assert "exclude_hosts" in err["message"]
        # a distinct refusal, not the "nothing serves this id" 404
        assert "no host in the fleet serves" not in err["message"]

    def test_the_refusal_cools_no_box_and_is_no_routing_failure(
            self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("sole-excluded-2")
        kid = int(meta["id"])
        _agent(kid, exclude=["p1"])
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

        assert _chat(client, raw).status_code == 403

        assert gw._host_cooldown == {} and not gw.host_cooling("p1")
        assert gw.stall_streak("p1") == 0
        assert not gw._inflight.get("p1")
        # no work was opened for it, and nothing is left standing
        assert [j for j in gw._active.values() if j.get("kind") == "inference"] == []
        # metered once, as the key's own policy answering (a 403), against no box
        rows = _usage(kid)
        assert [(x["status"], x["host"], x["model"]) for x in rows] == [(403, None, "m")]

    def test_a_streaming_request_is_refused_the_same_way(self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("sole-excluded-3")
        _agent(int(meta["id"]), exclude=["p1"])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, raw, stream=True)

        assert r.status_code == 403 and r.json()["error"]["code"] == "host_excluded"
        assert calls == []

    def test_this_boxs_own_engine_is_excluded_by_its_own_name(self, client, monkeypatch):
        # The local candidate is ("", id) and answers to HOST_NAME.
        _wire_targets(monkeypatch, [("", "m")])
        raw, meta = gw.mint_key("sole-excluded-4")
        _agent(int(meta["id"]), exclude=[gw.HOST_NAME.lower()])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, raw)

        assert r.status_code == 403 and r.json()["error"]["code"] == "host_excluded"
        assert calls == []

    def test_every_box_of_several_being_excluded_is_the_same_refusal(
            self, client, monkeypatch):
        # Before: 404 "no host in the fleet serves model", which blamed the model.
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("sole-excluded-5")
        _agent(int(meta["id"]), exclude=["p1", "p2"])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, raw)

        assert r.status_code == 403 and r.json()["error"]["code"] == "host_excluded"
        assert calls == []

    def test_the_refusal_comes_before_any_busy_fallback_is_weighed(
            self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("sole-excluded-6")
        _agent(int(meta["id"]), exclude=["p1"])
        asked: list[str] = []

        async def _bf(*a, **kw):
            asked.append("asked")
            return {"substitute": ""}
        monkeypatch.setattr(gw, "busy_fallback_decide", _bf)
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

        assert _chat(client, raw).status_code == 403
        assert asked == []

    def test_the_only_box_not_being_excluded_is_still_served(self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("sole-kept-1")
        _agent(int(meta["id"]), exclude=["some-other-box"])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, raw)

        assert r.status_code == 200, r.text
        assert calls == ["p1"]

    def test_prefer_hosts_never_turns_the_only_box_away(self, client, monkeypatch):
        # prefer_hosts is ordering, not a restriction: a list of one has no order.
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("sole-kept-2")
        _agent(int(meta["id"]), prefer=["p2"])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, raw)

        assert r.status_code == 200, r.text
        assert calls == ["p1"]

    def test_a_key_with_no_profile_is_untouched(self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, _meta = gw.mint_key("sole-kept-3")
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        assert _chat(client, raw).status_code == 200
        assert calls == ["p1"]

    def test_a_model_nothing_serves_is_still_the_404_it_was(self, client, monkeypatch):
        # The profile excludes apu-box-1, but there is nothing to exclude: that is
        # "no host serves it", and must not be told as a host-policy refusal.
        _wire_targets(monkeypatch, [])
        raw, meta = gw.mint_key("sole-kept-4")
        _agent(int(meta["id"]), exclude=["p1"])
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

        r = _chat(client, raw)

        assert r.status_code == 404
        assert "no host in the fleet serves model" in r.json()["error"]["message"]

    def test_another_box_that_is_not_excluded_keeps_the_request_alive(
            self, client, monkeypatch):
        # Another box that DOES serve the model and is not excluded keeps the
        # request alive: the excluded one is simply dropped from the walk.
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("sole-kept-5")
        _agent(int(meta["id"]), exclude=["p1"])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        assert _chat(client, raw).status_code == 200
        assert calls == ["p2"]


class TestResolveSaysWhyThereIsNoTarget:
    def test_the_only_box_being_excluded_is_no_target_and_says_why(
            self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("resolve-sole-1")
        kid = int(meta["id"])
        _agent(kid, exclude=["p1"])

        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": "m", "agent": kid})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["targets"] == [] and body["served"] is False
        hp = body["host_policy"]
        assert hp["refused"] is True and hp["status"] == 403
        assert hp["code"] == "host_excluded"
        assert hp["excluded"] == ["p1"] and hp["exclude_hosts"] == ["p1"]
        assert "p1" in hp["why"] and "exclude_hosts" in hp["why"]

    def test_the_view_and_the_proxy_give_the_same_verdict(
            self, client, monkeypatch, admin_headers):
        for n, (targets, exclude, refused) in enumerate([
                ([("p1", "m")], ["p1"], True),
                ([("p1", "m"), ("p2", "m")], ["p1", "p2"], True),
                ([("p1", "m"), ("p2", "m")], ["p1"], False),
                ([("p1", "m")], ["p9"], False),
                ([("p1", "m")], [], False)]):
            _wire_targets(monkeypatch, targets)
            raw, meta = gw.mint_key("resolve-same-%d" % n)
            kid = int(meta["id"])
            _agent(kid, exclude=exclude)
            monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

            live = _chat(client, raw)
            view = client.get("/admin/api/resolve", headers=admin_headers,
                              params={"model": "m", "agent": kid}).json()

            assert (live.status_code == 403) is refused, (targets, exclude, live.text)
            assert view["host_policy"]["refused"] is refused, (targets, exclude)
            assert (view["targets"] == []) is refused, (targets, exclude)

    def test_a_partly_excluded_list_names_what_was_dropped_and_is_not_refused(
            self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("resolve-sole-2")
        kid = int(meta["id"])
        _agent(kid, prefer=["p2"], exclude=["p1"])

        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": "m", "agent": kid}).json()

        assert [t["host"] for t in body["targets"]] == ["p2"]
        hp = body["host_policy"]
        assert hp["refused"] is False and hp["excluded"] == ["p1"]
        assert hp["prefer_hosts"] == ["p2"] and hp["code"] == "" and hp["why"] == ""

    def test_no_agent_is_an_empty_policy(self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m")])

        body = client.get("/admin/api/resolve", headers=admin_headers,
                          params={"model": "m"}).json()

        assert [t["host"] for t in body["targets"]] == ["p1"]
        hp = body["host_policy"]
        assert hp["refused"] is False and hp["excluded"] == []
        assert hp["prefer_hosts"] == [] and hp["exclude_hosts"] == []


class TestAHostListThatIsNotAListOfNames:
    """The columns are written by clean_host_list (a list of lower-case
    strings), so a corrupt one is unreachable through the API -- but with the
    policy applied to a list of ONE box the reader is on every request's path,
    and a value that is not a list of names must read as no policy, never a
    500 (`set(5)` and an unhashable item both raise TypeError)."""

    @staticmethod
    def _raw_agent(key_id: int, *, exclude: str = "[]", prefer: str = "[]") -> None:
        gw.db_exec(
            "INSERT INTO agents(key_id,enabled,name,allowed_models,force_model,"
            "param_overrides,prefer_hosts,exclude_hosts,updated_at) "
            "VALUES (?,1,'','[]','','{}',?,?,?)",
            (key_id, prefer, exclude, gw.now()))

    @pytest.mark.parametrize("raw", [
        "5", '[["p1"]]', '{"p1": 1}', '"p1"', "null", "not json", "", "[1, null, true]"])
    def test_a_corrupt_exclude_column_is_no_exclusion_and_no_500(
            self, client, monkeypatch, raw):
        _wire_targets(monkeypatch, [("p1", "m")])
        mint, meta = gw.mint_key("corrupt-excl-%r" % (raw,))
        self._raw_agent(int(meta["id"]), exclude=raw)
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, mint)

        assert r.status_code == 200, r.text
        assert calls == ["p1"]

    @pytest.mark.parametrize("raw", ["5", '[["p1"]]', '{"p1": 1}'])
    def test_a_corrupt_prefer_column_is_no_preference_and_no_500(
            self, client, monkeypatch, raw):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        mint, meta = gw.mint_key("corrupt-pref-%r" % (raw,))
        self._raw_agent(int(meta["id"]), prefer=raw)
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

        assert _chat(client, mint).status_code == 200

    def test_the_resolve_view_survives_one_too(self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m")])
        _mint, meta = gw.mint_key("corrupt-resolve")
        self._raw_agent(int(meta["id"]), exclude="5")

        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": "m", "agent": int(meta["id"])})

        assert r.status_code == 200, r.text
        body = r.json()
        assert [t["host"] for t in body["targets"]] == ["p1"]
        assert body["host_policy"]["refused"] is False
        assert body["host_policy"]["exclude_hosts"] == []

    def test_the_reader_keeps_only_names_lower_cased(self):
        read = gw._agent_host_policy_lists
        assert read({"prefer_hosts": '["mac-desktop", " mini-pc-1 ", 3, null, ""]',
                     "exclude_hosts": '["apu-box-1", ["x"], {"a": 1}]'}) \
            == (["mac-desktop", "mini-pc-1"], ["apu-box-1"])
        assert read({"prefer_hosts": "5", "exclude_hosts": '{"p1": 1}'}) == ([], [])
        assert read(None) == ([], [])

    def test_a_hand_written_upper_case_name_still_excludes_the_box(
            self, client, monkeypatch):
        # Every comparison against these lists is on the lower-cased box name,
        # and the API lower-cases what it stores: a row written some other way
        # must not turn an exclusion into nothing.
        _wire_targets(monkeypatch, [("p1", "m")])
        mint, meta = gw.mint_key("upper-excl")
        self._raw_agent(int(meta["id"]), exclude='["P1"]')
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, mint)

        assert r.status_code == 403 and r.json()["error"]["code"] == "host_excluded"
        assert calls == []


class TestTheRefusalNamesWhatIsTrue:
    def test_it_says_currently_the_boxes_that_are_down_are_not_in_the_table(
            self, client, monkeypatch):
        # model_routes drops an unreachable peer, so "every box that serves it"
        # is "every box that serves it right now". A key that excludes the one
        # box that is up is told that, not that nothing else exists.
        _wire_targets(monkeypatch, [("p1", "m")])
        mint, meta = gw.mint_key("msg-now")
        _agent(int(meta["id"]), exclude=["p1"])
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

        msg = _chat(client, mint).json()["error"]["message"]

        assert "currently serves model 'm'" in msg
        assert "p1" not in msg                  # still names no box

    def test_a_stand_in_the_hub_picked_is_named_as_the_stand_in(
            self, client, monkeypatch, admin_headers):
        # pick_fallback swaps the catalogue row BEFORE routing, so it is the
        # stand-in's boxes that the policy excluded; naming only the model the
        # caller asked for said the wrong model had no box.
        _wire_targets(monkeypatch, [("p1", "alt")])
        monkeypatch.setattr(gw, "_catalogue_row_for", lambda m: {"public_id": m})

        async def swap(*a, **kw):
            return {"public_id": "alt"}
        monkeypatch.setattr(gw, "pick_fallback", swap)
        mint, meta = gw.mint_key("msg-standin")
        kid = int(meta["id"])
        _agent(kid, exclude=["p1"])
        calls: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers(calls))

        r = _chat(client, mint, model="asked")

        assert r.status_code == 403 and r.json()["error"]["code"] == "host_excluded"
        msg = r.json()["error"]["message"]
        assert "'alt'" in msg and "'asked'" in msg and "stand-in" in msg, msg
        assert calls == []
        # the usage row is still what the caller asked for
        assert [(x["status"], x["model"]) for x in _usage(kid)] == [(403, "asked")]

    def test_a_request_that_was_not_swapped_names_only_its_own_model(
            self, client, monkeypatch):
        _wire_targets(monkeypatch, [("p1", "m")])
        mint, meta = gw.mint_key("msg-plain")
        _agent(int(meta["id"]), exclude=["p1"])
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_peers([]))

        msg = _chat(client, mint).json()["error"]["message"]

        assert "stand-in" not in msg


# ---------------------------------------------------------------------------
# GET /admin/api/resolve: the preview agrees with what the proxy just did
# ---------------------------------------------------------------------------

class TestResolvePreviewMatchesLiveRouting:
    def test_agent_param_reorders_the_preview_the_same_way(
            self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("host-policy-live-4")
        kid = int(meta["id"])
        _agent(kid, prefer=["p2"])

        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": "m", "agent": kid})
        assert r.status_code == 200, r.text
        assert r.json()["targets"][0]["host"] == "p2", \
            "the preview must apply the same policy the live proxy call used"

    def test_no_agent_param_is_unchanged_from_before(
            self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("host-policy-live-5")
        # This key HAS a real policy on file -- proving it is the missing
        # query param, not an absent profile, that keeps the order plain.
        _agent(int(meta["id"]), prefer=["p2"])

        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": "m"})
        assert r.status_code == 200, r.text
        hosts = [t["host"] for t in r.json()["targets"]]
        assert hosts == ["p1", "p2"], \
            "omitting agent= must leave resolve_targets()'s own order untouched"

    def test_disabled_or_nonexistent_agent_degrades_to_unmodified_order(
            self, client, monkeypatch, admin_headers):
        _wire_targets(monkeypatch, [("p1", "m"), ("p2", "m")])
        raw, meta = gw.mint_key("host-policy-live-6")
        kid = int(meta["id"])
        _agent(kid, prefer=["p2"])
        gw.db_exec("UPDATE agents SET enabled=0 WHERE key_id=?", (kid,))

        r = client.get("/admin/api/resolve", headers=admin_headers,
                       params={"model": "m", "agent": kid})
        assert r.status_code == 200, r.text
        assert [t["host"] for t in r.json()["targets"]] == ["p1", "p2"], \
            "a disabled profile must never error the preview -- just degrade"

        # A key_id naming no agent row at all behaves the same way.
        r2 = client.get("/admin/api/resolve", headers=admin_headers,
                        params={"model": "m", "agent": 9_999_999})
        assert r2.status_code == 200, r2.text
        assert [t["host"] for t in r2.json()["targets"]] == ["p1", "p2"]


# ---------------------------------------------------------------------------
# key_id (C1/C2): round-trips from _job_open through _job_view, and the /v1
# proxy's real per-key inference call site stamps it -- the dashboard's
# manual-routing controls (C4/C5) gate on this being present and correct.
# ---------------------------------------------------------------------------

class TestJobViewKeyId:
    def test_inference_job_open_with_key_id_round_trips_through_job_view(self):
        rec = gw._job_open("inference", key_id=7, what="m")
        try:
            assert gw._job_view(rec)["key_id"] == 7
        finally:
            gw._job_close(rec)

    def test_a_job_opened_without_key_id_serializes_as_null_not_a_keyerror(self):
        # team/demo/native/download/batch jobs never set key_id.
        rec = gw._job_open("team", what="team:x")
        try:
            assert gw._job_view(rec)["key_id"] is None
        finally:
            gw._job_close(rec)

    def test_the_v1_proxy_stamps_key_id_on_its_job(self, client, monkeypatch):
        # C1: openai_proxy's per-key job_open -- the ONE real fleet-routed
        # per-key inference call site (the native-proxy job_open is never
        # fleet-routed and is deliberately left unchanged; team/demo carry no
        # real per-key id at all) -- passes key_id=int(key['id']).
        _wire_targets(monkeypatch, [("p1", "m")])
        raw, meta = gw.mint_key("job-key-id-test")
        kid = int(meta["id"])

        seen: dict = {}
        orig_job_open = gw._job_open

        def _spy(kind, **kw):
            if kind == "inference":
                seen["key_id"] = kw.get("key_id")
            return orig_job_open(kind, **kw)

        monkeypatch.setattr(gw, "_job_open", _spy)
        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send_recording([]))
        r = client.post(
            "/v1/chat/completions", headers={"Authorization": "Bearer " + raw},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        assert seen.get("key_id") == kid
