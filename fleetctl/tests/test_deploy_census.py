"""Every box with a plan is a box CI deploys to.

gpu-laptop-4 joined on 2026-09-05 and gpu-laptop-5 on 2026-09-26, each with a
host.yml, a spec sheet and a place in the README -- and neither was in
deploy-gateway.sh. Nothing failed. `./deploy-gateway.sh all` went green
without them every half hour, and the two boxes simply stayed on the gateway
they were provisioned with.

This reads the checked-in script; it runs nothing and reaches no machine.

A plan marked `host.parked: true` is a box that has left (npu-box-1, 2026-10-24;
the seven machines still parked from the 2026-11-21 retirement) and whose plan is kept for its return
-- and the rule inverts for it: it must appear in no list at all.
"""
from __future__ import annotations

import re

import pytest

from fleetctl import hostfile

# The fleet name on the left is the key everything else uses. The deploy
# script's name on the right is the ssh alias it grew up with -- two strings
# on purpose (see `--host mac-desktop is not --host mac-desktop-1` in docs/fleetctl.md).
DEPLOY_NAME = {"mac-desktop-1": "mac-desktop"}

FAMILY_LIST = {"linux": "LINUX", "darwin": "MAC", "windows": "WIN"}

# Retired 2026-11-21, when the fleet was cut back to the boxes that stay on.
# Their plans are parked, not deleted: the directories hold the history of how
# each one was built, and a parked plan is how one comes back. (gpu-laptop-1, gpu-laptop-6
# and apu-tablet-2 were on this list too; they were decommissioned 2026-12-02 and
# their plans were deleted, so they are no longer a parked plan to check.)
#
# autobot is the one that is here for a different reason: it joined on
# 2026-12-10 and left on 2026-12-19, when user took it for his own Fedora
# development workstation. Its plan is parked the same way.
#
# cpu-box-1 is the third kind: it was in the always-on core until 2026-12-20,
# when its services were re-homed (website to server-1, standbys and the
# research service to hub, Lobster to apu-box-1) and the box was cleared for a
# Windows install. Its plan is parked the same way.
RETIRED = ("gpu-laptop-2", "mac-laptop-1", "apu-tablet-1",
           "gpu-laptop-3", "gpu-desktop-2", "gpu-laptop-4", "mac-laptop-2", "autobot", "cpu-box-1")


@pytest.fixture(scope="module")
def script(repo) -> str:
    path = repo / "deploy-gateway.sh"
    if not path.is_file():
        pytest.skip("no deploy-gateway.sh in this checkout")
    return path.read_text(encoding="utf-8")


def _list(script: str, name: str) -> list[str]:
    m = re.search(rf'^{name}="([^"]*)"', script, re.M)
    assert m, f"no {name}= line in deploy-gateway.sh"
    return m.group(1).split()


def _plans(repo) -> dict[str, dict]:
    out = {}
    for path in sorted((repo / "hosts").glob("*/host.yml")):
        out[path.parent.name] = hostfile.load(path)
    if not out:
        pytest.skip("no host plans in this checkout")
    return out


def _parked(plan: dict) -> bool:
    """`host.parked: true` -- a plan kept for a box that is nowhere right now.

    npu-box-1 is the case (2026-10-24): the npu-box-1 left BLACKBOX and its plan is
    kept, address commented out, for the node it is next hooked up through.
    Such a plan must NOT be in a deploy list -- the script would resolve the
    bare name to nothing and report a phantom box offline every half hour,
    or worse, deploy to the address of whatever machine inherited it.
    `fleetctl peers` skips it for the same reason (peers.desired()).

    The boxes retired on 2026-11-21 that were not decommissioned since are parked the same way, and for them
    the cost of staying listed was measured rather than feared: a probe of up
    to 90 s per box, every half hour, to learn that a machine that had been
    switched off for good was still off.
    """
    return bool((plan.get("host") or {}).get("parked"))


class TestEveryPlannedBoxIsDeployedTo:
    def test_each_one_is_in_the_list_for_its_own_os(self, repo, script):
        missing = []
        for name, plan in _plans(repo).items():
            if _parked(plan):
                continue
            family = (plan.get("platform") or {}).get("os")
            wanted = DEPLOY_NAME.get(name, name)
            if wanted not in _list(script, FAMILY_LIST[family]):
                missing.append(f"{name} ({family}) is not in {FAMILY_LIST[family]}")
        assert missing == []

    def test_a_parked_plan_with_no_address_is_in_no_list(self, repo, script):
        listed = {h for fam in FAMILY_LIST.values() for h in _list(script, fam)}
        parked = {DEPLOY_NAME.get(n, n) for n, p in _plans(repo).items() if _parked(p)}
        assert parked & listed == set(), (
            "a parked plan (host.parked) has no box to deploy to: "
            f"{sorted(parked & listed)}")
        # And the one parked today is the one this rule was written for.
        if "npu-box-1" in _plans(repo):
            assert "npu-box-1" in parked

    def test_nothing_is_deployed_to_that_has_no_plan(self, repo, script):
        planned = {DEPLOY_NAME.get(n, n) for n in _plans(repo)}
        listed = {h for fam in FAMILY_LIST.values() for h in _list(script, fam)}
        assert listed - planned == set()

    @pytest.mark.parametrize("name", ["gpu-laptop-5", "blackbox"])
    def test_a_fleetctl_provisioned_box_is_reached_by_the_address_in_its_plan(
            self, repo, script, name):
        """By 100.x, never by name: the default case in ssh_target() hands
        back the bare name, which resolves only through whatever ssh config
        the runner happens to have. (gpu-laptop-4 was the other half of this
        pair until it was retired on 2026-11-21; autobot, an Ubuntu box
        provisioned the same way, joined on 2026-12-10 and left on
        2026-12-19, and is checked as a retired box below.)"""
        plans = _plans(repo)
        if name not in plans:
            pytest.skip(f"no hosts/{name}/host.yml in this checkout")
        ip = plans[name]["network"]["tailnet_ip"]
        assert re.search(rf'^\s*{re.escape(name)}\)\s+echo "user@{re.escape(ip)}" ;;',
                         script, re.M)


class TestTheDecommissionedBoxesAreGoneFromEveryList:
    """2026-12-02: gpu-laptop-1 (sold), gpu-laptop-6 and apu-tablet-2 (given away) left for
    good and their plans were deleted, so the parked-plan checks below cannot
    see them. They are held to the same rule by name. So is server-1 from
    2026-12-25, when `server-2` took over every role and its plan."""

    NAMES = ("gpu-laptop-1", "gpu-laptop-6", "apu-tablet-2", "server-1")

    def test_none_is_in_a_deploy_list_or_ssh_target(self, script):
        listed = {h for fam in FAMILY_LIST.values() for h in _list(script, fam)}
        listed |= set(_list(script, "KEY_PENDING"))
        assert sorted(set(self.NAMES) & listed) == []
        body = script[script.index("ssh_target() {"):]
        body = body[:body.index("\n}\n")]
        left = [n for n in self.NAMES if re.search(rf"^\s*{n}\)", body, re.M)]
        assert left == []


class TestTheRetiredBoxesAreGoneFromEveryList:
    """2026-11-21: ten machines left the fleet. A retirement that misses one
    list is the bug this file exists for, run in reverse: the box is gone and
    something still asks for it every half hour."""

    def _retired_here(self, repo):
        plans = _plans(repo)
        here = [n for n in RETIRED if n in plans]
        if not here:
            pytest.skip("none of the retired plans are in this checkout")
        return plans, here

    def test_each_retired_plan_is_parked(self, repo):
        plans, here = self._retired_here(repo)
        assert [n for n in here if not _parked(plans[n])] == []

    def test_none_is_in_a_deploy_list_or_awaiting_a_key(self, repo, script):
        _, here = self._retired_here(repo)
        listed = {h for fam in FAMILY_LIST.values() for h in _list(script, fam)}
        listed |= set(_list(script, "KEY_PENDING"))
        assert sorted(set(here) & listed) == []

    def test_none_has_an_address_line_left_in_ssh_target(self, repo, script):
        """A case nobody can reach is how a stale address gets copied into
        the next box's line."""
        _, here = self._retired_here(repo)
        body = script[script.index("ssh_target() {"):]
        body = body[:body.index("\n}\n")]
        left = [n for n in here if re.search(rf"^\s*{re.escape(n)}\)", body, re.M)]
        assert left == []

    def test_push_sh_stages_to_none_of_them(self, repo):
        path = repo / "push.sh"
        if not path.is_file():
            pytest.skip("no push.sh in this checkout")
        _, here = self._retired_here(repo)
        text = path.read_text(encoding="utf-8")
        cases = text[text.index('case "$HOST" in'):text.index("esac")]
        left = [n for n in here if re.search(rf"^\s*{re.escape(n)}\)", cases, re.M)]
        assert left == []

    def test_the_boxes_that_stay_are_still_deployed_to(self, script):
        """The other half: retiring ten must not have cost the core one."""
        listed = {h for fam in FAMILY_LIST.values() for h in _list(script, fam)}
        assert {"hub", "apu-box-1", "server-2", "mini-pc-1",
                "mac-desktop", "blackbox", "gpu-desktop-1", "gpu-laptop-5"} <= listed


class TestAwaitingKeyIsAboutOnboardingOnly:
    def test_only_a_listed_box_can_be_pending(self, script):
        pending = _list(script, "KEY_PENDING")
        deployed = {h for fam in FAMILY_LIST.values() for h in _list(script, fam)}
        assert set(pending) <= deployed

    def test_the_pending_branch_comes_before_the_failing_one_and_never_fails(
            self, script):
        """A box in KEY_PENDING that refuses the key goes to `pend`, which is
        reported and does not reach `bad`. Every other box still fails."""
        first = script.index('"__AUTHFAIL__" && " $KEY_PENDING "')
        second = script.index(
            'if [[ "$state" == "__AUTHFAIL__" || "$state" == "__HOSTKEY__" ]]; then')
        assert first < second
        branch = script[first:script.index("fi", first)]
        assert 'pend+=("$h"); continue' in branch
        assert "bad+=" not in branch
        assert 'bad+=("$h"); continue' in script[second:second + 3000]

    def test_a_changed_host_key_is_never_mistaken_for_a_missing_key(self, script):
        """Both used to be __AUTHFAIL__. A pending box whose IDENTITY had
        changed -- a reinstall, another machine on the old address -- would
        have been "awaiting key" every half hour, green, for ever."""
        probe = script[script.index("probe_read() {"):]
        probe = probe[:probe.index("\n}\n")]
        hostkey = probe.index('"host key verification failed"')
        denied = probe.index('"permission denied|too many authentication failures"')
        assert hostkey < denied
        assert "echo __HOSTKEY__" in probe[hostkey:denied]
        assert "host key" not in probe[denied:]
        # ...and the pending branch is about the one state only.
        first = script.index('"__AUTHFAIL__" && " $KEY_PENDING "')
        line = script[script.rindex("\n", 0, first):script.index("\n", first)]
        assert "__HOSTKEY__" not in line

    def test_a_pending_box_is_named_in_the_summary(self, script):
        assert re.search(r'\$\{#pend\[@\]\} -gt 0 \]\] && echo "awaiting key:', script)


class TestAGatewayItsOwnerSwitchedOffIsLeftOff:
    """The keepalive means ending the gateway no longer keeps it off, so the
    way to have a laptop to yourself is to disable the task. A deploy that
    answered that by running it would be the fleet overruling the person
    whose machine it is."""

    def test_the_probe_reports_it_before_anything_else_is_asked(self, script):
        m = re.search(r"WIN_PROBE_PS='(.*?)'\nWIN_PROBE_B64", script, re.S)
        assert m, "no WIN_PROBE_PS payload"
        payload = m.group(1)
        disabled = payload.index("__DISABLED__")
        assert "-not $task.Settings.Enabled" in payload[:disabled]
        assert disabled < payload.index("/health")
        # By the task's own state, not by a word in schtasks' output that a
        # localised Windows spells differently.
        assert "Get-ScheduledTask -TaskName llm-gateway" in payload

    def test_it_is_skipped_green_and_said(self, script):
        start = script.index('if [[ "$state" == "__DISABLED__" ]]; then')
        branch = script[start:script.index("\n  fi\n", start)]
        assert 'swoff+=("$h"); continue' in branch
        assert "bad+=" not in branch
        assert re.search(r'\$\{#swoff\[@\]\} -gt 0 \]\] && echo "switched off:', script)

    def test_it_is_decided_before_the_deploy_in_both_modes(self, script):
        """A push deploys to a box that is busy. It must not deploy to one
        that is switched off."""
        assert script.index('"__DISABLED__" ]]; then') < script.index('"__BUSY__" ]]; then')


class TestADeployCannotPutABoxBackIntoUse:
    """"Not in use" is the hub's peers.json `routed` flag, set from the
    dashboard. The deploy has no business near it."""

    def test_the_script_never_mentions_the_peer_list_or_the_flag(self, script):
        code = "\n".join(line for line in script.splitlines()
                         if not line.lstrip().startswith("#"))
        for word in ("peers.json", "/admin/api/peers", "fleet-config", "routed"):
            assert word not in code, word

    def test_the_windows_restart_touches_one_task_and_only_fleet_processes(
            self, script):
        m = re.search(r"WIN_RESTART_PS='(.*?)\nexit 1'", script, re.S)
        assert m, "no WIN_RESTART_PS payload"
        payload = m.group(1)
        tasks = set(re.findall(r"/TN (\S+)", payload))
        assert tasks == {"llm-gateway"}
        # The only kill is of a uvicorn started out of the fleet's own
        # prefix. Matching on the name alone is how the gpu-laptop-2 box lost
        # every python.exe its owner had open.
        kills = [ln for ln in payload.splitlines() if "Stop-Process" in ln]
        assert len(kills) == 1
        assert 'CommandLine -match "uvicorn app:app"' in kills[0]
        assert 'CommandLine -match "llmstack"' in kills[0]
        for other in ("llama-swap", "llama-server", "ollama", "LM Studio", "taskkill"):
            assert other not in payload, other
