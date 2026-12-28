"""The net under the suite (_hermetic.py): no test may start sudo, systemctl,
nft, a reboot, an installed llmstack-* helper or a service/process killer for
real.

2026-12-10: a full run on server-1 executed `sudo -n systemctl restart
llama-swap.service` on the live box, twice. These tests pin what the guard
refuses, what it lets through (a test that runs `git` or a repo script against a
sandbox must not be broken by it), that it names the command and the test, and --
the part that matters -- that a test whose code swallowed the refusal still FAILS.

Run with: cd gateway && python -m pytest tests/test_hermetic_guard.py -q
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import _hermetic
from _hermetic import SpawnBlocked, forbidden

TESTS_DIR = Path(__file__).resolve().parent
REPO_HELPER = str(_hermetic.REPO_ROOT / "gateway" / "bin" / "llmstack-powercap")


class TestWhatIsRefused:
    @pytest.mark.parametrize("argv,word", [
        (["sudo", "-n", "true"], "sudo"),
        (["sudo", "-n", "/usr/bin/systemctl", "restart", "llama-swap.service"], "sudo"),
        (["/usr/bin/systemctl", "is-enabled", "llama-swap.service"], "systemctl"),
        (["systemctl", "show", "--no-pager", "--", "llm-gateway.service"], "systemctl"),
        (["nft", "list", "ruleset"], "nft"),
        (["reboot"], "reboot"),
        (["shutdown", "-r", "now"], "shutdown"),
        (["/sbin/poweroff"], "poweroff"),
        (["nsenter", "-t", "1", "-m", "--", "/usr/local/sbin/llmstack-gpuconf", "12"], "nsenter"),
        (["pkexec", "true"], "pkexec"),
        (["launchctl", "kickstart", "-k", "system/x"], "launchctl"),
        (["taskkill", "/F", "/T", "/PID", "123"], "taskkill"),
        (["C:\\Windows\\System32\\taskkill.exe", "/F"], "taskkill"),
        (["pkill", "-f", "llama-swap"], "pkill"),
        (["schtasks", "/End", "/TN", "llama-swap"], "schtasks"),
        (["schtasks", "/Run", "/TN", "llama-swap"], "schtasks"),
        (["/usr/local/sbin/llmstack-gpuconf", "12"], "llmstack-gpuconf"),
        (["llmstack-powercap", "apply"], "llmstack-powercap"),
        (["bash", "/usr/local/sbin/llmstack-gpuconf", "12"], "llmstack-gpuconf"),
    ])
    def test_a_denied_program_is_refused(self, argv, word):
        assert forbidden(argv) == word

    @pytest.mark.parametrize("argv,word", [
        # The reboot lever the dashboard pulls: a shell, then a sleep, then sudo.
        (["sh", "-c", "sleep 3; exec sudo -n /usr/bin/systemctl reboot"], "sudo"),
        (["bash", "-c", "echo hi && systemctl restart llm-gateway"], "systemctl"),
        (["bash", "-lc", "FOO=1 nohup sudo -n true"], "sudo"),
        (["env", "FOO=1", "sudo", "true"], "sudo"),
        (["timeout", "5", "systemctl", "stop", "x"], "systemctl"),
        (["nice", "-n", "5", "nft", "flush", "ruleset"], "nft"),
        (["cmd", "/c", "taskkill /F /IM llama-server.exe"], "taskkill"),
        (["powershell", "-Command", "Stop-Service x; shutdown /r /t 0"], "shutdown"),
    ])
    def test_it_looks_through_wrappers_and_shell_strings(self, argv, word):
        assert forbidden(argv) == word

    @pytest.mark.parametrize("command,word", [
        ("sudo -n true", "sudo"),
        ("sleep 3; exec sudo -n /usr/bin/systemctl reboot", "sudo"),
        ("systemctl restart llama-swap.service 2>&1", "systemctl"),
        ("(reboot)", "reboot"),
    ])
    def test_a_shell_string_is_read_command_by_command(self, command, word):
        assert forbidden(command, shell=True) == word

    @pytest.mark.parametrize("argv", [
        ["git", "commit", "-m", "fix sudo handling and systemctl restarts"],
        ["git", "-C", "/tmp/x", "init", "-q", "--bare", "-b", "main", "/tmp/x/sudo"],
        ["node", "check.mjs"],
        [sys.executable, "-c", "import subprocess; subprocess.run(['sudo','-n','true'])"],
        ["bash", "-n", "install.sh"],
        ["bash", "/some/test/fixture.sh"],
        ["schtasks", "/Query", "/TN", "llama-swap", "/XML"],
        ["journalctl", "-u", "llm-voice.service", "-n", "300", "--no-pager"],
        ["nvidia-smi", "--query-gpu=name", "--format=csv"],
        ["pgrep", "-f", "llama-swap"],
        ["dpkg-query", "-W", "-f=${Status}", "python3"],
        ["echo", "reboot"],
        ["whoami", "/user"],
        ["env", "FOO=1", "git", "status"],
        ["cmd", "/c", "echo hello"],
    ])
    def test_ordinary_commands_pass(self, argv):
        assert forbidden(argv) is None

    def test_the_helper_script_in_this_checkout_is_a_script_under_test(self):
        """test_powercap and test_review_fixes run it against a sandbox tree."""
        assert forbidden(["/bin/bash", REPO_HELPER, "status"]) is None
        assert forbidden([REPO_HELPER, "status"]) is None

    def test_a_helper_of_the_same_name_elsewhere_is_the_installed_one(self, tmp_path):
        elsewhere = tmp_path / "llmstack-powercap"
        assert forbidden(["/bin/bash", str(elsewhere), "apply"]) == "llmstack-powercap"

    def test_garbage_is_not_a_crash(self):
        assert forbidden(None) is None          # type: ignore[arg-type]
        assert forbidden([]) is None
        assert forbidden("") is None
        assert forbidden(["sh", "-c"]) is None
        assert forbidden("echo 'unterminated", shell=True) is None


class TestTheNetIsReallyInstalled:
    def test_popen_refuses_before_anything_starts(self, hermetic_guard):
        with hermetic_guard.expecting() as seen:
            with pytest.raises(SpawnBlocked):
                subprocess.Popen(["sudo", "-n", "true"])
        assert len(seen) == 1

    def test_run_check_output_and_call_all_go_through_it(self, hermetic_guard):
        with hermetic_guard.expecting() as seen:
            for fn in (subprocess.run, subprocess.check_output, subprocess.call,
                       subprocess.check_call):
                with pytest.raises(SpawnBlocked):
                    fn(["systemctl", "restart", "llama-swap.service"])
        assert len(seen) == 4

    def test_the_reboot_lever_is_refused(self, hermetic_guard):
        """api_reboot's own command, character for character."""
        with hermetic_guard.expecting() as seen:
            with pytest.raises(SpawnBlocked):
                subprocess.Popen(["sh", "-c", "sleep 3; exec sudo -n /usr/bin/systemctl reboot"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True)
        assert "sudo" in seen[0]

    def test_shell_true_is_read_too(self, hermetic_guard):
        with hermetic_guard.expecting():
            with pytest.raises(SpawnBlocked):
                subprocess.run("sudo -n systemctl restart llama-swap.service", shell=True)

    def test_os_system_and_popen_are_covered(self, hermetic_guard):
        with hermetic_guard.expecting() as seen:
            with pytest.raises(SpawnBlocked):
                os.system("systemctl restart llama-swap.service")
            with pytest.raises(SpawnBlocked):
                os.popen("sudo -n true")
        assert len(seen) == 2

    @pytest.mark.skipif(not hasattr(os, "execv"), reason="no exec on this platform")
    def test_exec_is_covered(self, hermetic_guard):
        with hermetic_guard.expecting():
            with pytest.raises(SpawnBlocked):
                os.execv("/usr/bin/sudo", ["sudo", "-n", "true"])

    def test_asyncio_subprocesses_are_covered_too(self, hermetic_guard):
        async def go():
            await asyncio.create_subprocess_exec("systemctl", "restart", "x")
        with hermetic_guard.expecting() as seen:
            with pytest.raises(SpawnBlocked):
                asyncio.run(go())
        assert len(seen) == 1

    def test_a_harmless_command_still_runs(self):
        p = subprocess.run([sys.executable, "-c", "print('sudo systemctl nft reboot')"],
                           capture_output=True, text=True, timeout=30)
        assert p.returncode == 0 and "systemctl" in p.stdout

    def test_it_is_still_installed_after_a_monkeypatch_round_trip(self, monkeypatch,
                                                                  hermetic_guard):
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
        monkeypatch.undo()
        with hermetic_guard.expecting():
            with pytest.raises(SpawnBlocked):
                subprocess.run(["sudo", "true"])


class TestWhatItSays:
    def test_the_message_names_the_test_the_command_and_the_way_out(self, hermetic_guard):
        with hermetic_guard.expecting() as seen:
            with pytest.raises(SpawnBlocked) as info:
                subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "restart",
                                "llama-swap.service"])
        msg = str(info.value)
        assert msg == seen[0]
        assert "hermetic suite" in msg
        assert "test_hermetic_guard.py" in msg                    # the test that did it
        assert "sudo -n /usr/bin/systemctl restart llama-swap.service" in msg
        assert "NOT run" in msg
        assert "fake it explicitly" in msg
        assert "no_systemd" in msg and "service_control" in msg    # what to fake
        assert "test_the_message_names_the_test" in msg           # where it was called from

    def test_an_attempt_inside_expecting_is_not_a_failure_of_this_test(self, hermetic_guard):
        before = list(hermetic_guard.pending)
        with hermetic_guard.expecting():
            with pytest.raises(SpawnBlocked):
                subprocess.run(["reboot"])
        assert hermetic_guard.pending == before


class TestAFakedCallNeverReachesIt:
    def test_a_test_that_fakes_subprocess_run_is_untouched(self, monkeypatch, hermetic_guard):
        seen: list = []

        def fake(argv, **kw):
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")
        monkeypatch.setattr(subprocess, "run", fake)
        import app as gw
        rc, out = gw.systemctl("restart", "llama-swap.service")
        assert rc == 0 and seen == [["sudo", "-n", "/usr/bin/systemctl", "restart",
                                     "llama-swap.service"]]
        assert not hermetic_guard.pending

    def test_a_test_that_fakes_the_function_is_untouched(self, monkeypatch, hermetic_guard):
        import app as gw
        monkeypatch.setattr(gw.platform, "system", lambda: "Linux")
        monkeypatch.setattr(gw, "systemctl", lambda *a: (0, "faked"))
        assert gw.service_control("restart", "llama-swap") in ((0, "faked"), (0, "faked\n"))
        assert not hermetic_guard.pending

    def test_the_real_systemctl_helper_is_refused_when_nobody_faked_it(self, hermetic_guard):
        """What test_audit_fixes' model PUT used to do for real."""
        import app as gw
        with hermetic_guard.expecting() as seen:
            rc, out = gw.systemctl("restart", "llama-swap.service")   # swallows, like the app
        assert rc == 1 and "hermetic suite" in out
        assert len(seen) == 1 and "sudo -n /usr/bin/systemctl restart" in seen[0]

    def test_no_systemd_gives_the_status_route_a_box_with_no_service_manager(
            self, no_systemd, hermetic_guard):
        import app as gw
        assert gw._systemd_states(("llama-swap",)) == {}
        gw.service_states()                      # falls to the process table
        assert not hermetic_guard.pending

    def test_unfaked_service_states_is_refused_on_linux(self, hermetic_guard, monkeypatch):
        import app as gw
        import shutil
        real_which = shutil.which
        monkeypatch.setattr(gw.platform, "system", lambda: "Linux")
        monkeypatch.setattr(shutil, "which", lambda name, *a, **k: (
            "/usr/bin/systemctl" if name == "systemctl" else real_which(name, *a, **k)))
        with hermetic_guard.expecting() as seen:
            gw.service_states()
        assert seen and "systemctl show" in seen[0]


class TestATestThatSwallowsTheRefusalStillFails:
    """The app's subprocess sites mostly say `except Exception: return 1, ...`.
    The guard fails the test from outside, so swallowing it hides nothing. Run in
    a child pytest so the failure is observed, not suffered."""

    def _run(self, tmp_path: Path, body: str) -> subprocess.CompletedProcess:
        (tmp_path / "conftest.py").write_text(textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {str(TESTS_DIR)!r})
            import pytest
            from _hermetic import HermeticGuard
            GUARD = HermeticGuard()
            GUARD.install()
            def pytest_configure(config):
                config.pluginmanager.register(GUARD, "hermetic-guard")
        """))
        (tmp_path / "test_child.py").write_text(textwrap.dedent(body))
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "-p", "no:randomly", str(tmp_path / "test_child.py"), "--rootdir", str(tmp_path)],
            capture_output=True, text=True, timeout=120, cwd=str(tmp_path),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    def test_a_swallowed_refusal_fails_the_test(self, tmp_path):
        p = self._run(tmp_path, """
            import subprocess
            def test_swallows_it():
                try:
                    subprocess.run(["sudo", "-n", "systemctl", "restart", "llama-swap.service"])
                except Exception:
                    pass
        """)
        out = p.stdout + p.stderr
        assert p.returncode != 0, out
        assert "1 failed" in out, out
        assert "hermetic suite" in out and "test_child.py::test_swallows_it" in out
        assert "sudo -n systemctl restart llama-swap.service" in out

    def test_a_test_that_does_not_spawn_passes(self, tmp_path):
        p = self._run(tmp_path, """
            import subprocess, sys
            def test_clean():
                r = subprocess.run([sys.executable, "-c", "print(1)"], capture_output=True)
                assert r.returncode == 0
        """)
        assert p.returncode == 0, p.stdout + p.stderr

    def test_a_test_that_fakes_it_passes(self, tmp_path):
        p = self._run(tmp_path, """
            import subprocess
            def test_fake(monkeypatch):
                monkeypatch.setattr(subprocess, "run", lambda *a, **k: 7)
                assert subprocess.run(["sudo", "true"]) == 7
        """)
        assert p.returncode == 0, p.stdout + p.stderr

    def test_the_refusal_in_a_fixture_fails_that_test_too(self, tmp_path):
        p = self._run(tmp_path, """
            import subprocess, pytest
            @pytest.fixture
            def sets_up():
                try:
                    subprocess.run(["systemctl", "daemon-reload"])
                except Exception:
                    pass
                yield
            def test_uses_it(sets_up):
                assert True
        """)
        assert p.returncode != 0
        assert "hermetic suite" in p.stdout + p.stderr


class TestTheFleetctlProbesThisBranchCannotEdit:
    """fleetctl/tests/test_steps.py probes `systemctl is-enabled <unit>` through
    ctx.probe (which treats 'could not run' as an answer). They are given the
    answer a laptop without systemd gives them, by node id, for those verbs
    only."""

    def test_only_the_named_nodes_get_the_fake(self, hermetic_guard, monkeypatch):
        faked = "fleetctl/tests/test_steps.py::TestCheckIsReadOnly::test_no_check_creates_anything[linux]"
        monkeypatch.setattr(hermetic_guard, "nodeid", faked)
        with hermetic_guard.expecting() as seen:
            with pytest.raises(FileNotFoundError):
                subprocess.run(["systemctl", "is-enabled", "llama-swap.service"])
            assert not seen                      # an answer, not a violation
            with pytest.raises(SpawnBlocked):    # any other verb or program still fails
                subprocess.run(["systemctl", "restart", "llama-swap.service"])
            with pytest.raises(SpawnBlocked):
                subprocess.run(["sudo", "-n", "true"])
        monkeypatch.setattr(hermetic_guard, "nodeid", "fleetctl/tests/test_other.py::test_x")
        with hermetic_guard.expecting():
            with pytest.raises(SpawnBlocked):
                subprocess.run(["systemctl", "is-enabled", "llama-swap.service"])
