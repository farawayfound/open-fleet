"""The suite must never run a privileged or service command for real.

2026-12-10: a full run of gateway/tests on server-1 executed
`sudo -n systemctl restart llama-swap.service` for real, twice, and cut live
work on that box. The app reaches the machine through subprocess in a dozen
places (service_control, systemctl, sudo_allows, the reboot lever, the GPU
helper, the Windows task runner, ...), and a test that exercises a route which
happens to touch one of them, without faking it, does the real thing on
whoever's machine runs the suite -- a laptop's scheduled task, a server's
llama-swap.

This module is the net under every test. It is installed for the whole pytest
session by conftest.py (so it covers fleetctl/tests and tools/export/tests too
when they run in the same invocation) and does two things:

  * every attempt to start a process that is on the DENIED list -- sudo,
    systemctl, nft, reboot-type commands, llmstack-* helpers installed on the
    machine, service/process killers -- raises SpawnBlocked instead of
    starting anything, and is remembered;
  * a test during which such an attempt happened FAILS, with the command and
    the call chain that made it, even if the code under test swallowed the
    exception (most of the app's subprocess sites do).

A test that really needs the call fakes it explicitly (monkeypatch
gw.service_control / gw.systemctl / gw.subprocess.run ..., or the `no_systemd`
fixture): a fake replaces the function before any process is started, so the
guard never sees it. Nothing here is a switch to turn it off.

The check reads the command, not the whole machine: it looks at the program
being started (through env/nohup/timeout/sudo-style wrappers, and into
`sh -c "..."`, `cmd /c ...`, `powershell -Command ...` strings), so
`git commit -m "fix sudo"` and `python -c "...systemctl..."` are fine, and
`sh -c "sleep 3; exec sudo -n /usr/bin/systemctl reboot"` is not.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


class SpawnBlocked(AssertionError):
    """A test (or the code it drove) tried to start a command the suite must
    never start for real."""


# Programs that change or read the state of the machine's services, its
# privileges, its firewall or its power. Compared lower-cased, without `.exe`.
DENIED = frozenset({
    # privilege
    "sudo", "doas", "pkexec", "su", "runuser",
    # service managers
    "systemctl", "systemd-run", "loginctl", "machinectl", "launchctl", "service",
    "sc", "nssm",
    # firewall
    "nft", "iptables", "ip6tables",
    # power and namespaces
    "reboot", "shutdown", "poweroff", "halt", "kexec", "telinit", "nsenter",
    # process killers
    "kill", "pkill", "killall", "taskkill",
})

# `schtasks` is how the Windows build supervises its units. Asking about a task
# is harmless; every other verb (/End, /Run, /Change, /Create, /Delete) is not.
READ_ONLY_VERBS = {"schtasks": ("/query",)}

# Programs that run another program: look through them at what they start.
WRAPPERS = frozenset({
    "env", "nohup", "nice", "ionice", "timeout", "setsid", "stdbuf", "time",
    "command", "exec", "xargs", "chroot", "flock", "unbuffer", "script",
})
SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "fish", "busybox"})
WIN_SHELLS = frozenset({"cmd", "powershell", "pwsh"})
# The flag that says "the next argument is a command line".
SHELL_C = ("-c", "-lc", "-ic", "-ec", "-xc", "-cl", "-ce")
WIN_C = ("/c", "/k", "-command", "-c", "-encodedcommand")

_SPLIT = re.compile(r"(?:&&|\|\||[;|&\n])")


def _base(word: str) -> str:
    name = word.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    return name[:-4] if name.endswith(".exe") else name


def _words(command: str) -> list[list[str]]:
    """A shell command line as simple commands, each a list of words."""
    out: list[list[str]] = []
    for part in _SPLIT.split(command):
        part = part.strip().lstrip("({").rstrip(")}")
        if not part:
            continue
        try:
            # Backslashes are Windows path separators here, not shell escapes:
            # only the program's name is wanted.
            words = shlex.split(part.replace("\\", "/"), posix=True)
        except ValueError:
            words = part.split()
        if words:
            out.append(words)
    return out


def _inside_repo(path: str) -> bool:
    if "/" not in path and "\\" not in path:
        return False            # a bare name is looked up on PATH: the installed one
    try:
        p = Path(path)
        if not p.is_absolute():
            p = Path.cwd() / p
        p.resolve().relative_to(REPO_ROOT)
        return True
    except (ValueError, OSError):
        return False


def _check_argv(argv: list[str], repo_ok: bool = True) -> str | None:
    """The offending program's name when this command starts a denied one."""
    # Leading VAR=value words belong to the shell, not to the program.
    while argv and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[0]):
        argv = argv[1:]
    if not argv:
        return None
    head = _base(argv[0])
    if head in DENIED:
        return head
    verbs = READ_ONLY_VERBS.get(head)
    if verbs is not None:
        rest = [a.lower() for a in argv[1:]]
        return None if any(v in rest for v in verbs) else head
    if head.startswith("llmstack-"):
        # An installed helper. The copy in this checkout is a script under
        # test, run against a sandbox tree.
        return None if (repo_ok and _inside_repo(argv[0])) else head
    if head in WRAPPERS:
        # Skip the wrapper's own options (and the number `timeout`/`nice` take).
        rest = [a for a in argv[1:] if not (a.startswith("-") or re.match(r"^\d+[smhd]?$", a)
                                           or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", a))]
        return _check_argv(rest, repo_ok) if rest else None
    if head in SHELLS:
        for i, a in enumerate(argv[1:], 1):
            if a in SHELL_C and i + 1 < len(argv):
                return _check_command(argv[i + 1], repo_ok)
        # `bash <script>`: the script is what runs.
        script = next((a for a in argv[1:] if not a.startswith("-")), "")
        if script and _base(script).startswith("llmstack-"):
            return None if (repo_ok and _inside_repo(script)) else _base(script)
        return None
    if head in WIN_SHELLS:
        low = [a.lower() for a in argv]
        for i, a in enumerate(low[1:], 1):
            if a in WIN_C and i + 1 < len(argv):
                return _check_command(" ".join(argv[i + 1:]), repo_ok)
    return None


def _check_command(command: str, repo_ok: bool = True) -> str | None:
    for words in _words(command):
        hit = _check_argv(words, repo_ok)
        if hit:
            return hit
    return None


def forbidden(args: object, shell: bool = False) -> str | None:
    """Why starting `args` (a Popen/os.system argument) is not allowed: the
    name of the denied program it would start, or None."""
    if isinstance(args, (str, bytes, os.PathLike)):
        text = os.fsdecode(args)
        return _check_command(text) if shell or isinstance(args, str) else _check_argv([text])
    try:
        argv = [os.fsdecode(a) for a in args]            # type: ignore[union-attr]
    except TypeError:
        return None
    if shell and argv:
        return _check_command(" ".join(argv))
    return _check_argv(argv)


# The test files outside gateway/tests whose read-only `systemctl is-enabled`
# probes (fleetctl/steps/*.py, through ctx.probe, which treats "could not run"
# as an answer) used to reach the machine's systemd. This branch may not edit
# them, so they are given their fake here: on these node ids, and only for
# these verbs, systemctl is "not installed". The same answer a Windows or macOS
# laptop already gives them. Any other denied command from them still fails.
FOREIGN_FAKES = (
    "fleetctl/tests/test_steps.py::TestCheckIsReadOnly::",
    "fleetctl/tests/test_steps.py::TestPowerCap::test_helper_missing_is_MISSING",
)
FAKED_SYSTEMCTL_VERBS = ("is-enabled", "is-active", "show", "status", "cat")


class HermeticGuard:
    """Installs the net and doubles as the pytest plugin that fails the test."""

    def __init__(self) -> None:
        self.nodeid = ""
        self.pending: list[str] = []
        self.attempts: list[tuple[str, str]] = []      # (nodeid, command), for the tests of the guard
        self._capture: list[list[str]] = []
        self._undo: list[tuple[object, str, object]] = []

    # -- installation -------------------------------------------------------

    def install(self) -> None:
        if self._undo:
            return
        guard = self

        orig_init = subprocess.Popen.__init__

        def popen_init(self_, args, *a, **kw):             # noqa: ANN001
            guard.check("subprocess", args, bool(kw.get("shell")))
            return orig_init(self_, args, *a, **kw)

        self._patch(subprocess.Popen, "__init__", popen_init)
        for name in ("system", "popen"):
            if hasattr(os, name):
                self._patch(os, name, self._wrap_os(name))
        for name in ("execv", "execve", "execvp", "execvpe", "posix_spawn", "posix_spawnp"):
            if hasattr(os, name):
                self._patch(os, name, self._wrap_path_argv(name))
        for name in ("spawnv", "spawnve", "spawnvp", "spawnvpe"):
            if hasattr(os, name):
                self._patch(os, name, self._wrap_spawn(name))

    def uninstall(self) -> None:
        for obj, name, orig in reversed(self._undo):
            setattr(obj, name, orig)
        self._undo.clear()

    def _patch(self, obj: object, name: str, new: object) -> None:
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, new)

    def _wrap_os(self, name: str):
        orig = getattr(os, name)

        def wrapper(command, *a, **kw):
            self.check("os." + name, command, True)
            return orig(command, *a, **kw)
        return wrapper

    def _wrap_path_argv(self, name: str):
        orig = getattr(os, name)

        def wrapper(path, argv, *a, **kw):
            self.check("os." + name, list(argv), False)
            return orig(path, argv, *a, **kw)
        return wrapper

    def _wrap_spawn(self, name: str):
        orig = getattr(os, name)

        def wrapper(mode, path, argv, *a, **kw):
            self.check("os." + name, list(argv), False)
            return orig(mode, path, argv, *a, **kw)
        return wrapper

    # -- the decision -------------------------------------------------------

    def check(self, via: str, args: object, shell: bool) -> None:
        hit = forbidden(args, shell)
        if hit is None:
            return
        cmd = args if isinstance(args, str) else " ".join(str(a) for a in args)  # type: ignore[union-attr]
        if hit == "systemctl" and self._foreign_fake(args):
            raise FileNotFoundError(2, "systemctl: not installed (faked for this test by "
                                       "gateway/tests/_hermetic.py: FOREIGN_FAKES)")
        where = " <- ".join(
            f"{Path(f.filename).name}:{f.lineno} {f.name}"
            for f in reversed(traceback.extract_stack()[:-2])
            if "site-packages" not in f.filename and "pytest" not in f.filename
            and not f.filename.startswith("<"))[:600]
        msg = (f"hermetic suite: {self.nodeid or '<outside a test>'} tried to start `{cmd[:200]}` "
               f"for real ({hit} is denied via {via}). It was NOT run. A test that reaches "
               f"this code must fake it explicitly (monkeypatch the function that spawns it, "
               f"gw.service_control / gw.systemctl / gw.subprocess.run, or use the no_systemd "
               f"fixture). Called from: {where}")
        self.attempts.append((self.nodeid, cmd))
        if self._capture:
            self._capture[-1].append(msg)
        else:
            self.pending.append(msg)
        raise SpawnBlocked(msg)

    def _foreign_fake(self, args: object) -> bool:
        if not any(self.nodeid.startswith(p) for p in FOREIGN_FAKES):
            return False
        argv = [str(a) for a in args] if not isinstance(args, str) else args.split()  # type: ignore[union-attr]
        return len(argv) > 1 and argv[0] == "systemctl" and argv[1] in FAKED_SYSTEMCTL_VERBS

    @contextmanager
    def expecting(self) -> Iterator[list[str]]:
        """For the tests of the guard itself: attempts inside are captured and
        handed back instead of failing the test."""
        seen: list[str] = []
        self._capture.append(seen)
        try:
            yield seen
        finally:
            self._capture.pop()

    # -- pytest plugin ------------------------------------------------------

    def pytest_runtest_logstart(self, nodeid, location):   # noqa: ANN001
        self.nodeid = nodeid

    def pytest_runtest_logfinish(self, nodeid, location):  # noqa: ANN001
        self.nodeid = ""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):       # noqa: ANN001
        """Fail the phase that was running when a denied command was attempted,
        whether or not the code under test swallowed the SpawnBlocked."""
        outcome = yield
        rep = outcome.get_result()
        if not self.pending:
            return
        text = "\n".join(self.pending)
        self.pending.clear()
        if rep.outcome in ("passed", "skipped"):
            rep.outcome = "failed"
            rep.longrepr = text
        else:
            rep.sections.append(("hermetic suite", text))
