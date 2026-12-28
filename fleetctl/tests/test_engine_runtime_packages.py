"""A prebuilt llama.cpp needs the OpenMP runtime, and the installer has to ask for it.

autobot (2026-12-10) was the first Linux box provisioned from the prebuilt CPU
archive instead of a source build. `fleetctl apply` reported it provisioned and
healthy, and the first model registration then failed: llama-server could not
start ("libgomp.so.1: cannot open shared object file"), llama-swap answered 500,
and the gateway said "engine refused the load". The packages step did not know
the archive has a run-time dependency a fresh Ubuntu server lacks.
"""
import pytest

from fleetctl import planner, shapes
from fleetctl.runner import Ctx
from fleetctl.steps.system import Packages


def ctx_for(facts, repo):
    plan, prov = planner.build(facts, repo=repo)
    ctx = Ctx(plan, facts, repo=repo)
    ctx.prov = prov
    return ctx


class TestAPrebuiltLlamaCppAsksForItsRuntime:
    def test_a_linux_box_on_the_prebuilt_archive_wants_libgomp(self, linux_facts, empty_repo):
        ctx = ctx_for(linux_facts, empty_repo)
        ctx.plan["engine"]["kind"] = "llama.cpp"
        ctx.plan["engine"].pop("build_from_source", None)
        fam = ctx.plan["platform"]["package_manager"]
        want = Packages()._wanted(ctx)
        for pkg in shapes.ENGINE_RUNTIME_PACKAGES[fam]:
            assert pkg in want, (fam, want)
        # ... on top of the base list, not instead of it
        for pkg in shapes.BASE_PACKAGES[fam]:
            assert pkg in want

    def test_an_ollama_box_does_not(self, linux_facts, empty_repo):
        ctx = ctx_for(linux_facts, empty_repo)
        ctx.plan["engine"]["kind"] = "ollama"
        ctx.plan["engine"].pop("build_from_source", None)
        fam = ctx.plan["platform"]["package_manager"]
        want = Packages()._wanted(ctx)
        assert not set(shapes.ENGINE_RUNTIME_PACKAGES[fam]) & set(want)

    def test_a_source_build_gets_the_compiler_list_and_no_duplicate_rule(self, linux_facts, empty_repo):
        ctx = ctx_for(linux_facts, empty_repo)
        ctx.plan["engine"]["kind"] = "llama.cpp"
        ctx.plan["engine"]["build_from_source"] = True
        fam = ctx.plan["platform"]["package_manager"]
        want = Packages()._wanted(ctx)
        for pkg in shapes.BUILD_PACKAGES[fam]:
            assert pkg in want
        assert len(want) == len(set(want))
        # The compiler brings the runtime with it; the source build asks for nothing extra.
        assert not set(shapes.ENGINE_RUNTIME_PACKAGES[fam]) & set(want)

    # Every family the installer can install packages for, so a family added
    # to PKG_INSTALL without a row here fails this test instead of quietly
    # shipping a box whose engine cannot start.
    @pytest.mark.parametrize("fam", sorted(f for f in shapes.PKG_INSTALL if f != "brew"))
    def test_every_linux_family_the_installer_drives_names_the_runtime(self, fam):
        assert shapes.ENGINE_RUNTIME_PACKAGES.get(fam), fam

    def test_the_package_names_are_the_ones_that_ship_libgomp_so_1(self):
        # Pinned by name: nothing else would notice a typo, because no test or
        # CI leg installs a package. apt's was proven on autobot (Ubuntu 26.04);
        # the others are each distribution's name for the gcc OpenMP runtime.
        assert shapes.ENGINE_RUNTIME_PACKAGES == {
            "apt": ("libgomp1",), "dnf": ("libgomp",), "pacman": ("gcc-libs",), "zypper": ("libgomp1",),
        }

    @pytest.mark.parametrize("fam", ["brew", "windows"])
    def test_the_other_shapes_are_left_alone(self, fam):
        assert fam not in shapes.ENGINE_RUNTIME_PACKAGES
