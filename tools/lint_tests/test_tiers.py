"""Lint controls: classes Tiers, GraphZone, PlanZones, EngineRoots, FacadeOpen, Reach, NoWriterInAServer and PluginKinds (run by tools/test_lint.py; shared harness in
lint_harness.py).

Tiers: cargo-strata's tier axis (strata.toml's ordered groups: core <- plan/schema <- graph <- plan/ir <- plan <- runtime <- std/<kind> <- engines <- cli). Each
control plants crates in the tiers with a permissive layer of their own (config/layers/999-planted.toml), so the layer axis
allows the edge and only the tier axis can refuse it.
EngineRoots: verus-lint's engines-no-proof and engines-size on a planted application, engines-no-proof on the shared server.
FacadeOpen: facade-open-callsite on a planted caller of the vendor runtimes' raw opens."""

from __future__ import annotations

import re

from lint_harness import Base, crate_path, pristine_all, rule_of, trust_assumption

SERVER = crate_path("coral-server-command", "src/lib.rs")

BLOCK = "runtime/planted-block"
PLUGIN = "std/planted-kind/planted-plugin"
CORE = "core/planted-core"
ROOT, OTHER_ROOT, SAME_MODEL = "engines/planted/mi210", "engines/planted-other/mi210", "engines/planted/shared"
CLI = crate_path("coral-cli")  # the real one: its layer is its folder, so a planted crate there would be in two
CRATES = {BLOCK: "coral-planted-block", PLUGIN: "coral-planted-plugin", CORE: "coral-planted-core",
          ROOT: "coral-planted-root", OTHER_ROOT: "coral-planted-root2", SAME_MODEL: "coral-planted-shared"}

SUPPORT = "support/planted-support"
CRATES[SUPPORT] = "coral-planted-support"


class Planting(Base):
    def member(self, rel: str) -> None:
        """Make crate dir `rel` a workspace member (the members list names each crate by path)."""
        self.t.edit("Cargo.toml", "members = [\n", f'members = [\n    "{rel}",\n')

    def plant(self, rel: str, deps: list[str] = (), files: dict[str, str] | None = None) -> None:
        self.t.new_crate(rel, CRATES.get(rel, "coral-" + rel.rsplit("/", 1)[-1]), list(deps), files)
        self.member(rel)

    def permissive_layers(self, rels: list[str]) -> None:
        """One layer per planted crate, each allowed to depend on every other: only the tier axis judges the edges."""
        names = [f"planted/{r}" for r in rels]
        allowed = ", ".join(f'"{m}"' for m in names)
        text = "".join(f'[[layer]]\nname = "{n}"\ncrates = ["{CRATES[r]}"]\nmay_depend_on = [{allowed}]\n\n'
                       for r, n in zip(rels, names))
        self.t.write("config/layers/999-planted.toml", text)

    def tier_errors(self) -> list[str]:
        # report_unused_edges flags the permissive layers' unused allowances; they are the plant's, not a finding.
        return [e for e in self.t.strata() if not e.startswith("error[unused-edge]")]

    def planted_layers(self, rels: list[str], real: list[str]) -> None:
        """One layer per planted crate, each allowed every planted crate and the real layers `real`."""
        for r in rels:
            CRATES.setdefault(r, "coral-" + r.rsplit("/", 1)[-1])
        names = [f"planted/{r}" for r in rels]
        allowed = ", ".join(f'"{m}"' for m in [*names, *real])
        self.t.write("config/layers/999-planted.toml", "".join(
            f'[[layer]]\nname = "{n}"\ncrates = ["{CRATES[r]}"]\nmay_depend_on = [{allowed}]\n\n' for r, n in zip(rels, names)))

    def reach_errors(self, target: str, who: str) -> list[str]:
        """The reach findings for `target` from crate `who` (a kind layer may refuse the direct edge as well)."""
        errs = [e for e in self.t.strata() if f"`{target}` is reachable through normal dependencies" in e]
        self.assertTrue(any(who in e for e in errs), "\n".join(self.t.strata()))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")
        return errs


class Tiers(Planting):
    def edge(self, src: str, dst: str, src_tier: str, dst_tier: str) -> None:
        self.plant(dst)
        self.plant(src, [dst])
        self.permissive_layers([src, dst])
        errs = self.tier_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"`{CRATES[src]}` -> `{CRATES[dst]}`", errs[0])
        self.assertIn(f"group `{src_tier}` may not depend on higher group `{dst_tier}`", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_block_never_depends_on_a_plugin(self):
        self.edge(BLOCK, PLUGIN, "runtime", "std/<kind>")

    def test_core_never_depends_on_a_block(self):
        self.edge(CORE, BLOCK, "core", "runtime")

    def test_core_never_depends_on_a_support_crate(self):
        self.edge(CORE, SUPPORT, "core", "support")

    def test_a_support_crate_never_depends_on_a_block(self):
        self.edge(SUPPORT, BLOCK, "support", "runtime")

    def test_core_never_depends_on_a_plugin(self):
        self.edge(CORE, PLUGIN, "core", "std/<kind>")

    def test_plugin_never_depends_on_an_engine_root(self):
        self.edge(PLUGIN, ROOT, "std/<kind>", "engines")

    def test_block_never_depends_on_an_engine_root(self):
        self.edge(BLOCK, ROOT, "runtime", "engines")

    def test_nothing_below_the_binary_depends_on_it(self):  # nothing reusable, and no application
        for src, tier in self.cases(((CORE, "core"), (BLOCK, "runtime"), (PLUGIN, "std/<kind>"), (ROOT, "engines"))):
            with self.subTest(src=src):
                self.planted_layers([src], [CLI])
                self.plant(src, [CLI])
                errs = [e for e in self.tier_errors() if "may not depend on higher group" in e]  # what it then reaches through the binary is refused too
                self.assertEqual(len(errs), 1, "\n".join(self.t.strata()))
                self.assertIn(f"`{CRATES[src]}` -> `coral-cli`", errs[0])
                self.assertIn(f"group `{tier}` may not depend on higher group `cli`", errs[0])
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_the_binary_has_no_verus_dependency(self):
        self.t.dep_line(CLI, "vstd.workspace = true")
        errs = [e for e in self.tier_errors() if "group `" in e]  # its layer allows no outside crate either
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("group `cli` may not depend on external `vstd`", errs[0])

    def sideways(self, src: str, dst: str, tier: str) -> None:
        CRATES.setdefault(src, "coral-" + src.rsplit("/", 1)[-1])
        CRATES.setdefault(dst, "coral-" + dst.rsplit("/", 1)[-1])
        self.plant(dst)
        self.plant(src, [dst])
        self.permissive_layers([src, dst])
        errs = self.tier_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"`{CRATES[src]}` -> `{CRATES[dst]}`", errs[0])
        self.assertIn(f"may depend on `{tier}` only where their captures agree", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_an_application_never_depends_on_another_models(self):
        self.sideways(ROOT, OTHER_ROOT, "engines")

    def test_an_engine_root_has_no_verus_dependency(self):
        self.plant(ROOT)
        self.t.dep_line(ROOT, "vstd.workspace = true")
        self.permissive_layers([ROOT])
        errs = self.tier_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("group `engines` may not depend on external `vstd`", errs[0])

    def test_a_dev_dependency_counts_too(self):
        self.plant(PLUGIN)
        self.plant(BLOCK)
        self.t.add_dep(BLOCK, PLUGIN, "dev-dependencies")
        self.permissive_layers([BLOCK, PLUGIN])
        errs = self.tier_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("(dev dependency)", errs[0])
        self.assertIn("group `runtime` may not depend on higher group `std/<kind>`", errs[0])

    def test_a_root_may_use_every_lower_tier(self):
        # Positive control: an application composes core, blocks and plugins; a block uses core; a plugin uses both.
        self.plant(CORE)
        self.plant(BLOCK, [CORE])
        self.plant(PLUGIN, [CORE, BLOCK])
        self.plant(SAME_MODEL)  # what the applications of one model share
        self.plant(ROOT, [CORE, BLOCK, PLUGIN, SAME_MODEL])
        self.permissive_layers([CORE, BLOCK, PLUGIN, SAME_MODEL, ROOT])
        self.assertEqual(self.tier_errors(), [])


class GraphZone(Planting):
    """graph/: what is computed and checked of a graph alone. It stands on the core, and the plan verifier stands on it."""

    GRAPH = "graph/planted-graph"

    def judged(self, src: str, dst: str) -> list[str]:
        self.plant(dst)
        self.plant(src, [dst])
        CRATES.setdefault(self.GRAPH, "coral-planted-graph")
        self.permissive_layers([src, dst])
        return self.tier_errors()

    def test_a_graph_check_never_depends_on_a_block(self):
        errs = self.judged(self.GRAPH, BLOCK)
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("group `graph` may not depend on higher group `runtime`", errs[0])

    def test_core_never_depends_on_a_graph_check(self):
        errs = self.judged(CORE, self.GRAPH)
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("group `core` may not depend on higher group `graph`", errs[0])

    def test_a_block_may_use_a_graph_check_and_that_the_core(self):  # positive control
        self.assertEqual(self.judged(BLOCK, self.GRAPH), [])

    def test_the_verifier_never_uses_a_part_of_the_plan_verifier(self):
        self.t.dep_line(crate_path("coral-graph-verifier"), 'coral-plan-analysis = { path = "../../plan/analysis", version = "0.1.0" }')
        errs = [e for e in self.t.strata() if "`coral-graph-verifier` -> `coral-plan-analysis`" in e]
        self.assertTrue(errs, "\n".join(self.t.strata()))

    def test_the_rewrites_never_use_a_part_of_the_plan_verifier(self):  # by its own layer, before the zone
        self.t.dep_line(crate_path("coral-graph-rewrites"), 'coral-plan-analysis = { path = "../../plan/analysis", version = "0.1.0" }')
        errs = [e for e in self.t.strata() if "`coral-graph-rewrites` -> `coral-plan-analysis`" in e]
        self.assertTrue(errs, "\n".join(self.t.strata()))


class PlanZones(Planting):
    """plan/schema stands below graph/; the types of a plan and its checks stand above it."""

    def judged(self, src: str, dst: str) -> list[str]:
        for rel in (src, dst):
            CRATES.setdefault(rel, "coral-" + rel.rsplit("/", 1)[-1])
        self.plant(dst)
        self.plant(src, [dst])
        self.permissive_layers([src, dst])
        return self.tier_errors()

    def refused(self, src: str, dst: str, low: str, high: str) -> None:
        errs = self.judged(src, dst)
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"group `{low}` may not depend on higher group `{high}`", errs[0])

    def test_a_graph_check_never_depends_on_a_plan_check(self):
        self.refused("graph/planted-graph", "plan/planted-check", "graph", "plan")

    def test_core_never_depends_on_a_plan_check(self):
        self.refused(CORE, "plan/planted-check", "core", "plan")

    def test_a_plan_check_never_depends_on_a_block(self):
        self.refused("plan/planted-check", BLOCK, "plan", "runtime")

    def test_no_crate_of_a_graph_uses_the_types_of_a_plan(self):  # the real crates: who takes a graph alone gets no plan with it
        for crate in ("coral-graph-rewrites", "coral-graph-verifier"):  # coral-graph-ir stands below that crate: cargo itself refuses the circle
            with self.subTest(crate=crate):
                self.t.add_dep(crate_path(crate), crate_path("coral-plan-ir"))
                errs = [e for e in self.tier_errors() if f"`{crate}` -> `coral-plan-ir` (" in e]
                self.assertEqual(sum(f"group `graph` may not depend on higher group `{crate_path('coral-plan-ir')}`" in e for e in errs), 1, "\n".join(errs))
                self.assertEqual(sum(f"layer `{crate_path(crate)}`" in e for e in errs), 1, "\n".join(errs))

    def test_the_types_of_a_plan_may_use_a_graph(self):  # positive control: they do
        self.assertIn("coral-graph-ir", (self.t.root / crate_path("coral-plan-ir") / "Cargo.toml").read_text())
        self.assertEqual(self.tier_errors(), [])

    def test_a_plan_check_may_use_a_graph_check(self):  # positive control
        self.assertEqual(self.judged("plan/planted-check", "graph/planted-graph"), [])


class EngineRoots(Planting):
    def test_no_proof_fn_in_an_engine_root(self):
        # (`uninterp spec fn` is refused outside the trusted crates of support/ by uninterp-outside-tcb, which judges applications too.)
        forms = ("proof fn lemma_x() {}", "pub broadcast proof fn lemma_y() {}", "axiom fn axiom_z();",
                 "pub open spec fn s() -> bool { true }",
                 "spec(checked) fn c() -> bool { true }")
        for form in self.cases(forms):
            with self.subTest(form=form):
                self.plant(ROOT)
                self.t.write(f"{ROOT}/src/lib.rs", f"verus! {{\n{form}\n}}\n")
                self.only_vla("engines-no-proof", "in an application")

    def test_no_proof_fn_in_an_engine_roots_tests_either(self):
        self.plant(ROOT, files={"src/lib.rs": "#[cfg(test)]\nmod tests;\n",
                                "src/tests.rs": "verus! {\nproof fn lemma_t() {}\n}\n"})
        self.only_vla("engines-no-proof", "in an application")

    def test_no_proof_fn_in_the_shared_server(self):
        for form in self.cases(("proof fn lemma_x() {}", "pub open spec fn s() -> bool { true }")):
            with self.subTest(form=form):
                self.t.append(SERVER, f"verus! {{\n{form}\n}}\n")
                self.only_vla("engines-no-proof", SERVER)

    def test_a_block_may_hold_proofs(self):
        # Positive control: the rule covers engines/ and server/worker/ only; a serving block proves its own code.
        self.plant(BLOCK, files={"src/lib.rs": "verus! {\nproof fn lemma_b() {}\n}\n"})
        self.assertFalse([e for e in self.t.vla(rules=("quarantined_syntax",)) if "engines-no-proof" in e])

    @staticmethod
    def root_of(lines: int) -> dict[str, str]:
        """An application of `lines` code lines: lib.rs declares 4 modules (4 lines) and they hold the rest, each file
        under the file caps, so only the crate cap can fire."""
        rest = lines - 4
        per = [rest // 4 + (1 if k < rest % 4 else 0) for k in range(4)]
        files = {"src/lib.rs": "".join(f"pub mod m{k};\n" for k in range(4))}
        for k, n in enumerate(per):
            files[f"src/m{k}.rs"] = "".join(f"pub fn f{i}() {{}}\n" for i in range(n))
        return files

    def test_an_engine_root_over_660_lines(self):
        self.plant(ROOT, files=self.root_of(661))
        self.only_vla("engines-size", "coral-planted-root")

    def test_an_engine_root_of_660_lines_passes(self):
        self.plant(ROOT, files=self.root_of(660))
        self.assertFalse([e for e in self.t.vla(sizes=True, rules=("crate_hygiene",)) if "engines-size" in e])


class FacadeOpen(Planting):
    # The four public safe GPU opens (std/drivers/{cuda,hip}/src/lib.rs), each a line of assumption facade-open.
    CALLS = ("coral_driver_cuda::LiveCudaFfi::open_on_device(0)", "LiveCudaFfi::open_pinned(&closure, 0)",
             "coral_driver_hip::LiveHipFfi::open_on_device(0)", "LiveHipFfi::open_pinned(&closure, 0)")

    @staticmethod
    def opened(call: str) -> str:
        return "::".join(call.split("(")[0].split("::")[-2:])

    def refused_by_both(self, call: str) -> None:
        """The planted call is refused by the assumption's rule, and by the one that goes by the function's name alone."""
        errs = [e for e in self.t.vla(rules=("restricted_constructors",)) if e not in pristine_all()]
        self.assertEqual({rule_of(e) for e in errs}, {"facade-open-callsite", "simt-device-makers"}, "\n".join(errs))
        for name in (self.opened(call), self.opened(call).split("::")[1]):
            self.assertTrue(any(f"`{name}` called outside its authorized call sites" in e for e in errs), "\n".join(errs))

    def test_a_new_caller_of_a_raw_open_is_refused(self):
        # Assumption facade-open (trust/assumptions/facade-open.md) authorizes no call site outside the trusted crates of support/: a caller anywhere else
        # is refused until a reviewed edit of it names the caller. simt-device-makers refuses each too, by the function's name alone:
        # it also meets a type that a trait names (`VendorOpener::Driver`), which this rule does not.
        for call in self.cases(self.CALLS):
            with self.subTest(call=call):
                self.plant(PLUGIN, files={"src/lib.rs": f"pub fn open() {{ let _ = {call}; }}\n"})
                self.refused_by_both(call)

    def test_the_simulated_cpu_device_opens_no_gpu(self):
        # It is a trusted crate outside the trusted crates of support/, and has none of the vendor crates' rights.
        for call in self.cases(self.CALLS):
            with self.subTest(call=call):
                self.t.append(crate_path("coral-simulated-driver", "src/device.rs"), f"\npub fn planted_open() {{ let _ = {call}; }}\n")
                self.refused_by_both(call)

    def test_a_site_the_row_names_may_call_them(self):
        # Positive control: once a reviewed edit of the assumption names a call site (its `Authorized call sites` cell), a
        # caller there passes; no file, the trusted crates of support/ included, is permitted by default (the base's own calls go through
        # `Self::`, which names no type).
        row = trust_assumption("facade-open")
        site = f"`{PLUGIN}/src/lib.rs`"
        for call in self.cases(self.CALLS):
            with self.subTest(call=call):
                self.t.plants_only = True  # as judged below; the test above shows that the rule finds such a plant there
                line = next(ln for ln in (self.t.root / row).read_text().splitlines()
                            if ln.startswith("| `facade-open` |") and f"| `{self.opened(call)}` |" in ln)
                cells = line.split("|")
                cells[4] = f" {site} "  # the assumption's `Authorized call sites` cell, whatever site it names today
                self.t.edit(row, line, "|".join(cells))
                self.plant(PLUGIN, files={"src/lib.rs": f"pub fn open() {{ let _ = {call}; }}\n"})
                found = self.t.vla(rules=("restricted_constructors",))
                # Only the planted caller is judged: the real sites the assumption named before the edit are not this
                # control's subject.
                self.assertFalse([e for e in found if "facade-open-callsite" in e and f"{PLUGIN}/" in e])


class Reach(Planting):
    """strata.toml's reach rules: no plugin but a policy reaches the engine (coral-runtime-execution), nothing reaches the
    skeleton's test crate (coral-skeleton), and no crate of a GPU the device that runs compiled programs, through normal dependencies, directly or through another crate."""

    ENGINE, SKELETON = crate_path("coral-runtime-execution"), crate_path("coral-skeleton")

    def test_a_model_never_reaches_the_engine(self):
        self.plant("std/models/planted-model", [self.ENGINE])
        errs = self.reach_errors("coral-runtime-execution", "coral-planted-model")
        self.assertIn("(`deny_reach` for `*` in `std/*`)", errs[0])

    def test_the_plain_data_of_the_runtime_never_reaches_the_engine(self):  # its folder is not under std/
        self.t.add_dep(crate_path("coral-runtime-requests"), self.ENGINE)
        self.reach_errors("coral-runtime-execution", "`coral-runtime-requests`")

    def test_the_shared_server_never_reaches_the_engine(self):  # plain Rust: a card's root does
        self.plant("server/worker/planted-serve", [self.ENGINE])
        self.reach_errors("coral-runtime-execution", "coral-planted-serve")

    def test_a_plugin_never_reaches_the_engine_through_a_block(self):
        block = "runtime/planted-block"
        self.planted_layers([block], [self.ENGINE])
        self.plant(block, [self.ENGINE])
        CRATES.setdefault("server/frontends/planted-front", "coral-frontend-planted")  # the frontends layer's name rule
        self.plant("server/frontends/planted-front", [block])
        self.reach_errors("coral-runtime-execution", "coral-frontend-planted")

    def test_a_policy_and_a_block_may_use_the_engine(self):  # positive control: the carve-outs
        block = "runtime/planted-block"
        self.planted_layers([block], [self.ENGINE])
        self.plant("std/policies/planted-policy", [self.ENGINE])
        self.plant(block, [self.ENGINE])
        self.assertEqual([e for e in self.t.strata() if not e.startswith("error[unused-edge]")], [])

    def test_a_root_may_reach_the_engine(self):  # positive control: through coral-runtime-serving, as every root does
        self.plant(f'{crate_path("coral-shared-mi210")}/planted-root', [crate_path("coral-runtime-serving")])
        self.assertEqual([e for e in self.t.strata() if not e.startswith("error[unused-edge]")], [])

    def test_nothing_in_the_workspace_reaches_the_facade_of_std(self):  # so no feature of it brings a crate into a serving root
        facade, near = crate_path("coral-std"), "runtime/planted-near"
        self.planted_layers([ROOT, near], [facade])  # layers that allow it, and through another crate
        self.plant(near, [facade])
        self.plant(ROOT, [near])
        for who in (near, ROOT):
            self.reach_errors("coral-std", CRATES[who])
        for own in self.cases(("coral-shared-h100", "coral-server-startup", "coral-planner-lm")):  # a real root, server and plugin: no layer names it
            with self.subTest(own=own):
                self.t.reset()
                self.t.add_dep(crate_path(own), facade)
                self.assertTrue(any("coral-std" in e and own in e for e in self.t.strata()), "\n".join(self.t.strata()))

    def test_nothing_that_ships_reaches_a_simulated_device(self):  # directly, with a layer that allows it, and through another crate
        for name in self.cases(("coral-simulated-driver", "coral-simulated-backend", "coral-block-diffusion-plugins", "coral-simulated-programs")):
            with self.subTest(name=name):
                self.t.reset()
                near = "runtime/planted-near"
                self.planted_layers([ROOT, near], [crate_path(name)])
                self.plant(near, [crate_path(name)])
                self.plant(ROOT, [near])
                errs = [e for e in self.t.strata() if f"`{name}` is reachable through normal dependencies" in e]
                for who in (CRATES[near], CRATES[ROOT]):
                    self.assertTrue(any(who in e for e in errs), "\n".join(self.t.strata()))

    def test_a_simulated_device_never_reaches_the_engine(self):  # as no plugin of std/ does
        for name in self.cases(("coral-simulated-driver", "coral-simulated-backend", "coral-block-diffusion-plugins", "coral-simulated-programs")):
            with self.subTest(name=name):
                self.t.reset()
                self.t.add_dep(crate_path(name), crate_path("coral-runtime-execution"))
                self.reach_errors("coral-runtime-execution", name)

    COMPILED = ("coral-backend-compiled", "coral-backend-pjrt", "coral-driver-pjrt")

    def test_no_crate_of_a_gpu_reaches_a_compiled_device(self):  # each kind of crate under a GPU's server, and the server's own start
        self.assertEqual([e for e in self.t.strata(whole=True) if any(f"`{n}` is reachable" in e for n in self.COMPILED)], [])  # positive control: the tree as it is, the TPU's crates with it
        applications = [(a, n) for a in ("coral-deepseek4-h100", "coral-gemma3-mi210") for n in self.COMPILED]
        others = ("coral-shared-mi210", "coral-deepseek4-h100-session", "coral-deepseek4-h100-pins", "coral-server-device-h100", "coral-server-startup", "coral-device-mi210",
                  "coral-kernel-h100-rows", "coral-backend-gpu-init", "coral-backend-cuda", "coral-driver-hip")
        for who, name in self.cases([*applications, *((o, self.COMPILED[0]) for o in others)]):
            with self.subTest(who=who, name=name):
                self.t.add_dep(crate_path(who), crate_path(name))
                self.reach_errors(name, f"`{who}`")

    def test_a_new_gpu_reaches_a_compiled_device_through_no_crate(self):  # a card that no list names, with layers that allow each edge
        card, near = "engines/planted/new-card", "runtime/planted-near"
        for name in self.cases(self.COMPILED):
            with self.subTest(name=name):
                self.planted_layers([card, near], [crate_path(name)])
                self.plant(near, [crate_path(name)])
                self.plant(card, [near])
                for who in (near, card):
                    self.reach_errors(name, f"`{CRATES[who]}`")

    def test_nothing_reaches_the_skeleton_test_crate(self):
        self.planted_layers([ROOT], [self.SKELETON])
        self.plant(ROOT, [self.SKELETON])
        errs = [e for e in self.t.strata() if "coral-skeleton` is reachable" in e]
        self.assertTrue(errs, "\n".join(self.t.strata()))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_the_binary_reaches_no_root_for_tests(self):  # directly, and through an application that it may link
        cli, near = crate_path("coral-cli"), crate_path("coral-llama31-mi210")
        self.assertEqual([e for e in self.t.strata() if "`coral-cli`" in e and "is reachable" in e], [])  # positive control: the tree as it is
        for name, way in self.cases([("coral-tpu-sim-root", w) for w in (cli, near)]):
            with self.subTest(name=name, way=way):
                self.t.reset()
                self.t.add_dep(way, crate_path(name))
                self.reach_errors(name, "`coral-cli`")


class NoWriterInAServer(Planting):
    """No crate but the engine's and a test's names the trait of a writer of tables, or what joins one to a library (verus-lint, no-writer-in-a-server)."""

    RULE = "no-writer-in-a-server"
    PLACES = ("coral-llama31-h100", "coral-server-device-h100", "coral-shared-h100", "coral-runtime-root-session", "coral-cli", "coral-rewrite-deepseek4")  # an application, a card, a root, the session that the roots share, a server program and the lists of one model

    def test_a_server_never_names_a_writer(self):
        line = {"a writer of its own": ("TableWriter", "use coral_plan_dataflow::table_writer::TableWriter;\n"),
                "what joins one to a library": ("WithWriters", "type Kinds = coral_plan_dataflow::with_writers::WithWriters<(), Mine>;\n"),
                "a list that says who writes": ("WritesTables", "impl coral_plan_dataflow::with_writers::WritesTables for Mine {}\n")}
        for crate, (word, src) in self.cases([(c, line["a writer of its own"]) for c in self.PLACES] + [("coral-shared-h100", x) for x in list(line.values())[1:]]):
            with self.subTest(crate=crate, word=word):
                self.t.append(crate_path(crate, "src/lib.rs"), src)
                self.only_new(self.RULE, f"`{word}`")

    def test_the_engine_may_name_one(self):  # positive control
        self.t.append(crate_path("coral-runtime-table-checks", "src/lib.rs"), "use coral_plan_dataflow::table_writer::TableWriter as Planted;\n")
        self.assertEqual(self.new_findings(rules=(self.RULE,)), [])


class PluginKinds(Planting):
    """config/layers's kind layers (450-905), one per plugin kind: formats, ops <- rewrites, decode <- kernels (and backends);
    coral-runtime-execution <- policy; the plain kinds (models, frontends <- serve <- applications) as test_boundary_layers.py says. No
    plugin depends on another of its own kind. The planted crates
    live under the real kind directories, so the kind layers judge them with no layer of their own."""

    def kind_errors(self) -> list[str]:
        return [e for e in self.t.strata() if not e.startswith("error[unused-edge]")]

    def refused(self, src: str, dst: str) -> None:
        self.plant(dst)
        self.plant(src, [dst])
        a, b = (CRATES.get(r, "coral-" + r.rsplit("/", 1)[-1]) for r in (src, dst))
        # The zone rule refuses the edge too when `dst` is above the serving boundary or higher up there.
        errs = [e for e in self.kind_errors() if not (f"`{a}` -> `{b}`" in e and "may not depend on higher group" in e)]
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"`{a}` -> `{b}`", errs[0])
        self.assertIn(f"layer `{'/'.join(src.split('/')[:2])}`", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_law_never_uses_a_model(self):
        self.refused("std/rewrites/planted-law", "std/models/planted-model")

    def test_a_model_never_uses_a_kernel_library(self):
        self.refused("std/models/planted-model", "std/kernels/planted-kernels")

    def test_a_kernel_library_never_uses_a_model(self):
        self.refused("std/kernels/planted-kernels", "std/models/planted-model")

    def test_a_model_never_uses_another_model(self):
        self.refused("std/models/planted-model", "std/models/planted-model2")

    def test_a_model_never_uses_a_planner(self):
        self.refused("std/models/planted-model", "std/planners/planted-planner")

    def test_a_planner_never_uses_a_model(self):
        self.refused("std/planners/planted-planner", "std/models/planted-model")

    def test_a_planner_never_uses_a_kernel_library(self):
        self.refused("std/planners/planted-planner", "std/kernels/planted-kernels")

    def test_a_vendors_backend_never_uses_anothers(self):
        self.t.add_dep(crate_path("coral-backend-hip"), crate_path("coral-backend-cuda"))
        errs = self.kind_errors()
        own = [e for e in errs if "`coral-backend-hip` -> `coral-backend-cuda` (" in e]
        self.assertEqual(len(own), 1, "\n".join(errs))
        self.assertIn("layer `std/backends`", own[0])
        # And each crate of the MI210 that stands on it reaches the other vendor's code now: refused by name, and nothing else is.
        reached = [e for e in errs if e.split(": ", 1)[1].startswith(crate_path("coral-device-mi210") + "/") and "`coral-backend-cuda" in e]
        self.assertTrue(reached, "\n".join(errs))
        self.assertEqual([e for e in errs if e not in own and not re.search(r"^error\[\w+\]: [\w/]*/mi210[\w-]*/Cargo\.toml: .*(`coral-(?:backend|driver)-cuda` is reachable|reaches `coral-(?:backend|driver)-cuda`)", e)], [])

    def test_the_shared_backend_never_uses_a_vendors(self):
        self.plant("std/backends/planted-backend")
        self.t.add_dep(crate_path("coral-backend-gpu"), "std/backends/planted-backend")
        errs = self.kind_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("`coral-backend-gpu` -> `coral-planted-backend`", errs[0])
        self.assertIn("layer `" + crate_path("coral-backend-gpu") + "`", errs[0])

    def test_the_shared_backend_never_uses_a_vendors_binding(self):  # RCCL's settings taken from HIP's would put AMD's calls into an NVIDIA build
        for binding in self.cases(("coral-driver-hip", "coral-driver-cuda")):
            with self.subTest(binding=binding):
                self.t.add_dep(crate_path("coral-backend-gpu"), crate_path(binding))
                errs = [e for e in self.kind_errors() if f"`coral-backend-gpu` -> `{binding}`" in e]
                self.assertEqual(len(errs), 1, "\n".join(errs))
                self.assertIn("layer `" + crate_path("coral-backend-gpu") + "`", errs[0])

    def test_a_devices_initialization_never_uses_another_devices(self):
        for src, dst in self.cases((("coral-device-h100", "coral-device-mi210"), ("coral-device-mi210", "coral-device-h100"))):
            with self.subTest(src):
                self.refused_edge_of(src, dst)

    def refused_edge_of(self, src: str, dst: str) -> None:
        self.t.add_dep(crate_path(src), crate_path(dst))
        errs = [e for e in self.kind_errors() if f"`{src}` -> `{dst}`" in e and "layer `" in e]
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"layer `{crate_path(src)}` may depend on", errs[0])

    def test_the_shared_device_initialization_never_uses_a_devices(self):
        for card in self.cases(("coral-device-h100", "coral-device-mi210")):
            with self.subTest(card):
                self.refused_edge_of("coral-backend-gpu-init", card)

    def test_an_operator_crate_never_uses_another(self):
        self.refused("std/ops/planted-op", "std/ops/planted-op2")

    def test_no_root_of_a_dense_model_links_a_rounded_operator(self):  # nor the law that splits one, nor the lists of a model that has them
        for crate, rounded in self.cases([(c, r) for r in ("coral-op-quant", "coral-rewrite-quant", "coral-rewrite-deepseek4") for c in ("coral-shared-h100", "coral-shared-mi210")]):
            with self.subTest(crate=crate, rounded=rounded):
                self.t.add_dep(crate_path(crate), crate_path(rounded))
                errs = [e for e in self.kind_errors() if f"`{crate}` -> `{rounded}`" in e]
                self.assertEqual(len(errs), 1, "\n".join(errs))
                self.assertIn(f"layer `{crate_path(crate)}`", errs[0])

    def test_no_root_uses_a_crate_of_the_core(self):  # what it needs of one, coral-runtime-serving hands on
        for crate in self.cases(("coral-shared-h100", "coral-qwen36-h100-fp8-session", "coral-deepseek4-h100-session")):
            with self.subTest(crate=crate):
                self.t.add_dep(crate_path(crate), crate_path("coral-plan-ir"))
                errs = [e for e in self.kind_errors() if f"`{crate}` -> `coral-plan-ir`" in e]
                self.assertEqual(len(errs), 1, "\n".join(errs))
                self.assertIn(f"layer `{crate_path(crate)}`", errs[0])

    def test_no_application_of_a_dense_model_uses_a_root_of_rounded_operators(self):  # until its layer says so, nothing serves it
        for app, root in self.cases([(a, r) for a in ("coral-llama31-h100", "coral-qwen36-h100", "coral-deepseek2-h100") for r in ("coral-qwen36-h100-fp8-session", "coral-deepseek4-h100-session")]):
            with self.subTest(app=app, root=root):
                self.t.add_dep(crate_path(app), crate_path(root))
                errs = [e for e in self.kind_errors() if f"`{app}` -> `{root}`" in e]
                self.assertEqual(len(errs), 1, "\n".join(errs))
                self.assertIn(f"layer `{crate_path(app)}`", errs[0])

    def test_a_policy_never_uses_a_model(self):
        self.refused("std/policies/planted-policy", "std/models/planted-model")

    def test_the_shared_server_never_uses_a_backend(self):
        self.refused("server/worker/planted-serve", "std/backends/planted-backend")

    def test_the_shared_server_never_uses_a_model(self):
        self.refused("server/worker/planted-serve", "std/models/planted-model")

    def test_a_policy_never_uses_the_shared_server(self):
        self.refused("std/policies/planted-policy", "server/worker/planted-serve")

    def test_nothing_reusable_uses_an_application(self):
        for src in self.cases(("server/worker/planted-serve", "std/backends/planted-backend", "std/models/planted-model", "std/planners/planted-planner")):
            with self.subTest(src=src):
                app = self.application()
                self.plant(src, [app])
                errs = [e for e in self.kind_errors() if f"-> `{self.t.package(app)}`" in e]
                self.assertTrue(any(f"layer `{'/'.join(src.split('/')[:2])}` may depend on" in e for e in errs), "\n".join(errs))
                self.assertTrue(any("may not depend on higher group `engines`" in e for e in errs), "\n".join(errs))

    def test_the_server_never_links_the_plan_verifiers_command_line(self):  # `coral-plan` is a program of its own
        server = crate_path("coral-cli")
        self.t.add_dep(server, crate_path("coral-plan-cli"))
        errs = self.kind_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("`coral-cli` -> `coral-plan-cli`", errs[0])
        self.assertIn(f"layer `{server}`", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_an_application_never_uses_a_backend(self):  # a root picks the backend; an application hands it plain data
        self.t.add_dep(crate_path("coral-llama31-mi210"), crate_path("coral-backend-hip"))
        errs = [e for e in self.kind_errors() if "`coral-llama31-mi210` -> `coral-backend-hip`" in e]
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"layer `{crate_path('coral-llama31-mi210')}`", errs[0])

    def test_the_shared_server_never_uses_a_checked_policy(self):  # a root picks it
        self.refused("server/worker/planted-serve", "std/policies/planted-policy")

    def test_a_model_never_uses_a_law(self):  # a law is checked code, a model is plain data
        self.refused("std/models/planted-model", "std/rewrites/planted-law")

    def allowed(self, src: str, dst: str) -> None:  # `dst` is a real crate of the workspace, or one planted here
        if dst.startswith("std/"):
            self.plant(dst)
        self.plant(src, [dst])
        self.assertEqual(self.kind_errors(), [])

    def test_an_operator_may_use_the_math_base(self):  # a meaning over the reals: exact sums and norms
        self.allowed("std/ops/planted-ops", crate_path("coral-math"))

    def test_an_operator_may_use_the_trusted_real_functions(self):  # exp, sin, cos, pi
        self.allowed("std/ops/planted-ops", crate_path("coral-real-axioms"))

    def test_a_format_may_use_the_math_base(self):  # a stored float's exact value
        self.allowed("std/formats/planted-format", crate_path("coral-math"))

    def test_a_law_may_use_the_math_base(self):
        self.allowed("std/rewrites/planted-law", crate_path("coral-math"))

    def test_a_law_may_use_an_operator(self):
        self.allowed("std/rewrites/planted-law", "std/ops/planted-ops")

    def test_a_kernel_library_may_use_the_math_base(self):  # a host kernel's proofs: index and row lemmas
        self.allowed("std/kernels/planted-kernels", crate_path("coral-math"))

    def test_a_kernel_library_may_be_verified(self):  # a host kernel is verified code
        self.plant("std/kernels/planted-kernels")
        self.t.dep_line("std/kernels/planted-kernels", "vstd.workspace = true")
        self.assertEqual(self.kind_errors(), [])

    def test_a_kernel_library_never_uses_the_trusted_base(self):  # its launch digest comes from coral-runtime-plugin
        self.plant("std/kernels/planted-kernels", [crate_path("coral-tcb")])
        errs = self.kind_errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn("`coral-planted-kernels` -> `coral-tcb`", errs[0])
        self.assertIn("layer `std/kernels`", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")
