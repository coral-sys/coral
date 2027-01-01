"""Lint controls: class BoundaryLayers (run by tools/test_lint.py; shared harness in lint_harness.py). The serving boundary
in strata: Layer 1 (runtime/requests) uses only itself; the plain crates above the boundary use Layer 1 and each other, and an application
the roots (engines/shared), the only checked crates plain Rust uses. Every planted crate lives in the real directory of its kind, so the real layer judges it."""

from __future__ import annotations

import re
import tomllib

from lint_harness import Base, crate_path, crates_by_name

WIRE, WIRE2 = crate_path("coral-runtime-requests", "planted-wire"), crate_path("coral-runtime-requests", "planted-wire2")
CATALOG, BATCHER = crate_path("coral-kernel-mi210"), crate_path("coral-server-scheduling-policy")  # each has a layer of its own, named by its place
MACROS, PARTS = crate_path("coral-kernel-contract-forms"), crate_path("coral-kernel-contract-parts")  # and so has each of these
BOOT = crate_path("coral-server-startup")  # and the boot that the applications share
APP = crate_path("coral-llama31-mi210")  # and each application
WORKER, COMMAND = crate_path("coral-server-worker"), crate_path("coral-server-command")  # and so has each of the serving loop and what every server shares
# One planted crate for each plain layer that holds a whole directory, and the real crate of each that holds one.
PLAIN = {
    "server/frontends": "server/frontends/planted-front",
    CATALOG: CATALOG,
    PARTS: PARTS,
    "std/drafters": "std/drafters/planted-drafter",
    "std/models": "std/models/planted-model",
    "std/planners": "std/planners/planted-planner",
    BATCHER: BATCHER,
    WORKER: "server/worker/planted-serve",
    APP: APP,
    BOOT: BOOT,
}
NAMES = {"server/frontends/planted-front": "coral-frontend-planted"}  # the frontends layer's name rule
CHECKED = crate_path("coral-plan-units")  # a checked crate; no plain layer names one but an application's, the roots
SERVING, OPEN = crate_path("coral-runtime-serving"), crate_path("coral-device-mi210")
EXECUTOR = crate_path("coral-runtime-executor")  # the traits between a server and an engine: checked, and server/worker may use it
# A root, and a crate inside its directory: cargo's `std/*/*` takes no directory there that is not a crate.
LIBRARY = "std/kernels/planted-library"  # a kernel library in the checked layer, where every new crate of the kind lands
LM = crate_path("coral-shared-mi210")  # the layer that a planted root joins: each card's root has one
ROOT, NESTED = f"{LM}/planted-root", f"{LM}/planted-root/planted-inner"


class BoundaryLayers(Base):
    def plant(self, rel: str, deps: list[str] = ()) -> str:
        """Crate `rel`, made if it is not there, with `deps`; its package name."""
        name = NAMES.get(rel, "coral-" + rel.rsplit("/", 1)[-1])
        if "/planted-" not in rel:
            for d in deps:
                self.t.add_dep(rel, d)
            return self.t.package(rel)
        if rel == NESTED and not (self.t.root / ROOT).exists():
            self.plant(ROOT)
        self.t.new_crate(rel, name, list(deps))
        return name

    def errors(self) -> list[str]:
        return [e for e in self.t.strata() if not e.startswith("error[unused-edge]")]

    def refused(self, *words: str) -> None:
        """Exactly one finding, and it says each of `words`."""
        errs = self.errors()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        for w in words:
            self.assertIn(w, errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def plain_data(self, layer: str) -> str:
        """What `layer` may use of the plain data: a planted crate of runtime/requests, or the plan's own where its list names that place alone."""
        (uses,) = [x["may_depend_on"] for f in (self.t.root / "config/layers").glob("*.toml") for x in tomllib.loads(f.read_text()).get("layer", []) if x["name"] == layer]
        return WIRE if crate_path("coral-runtime-requests") in uses else crate_path("coral-plan-schema")

    def edge(self, src: str, dst: str, layer: str) -> None:
        self.refused(f"`{self.t.package(src)}` -> `{self.t.package(dst)}`", f"layer `{layer}`")

    def users(self, name: str) -> set[str]:
        """The packages of the tree that use package `name`, by any number of normal dependencies."""
        deps = {}
        for f in self.t.root.rglob("Cargo.toml"):
            m = tomllib.loads(f.read_text())
            if "package" in m:
                deps[m["package"]["name"]] = set(m.get("dependencies", {}))
        out, todo = set(), [name]
        while todo:
            d = todo.pop()
            new = {n for n, ds in deps.items() if d in ds} - out
            out |= new
            todo += new
        return out

    def refused_edge(self, src: str, dst: str, *says: str) -> None:
        """`src` -> `dst` is refused with each of `says`, and nothing is refused but what `src` uses or reaches by it, and
        what a crate that uses `src` now reaches through it (coral-server-worker uses the batcher)."""
        errs, a, b = self.errors(), self.t.package(src), self.t.package(dst)
        self.assertTrue(errs)
        users = self.users(a)
        through = lambda e: "is reachable through normal dependencies" in e and re.search(r"`([\w-]+)` -> ", e)[1] in users or e.startswith("error[reach]") and f"{a} -> {b}" in e  # the way it names has this edge
        self.assertEqual([e for e in errs if f"`{a}` -> " not in e and not through(e)], [], "\n".join(errs))
        for w in says:
            found = [e for e in errs if w in e]
            self.assertTrue(found, f"no line says {w!r}:\n" + "\n".join(errs))
            print(f"  [{self._testMethodName}] rejected as expected: {found[0]}")
        self.assertTrue(any(f"`{a}` -> `{b}`" in e for e in errs) or "reachable" in errs[0], "\n".join(errs))

    def test_what_a_server_and_an_executor_exchange_is_judged_as_plain_data(self):  # by hygiene.py's plugin-kinds, though its folder is not under std/
        import hygiene
        self.assertEqual(hygiene.check_plugin_kinds(self.t.root), [])
        self.t.edit("config/layers/399-runtime-requests.toml", "may_depend_on = [\n", f'may_depend_on = [\n  "{EXECUTOR}",\n')
        self.assertTrue(any(f"layer `{crate_path('coral-runtime-requests')}` (plain) may use `{EXECUTOR}` (checked)" in e for e in hygiene.check_plugin_kinds(self.t.root)))

    def test_no_plain_crate_uses_coral_runtime_serving(self):  # generic, so it is not checked as plain Rust would call it: a root is
        for layer, rel in self.cases([*PLAIN.items(), (COMMAND, crate_path("coral-server-command"))]):
            with self.subTest(rel):
                self.plant(rel, [SERVING])
                self.refused_edge(rel, SERVING, f"layer `{layer}` may depend on")

    def test_what_a_root_picked_is_out_of_an_applications_reach(self):  # what tools/api_safety.py lets a root's `impl RootPicks` show rests on this
        rel, root = APP, crate_path("coral-shared-mi210")
        self.t.append(f"{rel}/src/lib.rs", "pub fn past_the_root(c: coral_plan_schema::open::SessionConfig) -> bool { use coral_runtime_serving::RootPicks; coral_shared_mi210::Mi210Lm::cache(&c).is_some() }\n")
        self.t.add_dep(rel, SERVING)
        self.refused_edge(rel, SERVING, f"layer `{APP}` may depend on", f"not `{SERVING}`")
        self.assertIn("impl RootPicks for Mi210Lm {", (self.t.root / root / "src/lib.rs").read_text())  # what the call names is there

    def test_only_a_root_uses_the_session_of_the_roots(self):  # plain Rust has its types from the root that fills them in
        session = crate_path("coral-runtime-root-session")
        for layer, rel in self.cases([*PLAIN.items(), (crate_path("coral-server-device-mi210"),) * 2]):
            with self.subTest(rel):
                self.plant(rel, [session])
                self.refused_edge(rel, session, f"layer `{layer}` may depend on")

    def test_a_root_uses_the_session_of_the_roots(self):  # positive control
        self.plant(ROOT, [crate_path("coral-runtime-root-session")])
        self.assertEqual(self.errors(), [])

    def test_no_plain_crate_but_an_application_uses_a_root(self):
        real = crate_path("coral-shared-mi210")
        for layer, rel, root in self.cases([*((a, b, ROOT) for a, b in PLAIN.items() if a != APP),
                                            (COMMAND, crate_path("coral-server-command"), real)]):
            with self.subTest(rel):
                if root == ROOT:
                    self.plant(ROOT)
                self.plant(rel, [root])
                self.refused_edge(rel, root, f"layer `{layer}` may depend on", f"not `{LM}`")

    def test_no_plain_crate_but_the_server_uses_the_executor(self):
        for layer, rel in self.cases([(a, b) for a, b in PLAIN.items() if a != WORKER]):
            with self.subTest(rel):
                self.plant(rel, [EXECUTOR])
                self.refused_edge(rel, EXECUTOR, f"layer `{layer}` may depend on")

    def test_the_server_uses_the_executor(self):  # positive control
        self.plant(PLAIN[WORKER], [EXECUTOR])
        self.assertEqual(self.errors(), [])

    def test_the_executor_uses_no_checked_crate(self):  # else a precondition could come with it
        self.t.add_dep(EXECUTOR, CHECKED)
        self.edge(EXECUTOR, CHECKED, EXECUTOR)  # its layer is named by its place

    def test_the_shared_boot_uses_no_application_and_no_kernel_table(self):  # what is a vendor's own comes in the value that an application gives
        for app in self.cases((True, False)):
            with self.subTest(app=app):
                dst = self.application() if app else CATALOG
                self.t.add_dep(BOOT, dst)
                self.refused_edge(BOOT, dst, f"layer `{BOOT}` may depend on", f"not `{dst}`")

    def test_the_shared_boot_uses_no_planner(self):  # an application says which one makes its plans; not for the tests either
        for planner, kind in self.cases([(p, k) for p in ("coral-planner-lm", "coral-planner-block-diffusion") for k in ("dependencies", "dev-dependencies")]):
            with self.subTest(planner=planner, kind=kind):
                dst = crate_path(planner)
                self.t.add_dep(BOOT, dst, kind)
                self.refused_edge(BOOT, dst, f"layer `{BOOT}` may depend on", "not `std/planners`")

    def test_a_drafter_uses_no_model_and_a_model_no_other_model(self):
        for layer, dst in self.cases([("std/drafters", PLAIN["std/models"]), ("std/models", crate_path("coral-model-diffusion"))]):
            with self.subTest(layer):
                if dst == PLAIN["std/models"]:
                    self.plant(dst)
                self.plant(PLAIN[layer], [dst])
                self.edge(PLAIN[layer], dst, layer)

    def test_a_model_uses_a_drafter(self):  # positive control
        self.plant(PLAIN["std/models"], [crate_path("coral-drafter-eagle1")])
        self.assertEqual(self.errors(), [])

    def test_the_shared_server_reaches_no_model_by_a_normal_dependency(self):  # its layer lists std/models for the tests
        model = crate_path("coral-model-diffusion")
        self.t.add_dep(BOOT, model)
        errs = self.errors()
        self.assertTrue(errs)
        # The card crates under server/ use the start, so each of them reaches the model too.
        self.assertEqual([e for e in errs if not ("`coral-model-diffusion`" in e and "in `server/*`)" in e)], [], "\n".join(errs))
        self.assertTrue(any("`coral-server-startup` -> `coral-model-diffusion`" in e for e in errs), "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_the_tests_of_the_shared_server_use_models(self):  # positive control: the two of today, and a third
        self.assertIn("coral-model-llama31 ", (self.t.root / BOOT / "Cargo.toml").read_text())
        self.t.add_dep(BOOT, crate_path("coral-model-diffusion"), "dev-dependencies")
        self.assertEqual(self.errors(), [])

    def test_the_scaffold_reaches_no_kernel_crate_by_a_normal_dependency(self):  # it writes files of theirs; its layer lists them for the tests
        scaffold = crate_path("coral-contract-scaffold")
        self.t.add_dep(scaffold, crate_path("coral-kernel-h100"))
        errs = self.errors()
        self.assertTrue(any("`coral-kernel-h100` is reachable through normal dependencies (`deny_reach` for `coral-contract-scaffold`" in e for e in errs), "\n".join(errs))
        self.assertEqual([e for e in errs if "`deny_reach` for `coral-contract-scaffold`" not in e], [], "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_the_backend_reaches_no_crate_of_its_tests_by_a_normal_dependency(self):  # its layer lists tests/driver-arguments for the tests
        self.assertIn("coral-driver-arguments ", (self.t.root / crate_path("coral-backend-compiled") / "Cargo.toml").read_text().split("[dev-dependencies]")[1])
        self.assertEqual(self.errors(), [])  # positive control: as it stands, in the tests alone
        self.t.add_dep(crate_path("coral-backend-compiled"), crate_path("coral-driver-arguments"))
        errs = self.errors()
        self.assertTrue(any("`coral-driver-arguments` is reachable through normal dependencies (`deny_reach` for `*` in `std/*`)" in e and "`coral-backend-compiled`" in e for e in errs), "\n".join(errs))
        self.assertEqual([e for e in errs if "coral-driver-arguments" not in e], [], "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_an_application_never_uses_the_device_plugin(self):  # its card's root does
        self.t.add_dep(APP, OPEN)
        self.refused_edge(APP, OPEN, f"layer `{APP}` may depend on", f"not `{OPEN}`")

    def test_coral_runtime_serving_never_uses_a_plugin(self):  # a root hands it one, as a type
        self.t.add_dep(SERVING, OPEN)
        self.refused_edge(SERVING, OPEN, "group `runtime` may not depend on higher group `std/<kind>`", f"layer `{SERVING}` may depend on")

    def test_a_device_plugin_never_uses_coral_runtime_serving(self):
        self.t.add_dep(OPEN, SERVING)
        errs = [e for e in self.errors() if f"`{self.t.package(OPEN)}` -> " in e]
        self.assertTrue(any("`coral-runtime-execution` is reachable through normal dependencies (`deny_reach` for `*` in `std/*`)" in e
                            for e in errs), "\n".join(errs))

    def test_a_root_uses_no_block_but_coral_runtime_serving_and_no_other_root(self):  # nor does one in a directory further down
        tcb = crate_path("coral-tcb")
        for src, dst, layer in self.cases([(ROOT, CHECKED, CHECKED), (NESTED, CHECKED, CHECKED), (ROOT, tcb, tcb),
                                           (ROOT, NESTED, LM), (NESTED, ROOT, LM)]):
            with self.subTest(f"{src} -> {dst}"):
                for rel in {ROOT, NESTED} & {src, dst}:
                    if not (self.t.root / rel).exists():
                        self.plant(rel)
                self.t.add_dep(src, dst)
                self.refused_edge(src, dst, f"layer `{LM}` may depend on", f"not `{layer}`")

    def test_no_checked_crate_uses_the_frontend_traits(self):  # traits that plain Rust implements: a layer of its own
        traits, kinds = crate_path("coral-frontend-traits"), ("dependencies", "dev-dependencies", "build-dependencies")
        for rel, section in self.cases([(r, k) for r in (ROOT, NESTED, SERVING, CHECKED) for k in kinds]):
            with self.subTest(f"{rel}: {section}"):
                if rel in (ROOT, NESTED):
                    self.plant(rel)
                self.t.add_dep(rel, traits, section)
                errs, edge = self.errors(), f"`{self.t.package(rel)}` -> `{self.t.package(traits)}` ("
                own = [e for e in errs if f"layer `{LM if rel in (ROOT, NESTED) else rel}` may depend on" in e]
                self.assertEqual(len(own), 1, "\n".join(errs))
                # Beside its layer, the tiers may refuse the same edge, and nothing else is refused.
                self.assertEqual([e for e in errs if edge not in e or e not in own and "may not depend on higher group" not in e], [])
                print(f"  [{self._testMethodName}] rejected as expected: {own[0]}")

    def test_no_crate_of_layer_1_uses_the_frontend_traits(self):  # so none is reached through one
        self.plant(WIRE, [crate_path("coral-frontend-traits")])
        self.refused_edge(WIRE, crate_path("coral-frontend-traits"), f"group `{crate_path('coral-runtime-requests')}` may not depend on higher group `server`", f"layer `{crate_path('coral-runtime-requests')}` may depend on")

    def test_a_root_joins_a_device_a_library_and_coral_runtime_serving(self):  # positive control
        self.plant(WIRE)
        for root in (ROOT, NESTED):
            self.plant(root, [WIRE, SERVING, OPEN])
            self.t.dep_line(root, "vstd.workspace = true")
        self.assertEqual(self.errors(), [])

    def test_a_plain_crate_never_uses_a_checked_crate(self):
        for layer, rel in self.cases(PLAIN.items()):
            with self.subTest(layer):
                self.plant(rel, [CHECKED])
                self.edge(rel, CHECKED, layer)

    def test_every_kind_of_edge_counts(self):
        name, up = self.t.package(CHECKED), f"../../../{CHECKED}"
        for section, line in self.cases([
            ("dev-dependencies", f'{name} = {{ path = "{up}" }}'),
            ("build-dependencies", f'{name} = {{ path = "{up}" }}'),
            ("dependencies", f'{name} = {{ path = "{up}", optional = true }}'),
            ("dependencies", f'harmless = {{ path = "{up}", package = "{name}" }}'),
            ("target.'cfg(windows)'.dependencies", f'{name} = {{ path = "{up}" }}'),
            ("target.'cfg(unix)'.dev-dependencies", f'harmless = {{ path = "{up}", package = "{name}", optional = false }}'),
        ]):
            with self.subTest(f"{section}: {line}"):
                rel = PLAIN[WORKER]
                self.plant(rel)
                self.t.dep_line(rel, line, section)
                self.edge(rel, CHECKED, WORKER)

    def test_a_checked_crate_through_another_plain_crate(self):  # the edge of the crate in the middle is refused
        self.plant(PLAIN["server/frontends"], [CHECKED])
        self.plant(BOOT, [PLAIN["server/frontends"]])
        self.edge(PLAIN["server/frontends"], CHECKED, "server/frontends")

    def test_the_serving_loop_uses_no_frontend(self):  # server/startup puts one before it: who takes the loop with an executor of their own links no HTTP server
        self.plant(PLAIN["server/frontends"])
        self.plant(PLAIN[WORKER], [PLAIN["server/frontends"]])
        self.edge(PLAIN[WORKER], PLAIN["server/frontends"], WORKER)

    def test_verify_true_takes_no_crate_out(self):
        rel = PLAIN[WORKER]
        self.plant(rel, [CHECKED])
        self.t.append(f"{rel}/Cargo.toml", "\n[package.metadata.verus]\nverify = true\n")
        self.edge(rel, CHECKED, WORKER)

    def test_a_plain_crate_never_uses_a_test_crate(self):  # what a test crate may use would come with it
        self.plant(PLAIN[WORKER], [crate_path("coral-test-plans")])
        self.refused_edge(PLAIN[WORKER], crate_path("coral-test-plans"), f"layer `{WORKER}` may depend on")

    def test_the_server_never_uses_the_checked_prefix_tree(self):  # beside the batcher, which it may use
        rel, radix = crate_path("coral-server-command"), crate_path("coral-policy-prefix-cache")
        self.t.add_dep(rel, radix)
        self.refused_edge(rel, radix, f"layer `{COMMAND}` may depend on")

    def test_the_server_never_uses_the_trusted_crate(self):  # its digest comes from the target, which has its root's
        rel, tcb = crate_path("coral-server-command"), crate_path("coral-tcb")
        self.t.add_dep(rel, tcb)
        self.edge(rel, tcb, COMMAND)

    def test_the_batcher_uses_no_vstd(self):  # its layer is not the checked policies', which may
        self.t.dep_line(BATCHER, "vstd.workspace = true")
        self.refused("`coral-server-scheduling-policy`", "vstd")

    def test_plain_crates_use_layer_1_and_an_application_a_root(self):  # positive control
        for rel in (WIRE, ROOT, NESTED):
            self.plant(rel)
        for layer, rel in PLAIN.items():
            data = self.plain_data(layer)
            if self.t.package(data) not in (self.t.root / rel / "Cargo.toml").read_text() if (self.t.root / rel).exists() else True:
                self.plant(rel, [data])
        app = self.application((LM, "std/models", "std/planners", WORKER, CATALOG, BATCHER))
        self.t.add_dep(BOOT, PLAIN["server/frontends"])
        for rel in (ROOT, NESTED, CATALOG, PLAIN["std/models"], PLAIN["std/planners"], BATCHER, PLAIN[WORKER]):
            self.t.add_dep(app, rel)
        for src, dst in ((CATALOG, MACROS), (CATALOG, PARTS), (PARTS, MACROS)):  # a contract, and the part it calls
            if self.t.package(dst) not in (self.t.root / src / "Cargo.toml").read_text():
                self.t.add_dep(src, dst)
        self.assertEqual(self.errors(), [])

    def test_no_checked_or_trusted_crate_uses_the_contract_forms(self):  # every crate of core/ and support/, and a checked kernel library
        core = sorted(rel for rel in crates_by_name().values() if rel.startswith(("core/", "support/")))
        self.assertIn(crate_path("coral-tcb"), core)
        for rel in self.cases([LIBRARY, crate_path("coral-kernel-host"), *core]):
            with self.subTest(rel):
                if rel == LIBRARY:
                    self.plant(rel)
                self.t.add_dep(rel, MACROS)
                self.refused_edge(rel, MACROS, "may depend on", f"not `{MACROS}`")

    def test_no_checked_kernel_library_uses_the_parts_and_no_part_uses_one(self):
        for src, dst, layer in self.cases([(LIBRARY, PARTS, "std/kernels"), (PARTS, LIBRARY, PARTS)]):
            with self.subTest(f"{src} -> {dst}"):
                self.plant(LIBRARY)
                self.t.add_dep(src, dst)
                self.edge(src, dst, layer)

    def test_the_contract_forms_use_nothing(self):  # the attributes run inside the compiler: no crate of ours, no outside one
        for section in self.cases(("dependencies", "dev-dependencies", "build-dependencies")):
            with self.subTest(section):
                self.plant(WIRE)
                self.t.add_dep(MACROS, WIRE, section)
                self.edge(MACROS, WIRE, MACROS)

    def test_the_contract_forms_use_no_outside_crate(self):
        self.t.dep_line(MACROS, 'libc = "0.2"')
        self.refused(f"`{self.t.package(MACROS)}`", "libc")

    def test_layer_1_uses_nothing_but_layer_1(self):
        for dst, section in self.cases([(CHECKED, "dependencies"), (CHECKED, "dev-dependencies"), (CHECKED, "build-dependencies"),
                                        (crate_path("coral-tcb"), "dependencies"), (crate_path("coral-runtime-serving"), "dependencies")]):
            with self.subTest(f"{section}: {dst}"):
                self.plant(WIRE)
                self.t.add_dep(WIRE, dst, section)
                errs = self.errors()
                edge = f"`coral-planted-wire` -> `{self.t.package(dst)}`"
                self.assertTrue(any(edge in e and f"layer `{crate_path('coral-runtime-requests')}`" in e for e in errs), "\n".join(errs))
                self.assertTrue(all("`coral-planted-wire` -> " in e for e in errs), "\n".join(errs))  # what the crate reaches

    def test_layer_1_uses_no_outside_crate(self):
        for line, name in self.cases([("vstd.workspace = true", "vstd"), ('libc = "0.2"', "libc")]):
            with self.subTest(name):
                self.plant(WIRE)
                self.t.dep_line(WIRE, line)
                self.refused("`coral-planted-wire`", name)

    def test_layer_1_crates_use_each_other(self):  # positive control
        self.plant(WIRE)
        self.plant(WIRE2, [WIRE])
        self.assertEqual(self.errors(), [])
