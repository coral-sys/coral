"""Lint controls: class PlanVerifierLayer (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import LayersCase, crate_path


class PlanVerifierLayer(LayersCase):
    """cargo-strata: the plan verifier (plan/verifier, layer 405) depends on core crates with no vendor
    binding only. It never reaches coral-runtime-plugin, coral-runtime-execution, a plugin, an FFI crate or HTTP, so the CLI and an outside engine can link it alone."""

    def test_never_depends_on_startup(self):
        for part in ("verifier", "ir", "analysis", "units", "dataflow", "devices"):
            with self.subTest(part):
                self.t.reset()
                self.edge(crate_path(f"coral-plan-{part}"), crate_path("coral-runtime-plugin"))

    def test_a_part_never_depends_on_one_beside_or_above_it(self):
        for src, dst in (("ir", "analysis"), ("analysis", "units"), ("units", "dataflow"), ("units", "devices"), ("devices", "dataflow"),
                         ("dataflow", "verifier")):
            with self.subTest(src):
                self.t.reset()
                self.edge(crate_path(f"coral-plan-{src}"), crate_path(f"coral-plan-{dst}"))

    def test_never_depends_on_the_engine(self):
        self.edge(crate_path("coral-plan-verifier"), crate_path("coral-runtime-execution"))

    def test_never_depends_on_vendor_ffi(self):
        self.edge(crate_path("coral-plan-verifier"), crate_path("coral-driver-hip"))

    def layer_refused(self, dst: str) -> None:
        """A plugin or HTTP crate sits in a higher group too, so the edge also breaks the tier axis; this checks only
        that the layer axis refuses it, once."""
        src = crate_path("coral-plan-verifier")
        self.t.add_dep(src, dst, "dependencies")
        errs = self.t.strata()
        layer = [e for e in errs if f"layer `{src}` may depend on" in e]
        self.assertEqual(len(layer), 1, "\n".join(errs))
        self.assertIn(f"`{self.t.package(src)}` -> `{self.t.package(dst)}`", layer[0])
        print(f"  [{self._testMethodName}] rejected as expected: {layer[0]}")

    def test_never_depends_on_a_plugin(self):
        self.layer_refused(crate_path("coral-decode-rules"))

    def test_never_depends_on_http(self):
        self.layer_refused(crate_path("coral-frontend-openai"))
