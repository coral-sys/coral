"""Lint controls: class OutsideClients (run by tools/test_lint.py; shared harness in lint_harness.py). An outside crate that stands for a client starts Coral's session
through coral-runtime-serving: `coral-runtime-session`, which that is built on, is no supported interface. Rust can name a crate only when the manifest does, so the manifests of
tests/external are asked. verus-lint cannot: those crates are no members of the workspace."""

from __future__ import annotations

import tomllib
import unittest

from lint_harness import WS

HELD = "coral-runtime-session"
# The probes: each drives the session by hand to show what no client's call shows. A crate that is a probe in one file and a client in another stands here too.
PROBES = {
    "block-diffusion/run": "the rounds of the loop beside a server's calls: what each step wrote and which pages it held, in its tests",
    "restarted-round": "a loop that no server has",
    "rwkv7/run": "each request's logits and two planted faults, in src/lib.rs; src/served.rs starts the same model as a client does",
    "simulator/eager": "plans with and without graphs on the same calls, in its test",
}


def naming(manifests: dict[str, str]) -> list[str]:
    """The folders whose manifest names the crate coral-runtime-session, under any table and any name that it is given."""
    out = []
    for folder, text in manifests.items():
        m = tomllib.loads(text)
        tables = [t.get(k, {}) for t in (m, *m.get("target", {}).values()) for k in ("dependencies", "dev-dependencies", "build-dependencies")]
        if any(HELD == (d.get("package", n) if isinstance(d, dict) else n) or isinstance(d, dict) and str(d.get("path", "")).endswith("runtime/session")
               for t in tables for n, d in t.items()):
            out.append(folder)
    return sorted(out)


class OutsideClients(unittest.TestCase):
    def test_only_the_probes_name_the_held_session(self):
        at = WS / "tests" / "external"
        manifests = {f.parent.relative_to(at).as_posix(): f.read_text() for f in at.rglob("Cargo.toml") if f.parent != at}
        self.assertGreater(len(manifests), 20, "the outside crates are not where this test looks")
        self.assertEqual(naming(manifests), sorted(PROBES), "an outside client starts its session through coral-runtime-serving; a probe that no longer needs the checked execution leaves the list")

    def test_a_client_that_names_it_is_found(self):
        """Each way to name it, and what is no such name."""
        for text, seen in (
            ('[dependencies]\ncoral-runtime-session = { path = "CORAL_ROOT/runtime/session" }\n', True),
            ('[dependencies]\ncoral-runtime-session = "0.1.0"\n', True),
            ('[dev-dependencies]\ncoral-runtime-session = { version = "0.1.0" }\n', True),
            ('[dependencies]\nother = { package = "coral-runtime-session", version = "0.1.0" }\n', True),
            ('[target."cfg(unix)".dependencies]\nother = { path = "CORAL_ROOT/runtime/session" }\n', True),
            ('[dependencies]\ncoral-runtime-serving = { path = "CORAL_ROOT/runtime/serving" }\n# coral-runtime-session\n', False),
        ):
            with self.subTest(text=text):
                self.assertEqual(naming({"planted": text}), ["planted"] if seen else [])
