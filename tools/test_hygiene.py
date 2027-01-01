#!/usr/bin/env python3
"""Negative-control tests for coral/tools/hygiene.py."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from unittest import mock
from pathlib import Path

import hygiene
import claim_ledger
import wall_clock

WS = Path(__file__).resolve().parents[1]
# llm-eq's list of private words, or for a tree of coral/ alone a made-up one: the tests plant their own words.
WORDS = WS / "tools/made_up_words.py" if hygiene.alone(WS) else WS.parent / "ci/public_text_check.py"
RULE = "its subject is a rule that is asked in llm-eq alone and reads paths by ci/named_paths.py"
LEFT_OUT = {"test_private_path_is_refused_in_any_file": "its subject is which paths llm-eq's own list, ci/public_text_check.py, names",
            "test_a_path_that_is_gone_is_refused_in_every_kind_of_text": RULE,
            "test_a_folder_of_rules_and_a_link": RULE,
            "test_a_path_joined_from_pieces": RULE,
            "test_what_is_right_passes": RULE,
            "test_the_kinds_that_are_not_asked_and_their_neighbours_that_are": RULE,
            "test_before_a_merge_what_the_base_says_too_is_mains": RULE,
            } if hygiene.alone(WS) else {}


def setUpModule():
    if hygiene.alone(WS):
        spec = hygiene.importlib.util.spec_from_file_location("public_text_check", WORDS)
        hygiene.public_text_check = hygiene.importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hygiene.public_text_check)
        print(f"LEFT OUT in a tree of coral/ alone: {len(LEFT_OUT)} test(s)" + "".join(f"\n  {t}: {why}" for t, why in LEFT_OUT.items()))



class SideBySide(unittest.TestCase):
    """The rules run in processes of their own; what comes back is as if they had run one behind the other."""

    def test_the_order_of_findings_and_of_what_is_printed(self):
        def rule(name, wait):
            def run():
                time.sleep(wait)
                print(f"note {name}")
                print(f"warning {name}", file=sys.stderr)
                return [f"{name}: one", f"{name}: two"]
            return run
        rules = [rule("a", 0.3), rule("b", 0), rule("c", 0.1), rule("d", 0)]
        said = []
        for lanes in (1, 3):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                said.append((hygiene.side_by_side(rules, lanes), out.getvalue(), err.getvalue()))
        self.assertEqual(said[0], said[1])
        self.assertEqual(said[1][0][:3], ["a: one", "a: two", "b: one"])

    def test_a_rule_that_falls_is_no_clean_tree(self):  # must fail
        def broken():
            raise RuntimeError("planted")
        for lanes in (1, 2):
            with self.assertRaisesRegex(RuntimeError, "planted"):
                hygiene.side_by_side([list, broken, list], lanes)

    def test_a_glob_meets_what_it_met(self):
        files = ["a/b.rs", "a/b/c.rs", "a/bc.rs", "ab.rs", "std/kernels/x/src/lib.rs", "std/kinds.rs", "z"]
        names = hygiene._Names(files)
        for g in ("a/b.rs", "a/none.rs", "a/*.rs", "a/**", "**/c.rs", "a/**/c.rs", "a/b?.rs", "a/b[!c].rs", "std/k{ernels,inds}/**", "std/k{ernels/x,inds}*", "none/**", "?", "**", "a", "a/b", "{a,z}", "[yz]"):
            self.assertEqual(names.some(g), any(re.match(hygiene._glob_regex(g) + r"\Z", f) for f in files), g)


class HygieneControls(unittest.TestCase):
    def test_real_workspace_passes(self):
        self.assertEqual(hygiene.check_all(WS), [])

    @staticmethod
    def _structural_tree(root: Path) -> None:
        """Every structural rule at its pins, and the zone groups: the pass state of no-exceptions."""
        (root / "config/lint-rules").mkdir(parents=True, exist_ok=True)
        for rid, pins in hygiene.STRUCTURAL_RULES.items():
            text = f'[ast.rules.{rid}]\nkind = "crate_hygiene"\nlevel = "deny"\n'
            for key, want in pins.items():
                if want is not None:
                    text += f"{key} = {json.dumps(want)}\n"
            (root / "config/lint-rules" / f"{rid}.toml").write_text(text)
        (root / "strata.toml").write_text('[[group]]\nname = "core"\ndir = "core"\n\n[[group]]\nname = "plan"\n'
                                          'dir = "plan"\nexclude_dirs = ' + json.dumps(hygiene.ZONE_CARVE_OUTS["plan"]) + "\n")

    def test_no_exceptions_negative_controls(self):  # one plant per exception key and per pin; each alone is refused
        plants = {f"{k} = [\"x\"]": f"has an exception list ({k})" for k in hygiene.EXCEPTION_KEYS}
        plants.update({
            'exclude = ["core/legacy/**"]': "has exclude = ['core/legacy/**']; it is pinned to None",
            'overridable = true': "has an exception list (overridable)",
            'forbid_identifiers = { pattern = "x", alias_allow = ["y"] }': "exception list (forbid_identifiers.alias_allow)",
        })
        for plant, needle in plants.items():
            with self.subTest(plant=plant), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self._structural_tree(root)
                self.assertEqual(hygiene.check_no_exceptions(root), [])  # pass control
                rule = root / "config/lint-rules" / "no-decoding-vocab.toml"
                key = plant.split(" =")[0]
                rule.write_text("\n".join(ln for ln in rule.read_text().splitlines() if not ln.startswith(key + " ="))
                                + "\n" + plant + "\n")
                errs = hygiene.check_no_exceptions(root)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(needle, errs[0])
        with tempfile.TemporaryDirectory() as d:  # the pins: include narrowed, level lowered, exclude widened, zone
            root = Path(d)
            self._structural_tree(root)
            rules = root / "config/lint-rules"
            (rules / "engines-size.toml").write_text((rules / "engines-size.toml").read_text()
                                                     .replace('["engines/**", "cli/**"]', '["cli/**"]'))
            (rules / "layer-purity.toml").write_text((rules / "layer-purity.toml").read_text()
                                                     .replace('level = "deny"', 'level = "warn"'))
            (rules / "no-blas-vendor-words.toml").write_text((rules / "no-blas-vendor-words.toml").read_text()
                                                             .replace('["support/sha256/**", ', '["core/x/**", "support/sha256/**", '))
            plain = (rules / "public-surface-plain.toml").read_text()  # no crate is left out, a trusted one included, and of the facade its one file alone
            (rules / "public-surface-plain.toml").write_text(plain.replace('["std/src/lib.rs"]', '["std/src/**"]'))
            wire = (rules / "wire-data-only.toml").read_text()  # one more type or derive would loosen the rule
            (rules / "wire-data-only.toml").write_text(wire.replace('"std::vec::Vec"', '"std::vec::Vec", "std::sync::Arc"')
                                                       .replace('"Clone"', '"Clone", "Serialize"'))
            (root / "strata.toml").write_text((root / "strata.toml").read_text() + '\n[[group]]\nname = "engines"\n'
                                              'dir = "engines/{model}"\nexclude = ["coral-special"]\n')
            errs = hygiene.check_no_exceptions(root)
            self.assertEqual(len(errs), 7, errs)
            self.assertIn("`engines-size` has include = ['cli/**']; it is pinned to ['engines/**', 'cli/**']", errs[0])
            self.assertIn("`layer-purity` has level 'warn'", errs[1])
            self.assertIn("`no-blas-vendor-words` has exclude = ['core/x/**', 'support/sha256/**', 'support/real-axioms/**']", errs[2])
            self.assertIn("`public-surface-plain` has exclude = ['std/src/**']; it is pinned to ['std/src/lib.rs']", errs[3])
            self.assertIn("`wire-data-only` has derives = ['Clone', 'Serialize'", errs[4])
            self.assertRegex(errs[5], "`wire-data-only` has types = .*'std::vec::Vec', 'std::sync::Arc'\\]; it is pinned")
            self.assertIn("no-exceptions: strata.toml zone `engines` has exclude", errs[6])
            (rules / "no-decoding-vocab.toml").unlink()
            self.assertIn("structural rule `no-decoding-vocab` is missing", "\n".join(hygiene.check_no_exceptions(root)))

    def test_crate_sources_negative_controls(self):
        """The first negative control: vstd from another repository, in two lines of the workspace's manifest."""
        vstd = '[patch."https://github.com/verus-lang/verus.git"]\nvstd = { git = "https://example.com/other.git" }\n'
        root = '[workspace]\nmembers = []\n'
        for rel, text, key in (("Cargo.toml", root + vstd, "patch"), ("core/x/Cargo.toml", '[package]\nname = "x"\n[patch.crates-io]\na = { path = "a" }\n', "patch"),
                               ("Cargo.toml", root + '[replace]\n"a:1.0.0" = { path = "a" }\n', "replace"), (".cargo/config.toml", vstd, "patch"), (".cargo/config", 'paths = ["a"]\n', "paths"),
                               ("tests/.cargo/config.toml", '[source.crates-io]\nreplace-with = "a"\n', "source"), ("../.cargo/config.toml", vstd, "patch"),
                               ("Cargo.toml", root, None), (".cargo/config.toml", '[build]\njobs = 4\n', None), ("a/Cargo.toml", '[package]\nname = "a"\n[package.metadata.x]\npatch = 1\n', None)):
            with self.subTest(rel, key=key), tempfile.TemporaryDirectory() as d:
                ws = Path(d) / "coral"
                ws.mkdir()
                (ws / rel).parent.mkdir(parents=True, exist_ok=True)
                (ws / rel).write_text(text)
                errs = hygiene.check_crate_sources(ws)
                self.assertEqual(len(errs), 0 if key is None else 1, errs)
                if key:
                    self.assertIn(f"`{key}` puts another crate in the place", errs[0])
        # A crate with a vstd, or a hyper, of its own, and a build script out of sight.
        own, there = 'vstd = { git = "https://example.com/other.git", rev = "00" }', "is another vstd than the workspace's"
        for rel, text, says in (("std/x", f"[dependencies]\n{own}\n", there), ("std/x", f"[target.'cfg(all())'.dependencies]\n{own}\n", there), ("core/x", f"[build-dependencies]\n{own}\n", there),
                                ("engines/x/y", '[dependencies]\nvstd = "1"\n', there), ("cli", '[dependencies]\nvstd = "1"\n', there), ("cli", None, "is not `build.rs`"), ("std/x", '[dependencies]\nmine = { package = "vstd", version = "1" }\n', there),
                                ("std/x", '[dependencies]\nhyper = "2"\n', "is another hyper than the workspace's"), ("std/x", None, "is not `build.rs`"),
                                *((f"{top}/x", '[dependencies]\nhyper = "2"\n', "is another hyper than the workspace's") for top in ("support", "graph", "plan", "runtime", "server")),
                                *((at, '[dependencies]\nhyper = "2"\n', "is another hyper than the workspace's") for at in ("tests/block-diffusion-plugins", "tests/simulated-backend", "tests/simulated-driver")),
                                ("std/x", "[dependencies]\nvstd.workspace = true\nhyper = { workspace = true, features = [\"a\"] }\nother = \"1\"\n", None), ("tests/x", f"[dependencies]\n{own}\n", there), ("tests/x", f"[workspace.dependencies]\n{own}\n", there),
                                ("tests/x", '[dependencies]\nvstd = "=1"\nhyper = "2"\n', None), ("tests/x", '[dependencies]\nvstd = { version = "=1", features = ["a"] }\n', None), ("tests/x", '[dependencies]\nvstd = "=2"\n', there),
                                ("tests/x", '[dependencies]\nvstd = { package = "other", version = "=1" }\n', "is another other than"), ("tests/x", '[dependencies]\nmine = { package = "vstd", version = "=1" }\n', None),
                                ("tests/x", '[dependencies]\nvstd = { git = "https://v", rev = "3a", version = "=1" }\n', there), ("std/x", '[dependencies]\nvstd = "=1"\n', there)):
            with self.subTest(rel, text=text), tempfile.TemporaryDirectory() as d:
                ws = Path(d) / "coral"
                (ws / rel).mkdir(parents=True)
                (ws / "Cargo.toml").write_text(root + '[workspace.dependencies]\nvstd = "=1"\nhyper = "1"\n')
                (ws / rel / "Cargo.toml").write_text('[package]\nname = "x"\n' + (text if text is not None else 'build = "scripts/make.rs"\n'))
                errs = hygiene.check_crate_sources(ws)
                self.assertEqual(len(errs), 0 if says is None else 1, errs)
                if says:
                    self.assertIn(says, errs[0])
        self.assertEqual(hygiene.check_crate_sources(WS), [])

    def test_crate_features_negative_controls(self):  # any feature but `mutant` is refused, in every crate
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            man = lambda rel, feats: ((root / rel).mkdir(parents=True),  # noqa: E731
                                      (root / rel / "Cargo.toml").write_text(f'[package]\nname = "x"\n\n[features]\n{feats}'))
            man("support/collections", 'mutant = []\n')
            man("runtime/submission", 'mutant = []\n')
            self.assertEqual(hygiene.check_crate_features(root), [])  # pass control: the switch, trusted crates too
            man("core/tcb/planted-ffi", 'release-claim = []\n')
            man("tests/planted", 'mut-x = ["mutant"]\n')  # a control as a feature, the form before the cfg
            man("std/models/planted", 'fast = []\n')
            man("runtime/planted", 'test-support = []\ndefault = ["mutant"]\nmutant = []\n')
            errs = hygiene.check_crate_features(root)
            self.assertEqual(len(errs), 5, errs)
            self.assertIn("crate-features: core/tcb/planted-ffi/Cargo.toml: feature `release-claim`", errs[0])
            self.assertIn("crate-features: runtime/planted/Cargo.toml: feature `test-support`", errs[1])
            self.assertIn("runtime/planted/Cargo.toml: feature `default`", errs[2])
            self.assertIn("crate-features: std/models/planted/Cargo.toml: feature `fast`", errs[3])
            self.assertIn("crate-features: tests/planted/Cargo.toml: feature `mut-x`", errs[4])
        # These crates have one feature more. Refused: that name in any other crate, another name in one of them, and the feature as the default.
        flag, server, fake = "unverified-test-build", "server/command", "only-by-run-sh"
        for rel, feats, bad in ((server, f"{flag} = []", []), (server, f'{flag} = []\nmutant = []', []), (server, f"{flag}-too = []", [f"{flag}-too"]),
                                (server, f'default = ["{flag}"]\n{flag} = []', ["default"]), ("cli", f'{flag} = ["coral-server-command/{flag}"]', []),
                                ("cli", f'default = ["{flag}"]\n{flag} = []', ["default"]), ("engines/llama31/other", f"{flag} = []", [flag]),
                                ("engines/shared/mi210", f"{flag} = []", [flag]), ("std/rewrites/deepseek4", f"{flag} = []", [flag]), ("runtime/plugin", f"{flag} = []", [flag]),
                                ("tests/fake-driver", f"{flag} = []", [flag]), ("tests/fake-driver", f"{fake} = []", []), ("tests/fake-driver", f"{fake} = []\nfast = []", ["fast"]), ("tests/fake-driver", f'default = ["{fake}"]\n{fake} = []', ["default"]),
                                ("tests/plans", f"{fake} = []", [fake]), (server, f"{fake} = []", [fake]), ("std/backends/hip", f"{fake} = []", [fake]), ("x/tests/fake-driver", f"{fake} = []", [fake]),
                                ("tests/block-diffusion-plugins", f"{flag} = []", [flag]), ("server/startup", f'{flag} = ["coral-server-command/{flag}"]', [flag]),
                                ("engines/llama31/mi210", f"{flag} = []", [flag]), ("engines/gemma3/mi210", f"{flag} = []", [flag]), ("server/devices/mi210", f"{flag} = []", [flag]), ("engines/qwen36/h100-fp8", f"{flag} = []", [flag]), ("std/backends/gpu-init", f"{flag} = []", [flag]),
                                ("server/worker", f'{flag} = ["coral-server-command/{flag}"]', [flag]), (f"x/{server}", f"{flag} = []", [flag])):
            with self.subTest(crate=rel, features=feats), tempfile.TemporaryDirectory() as d:
                (Path(d) / rel).mkdir(parents=True)
                (Path(d) / rel / "Cargo.toml").write_text(f'[package]\nname = "x"\n\n[features]\n{feats}\n')
                errs = hygiene.check_crate_features(Path(d))
                self.assertEqual([e.split("; ")[0] for e in errs], [f"crate-features: {rel}/Cargo.toml: feature `{b}`" for b in bad])
        self.assertEqual(hygiene.check_crate_features(WS), [])
        with tempfile.TemporaryDirectory() as d:  # the crate of the pretend cards may have its own, for it compiles nothing in or out
            (Path(d) / "tests/fake-driver").mkdir(parents=True)
            (Path(d) / "tests/fake-driver/Cargo.toml").write_text(f'[package]\nname = "x"\n\n[features]\n{fake} = ["coral-server-command/{flag}"]\n')
            self.assertEqual([e.split("; ")[0] for e in hygiene.check_crate_features(Path(d))], [f"crate-features: tests/fake-driver/Cargo.toml: feature `{fake}` turns something on"])
        # An optional dependency is a feature with no line in [features], in every table cargo takes one from.
        for table in ("dependencies", "build-dependencies", "build_dependencies", "target.'cfg(unix)'.dependencies"):
            for dep, bad in (('{ version = "1", optional = true }', 1), ("{ workspace = true, optional = true }", 1),
                             ('{ version = "1", optional = false }', 0), ('"1"', 0)):
                with self.subTest(table=table, dep=dep), tempfile.TemporaryDirectory() as d:
                    (Path(d) / "Cargo.toml").write_text(f'[package]\nname = "x"\n\n[{table}]\nplanted = {dep}\n')
                    errs = hygiene.check_crate_features(Path(d))
                    self.assertEqual(len(errs), bad, errs)
                    self.assertTrue(not bad or "dependency `planted` is `optional = true`" in errs[0], errs)

    def test_the_facade_has_features_and_no_code(self):  # one planted fault for each condition, and the same manifest in any other crate
        good = {"Cargo.toml": '[package]\nname = "coral-std"\n[lib]\nname = "coral_std"\n[features]\ndefault = []\na = ["dep:coral-a"]\nb = ["dep:coral-b", "a"]\nfull = ["b"]\n'
                              '[dependencies]\ncoral-a = { path = "kind/a", version = "0.1.0", optional = true }\ncoral-b = { path = "../plan/b", version = "0.1.0", optional = true }\n',
                "src/lib.rs": '//! It says pub fn, struct { and "quotes.\n#![forbid(unsafe_code)]\n#![doc = "fn f() {}"]\n/* enum */ pub mod kind {\n    /// A const.\n    #[cfg(feature = "a")]\n'
                              '    pub mod a {\n        pub use coral_a::{x::Y, z};\n    }\n}\n#[cfg(feature = "b")]\npub use coral_b::W;\n'}

        def refused(change: dict[str, tuple[str, str] | str], at: str = "std") -> list[str]:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d) / "coral"
                files = {f"{at}/{f}": text for f, text in good.items()}
                files |= {f"{at}/kind/a/Cargo.toml": '[package]\nname = "coral-a"\n', f"{at}/kind/a/src/lib.rs": "pub fn own() {}\n", "plan/b/Cargo.toml": '[package]\nname = "coral-b"\n',
                          "../out/Cargo.toml": '[package]\nname = "coral-b"\n'}
                for f, edit in change.items():
                    if isinstance(edit, str):
                        files[f"{at}/{f}"] = edit
                    else:
                        self.assertIn(edit[0], files[f"{at}/{f}"])
                        files[f"{at}/{f}"] = files[f"{at}/{f}"].replace(*edit)
                for f, text in files.items():
                    (ws / f).parent.mkdir(parents=True, exist_ok=True)
                    (ws / f).write_text(text)
                return hygiene.check_crate_features(ws)

        self.assertEqual(refused({}), [])  # pass control: comments and texts that speak of code, a crate below its folder with code of its own
        man, lib = "Cargo.toml", "src/lib.rs"
        plants = [
            ({man: ("default = []", 'default = ["a"]')}, "`default` is not `[]`"), ({man: ("default = []\n", "")}, "`default` is not `[]`"),
            ({man: ('"dep:coral-b", "a"', '"dep:coral-b", "a", "coral-a/fast"')}, "turns on `coral-a/fast`"), ({man: ('"dep:coral-b", "a"', '"dep:coral-b", "a", "coral-a?/fast"')}, "turns on `coral-a?/fast`"),
            ({man: ('"dep:coral-b", "a"', '"dep:coral-b", "a", "dep:serde"')}, "turns on `dep:serde`"),
            ({man: ('full = ["b"]', 'full = ["a"]')}, "`full` does not turn on `b`"), ({man: ('full = ["b"]\n', "")}, "`full` does not turn on `full`"),
            ({man: ('b = ["dep:coral-b", "a"]', 'b = ["a"]')}, "`full` does not turn on `dep:coral-b`"),
            ({man: ('path = "kind/a", version = "0.1.0", optional = true', 'path = "kind/a", version = "0.1.0"')}, "dependency `coral-a` is not"),
            ({man: ('path = "kind/a", ', "")}, "dependency `coral-a` is not"), ({man: ('"kind/a", ', '"kind/a", features = ["fast"], ')}, "dependency `coral-a` is not"),
            ({man: ('"kind/a", ', '"kind/a", package = "other", ')}, "dependency `coral-a` is not"),
            ({man: ('"../plan/b"', '"../../out"')}, "is at `../../out`, which is no crate of the workspace"), ({man: ('"kind/a"', '"kind/gone"')}, "is at `kind/gone`, which is no crate"),
            *(({man: ("[dependencies]", f'[{t}]\nx = {{ path = "kind/a", optional = true }}\n[dependencies]')}, f"it has a table `{t.split('.')[0]}`")
              for t in ("build-dependencies", "dev-dependencies", "target.'cfg(unix)'.dependencies")),
            ({man: ('[lib]\n', '[lib]\npath = "x.txt"\n')}, "it names `path` for its lib"), ({man: ("[lib]", 'build = "x.rs"\n[lib]')}, "it names `build` for its package"),
            ({"src/more.rs": "pub fn f() {}\n"}, "std/src/more.rs is a source file of it"), ({"build.rs": "fn main() {}\n"}, "std/build.rs is a source file of it"), ({"tests/t.rs": ""}, "std/tests/t.rs is a source file of it"),
            *(({f: ""}, f"std/{f} stands in no crate below it") for f in ("engine/a.md", "a.toml", "kernels/new/a.h", "kernels/cpu-ref.old/a.h", "models/configs/old/a.json", "src/a.txt")),  # what a move leaves behind
            *(({lib: ("pub use coral_b::W;", f"pub use coral_b::W;\n{code}")}, "it may hold `pub mod x { .. }` and `pub use`") for code in (
                "pub fn f() {}", "fn f() {}", "pub struct S;", "pub enum E {}", "pub trait T {}", "impl X {}", "pub const C: u8 = 0;", "pub static C: u8 = 0;", "pub type T = u8;",
                "macro_rules! m { () => {} }", "use coral_b::V;", "mod x {}", "pub mod x;", "pub use std::vec::Vec;", "pub use other::V;", "pub use {coral_b::V, std::vec};", "pub use coral_b::*;",
                "pub(crate) use coral_b::V;", "pub extern crate coral_b;", "coral_b::make!();", "}")),
        ]
        for change, says in plants:
            with self.subTest(change=change):
                errs = refused(change)
                self.assertTrue(errs and all(e.startswith("crate-features: std/Cargo.toml: ") for e in errs), errs)
                self.assertTrue(any(says in e for e in errs), errs)
        self.assertEqual(refused({f: "" for f in ("kernels/README.md", "kernels/cpu-ref/x/a.h", "models/configs/a.json", "kind/a/notes/a.md", "README.md")}), [])  # the named folders, and a crate's own
        for place in ("kernels", "kernels/cpu-ref", "kernels/receipts", "kernels/stand-ins", "models/configs"):  # each named one is still in use
            self.assertTrue(any((WS / "std" / place).iterdir()), place)
        for at in ("std/ops/dense", "server/startup", "engines/shared/h100", "sdk", "x/std"):  # the right is that one crate's
            with self.subTest(at=at):
                errs = refused({}, at)
                self.assertEqual(len([e for e in errs if f"{at}/Cargo.toml: feature `" in e]), 4, errs)
                self.assertEqual(len([e for e in errs if "is `optional = true`" in e]), 2, errs)

    def test_nothing_in_the_tree_sets_a_control(self):  # `coral_mut` is set by the control runner alone
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "coral"
            put = lambda rel, text: ((root / rel).parent.mkdir(parents=True, exist_ok=True),  # noqa: E731
                                     (root / rel).write_text(text))
            table = '\n[lints.rust]\nunexpected_cfgs = { level = "warn", check-cfg = ["cfg(coral_mut, values(any()))"] }\n'
            put("Cargo.toml", '[workspace]\n' + table.replace("[lints", "[workspace.lints"))
            put("a/Cargo.toml", '[package]\nname = "a"  # no coral_mut here\n' + table)
            put("a/build.rs", 'fn main() { println!("cargo:rustc-cfg=coral_mutant_check"); } // no coral_mut\n')
            put(".cargo/config.toml", "# coral_mut\n[build]\nrustflags = ['--cfg=coral_mutant_check']\n")
            self.assertEqual(hygiene.check_crate_features(root), [])  # pass control: the declaration, comments, another cfg
            put("b/Cargo.toml", '[package]\nname = "b"\n[profile.release]\nrustflags = [\n  "--cfg",\n  "coral_mut=\\"mut-x\\"",\n]\n')
            put("c/build.rs", 'fn main() { println!("cargo:rustc-cfg=coral_mut=\\"mut-x\\""); }\n')
            put("d/build/main.rs", 'fn main() { println!("cargo::rustc-cfg=coral_mut=\\"mut-x\\""); }\n')
            put("e/build/x/mod.rs", 'pub fn f() { println!("cargo:rustc-cfg=coral_mut=\\"mut-x\\""); }\n')
            put("f/Cargo.toml", '[package]\nname = "f"\nbuild = "src/script/gen.rs"\n')
            put("f/src/script/gen.rs", 'fn main() { println!("cargo:rustc-cfg=coral_mut=\\"mut-x\\""); }\n')
            for cfg in (".cargo/config.toml", "../.cargo/config.toml"):
                put(cfg, "[build]\nrustflags = ['--cfg=coral_mut=\"mut-x\"']\n")
            errs = sorted(hygiene.check_crate_features(root))
            self.assertEqual([e.split(": sets the cfg `coral_mut`")[0] for e in errs],
                             [f"crate-features: {at}" for at in ("../.cargo/config.toml:2", ".cargo/config.toml:2", "b/Cargo.toml:5",
                                                                "c/build.rs:1", "d/build/main.rs:1", "e/build/x/mod.rs:1",
                                                                "f/src/script/gen.rs:1")])

    def test_fake_driver_cfg_negative_controls(self):  # the fake-driver cfg is set only under coral/tests/
        cfg = "coral_" + "fake_driver"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            put = lambda rel, text: ((root / rel).parent.mkdir(parents=True, exist_ok=True),  # noqa: E731
                                     (root / rel).write_text(text))
            put("tests/fake-driver/run.sh", f'RUSTFLAGS="--cfg {cfg}" cargo test\n')
            put("std/drivers/hip/src/lib.rs", f"#[cfg({cfg})]\npub fn f() {{}}\n")
            put("Cargo.toml", f'[workspace.lints.rust]\nunexpected_cfgs = {{ check-cfg = ["cfg({cfg})"] }}\n')
            self.assertEqual(hygiene.check_fake_driver_cfg(root), [])  # pass control: the job, the gate, the check-cfg
            put("tests/simulated-backend/build.rs", f'fn main() {{ println!("cargo:rustc-cfg={cfg}"); }}\n')  # it stands in tests/, and what it says of itself is judged
            put("std/backends/gpu/build.rs", f'fn main() {{ println!("cargo:rustc-cfg={cfg}"); }}\n')
            put(".cargo/config.toml", f'[build]\nrustflags = ["--cfg", "{cfg}"]\n')
            put("tools/release.sh", f"RUSTFLAGS='--cfg={cfg}' cargo build --release -p coral-cli\n")
            errs = hygiene.check_fake_driver_cfg(root)
            self.assertEqual(len(errs), 4, errs)
            for where in ("tests/simulated-backend/build.rs:1", "std/backends/gpu/build.rs:1", ".cargo/config.toml:2", "tools/release.sh:1"):
                self.assertTrue(any(f"fake-driver-cfg: {where}" in e for e in errs), (where, errs))

    def test_agent_folder_negative_controls(self):  # git holds the link to the skills and nothing else of .claude; what it does not track is not asked
        def found(link: str | None = "../.agents/skills", skills: bool = True, untracked: tuple[str, ...] = (), below: str = "", **files: str) -> list[str]:
            with tempfile.TemporaryDirectory() as d:
                top = Path(d)
                ws = top / below
                for rel, text in {"README.md": "x", **({".agents/skills/one/SKILL.md": "one"} if skills else {}), **files, **{u: "{}" for u in untracked}}.items():
                    (ws / rel).parent.mkdir(parents=True, exist_ok=True)
                    (ws / rel).write_text(text)
                if link:
                    (ws / ".claude").mkdir(exist_ok=True)
                    (ws / ".claude/skills").symlink_to(link)
                self.assertEqual(hygiene.check_agent_folder(ws), [], "out of git nothing is tracked")
                for cmd in (["init", "-q"], ["add", "-A", "-f"], *(["rm", "-q", "--cached", str(ws / u)] for u in untracked)):
                    subprocess.run(["git", "-C", d, *cmd], check=True)
                return [e.split(": ")[1] for e in hygiene.check_agent_folder(ws)]
        self.assertEqual(found(), [])  # pass control
        self.assertEqual(found(link=None), [])  # no .claude at all
        self.assertEqual(found(untracked=(".claude/settings.json", ".claude/settings.local.json")), [])  # a contributor's own, ignored or not
        self.assertEqual(found(**{".claude/settings.json": "{}"}), [".claude/settings.json"])
        self.assertEqual(found(link=None, **{".claude/settings.local.json": "{}", ".claude/agents/a.md": "a"}), [".claude/agents/a.md", ".claude/settings.local.json"])
        self.assertEqual(found(link=None, **{".claude/skills": "a file"}), [".claude/skills"])
        self.assertEqual(found(link=None, **{".claude/skills/one/SKILL.md": "a folder with files of its own"}), [".claude/skills/one/SKILL.md"])
        self.assertEqual(found(link=None, **{".claude": "a file"}), [".claude"])
        for other in ("../docs", "../.agents", "/etc", "../.agents/skills/"):
            self.assertEqual(found(link=other), [".claude/skills"], other)
        self.assertEqual(found(skills=False), [".claude/skills"])
        # Where the workspace is the folder coral/ of a larger repository, its own .claude is held to the rule, the one above it is not asked.
        self.assertEqual(found(below="coral", link=None, **{"../.claude/settings.json": "{}"}), [])
        self.assertEqual(found(below="coral", **{"../.claude/settings.json": "{}", ".claude/settings.json": "{}"}), [".claude/settings.json"])

    def test_cfg_built_negative_controls(self):  # every declared cfg has a job that compiles with it, or says why none does
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "coral"
            put = lambda rel, text: ((root / rel).parent.mkdir(parents=True, exist_ok=True),  # noqa: E731
                                     (root / rel).write_text(text))
            lints = 'unexpected_cfgs = {{ level = "warn", check-cfg = [{}] }}\n'
            job = ("tests/x/run.sh", "main.yml", "tests/x/run.sh")
            good = {"one": job, "two": "by hand: a card's own timing build", "ctl": job}
            self.assertEqual(hygiene.check_cfg_built(Path(d), {}), [])  # nothing declared, nothing asked
            put("Cargo.toml", "[workspace.lints.rust]\n" + lints.format('"cfg(one)", "cfg(ctl, values(any()))"'))
            put("a/Cargo.toml", '[package]\nname = "a"\n[lints.rust]\n' + lints.format('"cfg(one)", "cfg(two)"'))
            script, flow = "# builds it\ncfg=one\nRUSTFLAGS='--cfg ctl' cargo check\n", "    run: bash coral/tests/x/run.sh --all\n"
            put("tests/x/run.sh", script)
            put("../.github/workflows/main.yml", flow)
            self.assertEqual(hygiene.declared_cfgs(root), {"one": "Cargo.toml", "ctl": "Cargo.toml", "two": "a/Cargo.toml"})
            self.assertEqual(hygiene.check_cfg_built(root, good), [])  # pass control

            def refused(says: str, table: dict | None = None) -> None:
                (err,) = hygiene.check_cfg_built(root, good if table is None else table)
                self.assertIn(says, err)
            refused("cfg-built: a/Cargo.toml: declares the cfg `two`", {k: v for k, v in good.items() if k != "two"})
            refused("cfg-built: Cargo.toml: declares the cfg `ctl`", {k: v for k, v in good.items() if k != "ctl"})
            refused("has `three`, which no `check-cfg` list declares", {**good, "three": job})
            for why in ("nobody", "by hand:", "by hand: ", "set by : x", "set by Verus"):
                refused("`two` names no job and does not say", {**good, "two": why})
            refused("`two`: tests/x/run.sh does not name it", {**good, "two": job})
            for bad in (script.replace("cfg=one", "# cfg=one"), script.replace("cfg=one", "cfg=one_more")):
                put("tests/x/run.sh", bad)
                refused("`one`: tests/x/run.sh does not name it")
            put("tests/x/run.sh", script)
            for bad in ("# " + flow, flow.replace("/x/", "/y/"), ""):
                put("../.github/workflows/main.yml", bad)
                errs = hygiene.check_cfg_built(root, good)
                self.assertEqual([e.split(":")[1] for e in errs], [" `one`", " `ctl`"], errs)
                self.assertIn("the workflow main.yml does not run `tests/x/run.sh`", errs[0])
            (root / "../.github/workflows/main.yml").unlink()
            (root / "../.github/workflows").rmdir()
            self.assertEqual(hygiene.check_cfg_built(root, good), [])  # a tree of coral/ alone has no jobs to ask
            (root / "../ci").mkdir()
            self.assertEqual(len(hygiene.check_cfg_built(root, good)), 2)  # llm-eq has
            put("../.github/workflows/main.yml", flow)
            (root / "tests/x/run.sh").unlink()
            self.assertEqual(len(hygiene.check_cfg_built(root, good)), 2)  # the script is gone: both of its cfgs

    ASKS = ('[package]\nname = "coral-{}"\n[package.metadata.verus]\nverify = true\n'
            '[package.metadata.coral]\ncheck-api-safety = true\n')

    def test_api_safety_negative_controls(self):  # every root, at any depth, and the executor ask for check-api-safety
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for at in ("engines/shared/first", "engines/shared/group/nested", "engines/one/card-session", "runtime/executor", "runtime/root-session", "runtime/serving", "engines/one/card", "engines/one/card-sessions"):
                (root / at).mkdir(parents=True)
                (root / at / "Cargo.toml").write_text(self.ASKS.format(at.rsplit("/", 1)[-1]), encoding="utf-8")
            for at in ("runtime/serving", "engines/one/card", "engines/one/card-sessions"):  # plain Rust does not use the first, and the others are no root by their place: nobody judges them
                (root / at / "Cargo.toml").write_text('[package]\nname = "coral-other"\n', encoding="utf-8")
            self.assertEqual(hygiene.check_api_safety(root), [])  # pass control
            for at in ("engines/shared/first", "engines/shared/group/nested", "engines/one/card-session", "runtime/executor", "runtime/root-session"):  # each alone, beside one that asks
                f = root / at / "Cargo.toml"
                good = f.read_text(encoding="utf-8")
                for bad in (good.replace("check-api-safety = true\n", ""), good.replace("safety = true", "safety = false"),
                            good.replace("safety = true", 'safety = "true"'), good.replace("verify = true", "verify = false"),
                            good.replace("verify = true\n", "")):
                    with self.subTest(at=at, bad=bad):
                        f.write_text(bad, encoding="utf-8")
                        (err,) = hygiene.check_api_safety(root)
                        self.assertIn(f"api-safety: {at}/Cargo.toml: `coral-{f.parent.name}` is called by plain Rust and must have "
                                      "`check-api-safety = true`", err)
                f.write_text(good, encoding="utf-8")

    def test_api_safety_refuses_an_empty_place(self):  # moved or renamed: nothing would be judged
        with tempfile.TemporaryDirectory() as d:
            for made in ("std", "engines/shared", "engines/shared/first/src", "engines/one/card-session/src"):
                (Path(d) / made).mkdir(parents=True, exist_ok=True)
                errs = hygiene.check_api_safety(Path(d))
                self.assertEqual([e.split(" holds no crate")[0] for e in errs], ["api-safety: engines/shared/", "api-safety: engines/*/*-session/", "api-safety: runtime/executor/", "api-safety: runtime/root-session/"])

    def test_the_pages_verify_command_reaches_the_theorem_and_every_root(self):
        crates = {"core/spec": (), "runtime/execution": ("core/spec",), "runtime/serving": ("runtime/execution",), "engines/shared/card": ("runtime/serving",), "engines/one/card-session": ("runtime/serving",)}
        block = "# x\n\n## Verify with Verus\n\n```bash\n{}\n```\n\n## Next\n\n```bash\ncargo verus build -p engines-shared-card\n```\n"
        both = "cargo verus build -p engines-shared-card \\\n  -p engines-one-card-session"
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d).resolve()
            (ws / "Cargo.toml").write_text(f"[workspace]\nmembers = {json.dumps(list(crates))}\n", encoding="utf-8")
            for at, uses in crates.items():
                (ws / at / "src").mkdir(parents=True)
                (ws / at / "Cargo.toml").write_text(f'[package]\nname = "{at.replace("/", "-")}"\n[dependencies]\n' + "".join(f'{u.replace("/", "-")} = {{ path = "x" }}\n' for u in uses), encoding="utf-8")
            claim = ws / "docs/guarantee/05-what-is-claimed.md"
            claim.parent.mkdir(parents=True)
            claim.write_text("**The one theorem to read first is `theorem_served`** (`runtime/serving/src/claim.rs`). It speaks\n", encoding="utf-8")

            def says(commands: str) -> list[str]:
                (ws / hygiene.GUIDE).write_text(block.format(commands), encoding="utf-8")
                return hygiene.check_verify_command(ws)
            (ws / "README.md").write_text(f"The [guide]({hygiene.GUIDE}).\n", encoding="utf-8")
            self.assertEqual(says(both), [])  # pass control: two crates over two lines
            self.assertEqual(says("cargo verus verify --package=engines-shared-card\ncargo verus build -p engines-one-card-session"), [])
            theorem, first, other = (f"do not reach {x}" for x in ("runtime/serving, which holds `theorem_served`", "engines/shared/card, a serving root", "engines/one/card-session, a serving root"))
            for commands, want in (("cargo verus build -p core-spec\ncargo verus build -p runtime-execution", (theorem, first, other)),  # below the theorem
                                   ("cargo verus build -p engines-shared-card", (other,)), ("cargo verus build -p runtime-serving", (first, other)),
                                   (both + " -p gone", ("`gone`, which is no crate",)), ("cargo build -p engines-shared-card", ("has no `cargo verus build",)),
                                   ("# " + both.replace("\\\n", ""), ("has no `cargo verus build",))):
                with self.subTest(commands=commands):
                    errs = says(commands)
                    self.assertEqual(len(errs), len(want), errs)
                    for e, w in zip(errs, want):
                        self.assertIn(w, e)
            (ws / "README.md").write_text(block.format(both), encoding="utf-8")  # the commands on the front page and no way to the guide: nobody would hold the two equal
            self.assertEqual(says(both), [f"verify-command: README.md does not link {hygiene.GUIDE}, which tells a reader how to check the proofs"])
            (ws / "README.md").write_text(f"The [guide]({hygiene.GUIDE}).\n", encoding="utf-8")
            (ws / hygiene.GUIDE).unlink()
            self.assertIn("has no `cargo verus build", hygiene.check_verify_command(ws)[0])
            root = ws / "engines/shared/card/Cargo.toml"
            good = root.read_text(encoding="utf-8")
            root.write_text(good.replace("[dependencies]", "[dev-dependencies]"), encoding="utf-8")  # a build of the root does not verify what only its tests use
            self.assertIn(theorem, says("cargo verus build -p engines-shared-card")[0])
            root.write_text(good, encoding="utf-8")
            for moved in ("The theorem is `theorem_served`.\n", "**The one theorem to read first is `theorem_served`** (`runtime/gone/src/claim.rs`).\n"):  # other words, and a file in no crate
                claim.write_text(moved, encoding="utf-8")
                (err,) = says(both)
                self.assertIn("does not name the one theorem to read first and its file in a crate", err)

    def plain_data_says(self, at: str, rule: str, layers: str) -> list[str]:
        """What the gate says of a workspace with one crate, at `at`."""
        with tempfile.TemporaryDirectory() as d:
            for f, text in {"Cargo.toml": f'[workspace]\nmembers = ["{at}"]\n', f"{at}/Cargo.toml": '[package]\nname = "coral-planted"\n', "strata.toml": layers,
                            "config/lint-rules/wire-data-only.toml": f'[ast.rules.wire-data-only]\ncrates = ["{rule}"]\n'}.items():
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).write_text(text, encoding="utf-8")
            return hygiene.check_plain_data(Path(d).resolve())

    def test_a_crate_at_a_place_of_plain_data_is_judged_as_plain_data(self):
        from api_safety import LAYER_1
        layer = lambda at, uses="", outside="": f'[[layer]]\nname = "{at}"\ndir = "{at}"\nmay_depend_on = [{uses}]\nexternal_allow = [{outside}]\n'  # noqa: E731
        unnamed, unheld = "wire-data-only.toml does not name its folder", "no layer of config/layers/ holds it as plain data"
        self.assertEqual(len(LAYER_1), 3)
        for place in LAYER_1:
            for at, rule in ((place, place), (f"{place}/planted", f"{place}/**")):  # the crate is the folder, or stands in it
                top, good = place.split("/")[0], layer(place, f'"{place}"')
                self.assertEqual(self.plain_data_says(at, rule, good), [], at)  # pass control
                for why, args, want in (("the rule names another folder", ("std/other/**", good), unnamed), ("no layer", (rule, ""), unheld), ("a layer of the whole top folder", (rule, layer(top)), unheld),
                                        ("a layer that uses checked code", (rule, layer(place, '"core"') + layer("core")), unheld), ("an outside crate", (rule, layer(place, "", '"serde"')), unheld),
                                        ("a layer without a list", (rule, good.replace("may_depend_on", "may_not")), unheld)):
                    with self.subTest(at=at, why=why):
                        (err,) = self.plain_data_says(at, *args)
                        self.assertIn(f"plain-data: `coral-planted` stands at {at}, ", err)
                        self.assertIn(want, err)
            (err,) = self.plain_data_says(place, f"{place}/**", layer(place))  # `/**` names what stands in the folder, and not a crate that is the folder
            self.assertIn(unnamed, err)
        self.assertEqual(self.plain_data_says("std/other/planted", "runtime/requests/**", ""), [])  # no such place: not asked

    def test_every_file_of_a_trusted_crate_is_counted_or_named(self):
        self.assertEqual(hygiene.check_trusted_counted(WS), [])
        files = [rel for rel, _ in hygiene.walk_files(WS, {".rs"})]
        for at in (*hygiene.TRUSTED_IN_PART, "std/kernels/contract-parts"):  # one file more in a crate counted in part; the last is counted whole, by a glob over src/
            with self.subTest(more=at):
                (err,) = hygiene.check_trusted_counted(WS, [*files, f"{at}/planted.rs"])
                self.assertIn(f"trusted-counted: {at} is trusted", err)
                self.assertIn("neither counted nor left out by name", err)
        gone = "std/kernels/h100/src/places.rs"
        self.assertIn(gone, files)
        self.assertEqual(len(hygiene.check_trusted_counted(WS, [f for f in files if f != gone])), 1)  # one less: the number follows
        self.assertEqual(hygiene.check_trusted_counted(WS, [*files, "std/kernels/contract-parts/tests/planted.rs", "std/kernels/contract-parts/vendor/planted.rs", "std/kernels/h100/src/catalog/planted.rs"]), [])

    def test_the_list_of_the_tests_takes_no_served_crate(self):
        """Else a crate that a server links would leave the size of the trusted code by a line in another list."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config/lint-rules").mkdir(parents=True)
            texts = {f: (WS / "config/lint-rules" / f).read_text(encoding="utf-8") for f in ("crate-classes.toml", "tcb-inventory.toml", "tcb-test-inventory.toml")}
            files = [rel for rel, _ in hygiene.walk_files(WS, {".rs"})]
            line = '  "support/sha256/**",'
            self.assertEqual(texts["tcb-inventory.toml"].count(line), 1)
            for moved in (False, True):
                now = dict(texts)
                if moved:
                    now["tcb-inventory.toml"] = texts["tcb-inventory.toml"].replace(line, "  #")
                    now["tcb-test-inventory.toml"] = texts["tcb-test-inventory.toml"].replace("\ninclude = [\n", f"\ninclude = [\n{line}\n")
                for f, text in now.items():
                    (Path(d) / "config/lint-rules" / f).write_text(text, encoding="utf-8")
                errs = hygiene.check_trusted_counted(Path(d), files)
                self.assertEqual(len(errs), int(moved), errs)
                self.assertTrue(all("support/sha256/** stands in" in e and "not under tests/" in e for e in errs), errs)

    def test_a_new_trusted_crate_is_counted_whole(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config/lint-rules").mkdir(parents=True)
            texts = {f: (WS / "config/lint-rules" / f).read_text(encoding="utf-8") for f in ("crate-classes.toml", "tcb-inventory.toml", "tcb-test-inventory.toml")}
            files = [rel for rel, _ in hygiene.walk_files(WS, {".rs"})]
            (Path(d) / "config/lint-rules/tcb-test-inventory.toml").write_text(texts["tcb-test-inventory.toml"], encoding="utf-8")
            for at in ("support/planted", "std/planted/one"):
                for counted, new, says in (((), ("src/lib.rs",), "1 of its 1 files"), (("src/lib.rs",), ("src/lib.rs", "src/more.rs"), "1 of its 2 files"), (("**",), ("src/lib.rs", "src/more.rs"), "")):
                    with self.subTest(at=at, counted=counted):
                        for f, head, items in (("crate-classes.toml", "\ntrusted = [\n", [at]), ("tcb-inventory.toml", "\ninclude = [\n", [f"{at}/{c}" for c in counted])):
                            self.assertEqual(texts[f].count(head), 1)
                            (Path(d) / "config/lint-rules" / f).write_text(texts[f].replace(head, head + "".join(f'  "{x}",\n' for x in items)), encoding="utf-8")
                        errs = hygiene.check_trusted_counted(Path(d), [*files, *(f"{at}/{x}" for x in new)])
                        self.assertEqual([says in e and f"trusted-counted: {at} is trusted" in e for e in errs], [True] if says else [], errs)

    def test_api_safety_refuses_every_link(self):  # cargo and rustc follow one; the search and verus-lint do not
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for at in ("engines/shared/first", "engines/one/card-session", "runtime/executor", "runtime/root-session", "std/elsewhere/quiet", "std/elsewhere/model/card-session"):
                (root / at / "src").mkdir(parents=True)
                (root / at / "Cargo.toml").write_text(self.ASKS.format("x"), encoding="utf-8")
                (root / at / "src/lib.rs").write_text("mod sub;\n", encoding="utf-8")
            (root / "std/elsewhere/link").symlink_to(root / "std/elsewhere/quiet")
            self.assertEqual(hygiene.check_api_safety(root), [])  # pass control: no link under engines/shared
            for link, to in (("engines/shared/second", "std/elsewhere/quiet"), ("engines/shared/first/src/sub.rs", "std/elsewhere/quiet/src/lib.rs"),
                             ("engines/shared/first/src/deep", "std/elsewhere/quiet/src"), ("engines/one/card-session/src/deep", "std/elsewhere/quiet/src"), ("engines/two/card-session", "std/elsewhere/quiet"), ("engines/three", "std/elsewhere/model"), ("runtime/executor/src/deep", "std/elsewhere/quiet/src"),
                             ("engines/shared/first/src/gone.rs", "std/nowhere.rs")):
                with self.subTest(link):
                    (root / link).parent.mkdir(exist_ok=True)
                    (root / link).symlink_to(root / to)
                    (err,) = hygiene.check_api_safety(root)
                    self.assertIn(f"api-safety: {link} is a symbolic link", err)
                    (root / link).unlink()
            (root / "engines/shared").rename(root / "std/real")
            (root / "engines/shared").symlink_to(root / "std/real")
            self.assertIn("api-safety: engines/shared is a symbolic link", "\n".join(hygiene.check_api_safety(root)))

    def test_roots_prints_every_root(self):  # what tools/bar.sh asks for
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(hygiene.main(["--workspace", d, "--roots"]), 1)
            self.assertIn("engines/shared/ holds no crate", err.getvalue())
            for at in ("engines/shared/first", "engines/shared/group/nested", "engines/one/card-session", "runtime/executor", "runtime/root-session"):
                (Path(d) / at).mkdir(parents=True)
                (Path(d) / at / "Cargo.toml").write_text(self.ASKS.format(at.replace("/", "-") if at.startswith("runtime/") else at.rsplit("/", 1)[-1]), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(hygiene.main(["--workspace", d, "--roots"]), 0)
            self.assertEqual(out.getvalue().split(), ["coral-first", "coral-nested", "coral-card-session", "coral-runtime-executor", "coral-runtime-root-session"])

    def test_example_tests_negative_controls(self):  # an example's tests run only through a test target of its name
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            put = lambda rel, text="": ((root / rel).parent.mkdir(parents=True, exist_ok=True),  # noqa: E731
                                        (root / rel).write_text(text))
            for f in ("Cargo.toml", "examples/run.rs", "examples/run/m.rs", "examples/dir/main.rs", "tests/other.rs"):
                put(f"tools/a/{f}")
            put("docs/examples/x.md")  # no crate
            errs = hygiene.check_example_tests(root)
            self.assertEqual(len(errs), 2, errs)
            self.assertIn("`tests/dir`", errs[0])
            self.assertIn("`tests/run`", errs[1])
            put("tools/a/tests/run.rs")
            put("tools/a/tests/dir/main.rs")
            self.assertEqual(hygiene.check_example_tests(root), [])  # pass control

    def test_the_cpu_device_and_the_vendors_drivers_share_no_right(self):
        """Read off the files."""
        def layer(name):
            found = [x for f in sorted((WS / "config/layers").glob("*.toml")) for x in tomllib.loads(f.read_text()).get("layer") or [] if x["name"] == name]
            self.assertEqual(len(found), 1, name)
            return found[0]
        # The CPU device leaves runtime/submission: it may use that crate, and of what it may use there only a part. A vendor's driver has nothing of it.
        was, cpu, vendors = layer("runtime/submission"), layer("tests/simulated-driver"), layer("std/drivers")
        self.assertLessEqual(set(cpu["may_depend_on"]) - {"runtime/submission"}, set(was["may_depend_on"]))
        self.assertLessEqual(set(cpu["external_allow"]), set(was["external_allow"]))
        self.assertEqual((cpu["external_build"], set(cpu["may_depend_on"]) & set(vendors["may_depend_on"])), (was["external_build"], set()))

    # {layer: (what it may use, how its crates are: checked, plain, macros)}: the kinds that the planted trees below begin with.
    KINDS = {"runtime/requests": (["runtime/requests"], "plain"), "std/ops": ([], "checked"), "std/rewrites": (["std/ops"], "checked"), "std/kernels": (["std/rewrites", "std/ops"], "checked"),
             "std/kernels/macros": ([], "macros"), "std/models": (["runtime/requests"], "plain"), "std/devices": (["std/kernels", "runtime/requests"], "checked"),
             "engines/shared/mi210": (["std/devices", "runtime/requests", "runtime/planted"], "checked"), "engines/shared/h100": (["std/devices", "runtime/requests"], "checked"), "server/worker": (["runtime/executor", "runtime/requests"], "plain"),
             "server/devices/mi210": (["engines/shared/mi210"], "plain"), "engines/one/mi210": (["std/models", "engines/shared/mi210", "server/worker", "server/devices/mi210"], "plain"),
             "cli": (["engines/one/mi210", "server/worker"], "plain"), "runtime/planted": ([], "checked"), "runtime/executor": ([], "checked")}

    def kinds_say(self, more: dict | None = None, edit=lambda name, text: text, crates: dict[str, str] | None = None, verified: tuple[str, ...] = ()) -> list[str]:
        """What the rule says of config/layers/ with KINDS and `more`, a crate `a` in each layer that has a word for it (`crates`: {folder: how it is} beside them); `edit` changes a layer's file.
        `verified`: the trusted crates that are checked all the same."""
        kinds = {**self.KINDS, **(more or {})}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config/layers").mkdir(parents=True, exist_ok=True)
            for i, (k, (uses, _)) in enumerate(kinds.items()):
                inside = [x for x in kinds if x.startswith(f"{k}/")]
                inside = [x for x in inside if not any(x.startswith(f"{y}/") for y in inside)]
                own = f"exclude_dirs = {json.dumps(inside)}\n" if k.startswith("server/") else "" if k.startswith(("runtime/", "engines/", "cli")) and k != "runtime/requests" and not hygiene.CHECKED_ROOT.match(k) else f"exclude_dirs = {json.dumps(inside)}\nreport_unused = false\n"
                (root / "config/layers" / f"{100 + i}-{k.replace('/', '-')}.toml").write_text(
                    edit(k, f'[[layer]]\nname = "{k}"\ndir = "{k}"\n{own}may_depend_on = {json.dumps(uses)}\n'))
            every = {**{f"{k}/a": how for k, (_, how) in kinds.items() if how}, **(crates or {})}
            for at, how in every.items():
                (root / at).mkdir(parents=True)
                (root / at / "Cargo.toml").write_text(f'[package]\nname = "{at.replace("/", "-")}"\n' + {"macros too": "[lib]\nproc_macro = true\n", "macros": "[lib]\nproc-macro = true\n"}.get(how, ""))
            # Each plain crate stands in one of the three lists, in turn; a checked one in none.
            lists = {key: [at for i, (at, how) in enumerate(every.items()) if how not in ("checked", "trusted") and i % 3 == n] for n, key in enumerate(("proposer", "trusted", "shell"))}
            lists["trusted"] += [at for at, how in every.items() if how == "trusted"]
            (root / "config/lint-rules").mkdir(parents=True, exist_ok=True)
            (root / "config/lint-rules/crate-classes.toml").write_text("[ast.rules.crate-classes]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in {**lists, "trusted_verified": verified}.items()))
            return hygiene.check_plugin_kinds(root)

    def test_a_new_layer_needs_its_own_file_alone(self):  # and no line in hygiene.py: every waiting request would be checked again for that
        self.assertEqual(self.kinds_say(), [])
        self.assertEqual(self.kinds_say({"std/writers": (["std/ops"], "checked"), "std/rewrites/planted": (["std/rewrites", "std/ops"], "checked"),
                                         "engines/two/mi210-two-session": (["std/devices", "runtime/requests"], "checked"), "engines/two/mi210": (["engines/shared/mi210", "server/worker"], "plain"),
                                         "engines/two/mi210-two": (["engines/two/mi210-two-session", "server/worker"], "plain")}), [])

    def test_the_plain_data_of_a_plan_is_judged_as_std_wire_is(self):
        self.assertEqual(self.kinds_say({"plan/schema": ([], "plain"), "std/devices": (["std/kernels", "runtime/requests", "plan/schema"], "checked")}), [])
        errs = self.kinds_say({"plan/schema": (["std/ops"], "plain")})
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("layer `plan/schema` (plain) may use `std/ops` (checked)", errs[0])
        errs = self.kinds_say({"plan/schema": ([], "plain")}, lambda name, text: text.replace("report_unused = false\n", "") if name == "plan/schema" else text)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("layer `plan/schema` needs `report_unused = false`", errs[0])

    def test_an_application_uses_the_roots_of_its_card_alone(self):
        """By the folders' names, for models and formats that the rule has never seen. Each fault beside the one that stands."""
        apart = {f"engines/{x}-session": (["std/devices", "runtime/requests"], "checked") for x in ("one/mi210-two", "one/h100-two", "one/startup-two", "one/new-two", "one/defaults", "two/h100", "two/h100-two")}
        for name, x in (("engines/one/mi210", "engines/one/mi210-two-session"),  # a dense server with the roots of rounded weights
                        ("engines/one/defaults", "engines/shared/mi210"), ("engines/one/defaults", "engines/one/mi210-two-session"), ("engines/one/defaults", "engines/one/defaults-session"),  # what a model's applications share opens nothing
                        ("engines/one/mi210-two", "engines/shared/mi210"), ("engines/one/mi210-two", "engines/one/h100-two-session"),  # the other way round, and another card's
                        ("engines/one/h100-two", "engines/two/h100-two-session"), ("engines/one/h100", "engines/two/h100-session"), ("engines/two/h100", "engines/shared/h100"),  # another model's, and the common one beside its own
                        ("engines/one/mi210", "engines/shared/h100"), ("engines/one/h100", "engines/shared/mi210"),  # the common one of the other card
                        ("engines/one/startup", "engines/shared/mi210"), ("engines/one/startup-two", "engines/one/startup-two-session"),  # the shared start in server/ is no card
                        ("engines/one/new", "engines/shared/mi210"), ("engines/one/new-two", "engines/one/new-two-session")):  # nor is a crate there that KIND_BORDER gives no roots
            with self.subTest(name=name, x=x):
                errs = self.kinds_say({**apart, **{x: (["runtime/requests"], "plain") for x in ("server/startup", "server/devices/new")}, name: (["server/worker", x], "plain")})
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(f"layer `{name}` (plain) may use `{x}` (checked)", errs[0])
        self.assertEqual(self.kinds_say({**apart, "engines/one/h100": (["engines/shared/h100"], "plain"), "engines/one/h100-two": (["engines/one/h100-two-session"], "plain"), "engines/two/h100": (["engines/two/h100-session"], "plain")}), [])

    def test_checked_and_plain_crates_meet_by_the_listed_pairs_alone(self):
        for name, x, says in (("std/models", "std/kernels", "(plain) may use `std/kernels` (checked)"), ("server/worker", "runtime/planted", "(plain) may use `runtime/planted` (checked)"),
                              ("server/worker", "engines/shared/mi210", "(plain) may use `engines/shared/mi210` (checked)"), ("runtime/requests", "engines/shared/mi210", "(plain) may use `engines/shared/mi210` (checked)"),
                              ("server/devices/mi210", "engines/shared/h100", "(plain) may use `engines/shared/h100` (checked)"),
                              ("engines/one/mi210", "runtime/executor", "(plain) may use `runtime/executor` (checked)"), ("engines/one/mi210", "std/devices", "(plain) may use `std/devices` (checked)"),
                              ("cli", "engines/shared/mi210", "(plain) may use `engines/shared/mi210` (checked)"), ("server/devices/mi210", "std/devices", "(plain) may use `std/devices` (checked)"), ("std/ops", "runtime/requests", "(checked) may use `runtime/requests` (plain)"),
                              ("std/kernels", "std/kernels/macros", "(checked) may use `std/kernels/macros` (plain)")):
            with self.subTest(name=name, x=x):
                errs = self.kinds_say({name: ([*self.KINDS[name][0], x], self.KINDS[name][1])})
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(f"layer `{name}` {says}", errs[0])

    def test_checked_or_plain_is_what_the_class_file_says(self):  # one source: no manifest is asked
        backend = {"std/backends": (["std/ops"], "trusted")}
        self.assertEqual(self.kinds_say(backend, verified=("std/backends/a",)), [])  # taken on trust, and checked in part: checked
        errs = self.kinds_say(backend)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("layer `std/backends` (plain) may use `std/ops` (checked)", errs[0])

    def test_what_each_layers_file_has_to_keep(self):
        for name, a, b, says in (("std/kernels", '["std/kernels/macros"]', "[]", "layer `std/kernels` holds its kind by directory"), ("std/rewrites", "exclude_dirs = []", 'exclude_dirs = ["std/rewrites/x"]', "holds its kind by directory"),
                                 ("std/models", 'dir = "std/models"', 'dir = "std/models/a"', "holds its kind by directory"), ("std/ops", "report_unused = false\n", 'report_unused = false\ncrates = ["x"]\n', "no `crates`"),
                                 ("std/devices", "report_unused = false\n", "", "layer `std/devices` needs `report_unused = false`"),
                                 ("runtime/planted", "may_depend_on", "report_unused = false\nmay_depend_on", "layer `runtime/planted` sets report_unused; only the plugin-kind layers may"),
                                 ("engines/shared/mi210", '"std/devices", ', '"std/devices", "engines/shared/mi210", ', "layer `engines/shared/mi210` may use itself"),
                                 ("engines/shared/h100", 'dir = "engines/shared/h100"', 'dir = "engines/shared"', "is `engines/shared`; under engines/ a layer is one application"),
                                 ("std/kernels/macros", "may_depend_on = []", 'may_depend_on = ["runtime/requests"]', "holds macros"),
                                 ("std/models", 'may_depend_on = ["runtime/requests"]\n', "", "layer `std/models` has no list `may_depend_on`"),
                                 ("std/kernels/macros", "may_depend_on = []", 'may_depend_on = "*"', "layer `std/kernels/macros` has no list `may_depend_on`"),
                                 ("std/models", '["runtime/requests"]', '["runtime/requests", "std/ker*"]', "may use `std/ker*`, which is no layer's name"),
                                 ("std/models", 'name = "std/models"', 'name = "models"', "layer `models` holds its kind by directory"),
                                 ("engines/one/mi210", 'dir = "engines/one/mi210"', 'dir = "engines/one"', "is `engines/one`; under engines/ a layer is one application"),
                                 ("engines/one/mi210", 'dir = "engines/one/mi210"', 'dir = "engines/*/mi210"', "is `engines/*/mi210`; under engines/ a layer is one application"),
                                 ("engines/one/mi210", "may_depend_on", 'crates = ["x"]\nmay_depend_on', "no `crates`"),
                                 ("engines/one/mi210", "may_depend_on", "report_unused = false\nmay_depend_on", "layer `engines/one/mi210` sets report_unused"),
                                 ("cli", "may_depend_on", "report_unused = false\nmay_depend_on", "layer `cli` sets report_unused"),
                                 # server/ stands beside the kinds: its lists are exact, and where checked and plain crates meet it is judged as they are
                                 ("server/worker", "may_depend_on", "report_unused = false\nmay_depend_on", "layer `server/worker` sets report_unused"),
                                 ("cli", '"server/worker"]', '"server/wor*"]', "may use `server/wor*`, which is no layer's name")):
            with self.subTest(name=name, b=b):
                def edit(k, text, name=name, a=a, b=b):
                    self.assertTrue(k != name or a in text)
                    return text.replace(a, b) if k == name else text
                errs = self.kinds_say(edit=edit)
                self.assertTrue(any(says in e for e in errs), errs)
        errs = self.kinds_say(crates={"cli/checked": "checked"})  # a layer that no other uses: one that does would be told too
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("layer `cli` holds checked crates and plain ones", errs[0])

    def test_a_layer_of_both_sides_and_one_without_a_crate(self):
        """Outside std/ a layer may hold checked crates and plain ones: it counts as each, so neither side may use it."""
        both = {"tests/both": ([], "checked")}
        for name in ("std/models", "std/ops"):
            with self.subTest(name=name):
                errs = self.kinds_say({**both, name: ([*self.KINDS[name][0], "tests/both"], self.KINDS[name][1])}, crates={"tests/both/b": "plain"},
                                      edit=lambda k, text: text.replace("report_unused = false\n", "") if k == "tests/both" else text)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(f"layer `{name}`", errs[0])
        # A crate of macros under cargo's other spelling; a layer inside the shared start, which is no card's.
        errs = self.kinds_say({"std/kernels/macros": (["runtime/requests"], "macros too")})
        self.assertTrue(any("holds macros" in e for e in errs), errs)
        boot = "server/" + "startup"  # not whole: see below
        errs = self.kinds_say({boot: ([], "plain"), f"{boot}/two": (["engines/two/card-session"], "plain"), "engines/two/card-session": ([], "checked")})
        self.assertEqual(len(errs), 1, errs)
        self.assertIn(f"layer `{boot}/two` (plain) may use `engines/two/card-session` (checked)", errs[0])
        # An empty layer waits for its first crate.
        self.assertEqual(self.kinds_say({"std/new": (["std/ops", "runtime/requests"], None)}), [])
        self.assertEqual(len(self.kinds_say({"std/new": (["std/ops", "runtime/requests"], "plain")})), 1)

    def test_the_real_kind_layers_keep_plain_and_checked_code_apart(self):
        """On the real files: each of these widenings is refused, by the name of its layer. The contract macros run in the compiler, so no checked code may lean on them."""
        self.assertEqual(hygiene.check_plugin_kinds(WS), [])
        macros = "std/kernels/contract-forms"
        real = {f: f.read_text() for f in sorted((WS / "config/layers").glob("*.toml"))}
        # In pieces: a suite that writes a crate's folder whole runs at each edit of that crate (test_lint.py's plan).
        fp8, boot, engine, h100, mi210 = "h100-fp8", "startup", "execution", "h100", "mi210"
        for name, x in (("std/kernels", macros), ("std/rewrites", macros), (macros, "runtime/requests"), ("std/models", "std/kernels"), ("server/worker", f"runtime/{engine}"), ("server/frontends", f"engines/shared/{h100}"),
                        # the session that the roots fill in: no server, and not itself
                        *(("runtime/" + "root-session", x) for x in ("server/worker", "runtime/" + "root-session")),
                        # near a pair that stands, and none itself
                        ("std/backends/gpu", "std/drivers"), (f"server/{boot}", f"engines/shared/{h100}"), (f"server/{boot}", f"engines/qwen36/{fp8}-session"), ("server/worker", f"engines/shared/{h100}"),
                        ("server/devices/" + "mi210", f"engines/shared/{h100}"), ("server/devices/" + "h100", f"engines/shared/{mi210}"), ("engines/llama31/" + "mi210", f"engines/shared/{h100}"), ("engines/llama31/" + "h100", f"engines/shared/{mi210}"),  # the other card's root
                        # a card's crate: the roots of 16-bit weights are the one checked layer that it may use
                        *((f"server/devices/{card}", x) for card in ("h100", "mi210") for x in (f"engines/qwen36/{fp8}-session", "std/devices", f"runtime/{engine}")),
                        # an application reaches checked code by a root alone, and the binary not at all
                        *((f"engines/{app}", x) for app in ("llama31/" + "mi210", "qwen36/" + fp8) for x in ("std/devices", f"runtime/{engine}")), ("cli", f"engines/shared/{h100}"), ("cli", "std/devices"),
                        # no server of 16-bit weights gets the roots that link the library of 8-bit ones, FP8 not the common ones, and what Qwen's applications share none
                        *((f"engines/{app}", f"engines/qwen36/{fp8}-session") for app in ("llama31/" + "h100", "qwen36/" + "h100", "deepseek2/" + "h100", "gemma3/" + "mi210", "qwen36/" + "defaults")),
                        ("engines/qwen36/" + fp8, f"engines/shared/{h100}"), ("engines/qwen36/" + "defaults", f"engines/shared/{h100}")):
            with self.subTest(name=name, x=x):
                file = next(f for f, t in real.items() if f'\nname = "{name}"\n' in t)
                wider = {**real, file: real[file].replace("may_depend_on = [", f'may_depend_on = ["{x}",', 1)}
                load = hygiene._load_toml
                with mock.patch.object(hygiene, "_load_toml", lambda p: tomllib.loads(wider[p]) if p in wider else load(p)):
                    errs = hygiene.check_plugin_kinds(WS)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(f"layer `{name}`", errs[0])

    def test_card_links_negative_controls(self):
        """A link into a folder that no card owns passes, and one within a card; one planted link into the other card's folder is refused."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for at in ("std/devices/h100", "std/devices/mi210", "std/kernels/stand-ins", "std/kernels/h100-rows", "std/kernels/h100/a", "std/kernels/mi210/src"):
                (root / at).mkdir(parents=True)
            for card in ("h100", "mi210"):
                (root / f"std/devices/{card}/vendor.toml").write_text('vendor = "x"\n')
            for at in ("std/kernels/stand-ins/shim.py", "std/kernels/h100-rows/own.py", "std/kernels/mi210/src/theirs.py"):
                (root / at).write_text("")
            (root / "std/kernels/h100/a/shim.py").symlink_to("../../stand-ins/shim.py")
            (root / "std/kernels/h100/a/own.py").symlink_to("../../h100-rows/own.py")
            self.assertEqual(hygiene.check_card_links(root), [])  # pass control
            (root / "std/kernels/h100/a/theirs.py").symlink_to("../../mi210/src/theirs.py")
            errs = hygiene.check_card_links(root)
            self.assertEqual(len(errs), 1, errs)
            self.assertIn("card-links: std/kernels/h100/a/theirs.py is a link from `h100`'s folder into `mi210`'s (std/kernels/mi210/src/theirs.py)", errs[0])
        self.assertEqual(hygiene.check_card_links(WS), [])

    def test_own_vendor_negative_controls(self):
        """The MI210's device initialization, card and application on HIP and the H100's on CUDA pass; each way to the other vendor's driver is refused with that way."""
        both = (("mi210", "hip"), ("h100", "cuda"))

        def tree(more: dict[str, list[str]], vendors: tuple[tuple[str, str], ...] = both) -> list[str]:
            deps = {"std/drivers/ffi": [], "std/drivers/hip": ["ffi"], "std/drivers/cuda": ["ffi"], "tests/simulated-backend": [], "std/backends/gpu": ["ffi"],
                    "std/backends/hip": ["gpu", "hip-ffi"], "std/backends/cuda": ["gpu", "cuda-ffi"], "std/open/lib": [], "std/devices/mi210": ["hip"], "std/devices/h100": ["cuda"],
                    "engines/shared/mi210": ["mi210"], "server/startup": [], "server/devices/mi210": ["shared-mi210", "serve-boot"], "server/devices/h100": ["h100", "serve-boot"],
                    "engines/one/mi210": ["serve-mi210", "one-defaults"], "engines/one/h100": ["serve-h100", "one-defaults"], "engines/one/defaults": ["serve-boot"], "cli": ["one-mi210", "one-h100"]}
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for at, on in {**deps, **more}.items():
                    (root / at).mkdir(parents=True)
                    kind = "dev-dependencies" if on[:1] == ["dev"] else "target.'cfg(unix)'.dependencies" if on[:1] == ["unix"] else "dependencies"
                    name = at.rsplit("/", 1)[-1] + ("-ffi" if at.startswith("std/drivers/") and at != "std/drivers/ffi" else "")
                    name = "serve-boot" if at == "server/startup" else f"serve-{name}" if at.startswith("server/devices/") else f"{at.split('/')[1]}-{name}" if at.startswith("engines/") else name
                    (root / at / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n[{kind}]\n' + "".join(f'{x} = {{ path = "x" }}\n' for x in on if x not in ("dev", "unix")))
                for t, v in vendors:
                    (root / f"std/devices/{t}").mkdir(parents=True, exist_ok=True)
                    (root / f"std/devices/{t}/vendor.toml").write_text(f'vendor = "{v}"\n')
                return hygiene.check_own_vendor(root)
        self.assertEqual(tree({}), [])  # pass control
        self.assertEqual(tree({"std/devices/mi210": ["dev", "cuda"]}), [])  # a test's dependency is in no server
        self.assertEqual(tree({"std/backends/other": ["gpu"], "std/devices/other": ["other"], "server/devices/other": ["other"], "engines/one/other": ["serve-other"]}, (*both, ("other", "other"))), [])  # a third vendor edits nothing
        says = "and std/devices/mi210/vendor.toml says `hip`"
        for case, more, way in (("by itself", {"std/devices/mi210": ["hip", "cuda"]}, "std/backends/cuda <- std/devices/mi210"), ("the driver", {"std/devices/mi210": ["hip", "cuda-ffi"]}, "std/drivers/cuda <- std/devices/mi210"),
                                ("on one system", {"std/devices/mi210": ["unix", "cuda"]}, "std/backends/cuda <- std/devices/mi210"),
                                ("two steps down", {"std/devices/mi210": ["hip", "part"], "std/ops/part": ["more"], "std/ops/more": ["cuda"]}, "std/backends/cuda <- std/ops/more <- std/ops/part <- std/devices/mi210")):
            with self.subTest(case):
                errs, card = tree(more), f"{way} <- engines/shared/mi210 <- server/devices/mi210"
                self.assertEqual(errs, [f"own-vendor: engines/one/mi210 holds `cuda`'s code ({card} <- engines/one/mi210), {says}", f"own-vendor: engines/shared/mi210 holds `cuda`'s code ({way} <- engines/shared/mi210), {says}", f"own-vendor: server/devices/mi210 holds `cuda`'s code ({card}), {says}",
                                        f"own-vendor: std/devices/mi210 holds `cuda`'s code ({way}), {says}"])
        heads = lambda errs: [e.split(" (")[0].removeprefix("own-vendor: ") for e in errs]  # noqa: E731
        # An application: with the other card beside its own, by itself and through what it shares, with the other vendor's startup past its card, and with no card.
        two = "own-vendor: engines/one/mi210 uses 2 cards (server/devices/h100, server/devices/mi210); an application is of one card"
        self.assertEqual(tree({"engines/one/mi210": ["serve-mi210", "serve-h100"]}), [two])
        self.assertEqual(tree({"engines/one/defaults": ["serve-h100"]}), [two])
        self.assertEqual(tree({"engines/one/mi210": ["serve-mi210", "h100"]}), [f"own-vendor: engines/one/mi210 holds `cuda`'s code (std/backends/cuda <- std/devices/h100 <- engines/one/mi210), {says}"])
        self.assertEqual(tree({"engines/one/mi210": ["shared-mi210"]}), ["own-vendor: engines/one/mi210 holds `hip`'s code (std/backends/hip <- std/devices/mi210 <- engines/shared/mi210 <- engines/one/mi210), and uses no card (server/devices/<card>) that says whose GPU it opens"])
        # A card's crate that takes the other card's startup, and the boot, which is for every card, that takes one.
        self.assertEqual(heads(tree({"server/devices/mi210": ["shared-mi210", "h100"]})), ["engines/one/mi210 holds `cuda`'s code", "server/devices/mi210 holds `cuda`'s code"])
        errs = [e for e in tree({"server/startup": ["h100"]}) if e.startswith("own-vendor: server/startup ")]
        self.assertEqual(errs, ["own-vendor: server/startup holds `cuda`'s code (std/backends/cuda <- std/devices/h100 <- server/startup), and no std/devices/startup/vendor.toml says whose GPU it opens"])
        # The shared backend brings no vendor's driver to the other.
        self.assertEqual(heads(tree({"std/backends/gpu": ["ffi", "hip-ffi"]})), [f"{at} holds `hip`'s code" for at in ("engines/one/h100", "server/devices/h100", "std/backends/cuda", "std/devices/h100")])
        # a simulated device holds no vendor's code, and neither do the plugins that its tests serve
        for at in ("tests/simulated-backend", "tests/simulated-driver", "tests/block-diffusion-plugins"):
            self.assertEqual(heads(tree({at: ["hip-ffi"]})), [f"{at} holds `hip`'s code"])
        # nor does the shared startup
        self.assertEqual(heads(tree({"std/backends/gpu-init": ["gpu", "hip-ffi"]})), ["std/backends/gpu-init holds `hip`'s code"])
        # A backend over the two parts that no vendor owns passes; with another vendor's driver, or in another card's opening, it is refused.
        compiled = {"std/drivers/pjrt": [], "std/backends/compiled": [], "std/backends/pjrt": ["compiled", "pjrt-ffi"]}
        self.assertEqual(tree(compiled), [])
        self.assertEqual(heads(tree({**compiled, "std/backends/pjrt": ["compiled", "pjrt-ffi", "hip-ffi"]})), ["std/backends/pjrt holds `hip`'s code"])
        self.assertEqual(heads(tree({**compiled, "std/backends/compiled": ["hip-ffi"]})), ["std/backends/pjrt holds `hip`'s code"])
        self.assertIn("std/devices/mi210 holds `tpu`'s code", heads(tree({**compiled, "std/devices/mi210": ["hip", "pjrt"]})))
        # a vendor's crate is judged from its first day, before a startup uses it
        self.assertEqual(tree({"std/drivers/other": ["gpu", "cuda-ffi"]}), ["own-vendor: std/drivers/other holds `cuda`'s code (std/drivers/cuda <- std/drivers/other), and stands among `other`'s crates"])
        # a GPU's card without its vendor.toml; `tree({})` above is the same tree with it
        errs = tree({}, (("h100", "cuda"),))
        self.assertEqual(heads(errs), [f"{at} holds `hip`'s code" for at in ("engines/one/mi210", "engines/shared/mi210", "server/devices/mi210", "std/devices/mi210")])
        self.assertTrue(all("no std/devices/mi210/vendor.toml says whose GPU it opens" in e for e in errs[1:]), errs)
        self.assertEqual(errs[-1], "own-vendor: std/devices/mi210 holds `hip`'s code (std/backends/hip <- std/devices/mi210), and no std/devices/mi210/vendor.toml says whose GPU it opens")
        # A TPU (`mesh` here, since a crate's name is its folder's): compiled programs in the place of a GPU's kernels, and no captured graph. It is asked for its vendor as a GPU is.
        tpu = {"std/backends/compiled": [], "std/drivers/pjrt": [], "std/backends/pjrt": ["compiled", "pjrt-ffi"], "std/devices/mesh": ["pjrt"], "server/devices/mesh": ["mesh", "serve-boot"], "engines/one/mesh": ["serve-mesh"]}
        three, way = (*both, ("mesh", "tpu")), "std/drivers/cuda <- std/devices/mesh"
        self.assertEqual(tree(tpu, three), [])
        # What is proved of any device of compiled programs is nobody's; a crate beside it under a name that the rule does not have is a vendor's.
        beside = lambda name: tree({**tpu, f"std/backends/{name}": [], "std/backends/pjrt": ["compiled", name, "pjrt-ffi"]}, three)  # noqa: E731
        self.assertEqual(beside("compiled-model"), [])
        self.assertIn("own-vendor: std/backends/pjrt holds `compiled-other`'s code (std/backends/compiled-other <- std/backends/pjrt), and stands among `tpu`'s crates", beside("compiled-other"))
        says = "and std/devices/mesh/vendor.toml says `tpu`"
        self.assertEqual(tree({**tpu, "std/devices/mesh": ["pjrt", "cuda-ffi"]}, three), [f"own-vendor: engines/one/mesh holds `cuda`'s code ({way} <- server/devices/mesh <- engines/one/mesh), {says}",
                         f"own-vendor: server/devices/mesh holds `cuda`'s code ({way} <- server/devices/mesh), {says}", f"own-vendor: std/devices/mesh holds `cuda`'s code ({way}), {says}"])
        self.assertEqual(tree(tpu)[-1], "own-vendor: std/devices/mesh holds `tpu`'s code (std/backends/pjrt <- std/devices/mesh), and no std/devices/mesh/vendor.toml says whose GPU it opens")
        # No vendor.toml at all, as after a move of the startups: the rule says that it can judge nothing.
        self.assertIn("own-vendor: no std/devices/<card>/vendor.toml says whose GPU a card is, so no opening and no application can be judged", tree({}, ()))

    def test_every_real_card_and_application_is_asked_for_its_vendor(self):
        """On the real files: a rule that finds no card or no application would judge nothing, and pass."""
        cards = sorted(p.parent.name for p in (WS / "std/devices").glob("*/vendor.toml"))
        self.assertEqual(cards, sorted(p.parent.name for p in (WS / "std/devices").glob("*/Cargo.toml")))  # each startup says its vendor, and no folder is one by its vendor alone
        self.assertLessEqual({"h100", "mi210"}, set(cards))
        apps = sorted(p.parent.relative_to(WS).as_posix() for p in (WS / "engines").glob("*/*/Cargo.toml"))
        self.assertGreaterEqual(len(apps), 6)
        self.assertEqual(hygiene.check_own_vendor(WS), [])
        load, other = hygiene._load_toml, {**dict.fromkeys(cards, "cuda"), "h100": "hip"}
        with mock.patch.object(hygiene, "_load_toml", lambda p: {"vendor": other[Path(p).parent.name]} if Path(p).name == "vendor.toml" else load(p)):
            asked = {e.split()[1] for e in hygiene.check_own_vendor(WS)}
        # What a model decides, by itself, and its servers' lists of kernels: they use no card, so no vendor is wrong for them. Of the lists the crate's layer names the one card whose kernels they are.
        of_no_card = {a for a in apps if a.endswith(("/defaults", "-policy", "/h100-kernels"))}
        self.assertEqual(set(apps) - asked, of_no_card)

    def test_trust_names_negative_controls(self):  # a row naming code or a path main lacks; a vendor's name needs an entry
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = root / "trust" / "assumptions"
            rows.mkdir(parents=True)
            (root / "support" / "sha256" / "src").mkdir(parents=True)
            (root / "support" / "sha256" / "src" / "lib.rs").write_text("pub fn open_device() {}\npub struct Lease;\nimpl Lease { pub fn take_one() {} }\n")
            row = rows / "planted.md"
            ok = ("| `planted` | `support/sha256/src/lib.rs` | `open_device`, `Lease::take_one` | none | `RCCL_TREES`, "
                  "`/proc/self/fd/N`, `CU_ATTR_WIDTH/HEIGHT` and `core/tcb/**` are no names of ours |\n")
            with mock.patch.object(hygiene, "VENDOR_NAMES", {"RCCL_TREES": "a vendor's"}):
                row.write_text(ok + "| `old` | none on main | `PinnedCode::new_one` | none | removed |\n")
                self.assertEqual(hygiene.check_trust_names(root), [])  # pass control, with a row that says its code is gone
                row.write_text(ok + "| `planted` | `support/sha256/src/gone.rs` | `Lease::take_two`, `RankMap` | none | `boot_rank(d)` |\n")
                errs = hygiene.check_trust_names(root)
                self.assertEqual(len(errs), 4, errs)
                self.assertIn("planted.md:2: `support/sha256/src/gone.rs` is a path main does not have", errs[0])
                for name, e in zip(("take_two", "RankMap", "boot_rank"), errs[1:]):
                    self.assertIn(f"planted.md:2: `{name}` names code main does not have", e)
                row.write_text(ok + "| `x` | `support/sha256/src/lib.rs` | `Lease::finalize` | none on main | `core/gone.rs::open_device` |\n")
                errs = hygiene.check_trust_names(root)  # a plain word beside `::`; the words in another cell than File's; a path before `::`
                self.assertEqual(len(errs), 2, errs)
                self.assertIn("planted.md:2: `core/gone.rs` is a path main does not have", errs[0])
                self.assertIn("planted.md:2: `finalize` names code main does not have", errs[1])
                row.write_text(ok.replace("`RCCL_TREES`, ", ""))
                errs = hygiene.check_trust_names(root)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("VENDOR_NAMES lists `RCCL_TREES`", errs[0])
            row.write_text(ok)
            with mock.patch.object(hygiene, "VENDOR_NAMES", {}):
                self.assertIn("`RCCL_TREES` names code", hygiene.check_trust_names(root)[0])

    def test_guarantee_names_negative_controls(self):  # a page naming code main lacks; notation needs an entry
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            page = root / "docs" / "guarantee" / "50-trust.md"
            page.parent.mkdir(parents=True)
            (root / "core").mkdir()
            (root / "core" / "lib.rs").write_text("pub fn open_device() {}\npub struct RankMap;\n")
            (root / "docs" / "old.md").write_text("`check_landed` stops the server.\n")  # prose is no definition
            ok = "`open_device(d)`, `RankMap`, `act8_*`, `f_i`, `core/no_such.rs` and `CancelIn(id)`.\n```\n`gone_name`\n```\n"
            with mock.patch.object(hygiene, "GUARANTEE_NOTATION", {"CancelIn": "an event"}):
                page.write_text(ok)
                self.assertEqual(hygiene.check_guarantee_names(root), [])
                page.write_text(ok + "Boot calls `check_landed`; `old::PickFault { x }` stops it.\n")
                errs = hygiene.check_guarantee_names(root)
                self.assertEqual(len(errs), 3, errs)
                for name, e in zip(("check_landed", "old", "PickFault"), errs):  # a word beside `::` is a name too
                    self.assertIn(f"50-trust.md:5: `{name}` names code main does not have", e)
                page.write_text(ok + "See `archive/pre-v11-cutover:coral/core/spec/src/a.rs`.\n")
                errs = hygiene.check_guarantee_names(root)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("50-trust.md:5: `archive/pre-v11-cutover:coral/core/spec/src/a.rs` is a path into", errs[0])
                page.write_text(ok + "Boot calls `open_device(d,\ncheck_landed)`, then `PickFault`.\n\n| `RankMap` | `gone_row` |\n")
                errs = hygiene.check_guarantee_names(root)  # a span over two lines, the span after it, a table cell
                self.assertEqual([e.split(" names code")[0] for e in errs],
                                 ["trust-names: docs/guarantee/50-trust.md:5: `check_landed`",
                                  "trust-names: docs/guarantee/50-trust.md:6: `PickFault`",
                                  "trust-names: docs/guarantee/50-trust.md:8: `gone_row`"])
                page.write_text(ok + "- a stray ` here\n- `core/lib.rs::gone_in_file`, `KVCache`, `131_072`\n- `GPUState`\n")
                errs = hygiene.check_guarantee_names(root)  # the next item is a block of its own; a number is no name
                self.assertEqual([e.split(" names code")[0] for e in errs],
                                 ["trust-names: docs/guarantee/50-trust.md:6: `gone_in_file`",
                                  "trust-names: docs/guarantee/50-trust.md:6: `KVCache`",
                                  "trust-names: docs/guarantee/50-trust.md:7: `GPUState`"])
                (root / "core" / "refused_join.rs").write_text("fn main() {}\n")
                page.write_text(ok + "Tested (`refused_join.rs`), not (`gone_join.rs`).\n")
                errs = hygiene.check_guarantee_names(root)  # a file's bare name, and one of a file that is gone
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("50-trust.md:5: `gone_join` names code", errs[0])
                page.write_text("`open_device`\n")
                errs = hygiene.check_guarantee_names(root)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("GUARANTEE_NOTATION lists `CancelIn`", errs[0])
            page.write_text(ok)
            with mock.patch.object(hygiene, "GUARANTEE_NOTATION", {}):
                self.assertIn("`CancelIn` names code", hygiene.check_guarantee_names(root)[0])

    def test_trust_archive_negative_controls(self):  # planted rows naming the archive tag; the tag form elsewhere passes
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = root / "trust" / "assumptions"
            (rows / "core" / "tcb").mkdir(parents=True)
            (root / "trust" / "README.md").write_text("# Trusted code\n\nThey live in assumptions/.\n")
            (rows / "code-pin.md").write_text("| `code-pin` | `std/drivers/ffi/src/runtime.rs` | none on main |\n")
            (root / "docs").mkdir()
            (root / "docs" / "x.md").write_text("Old proof: `archive/pre-v11-cutover:coral/core/spec/src/a.rs`.\n")
            self.assertEqual(hygiene.check_trust_archive(root), [])  # pass control: clean rows, tag form in a doc
            (rows / "core" / "tcb" / "planted.md").write_text(
                "| `core/tcb/planted` | ok |\n| evidence | `archive/pre-v11-cutover:coral/x/tests.rs` |\n")
            (root / "trust" / "README.md").write_text("# Trusted code\n\nSee archive/pre-v11-cutover.\n")
            errs = hygiene.check_trust_archive(root)
            self.assertEqual(len(errs), 2, errs)
            self.assertIn("trust-archive: trust/README.md:3: names `archive/`", errs[0])
            self.assertIn("trust-archive: trust/assumptions/core/tcb/planted.md:2: names `archive/`", errs[1])

    ROWS_HEAD = "| Name | File | Function | Authorized call sites | Premise |\n| --- | --- | --- | --- | --- |\n"

    def callsites(self, root: Path) -> list[str]:
        """trust-callsites over the ledger and rule directory of `root`."""
        return [e for e in hygiene.check_trust_callsites(root) if e.startswith("trust-callsites: ")]

    def test_trust_callsites_every_rule_is_needed(self):
        # Pass control: the real ledger and rules. Negative controls: with any one function dropped from its rule
        # (what deleting a rule file does), its row fails and names it.
        ws = Path(hygiene.__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shutil.copytree(ws / hygiene.ASSUMPTIONS_DIR, root / hygiene.ASSUMPTIONS_DIR)
            shutil.copytree(ws / hygiene.RULE_DIR, root / hygiene.RULE_DIR)
            self.assertEqual(self.callsites(root), [])
            live = {name for _, _, f, name in hygiene.restricted_entries(root) if f != "none on main"}
            for name in sorted(live & hygiene.ruled_functions(root)):
                with self.subTest(name=name):
                    rule = next(f for f in (root / hygiene.RULE_DIR).glob("*.toml") if f'name = "{name}"' in f.read_text())
                    old = rule.read_text()
                    rule.write_text("".join(ln for ln in old.splitlines(True) if f'name = "{name}"' not in ln))
                    errs = self.callsites(root)
                    self.assertTrue(errs and all(f"`{name}` has restricted call sites but no" in e for e in errs), errs)
                    rule.write_text(old)
            self.assertIn("end_at_once", live)
            self.assertIn("PinnedTuner::open", live)

    def test_trust_callsites_negative_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root, unruled = Path(d), hygiene.CALLSITE_UNRULED
            self.addCleanup(setattr, hygiene, "CALLSITE_UNRULED", unruled)
            hygiene.CALLSITE_UNRULED = {}
            rows = root / hygiene.ASSUMPTIONS_DIR
            for p in (rows, root / hygiene.RULE_DIR):
                p.mkdir(parents=True)
            row = "| `r` | `core/tcb/x` | `Gate::open` | none | p |\n"
            rule = root / hygiene.RULE_DIR / "r-callsite.toml"
            pinned = ('[ast.rules.r]\nkind = "restricted_constructors"\nledger = { file = "trust/assumptions" }\n'
                      'constructors = [{ name = "Gate::open", function = "open" }]\n')
            (rows / "r.md").write_text(self.ROWS_HEAD + row)
            rule.write_text(pinned)
            self.assertEqual(self.callsites(root), [])  # pass control
            rule.write_text(pinned.replace("trust/assumptions", "elsewhere"))  # a rule that reads another ledger
            self.assertIn("no restricted_constructors rule", self.callsites(root)[0])
            hygiene.CALLSITE_UNRULED = {("r", "Gate::open"): "planted"}
            self.assertEqual(self.callsites(root), [])  # a listed entry passes, and only while it is needed
            rule.write_text(pinned)
            self.assertIn("drop the entry", self.callsites(root)[0])
            hygiene.CALLSITE_UNRULED = {}
            (rows / "r.md").write_text(self.ROWS_HEAD + row.replace("`Gate::open`", "`Gate::open`, `Gate::shut` (`a`, `b`)"))
            errs = self.callsites(root)  # a second function of a cell is judged too; a list in parentheses is not
            self.assertEqual(len(errs), 1, errs)
            self.assertIn("`Gate::shut` has restricted call sites", errs[0])
            # A row over several lines hides neither its own function nor the row behind it.
            over_lines = "| `q` | `core/tcb/x` | `Gate::shut` | none | Two sentences.\n  On a line each. |\n"
            (rows / "r.md").write_text(self.ROWS_HEAD + over_lines + row.replace("Gate::open", "Gate::left"))
            self.assertEqual([e.split(" has ")[0].split("/r.md:")[1] for e in self.callsites(root)], ["3: `Gate::shut`", "5: `Gate::left`"])
            (rows / "r.md").write_text(self.ROWS_HEAD + "| `r` | none on main | `Gone::shut` | none | p |\n")
            rule.write_text("")
            self.assertEqual(self.callsites(root), [])  # code that is not on main needs no rule

    def premises_tree(self, root: Path) -> None:
        """The ledger, the crates its rows name and the trust assumptions, copied from the real tree."""
        ws = Path(hygiene.__file__).resolve().parents[1]
        self.assertEqual(claim_ledger.PREMISES_DIR, "core/spec/premises")  # named here: an edit of a row selects this suite
        ledger = root / claim_ledger.PREMISES_DIR
        shutil.copytree(ws / claim_ledger.PREMISES_DIR, ledger)
        need = {*claim_ledger.CLAIM.crates, claim_ledger.CLAIM_CRATE} | {hygiene._load_toml(f).get("crate") for f in ledger.glob("*.toml")}
        shutil.copy(ws / "Cargo.toml", root / "Cargo.toml")
        for rel, name, _ in hygiene.workspace_crates(ws):
            if name in need:
                shutil.copytree(ws / rel / "src", root / rel / "src")
                shutil.copy(ws / rel / "Cargo.toml", root / rel / "Cargo.toml")
        shutil.copytree(ws / hygiene.ASSUMPTIONS_DIR, root / hygiene.ASSUMPTIONS_DIR)
        shutil.copytree(ws / hygiene.RULE_DIR, root / hygiene.RULE_DIR)

    def test_premises_ledger_of_the_real_tree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.premises_tree(root)
            self.assertEqual(claim_ledger.check_premises_ledger(root), [])  # pass control: the real ledger and claim
            # The directories are named in full: an edit under one selects this suite (test_lint.py's plan()).
            held, core = root / "runtime/session/src", root / "core/spec/src"
            self.assertTrue(held.is_dir() and core.is_dir())
            says = claim_ledger.CLAIM.says
            head = re.compile(rf"\bspec fn {says[1]}\b")
            claim = next(p for p in core.rglob("*.rs") if head.search(p.read_text()))
            text = claim.read_text()
            at = head.search(text).start()
            body = text[at:text.index("\n}", at)]
            arrows = [m.start() for m in re.finditer(r" ==> ", body)]
            self.assertGreaterEqual(len(arrows), 2)
            for i in arrows:  # a condition written beside any that the statement has
                with self.subTest(statement=says[0], at=i):
                    claim.write_text(text.replace(body, f"{body[:i]} && planted_extra(w.d){body[i:]}"))
                    self.assertIn(f"{says[0]}: condition `planted_extra` has no row", "\n".join(claim_ledger.check_premises_ledger(root)))
            claim.write_text(text)
            # And in each line of each group that the statement is written with.
            groups = root / "core/spec/src/claim.rs"
            for group in claim_ledger.CLAIM_GROUPS:
                text2 = groups.read_text()
                at = text2.index(f"spec fn {group}(")
                body = text2[at:text2.index("\n}", at)]
                lines = [m.end() for m in re.finditer(r"\n    &&& ", body)]
                self.assertGreaterEqual(len(lines), 1, group)
                for i in lines:
                    with self.subTest(group=group, at=i):
                        groups.write_text(text2.replace(body, f"{body[:i]}planted_extra(t) ==> {body[i:]}"))
                        self.assertIn(f"{says[0]}: condition `planted_extra` has no row", "\n".join(claim_ledger.check_premises_ledger(root)))
                groups.write_text(text2)
            # A sixth group with a condition of its own, said by the claim and not named in the tool; and the module that has the groups gone.
            text2, last = groups.read_text(), f"&&& {claim_ledger.CLAIM.guard}"
            groups.write_text(text2 + "\npub open spec fn planted_group(t: SessionTrace) -> bool {\n    &&& planted_extra(t) ==> table_asked(t, t.table)\n}\n")
            self.assertEqual(claim_ledger.check_premises_ledger(root), [])  # pass control: nobody says it, as with the module's other functions
            said = claim.read_text()  # anew: the claim may stand in the groups' own file, and then the function planted there is in it
            top = said.index(f"spec fn {says[0]}(")
            claim.write_text(said[:top] + said[top:].replace(last, f"&&& planted_group(t)\n    {last}", 1))
            self.assertIn("name `planted_group` in CLAIM_GROUPS", "\n".join(claim_ledger.check_premises_ledger(root)))
            claim.write_text(text)
            groups.rename(groups.with_name("other.rs"))
            self.assertIn("the module `claim` of crate coral-spec is not there", "\n".join(claim_ledger.check_premises_ledger(root)))
            groups.with_name("other.rs").unlink()
            groups.write_text(text2)
            # What the statement asks is what the rows name, one for one.
            rows = [tomllib.loads(f.read_text()) for f in sorted((root / claim_ledger.PREMISES_DIR).glob("*.toml"))]
            crates = claim_ledger.workspace_crates(root)
            module, astray = claim_ledger._claim_module(claim_ledger._crate_files(root, "coral-spec", crates))
            self.assertEqual(astray, [])
            asked, odd = claim_ledger._claim_conditions(claim_ledger._crate_source(root, "coral-spec", crates), claim_ledger.CLAIM, module)
            self.assertEqual((sorted(asked), odd), (sorted(r["names"][0].split("::")[-1] for r in rows if "not_a_premise" not in r), []))
            # The fact that the claim says itself, spelled with a local name: the sets behind it are not read, and each line says so by its own text.
            fact = claim_ledger.CLAIM.guard
            top = text.index(f"spec fn {says[0]}(")
            start, at = text.index("{\n", top) + 2, text.index(f"&&& {fact}", top)
            short = fact.replace("t.opened.d,", "d,")
            self.assertNotEqual(short, fact)
            claim.write_text(f"{text[:start]}    let d = t.opened.d;\n{text[start:at]}&&& {short}{text[at + len('&&& ' + fact):]}")
            errs = "\n".join(claim_ledger.check_premises_ledger(root))
            self.assertIn(f"{says[0]}: `{short}` of `{says[0]}` is not `{fact}`, letter for letter", errs)
            self.assertIn("cannot be read as a set of conditions", errs)
            claim.write_text(text)

    CLAIM_RS = """pub proof fn lemma_claim<W>(s: S<W>)
    requires
        s.holds(),
    ensures
        release_claim(s.trace(any())),
{
}

impl<W> CheckedExecution<W> {
    pub fn serves(&self)
        ensures
            forall|pins: PinnedFiles| release_claim(#[trigger] self.execution_state().trace(pins)),
            forall|pins: PinnedFiles| claimed_by_any(#[trigger] self.execution_state().trace(pins)),
            weights_of_files(self.execution_state()),
    {
        proof { lemma_claim(self.execution_state()); }
    }

    pub fn serves_stream(&self, x: &Stream<W>)
        ensures
            x.ident().session == self.execution_state().clients_at() ==> stream_reads_sent_chunks(*x, self.execution_state().submitted(), self.execution_state().history()),
    {
        self.serves();
    }
}
"""
    CORE_RS = "".join(f"pub open spec fn {n}(d: D, r: R) -> bool {{\n    true\n}}\n" for n in ("moved_ok", "logged", "kernels_ok", "kept"))
    CORE_RS += "pub struct Run { x: u8 }\npub proof fn reachable(r: R) {}\n"
    CORE_RS += """pub open spec fn execution_assumptions(t: T, r: R) -> bool {
    let d = t.opened.d;
    &&& moved_ok(d, r) && logged(d, r)
}

pub open spec fn run_serves(t: T, w: Served) -> bool {
    let (d, c) = (t.opened.d, read_run(t, w));
    &&& execution_assumptions(t, w.r) ==> {
        &&& safe(d, c.r)
        &&& fed(c, d) && chains::<Seq<nat>, W>(t, w)
    }
    &&& execution_assumptions(t, w.r) && kernels_ok(d, w.r) ==> holds(d, c.r)
    &&& forall|q: ReqId| #[trigger] t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(t, w, q)
    &&& forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] reads_own(t, w, k)
    &&& calls_ok(d, w.r)
    &&& optimized_graph_explains_run(d, c.r) && submitted_work_follows_plans(t, w)
}

pub open spec fn release_claim(t: T) -> bool {
    &&& exists|w: Served| #[trigger] run_of(t, w)
    &&& forall|w: Served| #[trigger] run_of(t, w) ==> run_serves(t, w)
    &&& groups_of(t.opened.d, t.world.device_handles) && device_handles_distinct(t.world.device_handles)
    &&& rewrites_preserve_exact_reference(t.opened.d)
    &&& session_trace_consistent(t) && collectives_on_whole_joined_groups(t)
}
"""
    GROUPS_RS = """pub open spec fn rewrites_preserve_exact_reference(d: D) -> bool {
    &&& rewrites_keep(d) && reference_names(d)
}

pub open spec fn optimized_graph_explains_run(d: D, r: R) -> bool {
    &&& values_explained(d, r) && calls_ran(d, r)
}

pub open spec fn submitted_work_follows_plans(t: T, w: Served) -> bool {
    let c = read_run(t, w);
    &&& cuts_no_group(c.r.step_graph)
    &&& sent_back(t.opened.d, w.r)
}

pub open spec fn session_trace_consistent(t: T) -> bool {
    &&& steps_known(t) && steps_loaded(t)
}

pub open spec fn collectives_on_whole_joined_groups(t: T) -> bool {
    &&& calls_joined(t.opened.d, t.world)
}

pub open spec fn rules_fit(t: T) -> bool {
    forall|k: int| t.opened.rules.contains_key(k) ==> fits(t, k)
}

pub open spec fn sixth(t: T) -> bool {
    &&& extra(t) ==> at(t)
}
"""
    # A line of each group of the claim above.
    GROUP_LINES = {
        "rewrites_preserve_exact_reference": "    &&& rewrites_keep(d) && reference_names(d)\n",
        "optimized_graph_explains_run": "    &&& values_explained(d, r) && calls_ran(d, r)\n",
        "submitted_work_follows_plans": "    &&& sent_back(t.opened.d, w.r)\n",
        "session_trace_consistent": "    &&& steps_known(t) && steps_loaded(t)\n",
        "collectives_on_whole_joined_groups": "    &&& calls_joined(t.opened.d, t.world)\n",
    }

    def test_premises_ledger_controls(self):
        """On a claim and a ledger that are made up, so no change of the real ones moves a control."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ledger, engine, core = root / claim_ledger.PREMISES_DIR, root / "std/x/src/lib.rs", root / "core/spec/src/lib.rs"
            (root / "Cargo.toml").write_text('[workspace]\nmembers = ["core/spec", "std/x"]\n')
            for lib, crate, text in ((core, "coral-spec", self.CORE_RS), (engine, claim_ledger.CLAIM_CRATE, self.CLAIM_RS)):
                lib.parent.mkdir(parents=True)
                (lib.parent.parent / "Cargo.toml").write_text(f'[package]\nname = "{crate}"\n')
                lib.write_text(text)
            parts = core.with_name("claim.rs")
            parts.write_text(self.GROUPS_RS)
            for p in (ledger, root / hygiene.ASSUMPTIONS_DIR):
                p.mkdir(parents=True)
            shutil.copytree(Path(hygiene.__file__).resolve().parents[1] / hygiene.RULE_DIR, root / hygiene.RULE_DIR)
            (root / hygiene.ASSUMPTIONS_DIR / "r.md").write_text(self.ROWS_HEAD + "| `device-store` | x | x | none | p |\n")
            row = 'names = ["{0}"]\nkind = "predicate"\ncrate = "coral-spec"\nstatus = "Unresolved"\nowner = "x"\nnote = "x"\n'
            for n in ("moved_ok", "logged", "kernels_ok"):
                (ledger / f"{n}.toml").write_text(row.format(n))
            (ledger / "kept.toml").write_text(row.format("kept") + 'not_a_premise = "a relation between two tables"\n')
            gap = 'names = ["{0}"]\nkind = "gap"\ngap = "{1}"\nstatus = "Unresolved"\nowner = "x"\nnote = "x"\nnot_a_premise = "x"\n'
            (ledger / "Run.backend.toml").write_text(gap.format("Run", "backend"))
            (ledger / "reachable.token_run.toml").write_text(gap.format("reachable", "token_run"))
            (ledger / "reachable.block_run.toml").write_text(gap.format("reachable", "block_run") + 'rule = "coral/block-refine"\n')
            self.assertEqual(claim_ledger.check_premises_ledger(root), [])  # pass control

            def planted(path: Path, old: str, new: str) -> str:
                text = path.read_text()
                self.assertEqual(text.count(old), 1, (path.name, old))
                path.write_text(text.replace(old, new))
                errs = claim_ledger.check_premises_ledger(root)
                path.write_text(text)
                return "\n".join(errs)

            def refused(why: str, *plants: tuple[Path, str, str]) -> None:
                for plant in plants:
                    with self.subTest(old=plant[1], new=plant[2]):
                        self.assertIn(why, planted(*plant))

            # A condition of the claim without a row, wherever it stands.
            safe, both, told = "        &&& safe(d, c.r)\n", " && kernels_ok(d, w.r) ==>", "t.client_outputs.contains_key(q) ==>"
            whole = "    &&& calls_ok(d, w.r)\n"
            refused("condition `extra` has no row",
                    (core, both, both.replace(" ==>", " && w.m.extra(d) ==>")), (core, both, " && extra(d)" + both),
                    (core, safe, "        &&& extra(d) ==> safe(d, c.r)\n"),
                    (core, safe, "        &&& extra(d) ==> {\n            &&& safe(d, c.r)\n        }\n"),
                    (core, told, "t.client_outputs.contains_key(q) && extra(d) ==>"))
            # And in the set of rows that it names behind a `let`.
            each_rule, once = "    &&& forall|k: int| t.opened.rules.contains_key(k) ==>", " && device_handles_distinct(t.world.device_handles)\n"
            refused("release_claim: condition `extra` has no row",
                    (core, " && kernels_ok(d, w.r) ==>", " && kernels_ok(d, w.r) && extra(d) ==>"),
                    (core, "moved_ok(d, r) && logged(d, r)\n", "moved_ok(d, r) && logged(d, r) && extra(d)\n"),
                    (core, "    &&& calls_ok(d, w.r)\n", "    &&& extra(d) ==> calls_ok(d, w.r)\n"),
                    (core, each_rule, each_rule.replace(" ==>", " && extra(d) ==>")), (core, "run_of(t, w) ==>", "run_of(t, w) && extra(t) ==>"),
                    (core, once, once + "    &&& extra(t) ==> table_whole(t)\n"))
            refused("condition `contains_key` has no row", (core, each_rule, each_rule.replace("(k) ==>", "(first(t)) ==>")),  # of no variable that the line binds
                    (core, each_rule, each_rule.replace("t.opened.rules.", "t.seen.")),  # and of another table
                    # The line's own variable inside another call, beside the true guard too, or a field that has its name.
                    (core, each_rule, each_rule.replace("(k) ==>", "(only(t, k)) ==>")), (core, each_rule, each_rule.replace(" ==>", " && t.opened.rules.contains_key(only(t, k)) ==>")),
                    (core, each_rule, each_rule.replace("(k) ==>", "(t.k.len()) ==>")),
                    (core, "t.client_outputs.contains_key(q) ==>", "t.client_outputs.contains_key(q) && t.client_outputs.contains_key(only(t, q)) ==>"))
            # So it is in each group that the claim is written with, and a group that is not said, or that cannot be read, is no group.
            self.assertEqual(set(self.GROUP_LINES), set(claim_ledger.CLAIM_GROUPS))
            for group, line in self.GROUP_LINES.items():
                refused("release_claim: condition `extra` has no row", (parts, line, line.replace("&&& ", "&&& extra(t) ==> ")),
                        (parts, line, line + "    &&& moved_ok(d, r) && extra(t) ==> at(t)\n"))
                refused(f"`{group}` has no line `&&& ..`", (parts, line, line.replace("&&& ", "")) if group != "submitted_work_follows_plans" else
                        (parts, "    &&& cuts_no_group(c.r.step_graph)\n" + line, "    sent_back(t.opened.d, w.r)\n"))
                refused(f"`{group}` has `!`, in which a condition could hide", (parts, line, "    &&& !extra(t) || at(t)\n"))
                refused(f"defines `spec fn {group}` 0 times", (parts, f"spec fn {group}(", f"spec fn {group}_not("))
                refused(f"the group `{group}` does not stand in the module `claim`", (parts, f"spec fn {group}(", f"spec fn {group}_not("))
                said = re.search(rf"(?<!spec fn ){group}\([^)]*\)", self.CORE_RS)[0]
                refused(f"`release_claim` does not say `{group}`", (core, said, "at(t)"))
            # A group more, with a condition of its own, wherever the claim says it: it is named in CLAIM_GROUPS, and then its condition is seen. What the
            # module defines and the claim does not say is no fault (`rules_fit` and `sixth` in the pass control above).
            more = [(core, whole, whole + "    &&& sixth(t)\n"), (core, once, " && device_handles_distinct(t.world.device_handles) && claim::sixth(t)\n"),
                    (core, safe, safe + "        &&& sixth(t)\n"), (parts, self.GROUP_LINES["session_trace_consistent"], "    &&& steps_known(t) && steps_loaded(t) && sixth(t)\n")]
            refused("is a group that CLAIM_GROUPS does not name, so a condition in it is not seen: name `sixth` in CLAIM_GROUPS", *more)
            refused("name `rules_fit` in CLAIM_GROUPS", (core, whole, whole + "    &&& rules_fit(t)\n"))
            with mock.patch.object(claim_ledger, "CLAIM", claim_ledger.CLAIM._replace(says=(*claim_ledger.CLAIM.says, "sixth"))):
                refused("release_claim: condition `extra` has no row", *more)
            parts.rename(parts.with_name("other.rs"))
            self.assertIn("the module `claim` of crate coral-spec is not there", "\n".join(claim_ledger.check_premises_ledger(root)))
            parts.with_name("other.rs").rename(parts)
            runs = "forall|w: Served| #[trigger] run_of(t, w) ==>"
            refused("release_claim: condition `run_of` has no row", (core, runs, runs.replace("run_of(t, w)", "run_of(t, only(w))")),
                    (core, runs, runs.replace(" ==>", " && other::run_of(t, w) ==>")))
            # So is a call that only looks like a guard, and a guard of a variable that what the line says does not speak of.
            refused("condition `contains_key` has no row", (core, runs, "forall|w: Served, q: Q| #[trigger] run_of(t, w) && t.client_outputs.contains_key(q) ==>"))
            refused("release_claim: condition `is_run` has no row", (core, runs, runs.replace(" ==>", " && is_run(w) ==>")), (core, runs, runs.replace(" ==>", " && s.is_run(w) ==>")))
            refused("release_claim: condition `stream_reads_sent_chunks` has no row", (core, runs, runs.replace(" ==>", " && other::stream_reads_sent_chunks(w) ==>")))
            # What is said of each run is not said of one.
            refused("it is to hold of each", *((core, runs + " run_serves(t, w)", new) for new in (
                    "exists|w: Served| #[trigger] run_of(t, w) && run_serves(t, w)", "exists|w: Served| run_serves(t, w)", "exists|w: Served| { &&& run_of(t, w) &&& run_serves(t, w) }")))
            # An argument of a call in a named set could hide one too.
            refused("condition `execution_assumptions` has no row", *((core, "moved_ok(d, r) && logged(d, r)\n", f"moved_ok(d, r) && logged(d, {arg})\n") for arg in (
                    "if extra(r) { r } else { none() }", "choose|r2: R| extra(r2)", "r, extra(r) ==> kept(d, r)", "|x: R| extra(x)")))
            # A `let` in which a condition could hide opens no set: the set itself has no row then.
            refused("condition `execution_assumptions` has no row", (core, "    let d = t.opened.d;\n", "    let d = t.opened.d;\n    let ok = extra(d) ==> moved_ok(d, r);\n"),
                    (core, "moved_ok(d, r) && logged(d, r)\n", "moved_ok(d, r) && (extra(d) ==> logged(d, r))\n"))
            # A set may be asked behind the one fact that the claim says itself, whole or as one call: its conditions are named all the same.
            says = "    &&& groups_of(t.opened.d, t.world.device_handles)"
            fact = "contracts_declared(t.opened.d, t.opened.declared)"
            of_set, one = "    &&& moved_ok(d, r) && logged(d, r)\n}", "    &&& execution_assumptions(t, w.r) && kernels_ok(d, w.r) ==>"
            plain = core.read_text()
            behind = plain.replace(says, f"    &&& {fact}\n{says}").replace(of_set, of_set.replace("    &&&", "    contracts_declared(d, t.opened.declared) ==> {\n        &&&").replace("\n}", "\n    }\n}"))
            behind = behind.replace(one, one.replace("kernels_ok(d, w.r)", "kernel_assumption(t, w.r)")) + f"pub open spec fn kernel_assumption(t: T, r: R) -> bool {{\n    {fact} ==> kernels_ok(t.opened.d, r)\n}}\n"
            core.write_text(behind)
            self.assertEqual(claim_ledger.check_premises_ledger(root), [])  # pass control
            refused("condition `execution_assumptions` has no row", (core, f"    &&& {fact}\n", ""),  # the claim does not say the fact
                    (core, "contracts_declared(d, t.opened.declared) ==>", "extra(d, t.opened.declared) ==>"),  # another fact, or the fact of something else
                    (core, "contracts_declared(d, t.opened.declared) ==>", "contracts_declared(d, t.seen) ==>"),
                    (core, "    let d = t.opened.d;\n    contracts", "    let d = other(t);\n    contracts"),
                    # A second `d` or `t` behind the right one: the guard speaks of that.
                    *((core, "    let d = t.opened.d;\n    contracts", f"    let d = t.opened.d;\n    {second}\n    contracts") for second in (
                        "let d = other(t);", "let (d, c) = other(t);", "let d: D = other(t);", "let t = other(t);")),
                    (core, "moved_ok(d, r) && logged(d, r)\n", "moved_ok(d, r) && extra(d) ==> logged(d, r)\n"))
            refused("condition `kernel_assumption` has no row", (core, "==> kernels_ok(t.opened.d, r)", "==> extra(t) ==> kernels_ok(t.opened.d, r)"),
                    (core, "==> kernels_ok(t.opened.d, r)", "==> kernels_ok(t.opened.d, r) || extra(t)"))
            refused("condition `more_ok` has no row", (core, "logged(d, r)\n", "logged(d, r) && more_ok(d, r)\n"),
                    (core, "==> kernels_ok(t.opened.d, r)", "==> kernels_ok(t.opened.d, r) && more_ok(t)"))
            # Each of these says by its own text which line is not read, or not as it seems.
            short = fact.replace("t.opened.d,", "d,")
            refused(f"`{short}` of `release_claim` is not `{fact}`, letter for letter", (core, f"    &&& {fact}\n", f"    &&& {short}\n"))
            for gone in ("", f"    &&& {short}\n"):  # the fact is not said, or in another spelling: neither set is read
                refused("`execution_assumptions(t, w.r)` cannot be read as a set of conditions: `contracts_declared(d, t.opened.declared) ==>`", (core, f"    &&& {fact}\n", gone))
                refused(f"`kernel_assumption(t, w.r)` cannot be read as a set of conditions: `{fact} ==>`", (core, f"    &&& {fact}\n", gone))
            core.write_text(plain)
            of_set, line = "moved_ok(d, r) && logged(d, r)\n", "    &&& execution_assumptions(t, w.r) && kernels_ok(d, w.r) ==> holds(d, c.r)\n"
            refused("`logged(d, r) == on(r)` in it is not one named call", (core, of_set, "moved_ok(d, r) && logged(d, r) == on(r)\n"))
            refused("`extra(d)` stands before its first `&&&`", (core, "    let d = t.opened.d;\n    &&& moved", "    extra(d)\n    &&& moved"))
            refused("in it reads that condition twice", (core, of_set, "moved_ok(d, r) && logged(d, r) && moved_ok(d, r)\n"),
                    (core, of_set, "moved_ok(d, r) && logged(d, r) && moved_ok(d, r2)\n"))
            refused("`logged(d, other(r))` in it speaks of `other(r)`", (core, of_set, "moved_ok(d, r) && logged(d, other(r))\n"))
            refused("it binds `r` twice", (core, "    let d = t.opened.d;\n    &&& moved", "    let d = t.opened.d;\n    let r = other(t);\n    &&& moved"))
            refused("`holds(d, c.r)` in `execution_assumptions(t, w.r) && kernels_ok(d, w.r) ==> holds(d, c.r)` of `run_serves` is read twice", (core, line, line + line))
            refused("`calls_ok(d, w.r)` in `calls_ok(d, w.r)` of `run_serves` is read twice", (core, whole, whole + whole))
            refused("`run_serves(t, w)` in `forall|w: Served| run_of(t, w) ==> run_serves(t, w)` of `release_claim` is read twice",
                    (core, "==> run_serves(t, w)\n", "==> run_serves(t, w)\n    &&& forall|w: Served| run_of(t, w) ==> run_serves(t, w)\n"))
            refused("condition `kernels_ok` is read twice, in `execution_assumptions(t, w.r)` and in `kernels_ok(d, w.r)`", (core, of_set, "moved_ok(d, r) && logged(d, r) && kernels_ok(d, r)\n"))
            refused("`kernels_ok(d, w.r)` in `execution_assumptions(t, w.r) && kernels_ok(d, w.r) && kernels_ok(d, w.r) ==> holds(d, c.r)` of `run_serves` is read twice",
                    (core, both, " && kernels_ok(d, w.r)" + both))
            # One name asks one thing on every line: a row is found by the name alone.
            refused("of another line are two conditions by one name", (core, line, line.replace("(t, w.r)", "(t, c.r)")), (core, line, line + "    &&& kernels_ok(d, c.r) ==> held(d)\n"))
            refused("speaks of `other(w)`, which is no plain name", (core, line, line.replace("(d, w.r)", "(d, other(w))")), (core, "==> run_serves(t, w)", "==> run_serves(t, other(w))"))
            refused("`run_serves` binds `t` twice", (core, "    let (d, c)", "    let t = other(t);\n    let (d, c)"))
            refused("`forall|t: T| t.opened.rules.contains_key(k) ==> reads_own(t, w, k)` of `run_serves` binds `t` a second time",
                    (core, "forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger]", "forall|t: T| t.opened.rules.contains_key(k) ==> #[trigger]"))
            refused("of `run_serves` binds `d` a second time", (core, line, line.replace("&&& ", "&&& forall|d: D| ")))
            # The body that is read is the meaning, on no condition: nothing more stands around the name.
            of_run, of_claim, of_exec = "fn run_serves(t: T, w: Served) -> bool {", "fn release_claim(t: T) -> bool {", "fn execution_assumptions(t: T, r: R) -> bool {"
            when = "decreases 0nat when extra(t)"
            for name, head in (("run_serves", of_run), ("release_claim", of_claim)):
                refused(f"`-> bool {when}` stands around the name of `{name}`", (core, head, head.replace(" {", f"\n    {when}\n{{")))
                refused(f"`#[verifier::external_body] pub open` stands around the name of `{name}`", (core, f"pub open spec {head}", f"#[verifier::external_body]\npub open spec {head}"))
            refused("`<X: Calm>` stands around the name of `run_serves`", (core, of_run, of_run.replace("(", "<X: Calm>(", 1)))
            refused(f"cannot be read as a set of conditions: `-> bool {when}` stands around its name", (core, of_exec, of_exec.replace(" {", f"\n    {when}\n{{")))
            refused("cannot be read as a set of conditions: `#[verifier::external_body] pub open` stands", (core, f"pub open spec {of_exec}", f"#[verifier::external_body]\npub open spec {of_exec}"))
            self.assertEqual(planted(core, f"pub open spec {of_run}", f"#[verifier::opaque]\npub open spec {of_run}"), "")  # pass control
            # What a line speaks of: a `let`, the argument of a conclusion, the type of what it binds.
            pair = "(t.opened.d, read_run(t, w));"
            refused("a `let` of `run_serves` gives `(t.opened.d, read_run(t, other(w)))`", (core, pair, "(t.opened.d, read_run(t, other(w)));"))
            refused("a `let` of `run_serves` gives `(other(t), read_run(t, w))`", (core, pair, "(other(t), read_run(t, w));"))  # the second call
            refused("a `let` in it gives `other(t)`", (core, "    let d = t.opened.d;\n    &&& moved", "    let d = other(t);\n    &&& moved"))
            refused("`calls_ok(d, other(w))` in `calls_ok(d, other(w))` of `run_serves` speaks of `other(w)`", (core, whole, whole.replace("w.r", "other(w)")))
            refused("binds `w: Calm`, and", (core, runs, runs.replace("Served", "Calm")))
            refused("binds `k: u8`, and", (core, each_rule, each_rule.replace("int", "u8")))
            refused("binds `z: Never`, and", (core, runs, runs.replace("Served", "Served, z: Never")))
            refused("`let (d, c) = (t.opened.d, read_run(t, w)); extra(d)` of `run_serves` stands before the first `&&&`", (core, "read_run(t, w));\n", "read_run(t, w));\n    extra(d)\n"))
            refused("`release_claim` does not say `run_serves`", (core, "==> run_serves(t, w)", "==> run_says(t, w)"))
            refused("crate coral-spec defines `spec fn run_serves` 0 times", (core, "spec fn run_serves(", "spec fn run_says("))
            # A guard speaks of a variable that its line binds; of anything else it is a condition.
            refused("condition `run_of` has no row", (core, whole, "    &&& run_of(t, w) ==> table_whole(w, s.links())\n"),
                    (core, whole, "    &&& forall|x: Stream<W>| run_of(t, w) ==> table_at(x)\n"))
            # Any other form could hide one.
            hide = "a condition could hide"
            refused(hide, *((core, whole, f"    &&& {form}\n") for form in (
                        "(extra(w.d) ==> table_whole(w, s.links()))", "extra(w.d) ==> kernels_ok(w.sem, w.r) ==> table_whole(w, s.links())",
                        "table_whole(w, s.links()) <== extra(w.d)", "!extra(w.d) || table_whole(w, s.links())",
                        "if extra(w.d) { table_whole(w, s.links()) } else { true }", "w.m.len() > 0 ==> table_whole(w, s.links())",
                        "{ &&& extra(w.d) } ==> table_whole(w, s.links())", "exists|q: Q| extra(q) ==> table_whole(w, q)",
                        "(table_whole(w, s.links()) && extra(w.d)) == extra(w.d)", "extra(w.d) == (extra(w.d) && table_whole(w, s.links()))",
                        "table_whole(w, s.links()) == extra(w.d)", "same(table_whole(w, s.links()), extra(w.d) ==> fed(w))",
                        "forall|q: Q| #![trigger at(q)] { extra(w.d) ==> table_whole(w, q) }", "ok ==> table_whole(w, s.links())",
                        "match w.m { Some(m) => table_whole(w, m), None => true }", "x matches Some(m) ==> table_whole(w, m)",
                        "table_whole(w, s.links()) && forall|q: Q| extra(q) ==> at(q)",
                        "table_whole(w, if extra(w.d) { s.links() } else { none() })", "table_whole(w, choose|q: Q| extra(q))",
                        "kernels_ok(w.sem, extra(w.d) ==> fed(w)) ==> table_whole(w, s.links())",
                        "kernels_ok(w.sem, w.r) ==> same(fed(w), extra(w.d) ==> fed(w))")),
                    (core, "    let (d, c)", "    let ok = |q: Q| extra(q);\n    let (d, c)"),
                    (core, "    let (d, c)", "    let ok = extra(w.d) ==> fed(w);\n    let (d, c)"))
            for good in ("forall|q: ReqId| #[trigger] at(q)", "{ &&& at(w) }", "forall|q: ReqId| #![trigger at(q)] { &&& at(q) }"):  # pass controls
                self.assertEqual(planted(core, whole, f"{whole}    &&& {good}\n"), "")
            refused("has no line `&&& ..`", (core, whole, "    &&& kernels_ok(w.sem, w.r) ==> { table_whole(w, s.links()) }\n"))
            refused("defines `spec fn execution_assumptions` 2 times", (core, "pub open spec fn run_serves(", "spec fn execution_assumptions() -> bool;\npub open spec fn run_serves("))
            # Nothing is asked before the claim: a condition moved into the `requires` of the function that gives it.
            gives = "requires nothing, so what it rests on"
            serves, ens = "    pub fn serves(&self)\n", "        ensures\n"
            released = "            forall|pins: PinnedFiles| release_claim(#[trigger] self.execution_state().trace(pins)),\n"
            by_any = released.replace("release_claim", "claimed_by_any")
            ens += released + by_any + "            weights_of_files(self.execution_state()),\n    {"
            refused(gives, (engine, ens, "        requires\n            extra(self.execution_state()),\n" + ens),
                    (engine, ens, ens.replace("weights_of", "extra(self.execution_state()) ==> weights_of")), (engine, ens, ens.replace("weights_of", "other_of")),
                    (engine, ens, ens.replace("self.execution_state()", "self.first()")),  # of a session that is not its own
                    # The release claim: not said, said on a condition, of another trace.
                    (engine, released, ""), (engine, released, released.replace("| release", "| extra(pins) ==> release")),
                    (engine, released, released.replace("execution_state()", "first()")),
                    # The same by every measure of an acceptable result.
                    (engine, by_any, ""), (engine, by_any, by_any.replace("| claimed", "| extra(pins) ==> claimed")))
            # The one that a client's stream is said by, in the same way: of this session's streams, on no other condition.
            stream, made = "    pub fn serves_stream(&self, x: &Stream<W>)\n", "x.ident().session == self.execution_state().clients_at() ==>"
            told_of = " stream_reads_sent_chunks(*x, self.execution_state().submitted(), self.execution_state().history()),\n"
            refused(gives, (engine, stream, stream + "        requires\n            extra(self.execution_state()),\n"),
                    (engine, made, made.replace(" ==>", " && extra(self.execution_state()) ==>")), (engine, made, made.replace("ident()", "other()")),
                    (engine, told_of, ""), (engine, told_of, told_of.replace("stream_reads_sent_chunks", "extra(*x) ==> stream_reads_sent_chunks")),
                    # a session that is not its own, and a condition in an argument
                    (engine, told_of, told_of.replace("execution_state().history", "first().history")), (engine, told_of, told_of.replace("*x,", "if extra(*x) { *x } else { none() },")),
                    (engine, told_of, told_of.rstrip("\n") + " extra(*x) ==> on(),\n"))
            refused("not a `pub fn` that runs", *((engine, fn, fn.replace("pub fn", word)) for fn in (serves, stream)
                                                  for word in ("fn", "pub proof fn", "pub(crate) fn", "pub unsafe fn")))
            refused(gives, (engine, ens, ens.replace("    {", "            extra(self.execution_state()) ==> self.on(),\n    {")))
            # They are the owner's own, once in the crate, and nothing marks them.
            owner = "impl<W> CheckedExecution<W> {\n"
            for f in ("serves", "serves_stream"):
                refused(f"has `CheckedExecution::{f}` 0 times", (engine, owner, "impl<W> Other<W> {\n"), (engine, owner, "impl<W> Fake<CheckedExecution<W>> {\n"),
                        (engine, owner, "impl<W: Fn(u8) -> CheckedExecution<u8>> Other<W> {\n"), (engine, f"fn {f}(&self", f"fn {f}_not(&self"))
            for at, line in (("serves", serves), ("serves_stream", stream)):
                refused(f"`CheckedExecution::{at}` is not plainly a function that runs",
                        *((engine, line, f"    {mark}\n{line}") for mark in ("#[verifier::external_body]", "#[cfg(test)]", "#[cfg(any(\n        test,\n    ))]",
                                                                                  "#[verifier(external_body)] #[inline]")),
                        *((engine, owner, f"{mark}\n{owner}") for mark in ("#[cfg(any(\n    test,\n))]", '#[cfg(test)]\n#[doc = "}"]', "unsafe")),
                        *((engine, owner, f"#[cfg(test)]\nmod more{gap}{{\n}}\n{owner}") for gap in (" ", "\n")),
                        *((engine, "pub proof fn lemma_claim", f"{mark}\nverus! {{\npub proof fn lemma_claim") for mark in ("#[cfg(test)]", "#[verifier::external]")),
                        (engine, owner, "#[cfg(test)]\n" + owner), (engine, owner, "#[verifier::external]\n" + owner),
                        (engine, owner, "impl<W> Says for CheckedExecution<W> {\n"), (engine, "pub proof fn lemma_claim", "#![cfg(test)]\npub proof fn lemma_claim"))
            for name in ("tests.rs", "tests/more.rs", "claim_tests.rs", "test_claim.rs"):  # the same words in a test's file, and none elsewhere
                with self.subTest(file=name):
                    text, other = engine.read_text(), engine.parent / name
                    other.parent.mkdir(exist_ok=True)
                    i = text.index(owner)
                    engine.write_text(text[:i])
                    other.write_text(text[i:])
                    self.assertIn("`CheckedExecution::serves` is not plainly a function that runs", "\n".join(claim_ledger.check_premises_ledger(root)))
                    engine.write_text(text)
                    self.assertIn("has `CheckedExecution::serves` 2 times", "\n".join(claim_ledger.check_premises_ledger(root)))  # beside the real one
                    other.unlink()
            # The way to its file: each `mod` line is there and unmarked.
            text = engine.read_text()
            (engine.parent / "held").mkdir()
            for name, way in (("held.rs", {}), ("held/owner.rs", {"held.rs": "pub(crate) mod owner;\n"})):
                for f, t in (way | {name: text}).items():
                    (engine.parent / f).write_text(t)
                for line, good in (("pub mod held;\n", True), ("use x::y;\npub(in crate::z) mod held;\n", True), ("#[cfg(test)]\npub mod held;\n", False),
                                   ("#[verifier::external]\nmod held;\n", False), ("", False)):
                    with self.subTest(file=name, line=line):
                        engine.write_text(line)
                        errs = "\n".join(claim_ledger.check_premises_ledger(root))
                        self.assertEqual("is not plainly a function that runs" not in errs, good, errs)
                (engine.parent / name).unlink()
            engine.write_text(text)
            # The claim is read from its spec function, not from another function of that name.
            engine.write_text(text[:text.index(owner)] + "/* /* " + text[text.index(owner):] + " */ */\n")  # a comment is no code
            self.assertIn("has `CheckedExecution::serves` 0 times", "\n".join(claim_ledger.check_premises_ledger(root)))
            engine.write_text(text)
            clean = "pub proof fn run_serves(w: Served) {\n    &&& table_whole(w, w.links())\n}\n"
            text = core.read_text()
            core.write_text(clean + text.replace(both, both.replace(" ==>", " && extra(w.d) ==>")))
            self.assertIn("condition `extra` has no row", "\n".join(claim_ledger.check_premises_ledger(root)))
            core.write_text(text)
            # Rows: each condition's is needed, and a row that is no condition says why it stays.
            for n in ("moved_ok", "logged", "kernels_ok"):
                with self.subTest(row=n):
                    text = (ledger / f"{n}.toml").read_text()
                    (ledger / f"{n}.toml").unlink()
                    errs = claim_ledger.check_premises_ledger(root)
                    self.assertEqual(errs, [f"premises-ledger: {of}: condition `{n}` has no row in {claim_ledger.PREMISES_DIR}/"
                                            for of in ("release_claim",)])
                    (ledger / f"{n}.toml").write_text(text)
            refused("`kernels_ok` is no condition of release_claim", (core, " && kernels_ok(d, w.r) ==>", " ==>"))
            refused("`logged` is no condition of release_claim", (core, " && logged(d, r)\n", "\n"))
            kept, moved = ledger / "kept.toml", ledger / "moved_ok.toml"
            refused("`kept` is no condition", (kept, 'not_a_premise = "a relation between two tables"\n', ""))
            refused("so `not_a_premise` is false", (moved, 'note = "x"\n', 'note = "x"\nnot_a_premise = "x"\n'))
            refused("defines no spec predicate `gone`", (kept, '["kept"]', '["gone"]'))
            refused("is neither Unresolved nor Trusted", *((moved, '"Unresolved"', s) for s in ('"Proved"', '"Scope"')))
            refused("a Trusted row's `trust_row` names an assumption",
                    *((moved, '"Unresolved"', '"Trusted"\n' + t) for t in ("", 'trust_row = "nowhere"', 'trust_row = "none yet: the kernel receipts add it"')))
            refused("only a Trusted row has a `trust_row`", (moved, '"Unresolved"', '"Unresolved"\ntrust_row = "device-store"'))
            self.assertEqual(planted(moved, '"Unresolved"', '"Trusted"\ntrust_row = "device-store"'), "")
            refused("predicate or gap", (moved, '"predicate"', '"conjunct"'))
            refused("no field `path`", (moved, 'note = "x"\n', 'note = "x"\npath = "ran_physical.moved_ok"\n'))
            # A gap row: its item exists, it is a debt, and it stands for no condition.
            run = ledger / "Run.backend.toml"
            refused("defines no function or struct `theorem_gone`", (run, '["Run"]', '["theorem_gone"]'))
            refused("a gap row is Unresolved", (run, '"Unresolved"', '"Trusted"\ntrust_row = "device-store"'),
                    (run, 'not_a_premise = "x"\n', ""))
            refused("is named Run.other.toml", (run, 'gap = "backend"', 'gap = "other"'))
            # A row about one rule lets a target that does not serve the rule pass, so no other row may say it is one.
            rule = 'rule = "coral/block-refine"'
            refused("any other row is about every target", (run, 'note = "x"\n', f'note = "x"\n{rule}\n'),
                    (moved, 'note = "x"\n', f'note = "x"\n{rule}\n'))
            moved.rename(ledger / "moved.toml")
            self.assertIn("is named moved_ok.toml", "\n".join(claim_ledger.check_premises_ledger(root)))

    def test_trust_defined_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows, src = root / hygiene.ASSUMPTIONS_DIR, root / "core" / "tcb" / "x"
            for p in (rows, src):
                p.mkdir(parents=True)
            (src / "gate").write_text("//! `Gate::shut` is gone, and `Pin::open`.\npub struct Gate;\nimpl Gate { pub fn open() {} }\n")
            (src / "more").write_text("impl<'a> Drop for Gate<'a> { fn drop(&mut self) {} }\n")

            def errs(file: str, name: str) -> list[str]:
                (rows / "r.md").write_text(self.ROWS_HEAD + f"| `r` | {file} | {name} | none | p |\n")
                return hygiene.check_trust_defined(root)

            for name in ("`Gate::open`", "`Gate` (`read`, `write`)", "`Gate`, `Gate::open`"):  # pass controls
                self.assertEqual(errs("`core/tcb/x/gate`", name), [], name)
            self.assertEqual(errs("`core/tcb/x/more`", "`Gate::drop`"), [])  # a type defined elsewhere, its impl here
            self.assertEqual(errs("none on main", "`Gate::shut`"), [])  # a row that says its code is gone
            # Negative controls: a function that left main, though a comment still names it; another type's function of the
            # same name (a row for `PinnedCode::new` may name a file with other `fn new`s); the second name of a cell; a
            # name that only starts like one defined; a file that is gone.
            for file, name, bad in (("`core/tcb/x/gate`", "`Gate::shut`", "Gate::shut"),
                                    ("`core/tcb/x/gate`", "`Pin::open`", "Pin::open"),
                                    ("`core/tcb/x/gate`", "`Gate::open`, `Gate::shut`", "Gate::shut"),
                                    ("`core/tcb/x/gate`", "`Gate::ope`", "Gate::ope"),
                                    ("`core/tcb/x/gone`", "`Gate::open`", "Gate::open")):
                got = errs(file, name)
                self.assertEqual(len(got), 1, (name, got))
                self.assertIn(f"`{bad}` is defined in no file its File cell names", got[0])

    def test_trust_lists_negative_controls(self):  # config/lint-rules tcb_boundary path lists: one entry a line, sorted, reasons
        head = '[ast.rules.r]\nkind = "tcb_boundary"\nforbid = ["external_body"]\n'
        good = head + 'exclude = [\n  "core/a/**",  # row one\n  "core/b/x.rs",  # row two\n]\nreason = "outside the listed paths"\n'
        self.assertEqual(hygiene.check_trust_lists_text("r.toml", good), [])
        cases = {
            "not one entry per line": head + 'exclude = ["a/**", "b/x.rs"]\nreason = "outside the listed paths"\n',
            "not sorted": good.replace('"core/a/**"', '"core/c/**"'),
            "on a line of its own": good.replace('  # row two', ''),
            "names listed paths": good.replace('outside the listed paths', 'outside core/a and core/b/x.rs'),
        }
        for why, text in cases.items():
            errs = hygiene.check_trust_lists_text("r.toml", text)
            self.assertTrue(any(why in e for e in errs), (why, errs))
        # The list of what is trusted has the two forms that needs_sign.py reads: with another one it says of no file whether it is trusted.
        both = '[ast.rules.%s]\nkind = "tcb_boundary"\ninclude = [\n  "core/a/**",  # row one\n  "%s",  # row two\n]\nexclude = [\n  "%s",  # row three\n]\n'
        self.assertEqual(hygiene.check_trust_lists_text("r.toml", both % ("tcb-inventory", "core/b/x.rs", "core/a/y.rs")), [])
        for rows in (("core/b/src/*_tests.rs", "core/a/y.rs"), ("core/b/*/x.rs", "core/a/y.rs"), ("core/b/*", "core/a/y.rs"), ("core/b/x.rs", "core/a/y/**")):
            errs = hygiene.check_trust_lists_text("r.toml", both % ("tcb-inventory", *rows))
            self.assertEqual([("needs_sign.py reads" in e, next(p for p in rows if "*" in p) in e) for e in errs], [(True, True)], (rows, errs))
            self.assertEqual(hygiene.check_trust_lists_text("r.toml", both % ("another", *rows)), [])
        # `include` is held the same way.
        self.assertTrue(hygiene.check_trust_lists_text("r.toml", head + 'include = ["a/**"]\n'))
        # A rule of another kind is not held to it.
        self.assertEqual(hygiene.check_trust_lists_text("r.toml", good.replace("tcb_boundary", "forbid") .replace(
            'exclude = [\n  "core/a/**",  # row one\n  "core/b/x.rs",  # row two\n]', 'exclude = ["b", "a"]')), [])
        # The one-line form is refused.
        old = ('[ast.rules.tcb-external-body]\nkind = "tcb_boundary"\nforbid = ["external_body"]\nexclude = '
               '["std/drivers/**", "core/tcb/http/**"]\ntests = true\nreason = "outside std/drivers and core/tcb/http"\n')
        errs = hygiene.check_trust_lists_text("tcb-external-body.toml", old)
        self.assertTrue(any("one entry per line" in e for e in errs) and any("names listed paths" in e for e in errs), errs)

    def test_trust_lists_watched_negative_controls(self):  # a file left out of the trusted count is looked at by all three rules
        def rules(**change) -> dict[str, dict]:
            return {"tcb-inventory": {"include": ["a/**"], "exclude": ["a/p.rs", "a/q.rs"]}, "tcb-test-inventory": {"include": ["t/**"]},
                    "uncounted-is-verified": {"include": change.get("include", ["a/p.rs", "a/q.rs"])},
                    "plain-beside-trusted": {"uncounted": change.get("uncounted", ["a/p.rs", "a/q.rs"]), "counted": change.get("counted", ["a/**", "t/**"])},
                    "plain-exec-fns": {"uncounted": change.get("listed", ["a/p.rs", "a/q.rs"]), "counted": change.get("held", ["a/**", "t/**"])}}

        self.assertEqual(hygiene.check_trust_lists_watched(rules()), [])
        for word, key, file, have, said in (
                ("include", "include", "uncounted-is-verified", ["a/p.rs"], "1 file(s) that do not stand there ['a/q.rs']"),
                ("uncounted", "uncounted", "plain-beside-trusted", ["a/p.rs"], "1 file(s) that do not stand there ['a/q.rs']"),
                ("uncounted", "uncounted", "plain-beside-trusted", ["a/p.rs", "a/q.rs", "a/r.rs"], "1 that the inventory does not name ['a/r.rs']"),
                ("counted", "counted", "plain-beside-trusted", ["a/**"], "1 file(s) that do not stand there ['t/**']"),
                ("listed", "uncounted", "plain-exec-fns", ["a/p.rs"], "1 file(s) that do not stand there ['a/q.rs']"),
                ("held", "counted", "plain-exec-fns", ["a/**"], "1 file(s) that do not stand there ['t/**']")):
            errs = hygiene.check_trust_lists_watched(rules(**{word: have}))
            self.assertEqual([(f"{file}.toml: `{key}`" in e, said in e) for e in errs], [(True, True)], (word, have, errs))
        gone = rules()
        del gone["uncounted-is-verified"]  # a rule that is gone looks at no file
        self.assertEqual(len(hygiene.check_trust_lists_watched(gone)), 1)
        gone = rules()
        del gone["tcb-inventory"]  # without the inventory all three are refused; a tree that has none of the four passes
        self.assertEqual(["no rule tcb-inventory" in e for e in hygiene.check_trust_lists_watched(gone)], [True, True, True])
        self.assertEqual(hygiene.check_trust_lists_watched({}), [])
        # The tree itself: the check reads the lists of the files, not of a fixture alone.
        self.assertEqual([e for e in hygiene.check_trust_lists(hygiene.CORAL) if "not tcb-inventory" in e], [])

    def _scratch(self) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        (root / "core" / "tcb").mkdir(parents=True)
        (root / "trust").mkdir()
        (root / "trust" / "README.md").write_text("- `frame_ok`: ok\n", encoding="utf-8")
        (root / "engines" / "demo" / "src").mkdir(parents=True)
        (root / "engines" / "demo" / "src" / "claim.rs").write_text('pub const PREMISES: &[&str] = &["frame_ok"];\n',
                                                                     encoding="utf-8")
        return root

    def test_private_host_word_is_refused_in_any_file(self):
        root = self._scratch()
        planted = frozenset({hygiene.public_text_check.word_hash("zzhostq7")})
        (root / "run.log").write_text("ok\nran on ZZhostQ7 (one H100)\n", encoding="utf-8")
        (root / "lib.rs").write_text("// measured on zzhostq7\n", encoding="utf-8")
        (root / "clean.md").write_text("zzhostq7x is a different word; the build host\n", encoding="utf-8")
        errs = hygiene.check_private_text(root, planted)
        self.assertEqual(sorted(e.split(":")[1].strip() for e in errs), ["lib.rs", "run.log"], errs)

    def _tree(self, ci: bool, git_at: str | None) -> Path:
        """A scratch llm-eq/coral; `ci` adds llm-eq/ci/public_text_check.py (the real list); `git_at` is "llm-eq",
        "coral" or None (no repository)."""
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        coral = Path(td.name) / "llm-eq" / "coral"
        coral.mkdir(parents=True)
        if ci:
            (coral.parent / "ci").mkdir()
            shutil.copy(WORDS, coral.parent / "ci/public_text_check.py")
        if git_at:
            subprocess.run(["git", "init", "-q", str(coral.parent if git_at == "llm-eq" else coral)], check=True)
        return coral

    def test_ci_dir_without_the_list_is_an_error(self):  # (a) fail closed, never a silent skip
        coral = self._tree(ci=True, git_at="llm-eq")
        (coral.parent / "ci" / "public_text_check.py").unlink()
        with self.assertRaises(SystemExit) as e:
            hygiene.load_public_text(coral)
        self.assertIn("ci/public_text_check.py not found", str(e.exception))

    def test_archive_with_ci_still_refuses_private_text(self):  # (b) no .git, ci/ present: the rule runs
        coral = self._tree(ci=True, git_at=None)
        mod, skip = hygiene.load_public_text(coral)
        self.assertIsNotNone(mod)
        self.assertIsNone(skip)
        (coral / "notes.md").write_text("weights under " + "/mnt" + "/data/x\n", encoding="utf-8")
        shared, hygiene.public_text_check = hygiene.public_text_check, mod
        try:
            errs = hygiene.check_private_text(coral)
        finally:
            hygiene.public_text_check = shared
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("private-paths: notes.md:1", errs[0])

    def test_release_tree_skips_only_private_text_and_says_so(self):  # (c) coral/ alone: passes, prints why
        for git_at in ("coral", None):
            with self.subTest(git_at=git_at):
                coral = self._tree(ci=False, git_at=git_at)
                mod, skip = hygiene.load_public_text(coral)
                self.assertIsNone(mod)
                (coral / "notes.md").write_text("weights under " + "/mnt" + "/data/x\n", encoding="utf-8")
                saved = hygiene.public_text_check, hygiene.PRIVATE_TEXT_SKIP
                hygiene.public_text_check, hygiene.PRIVATE_TEXT_SKIP = None, skip
                err = io.StringIO()
                try:
                    with contextlib.redirect_stderr(err):
                        self.assertEqual(hygiene.check_private_text(coral), [])
                finally:
                    hygiene.public_text_check, hygiene.PRIVATE_TEXT_SKIP = saved
                self.assertIn("private-hosts and private-paths skipped: " + skip, err.getvalue())

    def test_git_repository_above_coral_without_ci_is_an_error(self):  # (step 3) neither llm-eq nor release tree
        coral = self._tree(ci=False, git_at="llm-eq")
        with self.assertRaises(SystemExit) as e:
            hygiene.load_public_text(coral)
        self.assertIn("is a git repository without ci/public_text_check.py", str(e.exception))

    def test_clean_cache_judges_changed_content_again(self):  # negctl: a cached clean file edited in place is refused
        coral = self._tree(ci=True, git_at="coral")
        cache = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, cache)
        bad = "weights under " + "/mnt" + "/data/x\n"
        (coral / "clean.md").write_text("nothing private\n", encoding="utf-8")
        (coral / "bad.md").write_text(bad, encoding="utf-8")
        (coral / "stale.md").write_text("<" * 7 + " ours\n", encoding="utf-8")
        git = ["git", "-C", str(coral), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "t"], check=True)
        mod, _ = hygiene.load_public_text(coral)
        saved, env = hygiene.public_text_check, dict(hygiene.os.environ)
        hygiene.public_text_check = mod
        hygiene.os.environ["CORAL_HYGIENE_CACHE"] = str(cache)
        try:
            for _ in range(2):  # cold, then warm: a file with a finding is never an entry
                hygiene._TRACKED.clear()
                self.assertEqual([e.split(":")[1].strip() for e in hygiene.check_private_text(coral)], ["bad.md"])
                self.assertEqual([e.split(":")[1].strip() for e in hygiene.check_merge_leftovers(coral)], ["stale.md"])
            self.assertEqual(sorted(p.name.split("-")[0] for p in cache.iterdir()), ["conflict", "private"])
            (coral / "clean.md").write_text(bad, encoding="utf-8")  # cached clean blob, now dirty in the work tree
            (coral / "bad.md").write_text("<" * 7 + " theirs\n", encoding="utf-8")
            hygiene._TRACKED.clear()
            self.assertEqual([e.split(":")[1].strip() for e in hygiene.check_private_text(coral)], ["clean.md"])
            self.assertEqual(sorted(e.split(":")[1].strip() for e in hygiene.check_merge_leftovers(coral)),
                             ["bad.md", "stale.md"])
        finally:
            hygiene.public_text_check = saved
            hygiene.os.environ.clear()
            hygiene.os.environ.update(env)
            hygiene._TRACKED.clear()

    def test_private_path_is_refused_in_any_file(self):
        # The planted paths are joined at run time, so this file holds no private path for the check to refuse.
        def path(*parts: str) -> str:
            return "/" + "/".join(parts)

        root = self._scratch()
        plants = {
            "decl.json": '{"when": "2026-12-12 on ' + path("mnt", "nvme1", "x") + '"}\n',
            "litmus.log": "built in " + path("home", "someone", "llm-eq") + "\n",
            "run.sh": "W=" + path("work1", "group", "sif") + "\n",
            "lib.rs": 'const C: &str = "' + path("data", "hub", "models") + '";\n',
            "notes.md": "from " + path("Users", "someone", "x") + "\n",
            "kern.cu": "// queue: ~" + path("coral-tmp", "bin", "q.sh") + "\n",
            "queue.sh": "Q=$HOME" + path("coral-tmp", "bin", "q.sh") + "\n",
            "queue2.sh": "Q=${HOME}" + path("coral-tmp", "bin", "q.sh") + "\n",
        }
        for name, text in plants.items():
            (root / name).write_text(text, encoding="utf-8")
        (root / "clean.md").write_text("CI logs in " + path("home", "runner", "work") + "; see github.com"
                                       + path("users", "someone") + "\n", encoding="utf-8")
        errs = hygiene.check_private_text(root, frozenset())
        self.assertEqual(sorted(e.split(":")[1].strip() for e in errs), sorted(plants), errs)
        self.assertTrue(all(e.startswith("private-paths: ") for e in errs), errs)

    def test_the_index_of_the_docs_links_each_page(self):
        root = self._scratch()
        self.assertEqual(hygiene.check_docs_index(root), [])  # a tree with no docs
        (root / "docs/guide").mkdir(parents=True)
        for f in ("a.md", "b.md", "guide/README.md", "guide/deep.md"):
            (root / "docs" / f).write_text("x\n", encoding="utf-8")
        (root / "docs/README.md").write_text("[a](a.md#top), [b](./b.md), [the guide](guide/README.md)\n", encoding="utf-8")
        self.assertEqual(hygiene.check_docs_index(root), [])
        (root / "docs/guide.md").write_text("the page from before the folder\n", encoding="utf-8")
        self.assertEqual([e.split(": docs/README")[0] for e in hygiene.check_docs_index(root)], ["docs-index: docs/guide.md"])

    def test_committed_merge_backups_are_refused(self):
        root = self._scratch()
        (root / "src").mkdir()
        for name in ("tests.rs", "notes.md", "tests.rs.original"):
            (root / "src" / name).write_text("fn x() {}\n", encoding="utf-8")
        self.assertEqual(hygiene.check_merge_leftovers(root), [])
        (root / "src" / "tests.rs.orig").write_text("fn x() {}\n", encoding="utf-8")
        (root / "src" / "lib.rs.rej").write_text("@@ -1 +1 @@\n", encoding="utf-8")
        errs = hygiene.check_merge_leftovers(root)
        self.assertEqual(sorted(e.split(":")[1].strip() for e in errs), ["src/lib.rs.rej", "src/tests.rs.orig"], errs)
        self.assertTrue(all(e.startswith("merge-leftover: ") for e in errs), errs)

    def test_a_pipe_into_grep_q_under_pipefail_is_refused(self):
        bad = ("if git diff | grep -q x; then", "! printf '%s' \"$l\" | grep -qvE '^(a|b)' || y", "a | LC_ALL=C grep -F -q x", "a | egrep --quiet x",
               "a |\n  grep -q x", "a \\\n  | grep -iq x", "head -n 20 f | grep -q x",
               "a | (grep -q x)", "a | { grep -q x; }", "a | command grep -q x", "a | env LC_ALL=C grep -q x", "a | /usr/bin/grep -q x")
        good = ("grep -q x <<< \"$(git diff)\"", "a || grep -q x f", "a | grep -c x", "a | grep x | sort", "head -n 1 f | grep -q x", "git log | tail -1 | grep -q x",
                "# a | grep -q x", "a | grep -E 'x' && grep -q y f")
        for line in bad:
            with self.subTest(line):
                self.assertEqual(hygiene.pipes_into_grep_q("#!/bin/bash\nset -euo pipefail\n" + line + "\n"), [3])
                self.assertEqual(hygiene.pipes_into_grep_q("#!/bin/bash\nset -eu\n" + line + "\n"), [])   # without pipefail grep's answer counts
        for line in good:
            with self.subTest(line):
                self.assertEqual(hygiene.pipes_into_grep_q("#!/bin/bash\nset -euo pipefail\n" + line + "\n"), [])

    def test_pipe_into_grep_q_reads_coral_tools_and_ci(self):
        root = self._scratch() / "coral"
        text = "set -o pipefail\na | grep -q x\n"
        for rel in ("tools/a.sh", "tools/sub/b.sh", "std/c.sh", "../ci/d.sh", "../ci/hooks/pre-push", "../ci/e.py", "../.github/workflows/w.yml"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        errs = hygiene.check_pipe_into_grep_q(root)
        self.assertEqual(sorted(e.split(": ")[1] for e in errs), [".github/workflows/w.yml:2", "ci/d.sh:2", "ci/hooks/pre-push:2", "coral/tools/a.sh:2",
                                                                      "coral/tools/sub/b.sh:2"], errs)
        step = "      - run: |\n          a | grep -q x\n"
        self.assertEqual(hygiene.pipes_into_grep_q(step + "        shell: bash\n"), [2])
        self.assertEqual(hygiene.pipes_into_grep_q(step), [])   # GitHub's own default is `bash -e`, without pipefail

    def test_a_tracked_name_that_git_quotes_or_a_tool_cuts_is_refused(self):
        root = self._scratch() / "coral"
        root.mkdir()
        git = lambda *a: subprocess.run(["git", "-C", str(root.parent), *a], check=True, capture_output=True, text=True).stdout
        git("init", "-q")
        good = ("coral/a.rs", "ci/b-1_2.py", "coral/E=256,N=128,shape=[128,128].json", "ci/x@y+z")
        bad = ("coral/a b.rs", 'ci/a"b.py', "coral/caf\u00e9.rs", "coral/a\\b", "coral/a\tb", "coral/a\nb", "ci/a'b", "coral/$x", ".github/workflows/a b.yml")
        for rel in good + bad:
            (root.parent / rel).parent.mkdir(parents=True, exist_ok=True)
            (root.parent / rel).write_text("x\n", encoding="utf-8")
        (root.parent / "docs").mkdir()
        (root.parent / "docs" / "a b.md").write_text("x\n", encoding="utf-8")  # needs no bar, so it is none of this rule's
        git("add", "--", *good, "docs")
        self.assertEqual(hygiene.check_plain_names(root), [])  # an untracked file is no finding
        for rel in bad:
            with self.subTest(rel):
                git("add", "--", rel)
                (err,) = hygiene.check_plain_names(root)
                self.assertTrue(err.startswith(f"plain-names: {ascii(rel)}: "), err)
                self.assertNotIn("\n", err)
                git("rm", "-q", "--cached", "--", rel)
        with mock.patch.dict("os.environ", {"GIT_DIR": str(root / "none")}):  # a repository that git cannot read
            (err,) = hygiene.check_plain_names(root)
            self.assertIn("git cannot list the tracked files", err)
        # what the tools would have read: three of them in quotes, one cut in two
        git("add", "--", *bad[:4])
        read = git("ls-files", "--", *bad[:4])
        self.assertEqual((read.count('"') // 2 >= 3, len(read.split())), (True, 5), read)

    def test_committed_conflict_markers_are_refused(self):
        root = self._scratch()
        lt, gt = "<" * 7, ">" * 7
        # A Markdown setext underline and markers not at a line start are not conflicts.
        (root / "notes.md").write_text("Title\n=======\nsee `" + lt + " x`\n", encoding="utf-8")
        self.assertEqual(hygiene.check_merge_leftovers(root), [])
        (root / "README.md").write_text(
            "a\n" + lt + " HEAD\nours\n=======\ntheirs\n" + gt + " origin/x\nb\n", encoding="utf-8")
        errs = hygiene.check_merge_leftovers(root)
        self.assertEqual(sorted(e.split(":")[1].strip() + ":" + e.split(":")[2] for e in errs),
                         ["README.md:2", "README.md:6"], errs)

    def _doc_scratch(self) -> Path:
        root = self._scratch()
        (root / "core" / "tcb" / "http").mkdir()  # a doc names it
        return root

    def test_doc_paths_refuses_missing_paths_and_links(self):
        root = self._doc_scratch()
        (root / "README.md").write_text(
            "The library is `lib/core/` and the engine `engines/demo/src`.\n"  # its first folder is gone, in an entry doc
            "See [the claim](engines/demo/src/claim.rs) and [gone](docs/gone.md).\n",
            encoding="utf-8",
        )
        (root / "std" / "x").mkdir(parents=True)
        (root / "std" / "x" / "README.md").write_text(
            "Upstream `vllm_tree/csrc/x.cu`; ours `engines/<engine>/src/claim.rs`, `trust/{README.md,GONE.md}`.\n",
            encoding="utf-8",
        )
        errs = hygiene.check_doc_paths(root)
        self.assertEqual(len(errs), 3, errs)
        self.assertIn("README.md:1: `lib/core/`", errs[0])
        self.assertIn("README.md:2: link target `docs/gone.md`", errs[1])
        self.assertIn("std/x/README.md:1: `trust/GONE.md`", errs[2])

    def test_doc_rows_refuses_a_row_no_file_defines(self):  # negative controls for check_doc_assumptions
        rows, clauses = hygiene.trust_assumption_names(WS), hygiene.trust_clauses(WS)
        rel = "docs/x.md"
        # Real rows pass: a row file, a crate row by its path, a premise a crate row defines (`**name**:`).
        good = ("Rests on assumption `code-pin`, assumptions `std/drivers/ffi`, `mapped-coherence` and `cuda-vendor` "
                "(assumptions process-end, two-streams). Output row `i` of a matrix is not a trust assumption.\n")
        self.assertEqual(hygiene.check_doc_assumptions_text(rel, good, rows, clauses), [])
        cases = {  # planted: each must refuse, naming the name
            "row `no-such-row` is checked.": "`no-such-row` is no file",
            "rests on row `code-pin`.": "`code-pin` is a trust assumption",
            "the wrappers (rows process-end); more.": "`process-end` is a trust assumption",
            "assumptions `code-pin` and `no-such-row`.": "`no-such-row` is no file",
            "the wrappers (rows os-proc, os-measure); more.": "`os-measure` is no file",
            "the hash premise, row `H`.": "`H` is a clause",
            "row `tc` builds it.": "`tc` is a clause",
        }
        for text, why in cases.items():
            errs = hygiene.check_doc_assumptions_text(rel, text + "\n", rows, clauses)
            self.assertTrue(errs and all(e.startswith("doc-assumptions: docs/x.md:1:") for e in errs), (text, errs))
            self.assertTrue(any(why in e for e in errs), (text, errs))
        # Code blocks are not citations.
        self.assertEqual(hygiene.check_doc_assumptions_text(rel, "```\nrow `no-such-row`\n```\n", rows, clauses), [])

    @staticmethod
    def _row_tree(root: Path) -> None:
        """A premise ledger (one gap, one predicate), one trust assumption, and text that cites all three."""
        for rel, text in {
            "core/spec/premises/Run.host_writes.toml": 'names = ["Run"]\nkind = "gap"\ngap = "host_writes"\n',
            "core/spec/premises/leaves_ok.toml":
                'names = ["leaves_ok"]\nkind = "predicate"\nnote = "see gap host_writes and assumption run-host\'s words"\n',
            "trust/assumptions/run-host.md": "| `run-host` | rests on gap `Run.host_writes`. |\n",
            "trust/assumptions/submit.md": "| `submit` | the home of rows **submit** and **run-host** (`tokens.rs`). |\n",
            "docs/guarantee/50-trust.md": "A run keeps the premise of row\n`leaves_ok`; a table row of one-hot words is none.\n",
        }.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")

    def test_row_refs_negative_controls(self):  # each deleted row is refused by name, at every file that cites it
        cases = {
            "core/spec/premises/Run.host_writes.toml": {
                "core/spec/premises/leaves_ok.toml:3: gap `host_writes`",
                "trust/assumptions/run-host.md:1: gap `Run.host_writes`"},
            "core/spec/premises/leaves_ok.toml": {
                "docs/guarantee/50-trust.md:2: row `leaves_ok`"},
            "trust/assumptions/run-host.md": {
                "core/spec/premises/leaves_ok.toml:3: assumption `run-host`",
                "trust/assumptions/submit.md:1: row `run-host`"},
        }
        for gone, want in cases.items():
            with self.subTest(gone=gone), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self._row_tree(root)
                self.assertEqual(hygiene.check_row_refs(root), [])  # pass control
                (root / gone).unlink()
                errs = hygiene.check_row_refs(root)
                self.assertEqual({e.removeprefix("row-refs: ").split(" does ")[0] for e in errs}, want)

    def test_witness_rows_negative_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            listed, rows = root / hygiene.WITNESSES, root / hygiene.ASSUMPTIONS_DIR
            listed.parent.mkdir(parents=True)
            (rows / "std/drivers").mkdir(parents=True)
            for r in ("cluster-launch", "std/drivers/hip"):
                (rows / f"{r}.md").write_text("| a row |\n")
            good = '[witness.a-cuda]\nrow = "cluster-launch"\n\n[witness.b-hip]\nrow = "std/drivers/hip"\n'
            listed.write_text(good)
            self.assertEqual(hygiene.check_witness_assumptions(root), [])  # pass control
            for bad in ('row = "KF-gone"\n', 'run = "missing"\n', 'row = ""\n'):  # a row that is not there, and none named
                listed.write_text(good + "\n[witness.c-cuda]\n" + bad)
                errs = hygiene.check_witness_assumptions(root)
                self.assertEqual(len(errs), 1, (bad, errs))
                self.assertIn("witness `c-cuda`", errs[0])
            listed.write_text(good)
            (rows / "std/drivers/hip.md").unlink()  # a trust assumption goes, its witness stays
            errs = hygiene.check_witness_assumptions(root)
            self.assertEqual(len(errs), 1, errs)
            self.assertIn("witness `b-hip` is for the trust assumption `std/drivers/hip`", errs[0])

    def test_witness_drivers_negative_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            listed, driver = root / hygiene.WITNESSES, root / hygiene.NVIDIA_DRIVER
            for p in (listed, driver):
                p.parent.mkdir(parents=True)
            driver.write_text('build = "580.196.07"\n')
            entry = '[witness.a]\nvendor = "{}"\n{}\n'.format
            good = ("580.196.07", "590.48.01: not shown on the served driver", "not recorded: not shown on the served driver", "none: it reads files")
            for v in good:  # pass controls
                listed.write_text(entry("cuda", f'driver = "{v}"'))
                self.assertEqual(hygiene.check_witness_drivers(root), [], v)
            listed.write_text(entry("hip", ""))
            self.assertEqual(hygiene.check_witness_drivers(root), [])
            for bad in ('driver = "590.48.01"', 'driver = "580.196"', 'driver = "none"', 'driver = ""', ""):  # another build, a part of one, no why, no name, no field
                listed.write_text(entry("cuda", bad))
                errs = hygiene.check_witness_drivers(root)
                self.assertEqual(len(errs), 1, (bad, errs))
                self.assertIn("witness `a` ran on driver", errs[0])
            listed.write_text(entry("cuda", 'driver = "580.196.07"'))
            driver.write_text('build = "620.70.06"\n')  # servers move to another driver: the runs of the old one are asked again
            self.assertEqual(len(hygiene.check_witness_drivers(root)), 1)

    def test_flush_flags_negative_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest, row = root / "std/kernels/k/a.manifest", root / hygiene.FLUSH_ASSUMPTION
            for p in (manifest, row):
                p.parent.mkdir(parents=True)
            row.write_text("| `number-formats` | flushes: `use_fast_math`, `ftz on` |\n")

            def flags(compiler: str) -> list[str]:
                manifest.write_text(f"kernel k\nprovenance compiler {compiler}\n")
                return hygiene.check_flush_flags(root)

            for ok in ("nvcc 13 -O3 --use_fast_math", "triton 3.8 ftz on fp-fusion on", "triton 3.8 ftz off",
                       "clang -fno-fast-math", "nvcc --ftz=false -prec-div=false"):
                self.assertEqual(flags(ok), [], ok)
            for bad, flag in {"clang -fgpu-flush-denormals-to-zero": "fgpu-flush-denormals-to-zero", "clang -ffast-math": "ffast-math",
                              "nvcc --ptxas-options=--ftz=true": "ftz=true", "clang -Ofast": "Ofast"}.items():
                errs = flags(bad)
                self.assertEqual(len(errs), 1, (bad, errs))
                self.assertIn(f"std/kernels/k/a.manifest:2: build flag `{flag}`", errs[0])
            row.write_text("| `number-formats` | flushes: `use_fast_math` |\n")  # the row stops naming a flag in use
            self.assertEqual(len(flags("triton 3.8 ftz on fp-fusion on")), 1)

    def test_doc_paths_read_coral_prefix_as_the_workspace_root(self):  # the release repository's root is coral/
        root = self._doc_scratch()  # a checkout whose directory is not named coral, as in the release repository
        (root / "README.md").write_text("Rows in `coral/trust/README.md`; also `coral/core/gone.md`.\n",
                                        encoding="utf-8")
        errs = hygiene.check_doc_paths(root)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("README.md:1: `coral/core/gone.md` names no file", errs[0])

    def test_standalone_checkout_skips_llm_eq_files_only(self):  # coral/ is the git root of the release repository
        root = self._doc_scratch()
        (root / "tools").mkdir()
        (root / "README.md").write_text("CI: `.github/workflows/coral-next.yml`; lint: `tools/gone.sh`.\n",
                                        encoding="utf-8")
        self.assertEqual(len(hygiene.check_doc_paths(root)), 2)  # inside llm-eq both are checked
        (root / ".git").mkdir()
        errs = hygiene.check_doc_paths(root)
        self.assertEqual(len(errs), 1, errs)  # `tools/` is a workspace directory, so its path is still checked
        self.assertIn("`tools/gone.sh`", errs[0])

    def _rule_tree(self) -> Path:
        """A scratch tree for rule-refs: a stages file defining two names, and the deleted litmus crate's sibling."""
        root = self._scratch()
        for rel, body in (("tools/x/src/stages.rs", "pub fn unit_roundoff() {}\npub enum AccUnit { Simt }\n"),
                          ("tools/offline/litmus-isa/src/lib.rs", "pub fn case() {}\n"),
                          ("tools/x/tests/t.rs", "fn t() {}\n")):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(body, encoding="utf-8")
        return root

    def _rule_refs(self, root: Path, text: str) -> list[str]:
        files = [rel for rel, _ in hygiene.walk_files(root, None)]
        return hygiene.check_rule_refs_text(root, "config/lint-rules/r.toml", text, files)

    def test_rule_refs_negative_controls(self):  # a dead glob, a missing path and a missing symbol each fail alone
        root = self._rule_tree()
        good = ('# Units come from tools/x/src/stages.rs (`unit_roundoff`, `AccUnit::Simt`), never a constant\n'
                '# (see tools/x/src/stages.rs (test_y: `NotHere` passes); coral/tools/x/src/stages.rs::AccUnit).\n'
                '[ast.rules.r]\nkind = "quarantined_syntax"\ninclude = ["tools/x/src/**", "tools/*/src/*.rs"]\n'
                'exclude = ["**/tests/**"]\nallow = [{ file = "tools/x/src/stages.rs", item = "unit_roundoff" }]\n'
                'help = "take it from tools/x/src/stages.rs or tools/<crate>/src"\n')
        self.assertEqual(self._rule_refs(root, good), [])
        cases = {
            "include glob `tools/gone/**` matches no file": good.replace('"tools/x/src/**"', '"tools/gone/**"'),
            "exclude glob `tools/*/benches/*.rs` matches no file": good.replace('"**/tests/**"', '"tools/*/benches/*.rs"'),
            "`tools/x/src/units.rs` names no file": good.replace("or tools/<crate>", "or tools/x/src/units.rs or tools/<crate>"),
            "`NoTable` is not in `tools/x/src/stages.rs`": good.replace("`AccUnit::Simt`", "`NoTable`"),
            "`AccUnit::Mfma` is not in": good.replace("`AccUnit::Simt`", "`AccUnit::Mfma`"),
            "`NoItem` is not in `coral/tools/x/src/stages.rs`": good.replace("stages.rs::AccUnit", "stages.rs::NoItem"),
            'item = "gone_fn" }: `gone_fn` is not in that file': good.replace('item = "unit_roundoff"', 'item = "gone_fn"'),
        }
        for why, text in cases.items():
            errs = self._rule_refs(root, text)
            self.assertEqual(len(errs), 1, (why, errs))
            self.assertIn(why, errs[0])
        # verus-lint refuses an exclude entry that keeps out no finding when the rule asks (report_unused_exclude), so
        # rule-refs leaves such an exclude list alone.
        unused = good.replace('"**/tests/**"', '"tools/gone/**"')
        self.assertEqual(self._rule_refs(root, unused + "report_unused_exclude = true\n"), [])
        # A rule whose glob still matches the case crate, but whose comment names a table file that is gone.
        old = ('# from tools/offline/litmus/src/stages.rs (`unit_roundoff`, `AccUnit`), never from a local constant\n'
               '[ast.rules.litmus-unit-roundoff-one-table]\nkind = "quarantined_syntax"\n'
               'include = ["tools/offline/litmus-isa/src/**"]\npatterns = ["powi(-24)"]\n'
               'help = "take the unit from tools/offline/litmus/src/stages.rs (unit_roundoff(Format::..), AccUnit::..)"\n')
        errs = self._rule_refs(root, old)
        self.assertEqual(len(errs), 2, errs)
        self.assertTrue(all("`tools/offline/litmus/src/stages.rs` names no file" in e for e in errs), errs)

    def test_rule_refs_known_list_only_shrinks(self):
        root = self._rule_tree()
        text = '[ast.rules.r]\nkind = "forbid"\ninclude = ["engines/**/src/bin/*.rs"]\n'
        saved = hygiene.RULE_REFS_KNOWN
        self.addCleanup(setattr, hygiene, "RULE_REFS_KNOWN", saved)
        hygiene.RULE_REFS_KNOWN = frozenset()
        self.assertIn("matches no file", "\n".join(self._rule_refs(root, text)))
        hygiene.RULE_REFS_KNOWN = frozenset({("config/lint-rules/r.toml", "engines/**/src/bin/*.rs")})
        self.assertEqual(self._rule_refs(root, text), [])
        (root / "engines" / "demo" / "src" / "bin").mkdir()
        (root / "engines" / "demo" / "src" / "bin" / "serve.rs").write_text("fn main() {}\n", encoding="utf-8")
        errs = self._rule_refs(root, text)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("in RULE_REFS_KNOWN but has no finding", errs[0])
        # A `reason` entry excuses the dead paths of the rule's `reason` line only (its findings' baseline key).
        text = '# names tools/gone.rs\n[ast.rules.r]\nkind = "forbid"\nreason = "outside tools/old and tools/x"\n'
        hygiene.RULE_REFS_KNOWN = frozenset({("config/lint-rules/r.toml", "reason")})
        errs = self._rule_refs(root, text)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("`tools/gone.rs` names no file", errs[0])
        errs = self._rule_refs(root, text.replace("tools/old and ", ""))
        self.assertEqual(len(errs), 2, errs)
        self.assertIn("`reason` is in RULE_REFS_KNOWN but has no finding", errs[1])

    def test_rule_refs_glob_is_verus_lints(self):  # `*` stays in one directory, `**` crosses them, `{a,b}` expands
        for glob, path, hit in (("a/*.rs", "a/b/c.rs", False), ("a/**/c.rs", "a/c.rs", True),
                                ("a/**/c.rs", "a/b/d/c.rs", True), ("a/**", "a/b/c.rs", True),
                                ("a/{b,d}/*.rs", "a/d/x.rs", True), ("a/?.rs", "a/bc.rs", False)):
            self.assertEqual(bool(re.match(hygiene._glob_regex(glob) + r"\Z", path)), hit, (glob, path))

    def test_doc_paths_skips_code_blocks_planned_designs_and_adopted_kernels(self):
        root = self._doc_scratch()
        (root / "docs").mkdir()
        (root / "docs" / "a.md").write_text("Schema `kernel-contracts/2`.\n```\n`spec/gone`\n```\n", encoding="utf-8")
        (root / "docs" / "b.md").write_text("# B\n\nStatus: accepted design, not yet implemented.\n`spec/gone`\n",
                                            encoding="utf-8")
        (root / "std" / "kernels" / "k" / "kernels" / "g").mkdir(parents=True)
        (root / "std" / "kernels" / "k" / "kernels" / "g" / "README.md").write_text("`coral/stack/x`\n",
                                                                                     encoding="utf-8")
        self.assertEqual(hygiene.check_doc_paths(root), [])
        (root / "docs" / "c.md").write_text("`spec/gone`\n", encoding="utf-8")
        self.assertEqual(len(hygiene.check_doc_paths(root)), 1)

    def test_a_folder_of_rules_stands_at_one_place(self):
        """The layers, the lint rules and the planted faults, at their new place or at their earlier one: whole at either it passes, by half or at neither it is refused by its name."""
        import claim_reach
        for now, was in claim_reach.MOVED_FOLDERS.items():
            for at, other in ((now, was), (was, now)):
                with self.subTest(at):
                    root = self._scratch()
                    here, there = (root / x.removeprefix("coral/") for x in (at, other))
                    (root / claim_reach.ROOTS_OF[now].removeprefix("coral/")).write_text(f'include = ["{at.removeprefix("coral/")}"]\n', encoding="utf-8")
                    self.assertIn(f"moved-folders: no .toml file stands in {now}", "".join(hygiene.check_moved_folders(root)))
                    for d in (here, there):
                        d.mkdir(parents=True)
                    (here / "one.toml").write_text("", encoding="utf-8")
                    (there / "README.toml.md").write_text("", encoding="utf-8")
                    self.assertEqual(hygiene.check_moved_folders(root), [])
                    config = root / claim_reach.ROOTS_OF[now].removeprefix("coral/")
                    text = config.read_text(encoding="utf-8")
                    config.write_text(f'include = ["{other.removeprefix("coral/")}"]\n', encoding="utf-8")  # the config is a step ahead of the move, or behind it
                    self.assertIn(f"names {other.removeprefix('coral/')}, and the files stand in {at}", "".join(hygiene.check_moved_folders(root)))
                    config.write_text(text, encoding="utf-8")
                    (there / "two.toml").write_text("", encoding="utf-8")
                    old = "one" if at == was else "two"
                    self.assertIn(f"git mv {was}/{old}.toml {now}/{old}.toml", "".join(hygiene.check_moved_folders(root)))

    def test_crate_readmes_negative_controls(self):
        root = self._scratch()
        (root / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
        internal = root / "internal_crate"
        internal.mkdir()
        (internal / "Cargo.toml").write_text('[package]\nname = "internal"\npublish = false\n', encoding="utf-8")
        # Missing README.md fails.
        self.assertTrue(any("missing README.md" in e for e in hygiene.check_crate_readmes(root)))
        # Missing heading fails.
        (internal / "README.md").write_text("# internal\n\n## Role\nDemo\n", encoding="utf-8")
        self.assertTrue(any("missing required section `## Trust`" in e for e in hygiene.check_crate_readmes(root)))
        # Over 60 lines fails.
        (internal / "README.md").write_text(
            "# internal\n## Role\nx\n## Trust\ny\n## Entry points\nz\n" + ("line\n" * 60),
            encoding="utf-8",
        )
        self.assertTrue(any("cap 60" in e for e in hygiene.check_crate_readmes(root)))
        # Valid internal README passes.
        (internal / "README.md").write_text("# internal\n## Role\nx\n## Trust\ny\n## Entry points\nz\n", encoding="utf-8")
        # Published crate with relative link fails.
        pub_crate = root / "pub_crate"
        pub_crate.mkdir()
        (pub_crate / "Cargo.toml").write_text('[package]\nname = "pub_crate"\npublish = true\n', encoding="utf-8")
        (pub_crate / "README.md").write_text("See [docs](../docs/foo.md).\n", encoding="utf-8")
        self.assertTrue(any("relative link" in e for e in hygiene.check_crate_readmes(root)))
        # Full GitHub URL passes.
        (pub_crate / "README.md").write_text("See [docs](https://github.com/uw-syfi/llm-eq).\n", encoding="utf-8")
        self.assertEqual(hygiene.check_crate_readmes(root), [])


    def _crate_ws(self) -> Path:
        """A two-crate workspace with one strata layer per crate and a README without a generated block."""
        root = self._scratch()
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["std/*"]\nexclude = ["std/bench"]\n', encoding="utf-8")
        (root / "strata.toml").write_text('include = ["config/layers"]\n', encoding="utf-8")
        (root / "config/layers").mkdir(parents=True, exist_ok=True)
        (root / "config/layers" / "010-std.toml").write_text('[[layer]]\nname = "std"\ndir = "std"\nmay_depend_on = []\n',
                                                        encoding="utf-8")
        for name in ("alpha", "beta"):
            (root / "std" / name).mkdir(parents=True)
            (root / "std" / name / "Cargo.toml").write_text(
                f'[package]\nname = "coral-{name}"\ndescription = "The {name} plugin."\n', encoding="utf-8")
        (root / "std" / "bench").mkdir()
        (root / "std" / "bench" / "Cargo.toml").write_text('[package]\nname = "bench"\n', encoding="utf-8")
        (root / "README.md").write_text("# x\n", encoding="utf-8")
        return root

    def test_package_and_library_follow_folder(self):
        root = self._crate_ws()
        manifest = root / "std/alpha/Cargo.toml"
        original = manifest.read_text()
        manifest.write_text(original.replace("coral-alpha", "coral-other"))
        self.assertIn("expected package `coral-alpha`, found `coral-other`", "\n".join(hygiene.check_crate_table(root)))
        manifest.write_text(original + '[lib]\nname = "coral_other"\n')
        self.assertIn("expected library `coral_alpha`", "\n".join(hygiene.check_crate_table(root)))

    def test_sdk_import_name(self):
        root = self._crate_ws()
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["sdk"]\n')
        (root / "config/layers/020-sdk.toml").write_text('[[layer]]\nname = "sdk"\ndir = "sdk"\nmay_depend_on = []\n')
        (root / "sdk").mkdir()
        manifest = root / "sdk/Cargo.toml"
        package = '[package]\nname = "coral-sdk"\ndescription = "Coral SDK"\n'
        manifest.write_text(package)
        self.assertIn("expected library `coral`", "\n".join(hygiene.check_crate_table(root)))
        manifest.write_text(package + '[lib]\nname = "coral"\n')
        self.assertEqual(hygiene.check_crate_table(root), [])

    def _filled(self, root: Path, page: str, text: str, check, inject, words: str) -> None:
        """A tree of coral/ alone may hold the table TEXT as it is made, no other one, and made again a wrong one is right; with llm-eq's ci/ beside it the table is refused."""
        was = (root / page).read_text(encoding="utf-8")
        for body, beside, good in ((text, False, True), (text.replace(words, "Planted."), False, False), (text, True, False)):
            (root / page).write_text(body, encoding="utf-8")
            with mock.patch.object(hygiene, "alone", lambda ws: not beside):
                self.assertEqual(check(root) == [], good, (body, beside))
            if not beside and "|\n" in body:
                self.assertEqual(inject(root, body.replace("Planted.", "0 third-party files") if page == "THIRD_PARTY.md" else body), text)
        (root / page).write_text(was, encoding="utf-8")

    def test_crate_table_negative_controls(self):
        root = self._crate_ws()
        # No finding, and the table is built from the workspace.
        self.assertEqual(hygiene.check_crate_table(root), [])
        lines, errs = hygiene.crate_table(root)
        self.assertEqual(errs, [])
        self.assertIn("| `coral-alpha` | `std/alpha` | std | The alpha plugin. |", lines)
        self.assertLess(lines.index("| `coral-alpha` | `std/alpha` | std | The alpha plugin. |"),
                        next(i for i, line in enumerate(lines) if "coral-beta" in line))
        self.assertFalse(any("`bench`" in line for line in lines))  # the excluded directory is left out
        # A new crate is in the table with no edit of a shared page.
        (root / "std" / "gamma").mkdir()
        manifest = root / "std" / "gamma" / "Cargo.toml"
        manifest.write_text('[package]\nname = "coral-gamma"\ndescription = "G."\n', encoding="utf-8")
        self.assertIn("| `coral-gamma` | `std/gamma` | std | G. |", hygiene.crate_table(root)[0])
        self.assertEqual(hygiene.check_crate_table(root), [])
        # A crate without a description, or held by no layer, is a finding.
        manifest.write_text('[package]\nname = "coral-gamma"\n', encoding="utf-8")
        self.assertTrue(any("no `package.description`" in e for e in hygiene.check_crate_table(root)))
        (root / "config/layers" / "010-std.toml").write_text(
            '[[layer]]\nname = "std"\ndir = "std"\nexclude = ["coral-gamma"]\nmay_depend_on = []\n', encoding="utf-8")
        self.assertTrue(any("held by 0 strata layers" in e for e in hygiene.check_crate_table(root)))

    def test_the_front_page_holds_no_generated_block(self):
        """In llm-eq and in a tree of coral/ alone: the crate table, a block that a tool made, and the marker of one."""
        root = self._crate_ws()
        for planted in ("\n".join(hygiene.crate_table(root)[0]), "<!-- crates: the crate table is put here -->", "<!-- /crates -->",
                        "<!-- toolchain-pins: the toolchain table is put here -->", "<!-- /toolchain-pins -->", hygiene.THIRD_PARTY_MARKER,
                        "<!-- layers: generated by `a tool` -->"):
            for beside in (True, False):
                with self.subTest(planted.split("\n")[0], beside=beside), mock.patch.object(hygiene, "alone", lambda ws: not beside):
                    (root / "README.md").write_text(f"# x\n\n{planted}\n", encoding="utf-8")
                    found = hygiene.check_crate_table(root)
                    self.assertEqual(len(found), 1, found)
                    self.assertIn("crate-table: README.md:3: a generated block or its marker", found[0])
        # Another table and a plain comment are the page's own.
        (root / "README.md").write_text("# x\n\n<!-- a note -->\n| Model | Speed |\n| --- | --- |\n| a | 1 |\n", encoding="utf-8")
        self.assertEqual(hygiene.check_crate_table(root), [])

    def _third_party_ws(self) -> Path:
        """A workspace with THIRD_PARTY.md holding the marker and one kernel set of two vendored files."""
        root = self._scratch()
        (root / "THIRD_PARTY.md").write_text(f"# Third-party\n\n{hygiene.THIRD_PARTY_MARKER}\n", encoding="utf-8")
        src = root / "std" / "k" / "src"
        (src / "up").mkdir(parents=True)
        entries = ""
        for name in ("a.cuh", "b.cuh"):
            (src / "up" / name).write_text(f"// {name}\n", encoding="utf-8")
            sha = hashlib.sha256(f"// {name}\n".encode()).hexdigest()
            entries += (f'[[file]]\npath = "up/{name}"\nkind = "verbatim"\nrepo = "https://example.org/up"\n'
                        f'commit = "{"cd" * 20}"\nupstream_path = "include/{name}"\nlicense = "MIT"\nsha256 = "{sha}"\n\n')
        (src / "UPSTREAM.toml").write_text(entries, encoding="utf-8")
        return root

    def test_third_party_table_negative_controls(self):
        root = self._third_party_ws()
        src = root / "std" / "k" / "src"
        row = "| `std/k/src` | https://example.org/up | `cdcdcdcdcdcd` | MIT | {} |"
        self.assertEqual(hygiene.check_third_party(root), [])
        self.assertIn(row.format("2 verbatim"), hygiene.third_party_table(root)[0])
        # A second kernel set adds a row without any edit to THIRD_PARTY.md, so two vendoring PRs share no line.
        (root / "std" / "m").mkdir(parents=True)
        (root / "std" / "m" / "x.py").write_text("x\n", encoding="utf-8")
        sha = hashlib.sha256(b"x\n").hexdigest()
        (root / "std" / "m" / "UPSTREAM.toml").write_text(
            '[[file]]\npath = "x.py"\nkind = "verbatim"\nrepo = "https://example.org/m"\nrelease = "v1.0"\n'
            f'upstream_path = "x.py"\nlicense = "Apache-2.0"\nsha256 = "{sha}"\n',
            encoding="utf-8")
        text = hygiene.inject_third_party(root, (root / "THIRD_PARTY.md").read_text(encoding="utf-8"))
        self.assertIn(row.format("2 verbatim"), text)
        self.assertIn("| `std/m` | https://example.org/m | v1.0 | Apache-2.0 | 1 verbatim |", text)
        self.assertIn("3 third-party files", text)
        self.assertNotIn(hygiene.THIRD_PARTY_MARKER, text)
        self.assertEqual(hygiene.check_third_party(root), [])
        self._filled(root, "THIRD_PARTY.md", text, hygiene.check_third_party, hygiene.inject_third_party, "3 third-party files")
        # Planted control: a hand-written row (here with a stale count) is refused, so no PR can edit a shared row.
        doc = root / "THIRD_PARTY.md"
        doc.write_text(doc.read_text(encoding="utf-8") + "\n" + row.format("1 verbatim") + "\n", encoding="utf-8")
        self.assertTrue(any("THIRD_PARTY.md:5: a committed table row" in e for e in hygiene.check_third_party(root)))
        # Without the marker, or with it twice, the check refuses and the export will not guess.
        for body in ("# x\n", f"{hygiene.THIRD_PARTY_MARKER}\n{hygiene.THIRD_PARTY_MARKER}\n"):
            doc.write_text(body, encoding="utf-8")
            self.assertTrue(any("marker line once" in e for e in hygiene.check_third_party(root)), body)
            self.assertIsNone(hygiene.inject_third_party(root, body))
        doc.write_text(f"{hygiene.THIRD_PARTY_MARKER}\n", encoding="utf-8")
        # An edited vendored file, a listed file that is gone, and an entry missing a field are each a finding.
        (src / "up" / "a.cuh").write_text("// a.cuh, edited\n", encoding="utf-8")
        (src / "up" / "b.cuh").unlink()
        errs = hygiene.check_third_party(root)
        self.assertTrue(any("(up/a.cuh): `sha256` is not our bytes'" in e for e in errs), errs)
        self.assertTrue(any("(up/b.cuh): the file does not exist" in e for e in errs), errs)
        up = src / "UPSTREAM.toml"
        up.write_text(up.read_text(encoding="utf-8").replace('kind = "verbatim"', 'kind = "copied"', 1)
                      .replace('license = "MIT"\n', "", 1), encoding="utf-8")
        errs = hygiene.check_third_party(root)
        self.assertTrue(any("kind 'copied' is not one of" in e for e in errs), errs)
        self.assertTrue(any("(up/a.cuh): no `license`" in e for e in errs), errs)

    def test_layer_of_reads_crates_names(self):  # a facade layer holds its crates by name, as cargo-strata does
        facade = {"name": "core/runtime", "dir": "core/runtime", "crates": ["coral-runtime"]}
        sub = {"name": "core/runtime/plan", "dir": "core/runtime/plan"}
        self.assertEqual(hygiene.layer_of([facade, sub], "core/runtime", "coral-runtime"), ["core/runtime"])
        self.assertEqual(hygiene.layer_of([facade, sub], "core/runtime/plan", "coral-runtime-plan"), ["core/runtime/plan"])
        # A new crate under the facade's directory with no layer of its own is in none (a crate-table finding).
        self.assertEqual(hygiene.layer_of([facade, sub], "core/runtime/new", "coral-runtime-new"), [])
        # Without `crates`, the directory decides and the facade would hold it too.
        self.assertEqual(hygiene.layer_of([{k: v for k, v in facade.items() if k != "crates"}, sub],
                                          "core/runtime/plan", "coral-runtime-plan"), ["core/runtime", "core/runtime/plan"])

    def test_workspace_deps_negative_controls(self):
        root = self._crate_ws()
        ws, beta = root / "Cargo.toml", root / "std" / "beta" / "Cargo.toml"
        head = ('[workspace]\nmembers = ["std/*"]\nexclude = ["std/bench"]\n\n[workspace.package]\nversion = "0.3.0"\n\n'
                '[workspace.dependencies]\nserde = "1"\n')
        ws.write_text(head, encoding="utf-8")
        plain = beta.read_text(encoding="utf-8")
        good = 'coral-alpha = { path = "../alpha", version = "0.3.0" }'

        def errs(line: str, kind: str = "dependencies") -> list[str]:
            beta.write_text(f"{plain}\n[{kind}]\n{line}\n", encoding="utf-8")
            return hygiene.check_workspace_deps(root)
        self.assertEqual(errs(good), [])
        self.assertEqual(errs('coral-alpha = { path = "../alpha" }', "dev-dependencies"), [])  # cargo package drops it
        self.assertEqual(errs('serde.workspace = true'), [])  # an external crate stays in the root manifest
        # `name.workspace = true`, a wrong path, a wrong version, no version, a registry crate of the same name; also
        # in a target's table and under another key.
        for bad in ("coral-alpha.workspace = true", "coral-alpha = { workspace = true }", good.replace("../alpha", "../gone"),
                    good.replace("0.3.0", "0.2.0"), 'coral-alpha = { path = "../alpha" }', 'coral-alpha = "0.3.0"',
                    'a = { package = "coral-alpha", path = "../gone", version = "0.3.0" }'):
            for kind in ("dependencies", "target.'cfg(unix)'.build-dependencies"):
                with self.subTest(bad=bad, kind=kind):
                    got = errs(bad, kind)
                    self.assertEqual(len(got), 1, got)
                    self.assertIn('std/beta/Cargo.toml', got[0])
                    self.assertIn('path = "../alpha", version = "0.3.0"', got[0])
        # A crate named in the root manifest, and a marker of the block that listed them all, are refused.
        errs(good)
        ws.write_text(head + 'coral-alpha = { path = "std/alpha", version = "0.3.0" }\n', encoding="utf-8")
        self.assertTrue(any("names the workspace crate `coral-alpha`" in e for e in hygiene.check_workspace_deps(root)))
        ws.write_text(head + "# END workspace crates\n", encoding="utf-8")
        self.assertTrue(any("marker line" in e for e in hygiene.check_workspace_deps(root)))

    def test_write_crates_rewrites_the_dependents(self):
        root = self._crate_ws()
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["std/*"]\nexclude = ["std/bench"]\n\n[workspace.package]\n'
                                         'version = "0.3.0"\n', encoding="utf-8")
        beta = root / "std" / "beta" / "Cargo.toml"
        plain = beta.read_text(encoding="utf-8")
        for old, new in (
                ("coral-alpha.workspace = true  # why", 'coral-alpha = { path = "../alpha", version = "0.3.0" }  # why'),
                ('coral-alpha = { workspace = true, features = ["a", "b"] }',
                 'coral-alpha = { path = "../alpha", version = "0.3.0", features = ["a", "b"] }'),
                ('coral-alpha = { optional = true, path = "../x", version = "0.1.0" }',
                 'coral-alpha = { path = "../alpha", version = "0.3.0", optional = true }'),
                ('serde.workspace = true', 'serde.workspace = true')):
            with self.subTest(old=old):
                beta.write_text(f"{plain}\n[features]\ncoral-alpha.workspace = true\n\n[dependencies]\n{old}\n", encoding="utf-8")
                self.assertEqual(hygiene.write_workspace_deps(root), [])
                self.assertEqual(beta.read_text(encoding="utf-8"),
                                 f"{plain}\n[features]\ncoral-alpha.workspace = true\n\n[dependencies]\n{new}\n")
        # A moved crate leaves its dependents' lines wrong until the rewrite; a path-only dev-dependency stays path-only.
        beta.write_text(f'{plain}\n[dev-dependencies]\ncoral-alpha = {{ path = "../alpha" }}\n', encoding="utf-8")
        (root / "std" / "alpha").rename(root / "std" / "alpha2")
        self.assertEqual(len(hygiene.check_workspace_deps(root)), 1)
        self.assertEqual(hygiene.write_workspace_deps(root), [])
        self.assertIn('coral-alpha = { path = "../alpha2" }\n', beta.read_text(encoding="utf-8"))
        # A dependency with a table of its own is not rewritten: named, never guessed.
        beta.write_text(f"{plain}\n[dependencies.coral-alpha]\nworkspace = true\n", encoding="utf-8")
        self.assertEqual(len(hygiene.write_workspace_deps(root)), 1)

    def test_two_branches_that_add_neighbouring_crates_merge(self):
        """The live root manifest: two branches each add a crate beside the other, plain git merges them, and both are
        members. Negative control: two edits of one dependency's version still conflict."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def git(*a: str) -> int:
                return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True).returncode

            def branch(name: str, edit) -> None:
                self.assertEqual(git("checkout", "-q", "-b", name, "start"), 0)
                edit()
                self.assertEqual(git("add", "-A") + git("commit", "-qm", name), 0)

            def crate(name: str):
                def add() -> None:
                    (root / "std/ops" / name).mkdir(parents=True)
                    (root / "std/ops" / name / "Cargo.toml").write_text(f'[package]\nname = "coral-op-{name}"\n', encoding="utf-8")
                return add

            def bump(v: str):
                toml = root / "Cargo.toml"
                return lambda: toml.write_text(re.sub(r'(?m)^serde_json = .*$', f'serde_json = "{v}"', toml.read_text(encoding="utf-8")),
                                               encoding="utf-8")
            (root / "Cargo.toml").write_text((WS / "Cargo.toml").read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(git("init", "-q") + git("add", "-A") + git("commit", "-qm", "start") + git("branch", "start"), 0)
            branch("one", crate("dense"))
            branch("two", crate("dot"))
            self.assertEqual(git("merge", "-q", "--no-edit", "one"), 0)
            self.assertEqual([n for _, n, _ in hygiene.workspace_crates(root)], ["coral-op-dense", "coral-op-dot"])
            branch("three", bump("9.0.1"))
            branch("four", bump("9.0.2"))
            self.assertNotEqual(git("merge", "-q", "--no-edit", "three"), 0)

    def test_workspace_members_negative_controls(self):
        root = self._crate_ws()
        (root / "std" / "bench" / "Cargo.toml").unlink()
        self.assertEqual(hygiene.check_workspace_members(root), [])
        # A crate in a directory no members glob reaches is refused, naming it.
        (root / "tools" / "delta").mkdir(parents=True)
        (root / "tools" / "delta" / "Cargo.toml").write_text('[package]\nname = "coral-delta"\n', encoding="utf-8")
        errs = hygiene.check_workspace_members(root)
        self.assertTrue(any("tools/delta/Cargo.toml" in e and "`coral-delta`" in e for e in errs), errs)
        # Cargo builds `[project]` as it does `[package]`; refused also with a [workspace] table of its own.
        for own in ("", "\n[workspace]\n"):
            (root / "tools" / "delta" / "Cargo.toml").write_text(f'[project]\nname = "coral-delta"\n{own}', encoding="utf-8")
            errs = hygiene.check_workspace_members(root)
            self.assertEqual([e.split(",")[0] for e in errs], ["workspace-members: tools/delta/Cargo.toml: `[project]`"])
        # A standalone package (its own [workspace] table) is not a member and is not refused.
        (root / "tools" / "delta" / "Cargo.toml").write_text('[package]\nname = "coral-delta"\n\n[workspace]\n',
                                                           encoding="utf-8")
        self.assertEqual(hygiene.check_workspace_members(root), [])
        # Cargo's `exclude` drops every path under an entry: excluding a directory of crates loses them, refused.
        (root / "std" / "group" / "eps").mkdir(parents=True)
        (root / "std" / "group" / "eps" / "Cargo.toml").write_text('[package]\nname = "coral-eps"\n', encoding="utf-8")
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["std/*", "std/group/*"]\nexclude = ["std/bench"]\n',
                                         encoding="utf-8")
        (root / "std" / "group" / "Cargo.toml").write_text('[package]\nname = "coral-group"\n', encoding="utf-8")
        self.assertEqual(hygiene.check_workspace_members(root), [])
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["std/*", "std/group/*"]\nexclude = ["std/group"]\n',
                                         encoding="utf-8")
        errs = hygiene.check_workspace_members(root)
        self.assertTrue(any("`coral-eps`" in e for e in errs) and any("`coral-group`" in e for e in errs), errs)
        self.assertNotIn("coral-eps", {n for _, n, _ in hygiene.workspace_crates(root)})
        # One entry on two lines is refused, in either list.
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["std/*", "std/group/*", "std/*"]\n'
                                         'exclude = ["std/bench", "std/bench/"]\n', encoding="utf-8")
        errs = hygiene.check_workspace_members(root)
        self.assertEqual([e.split(": keep")[0] for e in errs],
                         ['workspace-members: Cargo.toml: `members` lists "std/*" twice',
                          'workspace-members: Cargo.toml: `exclude` lists "std/bench" twice'])

    def test_pdl_wait_first_negative_controls(self):  # each line needs a listed receipt (kernel-verifiers checks it)
        m = "coral-code-object 1\nentry e\nsymbol k\ntarget cuda:sm_90:32\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "k").mkdir()
            (root / "tools").mkdir()
            (root / "k" / "a.manifest").write_text(m, encoding="utf-8")
            (root / hygiene.PDL_EVIDENCE).write_text("[evidence]\n", encoding="utf-8")
            self.assertEqual(hygiene.check_pdl_wait_first(root), [])
            # Control 1: a manifest with the line and no evidence entry is refused, naming the file and line.
            (root / "k" / "a.manifest").write_text(m + "pdl wait-first\n", encoding="utf-8")
            errs = hygiene.check_pdl_wait_first(root)
            self.assertTrue(any("k/a.manifest:5" in e and "no evidence entry" in e for e in errs), errs)
            # Control 2: an entry whose receipt file is missing is refused.
            (root / hygiene.PDL_EVIDENCE).write_text('[evidence]\n"k/a.manifest" = "receipts/a.txt"\n',
                                                    encoding="utf-8")
            errs = hygiene.check_pdl_wait_first(root)
            self.assertEqual(len(errs), 1, errs)
            self.assertIn("receipt `receipts/a.txt` is not a file", errs[0])
            # With the receipt present, the listed manifest passes.
            (root / "receipts").mkdir()
            (root / "receipts" / "a.txt").write_text("receipt\n", encoding="utf-8")
            self.assertEqual(hygiene.check_pdl_wait_first(root), [])
            # Each form that a build writes passes; every other is refused, with its evidence too.
            for form in ("wait-first trigger-after-wait", "wait-first-after params.n"):
                (root / "k" / "a.manifest").write_text(m + f"pdl {form}\n", encoding="utf-8")
                self.assertEqual(hygiene.check_pdl_wait_first(root), [], form)
            for form in ("wait-last", "wait-first ", "wait-first  trigger-after-wait", "wait-first-after", "wait-first-after a b", ""):
                (root / "k" / "a.manifest").write_text(m + f"pdl {form}\n", encoding="utf-8")
                errs = hygiene.check_pdl_wait_first(root)
                self.assertEqual(len(errs), 1, (form, errs))
                self.assertIn("k/a.manifest:5", errs[0])
            # Control 3: an entry naming a manifest without the line is stale, refused.
            (root / "k" / "a.manifest").write_text(m, encoding="utf-8")
            errs = hygiene.check_pdl_wait_first(root)
            self.assertTrue(any("remove the entry" in e for e in errs), errs)

    def test_pdl_wait_first_real_tree_passes(self):
        self.assertEqual(hygiene.check_pdl_wait_first(WS), [])


class WallClockBounds(unittest.TestCase):
    """Check 17: an upper bound on a wall-clock time in a Python test, against the per-file counts that stand."""

    BOUND = "import time\nclass T:\n    def test_a(self):\n        t = time.monotonic()\n        run()\n" \
            "        self.assertLess(time.monotonic() - t, 2.0)\n"

    def check(self, text: str, allowed: dict[str, int]) -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ci").mkdir()
            (root / "coral").mkdir()
            (root / "ci" / "test_x.py").write_text(text)
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "add", "-A"], check=True)
            return wall_clock.check_wall_clock(root / "coral", allowed)

    def test_a_new_bound_is_refused_and_a_count_only_falls(self):
        errs = self.check(self.BOUND, {})
        self.assertEqual(len(errs), 1)
        self.assertTrue(errs[0].startswith("wall-clock-bound: ci/test_x.py: 1 upper bounds on a wall-clock time (lines 6)"))
        self.assertEqual(self.check(self.BOUND, {"ci/test_x.py": 1}), [])
        self.assertIn("lower its row", self.check(self.BOUND, {"ci/test_x.py": 2})[0])

    def test_which_asserts_bound_the_wall_clock(self):
        body = "def test_a(self):\n    t0 = time.monotonic()\n    took = time.monotonic() - t0\n    cpu = time.process_time() - c0\n    {}\n"
        for line in ("self.assertLess(took, 5)", "self.assertLessEqual(time.time() - t0, 5)", "assert took < 5",
                     "assert ok and 5 >= took"):
            self.assertEqual(wall_clock.wall_clock_bounds(body.format(line)), [5], line)
        for line in ("self.assertGreaterEqual(took, 0.2)", "self.assertLess(cpu, 5)", "self.assertLess(n, took)",
                     "assert took > 1", "self.assertEqual(f(time.time() + 60), 0)"):
            self.assertEqual(wall_clock.wall_clock_bounds(body.format(line)), [], line)


class DanglingDeletions(unittest.TestCase):
    """dangling-deletion (hygiene --base): what a change deletes that tracked text still names. Each case is the shape
    of a real escape (specs naming a deleted kernel source, mutants anchored in a deleted file, a test naming a
    deleted column, a config/consumers row naming a deleted test) with its control: the mended
    tree passes, and the near misses that are not dangling pass."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.files({
            "coral/std/kernels/mi210/kernels/gfx90a/src/fused_moe.py": "def kernel():\n    pass\n",
            "coral/std/kernels/h100/kernels/sm90-qwen/specs/fmoe_align.json":
                '{\n "file": "../../../mi210/kernels/gfx90a/src/fused_moe.py"\n}\n',
            "coral/engines/clean/lower/src/moe_note.rs": "/// vLLM's `fused_moe.py` zeroes the picks.\npub fn ep() {}\n",
            "coral/engines/clean/lower/src/mla.rs": "pub fn lower_mla() {}\n",
            "coral/.verus-mutants.toml": '[[manual_mutant]]\nid = "M-lower-mla"\nfile = "engines/clean/lower/src/mla.rs"\n'
                                        'command = ["cargo", "test", "--", "mla_tests::lowers_mla", "--exact"]\n',
            "coral/engines/clean/lower-tests/src/mla_tests.rs": "#[test]\nfn lowers_mla() {}\n",
            "coral/engines/clean/lower-tests/src/lib.rs": "#[cfg(test)]\nmod mla_tests;\n",
            "coral/tools/lease_kit.py": 'def env(a):\n    return {"TP": a, "MLA_DECODE": a}\n',
            "coral/tests/test_derisk.py": 'def check(r):\n    assert r["MLA_DECODE"] in ("own", "fa3")\n'
                                          '    """Prose may say MLA_DECODE was a column."""\n'
                                          'KIT = "tools/lease_kit.py"\n',
            "coral/tests/unrelated.py": 'def other(r):\n    return r["MLA_DECODE"]\n',  # names no lease_kit.py
            "coral/core/spec/src/parts.rs": "pub open spec fn MLA_DECODE() -> nat { 0 }\n",
            "coral/tools/names_kept.tsv": "vocab\tcore/spec/src/parts.rs\t-\tMLA_DECODE\n",
            "coral/engines/clean/boot-tests/src/view_census_tests.rs": "#[test]\nfn view_census_is_current() {}\n",
            "coral/config/consumers/54.toml": '[premerge]\n"x/**" = ["coral-clean-boot-tests=view_census_tests::'
                                               'view_census_is_current", "a=b::other_test_name"]\n',
            "ci/main_test_costs.tsv": "test\tcoral-clean-boot-tests\tview_census_tests::view_census_is_current\t61\n",
            "coral/engines/clean/serve/src/closure.rs": "pub closed spec fn out_tok_of() -> u64 { 0 }\n",
            "coral/tests/report.py": 'print(f"out_tok_of/s={1}")\nX = "out_tok_of"\n',
        }, "base")

    def files(self, files: dict[str, str | None], msg: str) -> None:
        for rel, text in files.items():
            p = self.root / rel
            if text is None:
                p.unlink()
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
        g = ["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", msg], check=True)

    def findings(self, head: str | None = "HEAD") -> list[str]:
        return hygiene.dangling_deletions(self.root, "HEAD~1", head)

    def test_a_line_that_says_the_past_and_its_neighbours(self):
        old = "coral/engines/clean/lower/src/mla.rs"
        past, now = "provenance pin the binary of engines/clean/lower/src/mla.rs (its digest)", "engines/clean/lower/src/mla.rs"
        for file, text, refused in (
                ("coral/std/kernels/x/sum.manifest", past, 0), ("coral/std/kernels/x/sum.manifest", f"vendor-lib {now}", 1), ("coral/std/kernels/x/sum.manifest", f" {past}", 1), ("coral/std/kernels/x/sum.toml", f'provenance = "{now}"', 1),
                ("coral/release/replays/h100/judged/x.toml", f'file = "{now}"', 0), ("coral/release/replays/h100/x.toml", f'file = "{now}"', 1),
                ("coral/tools/reads_old_commits.py", f'EARLIER_DIRS = (\n    "{now}",\n)', 0), ("coral/tools/reads_old_commits.py", f'WAS = "{now}"', 1)):
            with self.subTest(file, text=text):
                self.files({old: "pub fn lower_mla() {}\n", file: f"{text}\n"}, "the text")
                self.files({old: None}, "the file goes")
                self.assertEqual(len([e for e in self.findings() if f"{file}:" in e]), refused, self.findings())
                self.files({file: None}, "the text goes")

    def test_a_deleted_file_a_spec_names_by_relative_path(self):
        self.files({"coral/std/kernels/mi210/kernels/gfx90a/src/fused_moe.py": None}, "delete the source")
        errs = self.findings()
        self.assertEqual(errs, ["dangling-deletion: deleted file coral/std/kernels/mi210/kernels/gfx90a/src/"
                                "fused_moe.py is still named by coral/std/kernels/h100/kernels/sm90-qwen/specs/"
                                "fmoe_align.json:2 (keep or move the file if a reference is live, else delete the "
                                "references with it)"], errs)  # moe_note.rs's bare `fused_moe.py` is vLLM's, not ours
        # The lander's train asks the search itself, for the files any side of a merged tree deleted: this file and no other.
        gone, tree = "coral/std/kernels/mi210/kernels/gfx90a/src/fused_moe.py", hygiene._Tree(self.root, None)
        self.assertEqual(hygiene.deleted_file_hits(tree, [gone, "coral/std/kernels/other.py"]),
                         {(gone, "coral/std/kernels/h100/kernels/sm90-qwen/specs/fmoe_align.json"): [2]})
        # Control: the source kept, nothing to judge.
        self.files({"coral/std/kernels/mi210/kernels/gfx90a/src/fused_moe.py": "def kernel():\n    pass\n"}, "restore")
        self.assertEqual(self.findings(), [])

    def test_a_moved_file_names_its_new_path(self):
        subprocess.run(["git", "-C", str(self.root), "mv", "coral/engines/clean/lower/src/mla.rs",
                        "coral/engines/clean/lower/src/attn.rs"], check=True)
        self.files({}, "move")
        errs = self.findings()
        self.assertTrue(any("deleted file coral/engines/clean/lower/src/mla.rs is still named by "
                            "coral/.verus-mutants.toml:3 (it moved to coral/engines/clean/lower/src/attn.rs" in e
                            for e in errs), errs)

    def test_controls_and_a_key_of_a_deleted_file_and_the_mended_tree(self):  # mutants anchored in a deleted file; a test reading a gone key
        self.files({"coral/engines/clean/lower/src/mla.rs": None, "coral/engines/clean/lower-tests/src/mla_tests.rs": None,
                    "coral/engines/clean/lower-tests/src/lib.rs": "", "coral/tools/lease_kit.py": 'def env(a):\n    return {"TP": a}\n'}, "cut 6")
        errs = self.findings()
        self.assertTrue(any(e.startswith("dangling-deletion: deleted file coral/engines/clean/lower/src/mla.rs is "
                                         "still named by coral/.verus-mutants.toml:3 ") for e in errs), errs)
        self.assertTrue(any("coral/.verus-mutants.toml:4 names `mla_tests`" in e for e in errs), errs)
        self.assertTrue(any("coral/.verus-mutants.toml:4 names `lowers_mla`" in e for e in errs), errs)
        self.assertTrue(any(e.startswith("dangling-deletion: coral/tests/test_derisk.py:2 names `MLA_DECODE`, whose "
                                         "last py definition this change deletes (from coral/tools/lease_kit.py)")
                            for e in errs), errs)
        # Not dangling: the docstring's prose (line 3) and the row of names_kept.tsv, which names a file that still holds it.
        self.assertFalse(any("test_derisk.py:2,3" in e or "names_kept" in e for e in errs), errs)
        self.assertEqual(len(errs), 4, errs)
        # Control: the controls and the assertion deleted with the code.
        self.files({"coral/.verus-mutants.toml": "", "coral/tests/test_derisk.py": "def check(r):\n    pass\n"}, "red-fix")
        self.assertEqual(hygiene.dangling_deletions(self.root, "HEAD~2"), [])

    def test_a_planted_function_that_moves_to_its_controls_file_is_not_deleted(self):
        rs, own = "coral/runtime/execution/src/teardown.rs", "coral/config/planted-faults/PF-coral-runtime-execution.mut-ends-none.toml"
        head = '[planted_features.expect."PF-coral-runtime-execution.mut-ends-none"]\nsite = "runtime/execution/src/teardown.rs::control_ends_none"\n'
        edit = ('[[planted_features.expect."PF-coral-runtime-execution.mut-ends-none".edit]]\nfile = "runtime/execution/src/teardown.rs"\n'
                "after = \"end\"\nwith = '''\nproof fn control_ends_none() {\n    assert(false);\n}\n'''\n")
        self.files({rs: "pub fn end() {}\nproof fn control_ends_none() { assert(false); }\n", own: head}, "in the source")
        self.files({rs: "pub fn end() {}\n", own: head + edit}, "outside it")
        self.assertEqual(self.findings(), [])
        # Control: a file that only names the function, and plants nothing by that name, is still told.
        self.files({own: head + edit.replace("fn control_ends_none", "fn control_other")}, "another function")
        errs = hygiene.dangling_deletions(self.root, "HEAD~2")
        self.assertEqual(len(errs), 1, errs)
        self.assertIn(f"{own}:2 names `control_ends_none`", errs[0])

    def test_a_map_row_moved_to_a_table_is_not_deleted(self):  # as affected.py's exempt crates to a .tsv
        env = 'def env(a):\n    return {"TP": a}\n'
        self.files({"coral/tools/lease_kit.py": env, "coral/tools/env.tsv": "# key\tvalue\nMLA_DECODE\t1\n"}, "move the row")
        self.assertFalse(any("MLA_DECODE" in e for e in self.findings()), self.findings())
        # Controls: the name only inside a row, or in a table the change does not edit, is still a deleted key; and a row
        # named after a deleted Rust test keeps no test.
        self.files({"coral/tools/env.tsv": "OTHER\tMLA_DECODE\n",
                    "coral/engines/clean/boot-tests/src/view_census_tests.rs": None,
                    "coral/tools/cost.tsv": "view_census_is_current\t3\n"}, "no row of it")
        errs = hygiene.dangling_deletions(self.root, "HEAD~2")
        self.assertTrue(any("test_derisk.py:2 names `MLA_DECODE`, whose last py definition" in e for e in errs), errs)
        self.assertTrue(any("54.toml:2 names `view_census_is_current`, whose last rs definition" in e for e in errs), errs)

    def test_a_consumer_table_that_names_a_deleted_test_is_refused(self):
        self.files({"coral/engines/clean/boot-tests/src/view_census_tests.rs": None}, "delete the census test")
        errs = self.findings()
        self.assertEqual(errs, ["dangling-deletion: coral/config/consumers/54.toml:2 names `view_census_is_current`, "
                                "whose last rs definition this change deletes (from coral/engines/clean/boot-tests/src/"
                                "view_census_tests.rs); delete or update the reference"], errs)  # cost table: generated
        # Control: a test of that name left in another module keeps the name live.
        self.files({"coral/engines/clean/boot-tests/src/other.rs": "#[test]\nfn view_census_is_current() {}\n"}, "keep")
        self.assertEqual(hygiene.dangling_deletions(self.root, "HEAD~2"), [])

    def test_only_a_reference_that_can_break_refuses(self):  # the replay's false and harmless kinds pass
        src = "coral/std/kernels/mi210/kernels/gfx90a/src/fused_moe.py"
        self.files({
            "coral/docs/designs/kernels.md": f"The MoE kernel lives in `{src}`.\n",  # a doc
            "coral/std/kernels/h100/kernels/sm90-qwen/src/a.cu": f"// from {src}\n#include <x.h>\n",  # a comment
            "coral/std/kernels/h100/kernels/sm90-qwen/specs/b.json":  # a sentence inside a quoted value
                f'{{\n "reason": "a build of {src} at the decode shape"\n}}\n',
            "coral/tools/test_fixture_paths.py": f'FILES = ["{src}"]\n',  # a test's fixture data
            "coral/tools/fixtures/tree.toml": f'file = "{src}"\n',
            "coral/config/lint-rules/block-imports-x.toml": f'include = ["{src}"]\n',  # a rule file: rule 15 judges it
            "coral/tools/test_selection.py": 'ITEMS = ["coral-clean-boot-tests=view_census_tests::view_census_is_'
                                             'current"]\n',  # a Rust name as a test's data
        }, "readers")
        self.files({src: None, "coral/engines/clean/boot-tests/src/view_census_tests.rs": None}, "delete")
        errs = self.findings()
        self.assertEqual(len(errs), 2, errs)  # only the spec's "file" and config/consumers/54, the controls of the others
        self.assertTrue(errs[0].startswith(f"dangling-deletion: deleted file {src} is still named by coral/std/kernels/"
                                           "h100/kernels/sm90-qwen/specs/fmoe_align.json:2 ("), errs)
        self.assertIn("config/consumers/54.toml:2 names `view_census_is_current`", errs[1])

    def test_the_protected_kernel_verifier_tree_and_discharge_names_are_never_flagged(self):
        src = "coral/std/kernels/mi210/kernels/gfx90a/src/fused_moe.py"
        spec = '{\n "file": "../../../../../std/kernels/mi210/kernels/gfx90a/src/fused_moe.py"\n}\n'
        kv = "coral/tools/offline/kernel-verifiers/evidence/clean/x/spec.json"
        elsewhere = "coral/tools/offline/other-verifiers/evidence/clean/x/spec.json"  # the control: same file, same depth
        self.files({kv: spec, elsewhere: spec,
                    "coral/tools/offline/sentryward/src/lib.rs": "pub trait SentryWardDischarge {}\npub trait RowWard_x {}\n",
                    "coral/tools/discharge.toml": '[premerge]\n"x" = ["coral-x=ward::SentryWardDischarge", '
                                                  '"coral-x=ward::RowWard_x"]\n'}, "protected readers")
        self.files({src: None, "coral/tools/offline/sentryward/src/lib.rs": "\n"}, "delete")
        errs = self.findings()
        moe = next(e for e in errs if f"deleted file {src} " in e)
        self.assertIn(f"{elsewhere}:2", moe)
        self.assertNotIn(kv, moe)  # the protected tree's copy passes
        names = [e for e in errs if "discharge.toml" in e]
        self.assertEqual(names, [], errs)  # a line naming a discharge interface passes, whatever else it names
        # the control: the same reference to a deleted name that is not a discharge interface refuses
        self.files({"coral/tools/ward.toml": '[premerge]\n"x" = ["coral-x=ward::RowWard_y"]\n',
                    "coral/tools/offline/sentryward/src/lib.rs": "pub trait RowWard_y {}\n"}, "another")
        self.files({"coral/tools/offline/sentryward/src/lib.rs": "\n"}, "delete it")
        self.assertTrue(any("coral/tools/ward.toml:2 names `RowWard_y`" in e for e in self.findings()), self.findings())

    def test_a_rust_name_read_as_a_plain_word_is_not_its_reference(self):  # `out_tok/s=` in a report, not the item
        self.files({"coral/engines/clean/serve/src/closure.rs": "pub fn other() {}\n"}, "delete out_tok_of")
        self.assertEqual(self.findings(), [])

    def test_a_mod_line_whose_file_stays_deletes_nothing(self):  # boot-tests' build.rs-derived module list
        self.files({"coral/engines/clean/lower-tests/src/lib.rs": "include!(\"mods.rs\");\n"}, "derive the mods")
        self.assertEqual([e for e in self.findings() if "mla_tests" in e], [], self.findings())
        # the control: the same line removed with its file deleted is still a dangling name
        (self.root / "coral/engines/clean/lower-tests/src/mla_tests.rs").unlink()
        self.files({}, "delete the module")
        self.assertTrue(any("names `mla_tests`" in e for e in hygiene.dangling_deletions(self.root, "HEAD~2", "HEAD")),
                        hygiene.dangling_deletions(self.root, "HEAD~2", "HEAD"))

    def test_the_working_tree_is_judged_and_an_unknown_base_fails_closed(self):
        (self.root / "coral/engines/clean/lower/src/mla.rs").unlink()  # not committed
        self.assertTrue(any("deleted file coral/engines/clean/lower/src/mla.rs" in e
                            for e in hygiene.dangling_deletions(self.root, "HEAD", None)))
        errs = hygiene.check_dangling_deletions(self.root / "coral", "no-such-rev")
        self.assertTrue(errs and errs[0].startswith("dangling-deletion: cannot judge the change against no-such-rev"),
                        errs)
        self.assertEqual(hygiene.check_dangling_deletions(self.root / "coral", None), [])  # no base: nothing to judge


class NamedPaths(unittest.TestCase):
    """named-paths (rule 39): a path written from the top exists. Each control is the shape of what a move left behind; beside it stands what is right."""

    GONE = "std/engine/old"

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.commit({"coral/std/kernels/h100/src/runs.rs": "", "coral/std/kernels/h100/tests/feed.rs": "", "coral/std/kernels/h100/src/runtime/entry.rs": "", "coral/runtime/serving/src/lib.rs": "",
                     "coral/config/layers/399-serving.toml": "", "coral/docs/README.md": "", "coral/tools/x.py": "", "ci/run.sh": "", ".gitignore": "coral/target/\n"})

    def commit(self, files: dict[str, str | None]) -> None:
        for rel, text in files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if text is None:
                p.unlink()
            else:
                p.write_text(text, encoding="utf-8")
        g = ["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "x"], check=True)

    def found(self, base: str | None = None) -> list[str]:
        return hygiene.check_named_paths(self.root / "coral", base)

    def places(self, base: str | None = None) -> list[str]:
        return [e.removeprefix("named-paths: ").split(": `")[0] for e in self.found(base)]

    def test_a_path_that_is_gone_is_refused_in_every_kind_of_text(self):
        kinds = {"coral/docs/a.md": f"The engine is `{self.GONE}`.\n", "coral/docs/b.md": f"It stood in coral/{self.GONE}.\n", "ci/a.sh": f"cd coral/{self.GONE} && cargo test\n", "ci/b.sh": f'[ -d "$ws/{self.GONE}" ]\n', "ci/c.sh": f'ls "${{ws}}/{self.GONE}/src"\n',
                 ".github/workflows/a.yml": f"      - run: ls coral/{self.GONE}/src\n", "coral/runtime/serving/Cargo.toml": f"# as {self.GONE} had it\n", "coral/tools/a.py": f'P = "{self.GONE}/src/lib.rs"\n',
                 "coral/runtime/serving/src/a.rs": f"//! It stood in {self.GONE}.\n", "sea_lion/a.md": f"coral/{self.GONE}\n", "coral/docs/c.txt": f"{self.GONE}: a note\n"}
        self.commit(kinds)
        self.assertEqual(self.places(), sorted(f"{f}:1" for f in kinds))
        self.assertIn(f"named-paths: coral/docs/a.md:1: `{self.GONE}` is no file and no folder", self.found())
        self.commit({f"coral/{self.GONE}/src/lib.rs": ""})  # the same texts, once the folder stands there
        self.assertEqual(self.found(), [])

    def test_a_folder_of_rules_and_a_link(self):
        self.commit({"coral/strata.toml": 'include = ["layers.d"]\n', "coral/docs/a.md": "One file a layer in layers.d/x.toml.\n", "coral/docs/b.md": "in `coral/layers.d`\n"})
        (self.root / "coral/docs/link").symlink_to(f"../{self.GONE}")
        (self.root / "coral/docs/good").symlink_to("../runtime/serving")
        self.commit({})
        self.assertEqual(self.places(), ["coral/docs/a.md:1", "coral/docs/b.md:1", "coral/docs/link (a link)", "coral/strata.toml:1"])
        self.commit({"coral/layers.d/x.toml": "", f"coral/{self.GONE}/src/lib.rs": ""})
        self.assertEqual(self.found(), [])

    def test_a_path_joined_from_pieces(self):
        head = "from pathlib import Path\nROOT = Path(__file__).parent\nTOP = 'std/'\n"
        for join in ("A = 'std/' + 'engine/old'", "A = Path('coral') / 'std' / 'old'", "A = ROOT / 'coral' / 'std' / 'old' / 'x.rs'", "A = f'{TOP}engine/old'", "A = f'{ROOT}/coral/std/{\"old\"}'", "A = ('std/'\n     'engine/old')", "A = 'std/\\x6fld'"):
            with self.subTest(refused=join):
                self.commit({"coral/tools/a.py": f"{head}{join}\n"})
                self.assertEqual(self.places(), ["coral/tools/a.py:4"])
        for join in ("A = 'std/' + 'kernels/h100'", "A = ROOT / 'coral' / 'std' / 'kernels'", "def f(x): return 'std/' + x, ROOT / 'std' / x / 'old', f'std/{x}/old'", "A = ROOT / 'coral' / 'target' / 'old'", "A = 'a word/' + 'std'",
                     "EARLIER = 'std/' + 'engine/old'", "EARLIER_DIR = 'std/'\nA = ROOT / f'{EARLIER_DIR}old'"):
            with self.subTest(passes=join):
                self.commit({"coral/tools/a.py": f"{head}{join}\n"})
                self.assertEqual(self.found(), [])
        self.commit({"coral/tools/a.py": None, "coral/tools/test_a.py": f"{head}A = 'std/' + 'engine/old'\n"})  # a scratch tree's
        self.assertEqual(self.found(), [])

    def test_what_is_right_passes(self):
        self.commit({"coral/docs/a.md": "`std/kernels/h100/src/runs`, std/kernels/<card>/src, std/kernels/*/src, std/kernels/{h100,mi210}, config/layers/399, coral/target/debug/x, tests/feed.rs, runtime/entry.rs, tests/x.rs,\n"
                                        "tests/NAME.rs, `std/kernels/h1*`, coral/matmul, coral/launch/1, $ws/std/kernels/h100, REV:coral/std/none, src/std/none, std/kernels/h100/feed, and (std/kernels/h100).\n",
                     "coral/tools/a.py": 'R = r"^coral/std/kernels/.+/src"\nS = r"coral/.+/Cargo\\.toml"\n', "coral/std/kernels/h100/Cargo.toml": "# runtime/a.rs, docs/x.txt\n", "coral/std/kernels/h100/tests/runtime/a.rs": "",
                     "coral/std/kernels/h100/docs/x.txt": "", "coral/runtime/serving/src/a.rs": "// as docs/x.txt and tests/feed.rs of the kernels do\n"})
        self.assertEqual(self.found(), [])

    def test_the_kinds_that_are_not_asked_and_their_neighbours_that_are(self):
        g = self.GONE
        kinds = {"coral/release/replays/h100/judged/x.txt": "coral/release/replays/h100/x.txt", "coral/release/witness-runs/x.txt": "coral/release/x.txt", "coral/std/kernels/h100/x.log": "coral/std/kernels/h100/x.txt",
                 "coral/tools/test_a.py": "coral/tools/a_test_of.py", "coral/tools/bar_tests/a.sh": "coral/tools/bar_tester.sh", "coral/tools/cli/src/tests_a.rs": "coral/tools/cli/src/testsa.rs", "ci/fixtures/a.json": "ci/a.json",
                 "coral/std/kernels/h100/kernels/k/a.cu": "coral/std/kernels/h100/kernels/k/a.roles"}
        self.commit({f: f"{g}\n" for pair in kinds.items() for f in pair})
        self.assertEqual(self.places(), sorted(f"{f}:1" for f in kinds.values()))
        self.commit({f: None for pair in kinds.items() for f in pair})
        self.commit({"coral/tools/a.py": f'EARLIER_DIRS = (\n    "{g}",\n)\nMOVED = {{"x": "{g}"}}\nHERE = "{g}"\n', "coral/std/kernels/h100/a.manifest": f"provenance pin of {g}\nentry of {g}\n",
                     "coral/std/kernels/h100/v/UPSTREAM.toml": '[[file]]\npath = "a.h"\nkind = "verbatim"\n[[file]]\npath = "b.h"\nkind = "ported"\n', "coral/std/kernels/h100/v/a.h": f"// {g}\n",
                     "coral/std/kernels/h100/v/b.h": f'#include "{g}"\n// {g}\n'})
        self.assertEqual(self.places(), ["coral/std/kernels/h100/a.manifest:2", "coral/std/kernels/h100/v/b.h:2", "coral/tools/a.py:5"])

    def test_before_a_merge_what_the_base_says_too_is_mains(self):
        self.commit({"coral/docs/a.md": f"{self.GONE}\n"})
        self.commit({"coral/docs/b.md": f"{self.GONE}\n"})
        self.assertEqual(self.places("HEAD~1"), ["coral/docs/a.md:1", "coral/docs/b.md:1"])
        with mock.patch.dict(hygiene.os.environ, {"CORAL_LINT_NEW_FINDINGS_ONLY": "1"}):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(self.places("HEAD~1"), ["coral/docs/b.md:1"])
            self.assertIn("coral/docs/a.md names", err.getvalue())
            self.commit({"coral/docs/a.md": "runtime/serving\n", "coral/docs/b.md": None, "coral/runtime/other/src/lib.rs": ""})
            self.commit({"coral/runtime/serving/src/lib.rs": None})  # the folder goes with this change, so what still names it is its own
            self.assertEqual(self.places("HEAD~1"), ["coral/docs/a.md:1"])

    def test_the_real_tree(self):
        self.assertEqual(hygiene.check_named_paths(WS, None), [])


def leave_out() -> None:
    for test, why in LEFT_OUT.items():  # by name: one that is gone is an error here
        (cls,) = [c for c in (HygieneControls, NamedPaths) if test in vars(c)]
        setattr(cls, test, unittest.skip(why)(vars(cls)[test]))


leave_out()


if __name__ == "__main__":
    unittest.main(verbosity=2)
