"""Code that leaves every server loses no guard but those of trust (tools/move_rights.py, `left_the_server`; lint.sh gate rights). Run by tools/test_bar.py.

Each case is a small repository in which std/a/src/m.rs moves to the crate tools/t. The planted ones let a server build that crate or that file in, by one way each, and
have to be red as the move was before; beside them stand the ways that build nothing in."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE

import move_rights

WS = HERE.parent
BODY = "".join(f"pub fn f{i}() -> u32 {{ {i} }}\n" for i in range(30))
OLD, NEW = "std/a/src/m.rs", "tools/t/src/m.rs"
# Built from parts: a literal would have every edit of the real file run this suite.
RULES, ROOTS, GUARD = "config/" + "lint-rules", "tools/claim_" + "roots.toml", "tools/needs_" + "sign.py"


def crate(name: str, more: str = "") -> str:
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\n{more}'


BASE = {
    "Cargo.toml": '[workspace]\nmembers = ["std/*", "tools/*"]\n',
    f"{RULES}/r.toml": '[ast.rules.r]\ninclude = ["std/**", "tests/**"]\n',
    "std/a/Cargo.toml": crate("a"), "std/a/src/lib.rs": "pub mod m;\n", OLD: BODY,
    "std/b/Cargo.toml": crate("b"), "std/b/src/lib.rs": "pub fn b() {}\n",
    "tools/t/Cargo.toml": crate("t"), "tools/t/src/lib.rs": "pub fn t() {}\n",
    "tools/u/Cargo.toml": crate("u"), "tools/u/src/lib.rs": "pub fn u() {}\n",
}
MOVED = {OLD: None, NEW: BODY, "std/a/src/lib.rs": "pub fn a() {}\n", "tools/t/src/lib.rs": "pub mod m;\n"}


class MovedOutOfTheServer(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="moved-out."))
        self.addCleanup(shutil.rmtree, self.d)
        self.git("init", "-q")

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a], capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, files: dict[str, str | None]) -> str:
        for f, text in files.items():
            at = self.d / "coral" / f
            if text is None:
                at.unlink()
            else:
                at.parent.mkdir(parents=True, exist_ok=True)
                at.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-qm", "c", "--allow-empty")
        return self.git("rev-parse", "HEAD")

    def lost(self, head: dict[str, str | None], base: dict[str, str] | None = None, move: dict[str, str | None] | None = None) -> tuple[list[str], int]:
        """(the lists that name the move, how many files are said to have left the server), in a tree of its own."""
        for path in self.d.glob("coral/*"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        was = self.commit({**BASE, **(base or {})})
        told: list = []
        lost, _ = move_rights.judge(self.d / "coral", was, self.commit({**(MOVED if move is None else move), **head}), told=told)
        return sorted(lost), len(told)

    def test_control_a_crate_that_no_server_builds_in(self):
        dep = '[dev-dependencies]\nt = { path = "../../tools/t" }\n'
        for what, head in (("alone", {}), ("a server's own tests depend on it", {"std/b/Cargo.toml": crate("b", dep)}),
                           ("a comment, a sentence, prose, data and a list of the tools name it", {"std/b/src/lib.rs": '// see tools/t/src/m.rs\n/// and tools/t\npub const B: &str = "as tools/t/src/m.rs says";\n',
                                                                                "std/b/README.md": "tools/t/src/m.rs\n", "std/b/data/k.txt": "made by tools/t/src/m.rs\n",
                                                                                "lists.d/x.toml": 'file = "tools/t/src/m.rs"\n'}),
                           ("another tool uses it", {"tools/u/Cargo.toml": crate("u", '[dependencies]\nt = { path = "../t" }\n')}),
                           ("a server names a file of its own", {"std/b/src/lib.rs": '#[path = "deep/m.rs"]\nmod m;\n', "std/b/src/deep/m.rs": "fn x() {}\n"})):
            with self.subTest(what):
                self.assertEqual(self.lost(head), ([], 1))

    def test_a_server_that_depends_on_the_crate_is_red(self):
        t = '{ path = "../../tools/t" }'
        ways = {
            "normal": {"std/b/Cargo.toml": crate("b", f"[dependencies]\nt = {t}\n")},
            "of the build script": {"std/b/Cargo.toml": crate("b", f"[build-dependencies]\nt = {t}\n")},
            "of one platform": {"std/b/Cargo.toml": crate("b", f"[target.'cfg(unix)'.dependencies]\nt = {t}\n")},
            "optional": {"std/b/Cargo.toml": crate("b", '[dependencies]\nt = { path = "../../tools/t", optional = true }\n')},
            "under another name": {"std/b/Cargo.toml": crate("b", '[dependencies]\nx = { path = "../../tools/t", package = "t" }\n')},
            "of the workspace": {"Cargo.toml": BASE["Cargo.toml"] + '[workspace.dependencies]\nx = { path = "tools/t", package = "t" }\n', "std/b/Cargo.toml": crate("b", "[dependencies]\nx.workspace = true\n")},
            "through another tool": {"std/b/Cargo.toml": crate("b", '[dependencies]\nu = { path = "../../tools/u" }\n'), "tools/u/Cargo.toml": crate("u", '[dependencies]\nt = { path = "../t" }\n')},
            "in the place of an outside crate": {"Cargo.toml": BASE["Cargo.toml"] + '[patch.crates-io]\nserde = { path = "tools/t", package = "t" }\n'},
            "from a folder that is new": {"extra/e/Cargo.toml": crate("e", f"[dependencies]\nt = {t}\n"), "extra/e/src/lib.rs": "\n"},
        }
        for what, head in ways.items():
            with self.subTest(what):
                self.assertEqual(self.lost(head), (["r"], 0))

    def test_a_server_that_names_the_file_is_red(self):
        near = "../../../tools/t/src"
        ways = {
            "path": {"std/b/src/lib.rs": f'#[path = "{near}/m.rs"]\nmod m;\n'},
            "path, by a cfg_attr": {"std/b/src/lib.rs": f'#[cfg_attr(unix, path = "{near}/m.rs")]\nmod m;\n'},
            "path, from a module in the file": {"std/b/src/lib.rs": f'mod a {{ mod b {{ #[path = "../../{near}/m.rs"] mod m; }} }}\n'},
            "path, by a way round": {"std/b/src/lib.rs": '#[path = "../../../std/../tools/t/src/m.rs"]\nmod m;\n'},
            "include": {"std/b/src/lib.rs": f'include!("{near}/m.rs");\n'},
            "include of pieces": {"std/b/src/lib.rs": 'include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../..", "/tools/t/src/m.rs"));\n'},
            "a file that brings it in": {"std/b/src/lib.rs": f'#[path = "{near}/lib.rs"]\nmod t;\n'},
            "a file of no Rust name": {"std/b/src/lib.rs": f'include!("{near}/all.in");\n', "tools/t/src/all.in": "mod m;\n"},
            "its folder, in a build script": {"std/b/build.rs": 'fn main() { copy("../../tools/t/src") }\n'},
            "a build script of another name": {"std/b/Cargo.toml": '[package]\nname = "b"\nbuild = "make.rs"\n', "std/b/make.rs": f'fn main() {{ copy("{near[3:]}/m.rs") }}\n'},
            "a target of a manifest": {"std/b/Cargo.toml": crate("b", '[lib]\npath = "../../tools/t/src/m.rs"\n')},
            "a file of no server's Rust": {"std/b/src/lib.rs": 'include!("x.inc");\n', "std/b/src/x.inc": f'#[path = "{near}/m.rs"]\nmod m;\n'},
            "a helper of the build script": {"std/b/build.rs": "mod h;\nfn main() {}\n", "std/b/h.rs": 'pub const P: &str = "../../tools/t/src/m.rs";\n'},
            "a build script, from the root on": {"std/b/build.rs": 'fn main() { copy(root().join("tools/t/src/m.rs")) }\n'},
            "a build script, word by word": {"std/b/build.rs": 'fn main() { copy(root().join("tools").join("t").join("src/m.rs")) }\n'},
            "a file of no crate": {"std/shared.rs": f'include!("{near[3:]}/m.rs");\n'},
            "a command of a build script": {"std/b/build.rs": 'fn main() { sh("cp ../../tools/t/src/m.rs out/m.rs") }\n'},
            "a script that the build script runs": {"std/b/build.rs": 'fn main() { run("copy.sh") }\n', "std/b/copy.sh": "cp ../../tools/t/src/m.rs out/\n"},
            "a build script, from a format": {"std/b/build.rs": 'fn main() { copy(format!("{}/tools/t/src/m.rs", root())) }\n'},
            "from a folder that the environment says": {"std/b/src/lib.rs": 'include!(concat!(env!("ROOT_"), "tools/t/src/m.rs"));\n'},
            "a file of a test crate that names it in turn": {"std/b/src/lib.rs": '#[path = "../../../tests/w/tests/s.rs"]\nmod s;\n', "tests/w/Cargo.toml": crate("w"), "tests/w/src/lib.rs": "\n",
                                                            "tests/w/tests/s.rs": f'#[path = "{near}/m.rs"]\nmod m;\n'},
            "cargo's own config": {".cargo/config.toml": 'paths = ["tools/t"]\n'},
            "a file of its tests/, which its library takes in": {"std/b/src/lib.rs": '#[path = "../tests/x.rs"]\nmod x;\n', "std/b/tests/x.rs": f'#[path = "{near}/m.rs"]\nmod m;\n'},
            "a file of its tests/ as a program": {"std/b/Cargo.toml": crate("b", '[[bin]]\nname = "x"\npath = "tests/x.rs"\n'), "std/b/tests/x.rs": f'#[path = "{near}/m.rs"]\nmod m;\nfn main() {{}}\n'},
            "a file that takes it in by a macro of the server": {"std/b/src/lib.rs": f'#[path = "{near}/z.rs"]\nmod z;\n', "tools/t/src/z.rs": 'crate::take!("m.rs");\n'},
            "through another tool": {"std/b/Cargo.toml": crate("b", '[dependencies]\nu = { path = "../../tools/u" }\n'), "tools/u/src/lib.rs": '#[path = "../../t/src/m.rs"]\nmod m;\n'},
        }
        for what, head in ways.items():
            with self.subTest(what):
                self.assertEqual(self.lost(head), (["r"], 0))

    def test_no_spelling_hides_the_path(self):
        near = "../../../tools/t/src/m.rs"
        for text in (f'#[path = r"{near}"]\nmod m;', f'#[path = r#"{near}"#]\nmod m;', f'#[path\n=\n"{near}"]\nmod m;', f'#[path /* x */ = "{near}"]\nmod m;', f'#[path = /* x */ "{near}"]\nmod m;',
                     '#[path = "..\\x2f../../tools\\x2ft/src/m.rs"]\nmod m;', '#[path = "\\u{2e}\\u{2e}/../../\\u{74}ools/t/src/m\\x2ers"]\nmod m;', '#[path = "../../../tools//t/./src/../src/m.rs"]\nmod m;',
                     f'include ! ("{near}");', f'std::include!["{near}"];', f'use std::include as inc;\ninc!("{near}");', f'include!({{ ";"; "{near}" }});', 'include!(concat!("../../../to", "ols/t/src/m.rs"));',
                     f'macro_rules! p {{ ($p:literal) => {{ #[path = $p] mod m; }} }}\np!("{near}");', f'/* see */ include!("{near}"); // {near}'):
            with self.subTest(text):
                self.assertEqual(self.lost({"std/b/src/lib.rs": text + "\n"}), (["r"], 0))

    def test_a_link_in_a_server_is_red(self):
        for to, text, want in (("../../../tools/t/src/m.rs", "", ["r"]), ("../../../tools/t", '#[path = "m/src/m.rs"]\nmod m;\n', ["r"]), ("../../../tools", '#[path = "m/t/src/m.rs"]\nmod m;\n', ["r"]),
                               ("../../../tools/", '#[path = "m/t/src/m.rs"]\nmod m;\n', ["r"]), ("../../../std/a", "", [])):  # the last: a link to another crate of a server
            with self.subTest(to):
                for path in self.d.glob("coral/*"):
                    shutil.rmtree(path) if path.is_dir() else path.unlink()
                was = self.commit(BASE)
                self.commit({**MOVED, "std/b/src/lib.rs": text})
                (self.d / "coral/std/b/src/m").symlink_to(to)
                self.assertEqual(sorted(move_rights.judge(self.d / "coral", was, self.commit({}))[0]), want)

    def test_a_move_that_does_not_leave_the_server_is_red(self):
        rule = {f"{RULES}/r.toml": '[ast.rules.r]\ninclude = ["std/a/**", "tests/**"]\n'}
        self.assertEqual(self.lost({}, rule, {OLD: None, "std/b/src/m.rs": BODY}), (["r"], 0))
        self.assertEqual(self.lost({}, None, {OLD: None, "tools/loose/m.rs": BODY}), (["r"], 0))  # of no crate: nobody knows who takes it
        w = {"tests/w/Cargo.toml": crate("w"), "tests/w/src/lib.rs": "mod n;\n", "tests/w/src/n.rs": BODY.replace("f", "g")}
        self.assertEqual(self.lost({}, w, {"tests/w/src/n.rs": None, "tools/t/src/n.rs": BODY.replace("f", "g")}), (["r"], 0))  # it was in no server: the rule meant it as it stood

    def test_a_test_leaves_only_beside_its_code(self):
        rule = {f"{RULES}/r.toml": '[ast.rules.r]\ninclude = ["std/**"]\ntests = true\n', "std/a/tests/x.rs": BODY.replace("f", "h")}
        gone = {"std/a/tests/x.rs": None}
        self.assertEqual(self.lost({}, rule, {**gone, "tools/t/tests/x.rs": rule["std/a/tests/x.rs"]}), (["r"], 0))
        self.assertEqual(self.lost({}, rule, {**MOVED, **gone, "tools/t/tests/x.rs": rule["std/a/tests/x.rs"]}), ([], 2))
        self.assertEqual(self.lost({}, rule, {**MOVED, **gone, "tools/u/tests/x.rs": rule["std/a/tests/x.rs"]}), (["r"], 1))  # its code went to another crate
        # A test that is no file of tests/: by its name, of which verus-lint.toml says that it is one, and a bench.
        named = {f"{RULES}/r.toml": rule[f"{RULES}/r.toml"], "verus-" + "lint.toml": '[ast]\ntest_files = ["**/*_tests.rs"]\n'}
        for old, new in (("std/a/src/m_tests.rs", "tools/t/src/m_tests.rs"), ("std/a/benches/k.rs", "tools/t/benches/k.rs")):
            with self.subTest(old):
                text = BODY.replace("f", "k")
                self.assertEqual(self.lost({}, {**named, old: text}, {old: None, new: text}), (["r"], 0))
                self.assertEqual(self.lost({}, {**named, old: text}, {**MOVED, old: None, new: text}), ([], 2))

    def test_a_tests_folder_of_which_a_server_names_a_file(self):
        """tests/plans: tests/simulated-backend names one file of its tests/, which brings in no other. That one stays guarded, and the one beside it does not."""
        text = BODY.replace("f", "g")
        rule = {f"{RULES}/r.toml": '[ast.rules.r]\ninclude = ["std/**", "tests/w/src/**"]\n'}
        self.assertEqual(move_rights.BRINGS.search(move_rights.said_in("x.rs", (WS / "tests/plans/tests/support/device_table.rs").read_text())), None)  # the real one
        w = {**rule, "tests/w/Cargo.toml": crate("w"), "tests/w/src/lib.rs": "mod n;\n", "tests/w/src/n.rs": text, "tests/w/tests/support/one.rs": "pub fn one() {}\n",
             "std/b/src/lib.rs": '#[path = "../../../tests/w/tests/support/one.rs"]\nmod one;\n'}
        move = {"tests/w/src/n.rs": None, "tests/w/tests/support/n.rs": text}
        self.assertEqual(self.lost({}, w, move), ([], 1))
        for text in ("mod n;\n", 'include!("n.rs");\n', 'take!("n.rs");\n'):
            self.assertEqual(self.lost({"tests/w/tests/support/one.rs": text}, w, move), (["r"], 0))
        self.assertEqual(self.lost({"std/b/src/lib.rs": '#[path = "../../../tests/w/tests/support/n.rs"]\nmod n;\n'}, w, move), (["r"], 0))

    def test_a_right_that_the_new_place_gives_is_red(self):
        for key in ("allow", "home"):
            with self.subTest(key):
                self.assertEqual(self.lost({}, {f"{RULES}/r.toml": f'[ast.rules.r]\ninclude = ["std/**"]\n{key} = ["tools/t/**"]\n'}), ([f"r.{key}"], 1))
        said = {f"{RULES}/r.toml": '[ast.rules.r]\ninclude = ["std/**"]\ntest_callers = ["tools/t/**"]\n'}
        self.assertEqual(self.lost({}, said), ([], 1))  # control: its calls do not count as a server's, which is so
        self.assertEqual(self.lost({"std/b/Cargo.toml": crate("b", '[dependencies]\nt = { path = "../../tools/t" }\n')}, said), (["r", "r.test_callers"], 0))

    def test_the_lists_of_trust_follow_or_their_row_goes_out_by_name(self):
        inventory = f"{RULES}/tcb-inventory.toml"
        trusted = '[ast.rules.tcb-inventory]\ninclude = [{}]\n'.format
        sign = 'sign = [{}]\n'.format
        for f, name, form in ((inventory, "tcb-inventory", trusted), (ROOTS, f"{ROOTS}:sign", sign)):
            old, new, other = (f'"{"coral/" if f == ROOTS else ""}{x}"' for x in (OLD, NEW, "core/z.rs"))
            folder = old.replace("/m.rs", "")
            with self.subTest(name):
                was = {f: form(f"{old}, {other}")}
                self.assertEqual(self.lost({}, was), ([name], 1))  # planted: nobody looked at the list
                self.assertEqual(self.lost({f: form(f"{new}, {other}")}, was), ([], 1))  # it follows
                self.assertEqual(self.lost({f: form(other)}, was), ([], 1))  # its row goes out
                self.assertEqual(self.lost({f: form(f"{other}, {folder}")}, {f: form(f"{folder}, {old}")}), ([name], 1))  # planted: another row of the list read it too, and stands
        was = {GUARD: 'import re\nLOCK_PATHS = re.compile(r"^coral/(std/a/src/m|std/z)\\.rs")\n'}
        for head, want in (({}, [f"{GUARD}:LOCK_PATHS"]), ({GUARD: was[GUARD].replace("std/a/src/m|", "")}, [f"{GUARD}:LOCK_PATHS"]), ({GUARD: was[GUARD].replace("std/a/", "tools/t/")}, [])):
            with self.subTest(head=head):  # an expression has no rows: it follows
                self.assertEqual(self.lost(head, was), (want, 1))
