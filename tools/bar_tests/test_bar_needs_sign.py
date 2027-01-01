import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from bar_harness import HERE

import needs_sign

NS_TOOLS = ("needs_sign.py", "assumed_changes.py", "contract_items.py", "claim_reach.py", "claim_roots.toml", "trust_sign.py", "cap_delta.py")
ROW = "trust/assumptions/KF-x.md"
# Built, not written out: a literal tool path makes lint_controls.sh select this whole file for every release_build.py
# edit, though no test here runs that tool.


class BarNeedsSign:
    """What tools/needs_sign.py says of a change to its author: which signs it needs before it can land. The check does not ask it: the lander does, for each head."""

    PART_OF = "Bar"

    def ns_head(self, files: dict[str, str]) -> str:
        """Commit the NEEDS-SIGN tools (the base), then `files` (the change); returns the base sha."""
        for name in NS_TOOLS:
            shutil.copy(HERE / name, self.ws / "tools" / name)
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "needs_sign tools"], check=True)
        base = subprocess.run(self.git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        for rel, text in files.items():
            self.commit(rel, text)
        return base

    def says(self, base: str, body: str | None = None) -> str:
        env = {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "CORAL_PR_BODY", "GH_TOKEN", "GITHUB_EVENT_PATH")}
        got = subprocess.run([sys.executable, str(self.ws / "tools" / "needs_sign.py"), "--workspace", str(self.ws), "--base", base], env=env | ({"CORAL_PR_BODY": body} if body else {}),
                             stdin=subprocess.DEVNULL, capture_output=True, text=True)
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        return got.stdout

    def test_needs_sign_lists_rows_and_paths(self):
        base = self.ns_head({ROW: "| `KF-x` | f | a premise. |\n", "config/layers/x.toml": "# layer\n",
                             "alpha/src/lib.rs": "// edit\n"})
        block = self.says(base)
        self.assertIn("NEEDS-SIGN: 2 lead action(s)", block)  # the body line, and the record without which the lander does not arm
        self.assertIn("1. trust assumption coral/trust/assumptions/KF-x.md: class?", block)
        self.assertIn("trust assumptions KF-x: the Core lead signs `Core lead: KF-x <SAME|", block)
        self.assertIn("the body cannot be read (CORAL_PR is not set)", block)
        self.assertNotIn("alpha", block)

    def test_needs_sign_asks_nothing_for_a_page_of_the_guarantee(self):  # it is told behind the landing with its old and new lines
        base = self.ns_head({"docs/guarantee/05-what-is-claimed.md": "one line more\n"})
        out = self.says(base)
        self.assertIn("NEEDS-SIGN: none (no trust assumption", out)

    def test_needs_sign_a_row_of_the_trust_page_and_not_a_sentence_beside_it(self):  # else a changed row lands before its sign
        page = "docs/guarantee/50-trust.md"
        self.commit(page, "| Clause | Statement |\n| --- | --- |\n| **REF** | The authors' graph. |\n\nA sentence.\n")
        base = self.ns_head({page: "And another.\n"})
        out = self.says(base)
        self.assertIn("NEEDS-SIGN: none (no trust assumption", out)
        (self.ws / page).write_text((self.ws / page).read_text().replace("The authors' graph", "Another graph"))
        self.commit(page, "")
        out = self.says(base)
        self.assertIn("NEEDS-SIGN: 1 lead action(s)", out)
        self.assertIn("1. trust assumption **REF** of coral/docs/guarantee/50-trust.md: class?", out)
        self.assertEqual(list(self.answer(out)), ["trust assumption **REF** of coral/docs/guarantee/50-trust.md"])

    def answer(self, out):
        """What the block says for the lander: it counts only when the programs that made it are main's own, so their texts are named."""
        got = [json.loads(ln.split(": ", 1)[1]) for ln in out.splitlines() if ln.startswith("  ASSUMED-CHANGES: ")]
        self.assertEqual(len(got), 1, out)
        self.assertEqual(got[0]["by"], {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12] for f in ("assumed_changes.py", "claim_reach.py", "needs_sign.py")})
        return got[0]["changes"]

    def test_needs_sign_sees_the_signed_body_line(self):
        base = self.ns_head({ROW: "| `KF-x` | f | a premise. |\n"})
        out = self.says(base, "Body.\n\n`Core lead: KF-x NEW, signed at " + "a" * 40 + "`\n")
        self.assertIn("NEEDS-SIGN: 1 lead action(s)", out)  # the record alone is left
        self.assertIn("the body (the CI event's pull request body) has it; the gate checks its sha", out)

    def test_needs_sign_none_for_a_plain_change(self):
        base = self.ns_head({"alpha/src/lib.rs": "// edit\n"})
        out = self.says(base)
        self.assertIn("NEEDS-SIGN: none (no trust assumption", out)
        self.assertIn("the release claim, to copy into the pull request's body: no file the claim reads is changed", out)
        self.assertEqual(self.answer(out), {})


class NeedsSignBlock(unittest.TestCase):
    """tools/needs_sign.py on its own: the arm script's path lists, the body line."""

    def body(self, text):
        calls = []

        def read():
            calls.append(1)
            return text, "fixture"
        return read, calls

    def guarded(self, files):
        return [f for f in files if needs_sign.STRICT.search(f)]

    def test_path_lists(self):
        # The trusted base and the pages of the top-level claim, whose edit starts the lander's measure of trust; routine Core, boot, lint and layer edits
        # (internal proofs, refactors, deletions) do not.
        strict = self.guarded([
            "coral/trust/assumptions/a.md", "coral/support/sha256/src/lib.rs", "coral/docs/guarantee/50-trust.md",
            "coral/docs/guarantee/05-what-is-claimed.md", "coral/release/RELEASE_ALLOWLIST.toml",
            "coral/core/spec/src/a.rs", "coral/core/runtime/Cargo.toml", "coral/engines/clean/boot/src/certified/x.rs",
            "coral/config/lint-rules/r.toml", "coral/tools/lint.sh", "coral/config/layers/l.toml", "coral/tools/release_claim.py",
            "coral/tools/bar.sh", "coral/engines/clean/boot/src/program.rs", "coral/docs/guarantee/05-open.d/a.md",
            "coral/tools/offline/kernel-verifiers/schema/contracts.json"])
        self.assertEqual(strict, ["coral/trust/assumptions/a.md", "coral/support/sha256/src/lib.rs",
                                  "coral/docs/guarantee/50-trust.md", "coral/docs/guarantee/05-what-is-claimed.md",
                                  "coral/release/RELEASE_ALLOWLIST.toml"])
        self.assertEqual(needs_sign.STRICT.pattern, needs_sign.BOUNDARY.pattern)
        # The page that explains the rows asks as they do, and so does a page of the claim at the place that a branch from before its move has it.
        rows = ["coral/trust/README.md", "coral/docs/guarantee.d/50-trust.md"]
        self.assertEqual(self.guarded([*rows, "coral/trusted/a.md", "coral/std/trust/a.md"]), rows)
        # Trusted code asks where it stands; a place that only looks like one does not.
        moved = ["coral/runtime/submission/src/tokens.rs", "coral/runtime/submission/Cargo.toml", "coral/support/real-axioms/src/lib.rs"]
        self.assertEqual(self.guarded([*moved, "coral/core/submitted/src/lib.rs", "coral/plan/ir/src/lib.rs", "coral/std/runtime/submission/src/lib.rs"]), moved)

    def test_every_page_of_the_claim_and_of_the_trust_base_is_guarded(self):
        """Sections 05 and 50 of the guarantee are several files by subject. Each of them asks for a lead, also one that a later cut adds; the other sections do not."""
        root = Path(__file__).resolve().parents[3]
        pages = sorted(str(p.relative_to(root)) for p in (root / "coral/docs/guarantee").glob("*.md"))
        ours = [p for p in pages if p.rsplit("/", 1)[-1][:2] in ("05", "50")]
        self.assertGreater(len([p for p in ours if "/05" in p]), 1)
        self.assertGreater(len([p for p in ours if "/50" in p]), 1)
        self.assertEqual(self.guarded(pages), ours)
        self.assertEqual(self.guarded(["coral/docs/guarantee/05k-new.md", "coral/docs/guarantee/50f-new.md", "coral/docs/guarantee/51-new.md", "coral/docs/05-new.md"]),
                         ["coral/docs/guarantee/05k-new.md", "coral/docs/guarantee/50f-new.md"])

    # Where the vendors' bindings and what they share go. The two folders that hold the startup calls of simt's vendor.rs then are the backends'.
    HOMES = ("coral/std/drivers/ffi/", "coral/std/drivers/hip/", "coral/std/drivers/cuda/")

    def test_a_drivers_file_is_guarded(self):
        """Every file of the three crates asks for the Core lead, and each list of this guard that knows paths has some of them."""
        root = Path(__file__).resolve().parents[3]
        files = [str(p.relative_to(root)) for home in self.HOMES for p in (root / home).rglob("*") if p.is_file()]
        for name in ("STRICT", "BOUNDARY"):
            self.assertEqual([f for f in files if not getattr(needs_sign, name).search(f)], [], name)
        for home in self.HOMES:
            for name in ("PREMISE_PATHS", "REPLAY_PATHS"):
                self.assertTrue(any(getattr(needs_sign, name).search(f) for f in files if f.startswith(home)), f"{name} in {home}")
        self.assertTrue(any(needs_sign.LOCK_PATHS.search(f) for f in files))
        # Another vendor's files, which nobody has named: its driver, its startup calls and its list of runtime files. The shared crates go by their own lines.
        for f, asked in (("coral/std/backends/hip/src/open.rs", True), ("coral/std/backends/third/src/vendor.rs", True), ("coral/std/drivers/third/src/any.rs", True),
                         ("coral/std/kernels/card/kernels/third/closure-files", True), ("coral/std/drivers/third/src/peer.rs", False), ("coral/std/drivers/third/src/peer.rs/any.rs", True), ("coral/std/drivers/third/src/any_tests.rs", False), ("coral/tests/simulated-backend/src/lib.rs", False), ("coral/std/backends/gpu/src/backend.rs", False), ("coral/std/backends/gpu-init/src/lib.rs", False),
                         ("coral/tests/simulated-driver/src/lib.rs", False), ("coral/std/drivers/ffi/src/node.rs", False)):
            self.assertEqual(bool(needs_sign.REPLAY_PATHS.search(f)), asked, f)
            self.assertTrue(not asked or needs_sign.PREMISE_PATHS.search(f), f)

    def test_nothing_asked_reads_no_body(self):
        read, calls = self.body("x")
        self.assertEqual(needs_sign.block([], read)[0][:16], "NEEDS-SIGN: none")
        self.assertEqual(calls, [])

    def test_the_body_line_is_checked_by_shape(self):
        sha = "b" * 40
        read, calls = self.body(f"Core lead: a SAME, b NEW, signed at {sha}\n")
        out = needs_sign.block(["a", "b"], read)
        self.assertTrue(out[0].startswith("NEEDS-SIGN: every body line is present"), out)
        self.assertEqual(calls, [1])
        for bad in (f"Core lead: a SAME, signed at {sha}\n",  # wrong rows
                    f"Core lead: a b SAME, signed at {sha}\nCore lead: a SAME, signed at {sha}\n"):  # two lines
            out = needs_sign.block(["a", "b"], self.body(bad)[0])
            self.assertTrue(out[0].startswith("NEEDS-SIGN: 1 lead action(s)"), (bad, out))
            self.assertIn("missing from the body", out[1])

    def test_unreadable_body_is_said(self):
        out = needs_sign.block(["a"], lambda: (None, "CORAL_PR is not set"))
        self.assertIn("the body cannot be read (CORAL_PR is not set)", out[1])

    def test_long_lists_are_counted(self):
        out = needs_sign.block([f"KF-{i}" for i in range(11)], self.body("")[0])
        self.assertIn("KF-7 and 3 more:", out[1])

class NeedsSignInTime(unittest.TestCase):
    """The bar gives the tool 60 s. A change of the guard measures the claim twice: one after the other that can pass the limit, so the two run side by side."""

    def test_the_two_measurements_run_side_by_side(self):
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        both = threading.Barrier(2, timeout=10)  # broken, and so an error, when one waits for the other to end
        with mock.patch.multiple(needs_sign, measure=lambda *a: both.wait() * 0 or ({}, [], "read"), unread_by_main=lambda *a: both.wait() and None, changed_files=lambda *a: [], assumed=lambda *a: None, held_of=lambda run: {}), \
             mock.patch.multiple(needs_sign.trust_sign, change_base=lambda *a: "B", touched_assumptions=lambda *a: []), \
             mock.patch.object(needs_sign.claim_reach, "view", lambda at, *revs: contextlib.nullcontext((at, revs))), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(needs_sign.main(["--workspace", ".", "--base", "B"]), 0)
        self.assertTrue(out.getvalue().startswith("NEEDS-SIGN: none"), out.getvalue())

    def test_a_tool_that_is_stopped_says_why(self):
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]); import needs_sign as n; n.trust_sign.change_base = lambda *a: (print('up', file=sys.stderr, flush=True), time.sleep(60))\n"
                "n.main(['--workspace', 'W', '--base', 'B'])")
        with subprocess.Popen([sys.executable, "-c", code, str(HERE)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
            self.assertEqual(p.stderr.readline(), "up\n")
            p.terminate()
            out = p.communicate(timeout=20)[0]
        self.assertEqual(p.returncode, 2)
        self.assertRegex(out, r"^NEEDS-SIGN: unknown \(no answer within the bar's time limit.*needs_sign\.py --workspace W --base B\n$")


class PremiseAsk(unittest.TestCase):
    """The open-premise ask (needs_sign.premise_changes): what the release claim assumes changes only
    under the Core lead's sign. Each case is one edit of a small theorem tree."""
    THEOREM = "std/claim/src/theorem/deploy_closure.rs"
    OTHER = "std/claim/tests/other.rs"
    EMIT = "std/session/src/emit.rs"
    SPEC = "core/spec/src/ops.rs"
    E2E = "std/claim/src/e2e.rs"
    RELEASE = "core/runtime/served-ok/src/release.rs"
    ROOTS = "tools/claim_roots.toml"
    BASE = {
        THEOREM: """verus! {
/// What the claim assumes.
pub open spec fn deploy_open(m: M) -> bool {
    &&& open_a(m)
    &&& real::open_b::<N>(m, m.b)
    &&& outside_facts()
    &&& coral_clean_session::emit::sampler_picks(m)
    &&& children(m)
}
spec fn children(m: M) -> bool { &&& child_c(m) &&& child_d(m) }
spec fn child_c(m: M) -> bool { both(m) ==> m.c }
spec fn child_d(m: M) -> bool { m.d }
spec fn both(m: M) -> bool { &&& left(m) &&& right(m) }
spec fn left(m: M) -> bool { m.l }
spec fn right(m: M) -> bool { m.r }
#[cfg(all(feature = "mutant", coral_mut = "mut-x"))]
spec fn open_a(m: M) -> bool { true }
#[cfg(not(all(feature = "mutant", coral_mut = "mut-x")))]
spec fn open_a(m: M) -> bool {
    forall|q: nat| q < m.world ==> #[trigger] shape(m, q) // each rank
}
spec fn open_b(m: M, b: B) -> bool { b.ok }
spec fn shape(m: M, q: nat) -> bool { m.at(q) == 1 }
spec fn unread(m: M) -> bool { m.x }
proof fn lemma_shape(m: M) ensures shape(m, 0) ==> m.at(0) == 1, { }
}
""",
        "std/claim/Cargo.toml": '[package]\nname = "coral-clean-serve"\n[dependencies]\ncoral-clean-session = "0"\n',
        "std/session/Cargo.toml": '[package]\nname = "coral-clean-session"\n[dependencies]\ncoral-spec = "0"\n',
        "core/spec/Cargo.toml": '[package]\nname = "coral-spec"\n',
        "core/runtime/served-ok/Cargo.toml": '[package]\nname = "coral-runtime-served-ok"\n[dependencies]\ncoral-spec = "0"\n',
        ROOTS: """premises = ["coral_clean_serve::theorem::deploy_closure::deploy_open"]
# What it concludes
conclusions = ["coral_runtime_served_ok::release::release_claim"]
contracts = ["coral_clean_serve::e2e::compose_served"]
ends = []
outside = ["Ok", "Result", "outside_facts"]
sign = [
    "coral/std/claim/src/theorem",
    "coral/core/spec/",
]
""",
        # `picks` is imported under another name, `rate` is reached by a re-export, and `ok` by a method: each premise
        # reads core/spec only through another crate.
        EMIT: """// The sampler.
use coral_spec::{ops::picks as picked, rate};
pub open spec fn sampler_picks(m: M) -> bool { picked(m) && rate(m) == 1 && m.cfg().ok() }
pub open spec fn picks(m: M) -> bool { m.other }
proof fn lemma_p() { }
""",
        "core/spec/src/lib.rs": "pub mod ops;\npub use ops::rate;\n",
        SPEC: """pub open spec fn picks(m: M) -> bool { m.picks && hold(m).level() == 5 && m.n > LOW && at(m).mode is A && forall|f: spec_fn(u8) -> u8, g: fn(u8) -> u8| f(1) == 1 }
spec fn at(m: M) -> World { m.w }
pub open spec fn rate(m: M) -> nat { 1 }
pub open spec fn unread(m: M) -> nat { 2 }
pub const LOW: u8 = 1;
pub const HIGH: u8 = 9;
pub const fn size(f: fn(u8) -> u8) -> u8 { 4 }
pub ghost struct World {
    pub mode: Mode, // which
}
pub enum Mode { A, B }
impl<T: Q> Cfg<T> {
    pub open spec fn ok(self) -> bool { self.a > 0 }
}
pub struct Held { pub b: u8 }
impl Held {
    pub open spec fn level(self) -> nat { 5 }
}
pub struct Apart { pub c: u8 }
impl Apart {
    pub open spec fn level(self) -> nat { 6 }
}
pub struct Third { pub d: u8 }
impl Leveled for Third {
    open spec fn level(self) -> nat { self.low() }
}
impl Third {
    pub open spec fn low(self) -> nat { 7 }
}
pub open spec fn hold(m: M) -> Held { m.h }
pub open spec fn served(s: S) -> bool { s.log == s.want }
""",
        E2E: """use coral_spec::ops::served;
pub fn compose_served(x: X) -> (r: Result<S, E>)
    requires
        x.fits(),
    ensures
        r matches Ok(s) ==> {
            &&& served(s)
        },
{
    build(x)
}
""",
        RELEASE: "pub open spec fn release_claim(s: V) -> bool { coral_spec::ops::served(s.log()) }\n",
        OTHER: "// a test\n#[test]\nfn one() {}\n",
    }

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="needs-sign-premise."))
        self.addCleanup(setattr, needs_sign, "ROOTS", needs_sign.ROOTS)
        needs_sign.ROOTS = tomllib.loads(self.BASE[self.ROOTS])
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        (self.d / "coral").mkdir()
        (self.d / "coral/Cargo.toml").write_text("[workspace]\n")  # with the list of roots, by which a workspace is known
        self.base = self.commit(self.BASE)

    def commit(self, files):
        for rel, text in files.items():
            (self.d / "coral" / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.d / "coral" / rel).write_text(text)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "c", "--allow-empty"], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def asked(self, *edits):
        """The premises asked for when each (file, from, to) is applied to BASE."""
        files = dict(self.BASE)
        for rel, a, b in edits:
            self.assertIn(a, files[rel], "the edit changes nothing")
            files[rel] = files[rel].replace(a, b, 1)
        return needs_sign.claim_changes(self.d, self.base, self.commit(files))[0]

    ROW_A = '    Premise { name: "open_a", digest: "aaaa" },\n'

    def report(self, *edits):
        """(asks, listed) of the change that applies each (file, from, to) to BASE."""
        self.asked(*edits)
        return needs_sign.claim_changes(self.d, self.base, "HEAD")

    def test_a_definition_in_another_crate_is_followed(self):
        """The premise reads core/spec only through session: by a renamed import, a re-export and a method."""
        for a, b, key in (("{ m.picks &&", "{ true &&", "ops::picks"), ("nat { 1 }", "nat { 3 }", "ops::rate"), ("self.a > 0", "true", "ops::Cfg::ok")):
            self.assertEqual(set(self.asked((self.SPEC, a, b))), {"coral_spec::" + key})

    def test_a_const_a_struct_and_an_enum_are_followed(self):
        for a, b, key in (("u8 = 1", "u8 = 2", "LOW"), ("pub mode: Mode,", "pub mode: Mode, pub x: u8,", "World"), ("A, B }", "A, B, C }", "Mode")):
            self.assertEqual(set(self.asked((self.SPEC, a, b))), {"coral_spec::ops::" + key})
        for a, b in (("u8 = 9", "u8 = 8"), ("// which", "// the mode"), ("{ 4 }", "{ 5 }")):  # controls: a const nothing reads, a comment, a `const fn`
            self.assertEqual(self.asked((self.SPEC, a, b)), {})

    def test_a_change_outside_the_signed_places_is_listed_only(self):
        key = "coral_clean_session::emit::sampler_picks"
        self.assertEqual(self.report((self.EMIT, "== 1", "== 2")), ({}, [key]))
        got = self.cli(self.base, "HEAD")
        self.assertEqual((got.returncode, json.loads(got.stdout), got.stderr.splitlines()[1:]), (0, {}, []))
        self.assertIn(": 0 ask for a sign, 1 more changed and ask for none", got.stderr)
        got = self.cli(self.base, "HEAD", "--all")
        self.assertEqual((json.loads(got.stdout), got.stderr.splitlines()[1:]), ({}, ["  NOT THESE 1: they changed, ask for no sign and want no class:", f"       (not asked) {key}"]))

    def test_planted_one_list_is_printed_and_it_is_the_one_that_asks(self):
        """Where the names that ask stand in one line between digests and others below each other, a reader takes the others."""
        asks, other = "coral_spec::ops::picks", "coral_clean_session::emit::sampler_picks"
        self.assertEqual([*self.asked((self.SPEC, "{ m.picks &&", "{ true &&"), (self.EMIT, "== 1", "== 2"))], [asks])
        want = ["  THESE 1 ASK FOR A SIGN. The reader's PASS classes each by its name, SAME, STRONGER, WEAKER or NEW:", f"  1. {asks}: class?"]
        got = self.cli(self.base, "HEAD")
        self.assertEqual(([*json.loads(got.stdout)], got.stderr.splitlines()[1:]), ([asks], want))
        self.assertNotIn(other, got.stdout + got.stderr)
        self.assertEqual(self.cli(self.base, "HEAD", "--all").stderr.splitlines()[1:], [*want, "  NOT THESE 1: they changed, ask for no sign and want no class:", f"       (not asked) {other}"])

    def test_the_bar_s_report_has_the_same_list(self):
        asks, other = "coral_spec::ops::picks", "coral_runtime_served_ok::release::release_claim"  # an assumption reads the one; what the claim concludes waits for no sign
        self.report((self.SPEC, "{ m.picks &&", "{ true &&"), (self.RELEASE, "coral_spec::ops::served(s.log())", "true"))
        for more, told in (([], 0), (["--all"], 1)):
            got = subprocess.run([sys.executable, str(HERE / "needs_sign.py"), "--workspace", str(self.d / "coral"), "--base", self.base, *more], env={**os.environ, "CORAL_PR_BODY": "x"},
                                 capture_output=True, text=True).stdout
            self.assertRegex(got, rf"(?m)^  open premises, 1: .*\n  THESE 1 ASK FOR A SIGN\. .*\n  1\. {asks}: class\?$")
            self.assertEqual(got.count(other), told, got)

    def test_each_name_that_asks_is_printed_whatever_their_number(self):
        got = needs_sign.asking([f"a::n{i}" for i in range(25)], ["b"], False)
        self.assertEqual((len(got), got[-1]), (26, "  25. a::n24: class?"))
        self.assertEqual(needs_sign.asking([], ["b"], False), [])
        self.assertFalse([x for x in got if x.startswith("    ")])  # the lander reads such a line as the tool's words to the signer

    def test_control_what_no_root_reads_asks_nothing(self):
        # Another crate's fn of the same short name, a fn nothing reads, a proof, a comment.
        for f, a, b in ((self.EMIT, "m.other", "true"), (self.SPEC, "nat { 2 }", "nat { 4 }"), (self.EMIT, "lemma_p() { }", "lemma_p() { assert(true); }"),
                        (self.SPEC, "pub open spec fn picks", "/// Doc.\npub open spec fn picks"), (self.E2E, "build(x)", "build(x.y)")):
            self.assertEqual(self.report((f, a, b)), ({}, []), b)

    def test_the_conclusion_asks(self):
        self.assertEqual(set(self.asked((self.SPEC, "s.log == s.want", "true"))), {"coral_spec::ops::served"})
        self.assertEqual(set(self.asked((self.E2E, "&&& served(s)", "&&& true"))), {"coral_clean_serve::e2e::compose_served"})
        self.assertEqual(set(self.asked((self.E2E, "x.fits(),", "x.fits(), x.small(),"))), {"coral_clean_serve::e2e::compose_served"})
        self.assertEqual(set(self.asked((self.RELEASE, "coral_spec::ops::served(s.log())", "true"))), {"coral_runtime_served_ok::release::release_claim"})
        root = '"coral_clean_serve::e2e::compose_served"'  # renamed: its line in the list names the new one, and Core is asked
        self.assertEqual(set(self.asked((self.E2E, "fn compose_served", "fn compose_all"), (self.ROOTS, root, root.replace("served", "all")))),
                         {"coral_clean_serve::e2e::compose_served", "coral_clean_serve::e2e::compose_all", needs_sign.ROOTS_FILE})

    def test_a_moved_definition_asks_nothing(self):
        rate = "pub open spec fn rate(m: M) -> nat { 1 }\n"
        lib = ("core/spec/src/lib.rs", "pub use ops::rate;\n", rate)
        self.assertEqual(self.asked((self.SPEC, rate, ""), lib), {})
        self.assertEqual(set(self.asked((self.SPEC, rate, ""), (*lib[:2], rate.replace("1", "3")))), {"coral_spec::rate"})  # control

    def test_a_crate_that_leaves_the_signed_places_asks(self):
        """core/spec moves whole: its definitions keep their paths. To a place that is not signed each asks, as its next edit would ask nobody. Control: to one that is."""
        wide = {**self.BASE, self.ROOTS: self.BASE[self.ROOTS].replace("coral/core/spec/", "coral/core/")}
        needs_sign.ROOTS = tomllib.loads(wide[self.ROOTS])
        for place, asks in (("std/words/", True), ("core/words/", False)):
            with self.subTest(place):
                base = self.commit(wide)
                for f in wide:
                    if f.startswith("core/spec/"):
                        (self.d / "coral" / f).unlink()
                new = {f.replace("core/spec/", place) for f in wide if f.startswith("core/spec/")}
                got = needs_sign.claim_changes(self.d, base, self.commit({f.replace("core/spec/", place): t for f, t in wide.items()}))[0]
                self.assertEqual({"coral_spec::ops::served", "coral_spec::ops::rate", "coral_spec::ops::World"} <= set(got), asks, got)
                if not asks:  # its two manifests, no definition
                    self.assertEqual(set(got), {"coral/core/spec/Cargo.toml", "coral/core/words/Cargo.toml"})
                for f in new:
                    (self.d / "coral" / f).unlink()

    def test_what_a_new_file_says_of_the_build_asks(self):
        """A crate that moves makes a new lib.rs, and a condition there gave the proofs one module and the server another. Controls: the plain lines, what only
        tests have, and a condition that moved with its line."""
        ops, lib, wide = "core/words/src/ops.rs", "core/words/src/lib.rs", '#[cfg(feature = "wide")]\n'
        base = {**self.BASE, self.ROOTS: self.BASE[self.ROOTS].replace("coral/core/spec/", "coral/core/"), "core/spec/src/lib.rs": wide + "pub mod far;\n" + self.BASE["core/spec/src/lib.rs"],
                "core/spec/src/far.rs": "pub fn far() {}\n"}
        moved = {f.replace("core/spec/", "core/words/"): t for f, t in base.items()}
        needs_sign.ROOTS = tomllib.loads(base[self.ROOTS])
        at = self.commit(base)
        text, other = moved[lib], {"core/words/src/other.rs": moved[ops]}
        cases = (("nothing more", {}, None), ("a module of the tests", {lib: text + '#[cfg(test)]\n#[path = "ops_tests.rs"]\nmod t;\n', "core/words/src/ops_tests.rs": "fn t() {}\n"}, None),
                 ("a condition on a module", {lib: text.replace("pub mod ops", wide + "pub mod ops")}, lib),
                 ("a condition on a use", {ops: wide + "use crate::far::far;\n" + moved[ops]}, ops), ("a condition on the whole file", {ops: "#![cfg(feature = \"wide\")]\n" + moved[ops]}, ops),
                 ("one that sets a condition", {ops: "#![cfg_attr(feature = \"wide\", cfg(any()))]\n" + moved[ops]}, ops), ("a setting of the tests alone", {ops: "#![cfg_attr(test, recursion_limit = \"256\")]\n" + moved[ops]}, None),
                 *((f"beside a lint: {x}", {ops: f'#![cfg_attr(feature = "wide", {x})]\n' + moved[ops]}, ops) for x in ("allow(unused), cfg(any())", "cfg(any()), allow(unused)")),
                 ("behind a lint on the line of its module", {lib: text.replace("pub mod ops", "#[allow(unused)] " + wide.replace("\n", " ") + "pub mod ops")}, lib),
                 ("the guard against a planted fault", {lib: '#[cfg(not(coral_mutant_check))]\n#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n::core::compile_error!("x");\n' + text}, None),
                 ("a condition on the line of its module", {lib: text.replace("pub mod ops", wide.replace("\n", " ") + "pub mod ops")}, lib),
                 ("two modules of one name", {lib: text.replace("pub mod ops;", "#[cfg(verus_keep_ghost)]\npub mod ops;\n#[cfg(not(verus_keep_ghost))]\npub use other as ops;\npub mod other;"), **other}, lib))
        for what, edit, asks in cases:
            with self.subTest(what):
                shutil.rmtree(self.d / "coral/core")
                got, _, why = needs_sign.measure(self.d, at, self.commit({**moved, **edit}))
                self.assertEqual({f for f in got if f.endswith(".rs")}, {f"coral/{asks}"} if asks else set(), got)
                self.assertEqual("not understood" in why, bool(asks), why)
        shutil.rmtree(self.d / "coral/core")
        with self.subTest("a file that was there"):
            old = self.commit(moved)
            for says, asks in (("#[cfg(verus_keep_ghost)]\npub mod ops;", True), ("#[cfg(not(verus_keep_ghost))]\npub mod ops;", True), ("#![cfg(feature = \"wide\")]\npub mod ops;", True), ("#[cfg_attr(feature = \"wide\", path = \"far.rs\", allow(unused))]\npub mod ops;", True),
                               *((f"#[cfg_attr(not(verus_keep_ghost), {x})]\npub mod ops;", False) for x in ("allow(unused)", "allow(a), expect(b)", 'allow(a, reason = "(b, cfg(c")')),
                               ('#[cfg(test)]\n#[path = "ops_tests.rs"]\nmod t;\npub mod ops;', False)):
                got = needs_sign.claim_changes(self.d, old, self.commit({**moved, lib: text.replace("pub mod ops;", says)}))[0]
                self.assertEqual(set(got), {f"coral/{lib}"} if asks else set(), says)

    def test_a_dropped_root_asks_and_is_still_measured(self):
        root = '"coral_runtime_served_ok::release::release_claim"'
        self.assertEqual(set(self.asked((self.ROOTS, root, ""))), {needs_sign.ROOTS_FILE})
        self.assertEqual(set(self.asked((self.ROOTS, '    "coral/core/spec/",\n', ""), (self.SPEC, "s.log == s.want", "true"))),
                         {needs_sign.ROOTS_FILE, "coral_spec::ops::served"})  # the base's list still holds: the edit asks too
        self.assertEqual(self.asked((self.ROOTS, "# What it concludes", "# The conclusion")), {})  # control

    def test_a_calls_every_definition_when_the_text_gives_no_owner(self):
        """Never unresolved: a method call reads each spec fn of its name."""
        t = needs_sign.claim_reach.Tree(self.d, self.base)
        self.assertIn("coral_spec::ops::Cfg::ok", t.reach(["coral_clean_session::emit::sampler_picks"]))
        self.assertIn("ok", t.loose)

    def test_a_method_of_a_type_the_claim_never_names_asks_nothing(self):
        """A method that only shares its name with one the claim calls. `hold` gives a Held, so its `level` is read; nothing gives an Apart."""
        self.assertEqual(self.report((self.SPEC, "nat { 6 }", "nat { 8 }")), ({}, []))
        self.assertEqual(set(self.asked((self.SPEC, "nat { 5 }", "nat { 8 }"))), {"coral_spec::ops::Held::level"})
        # A trait's method is read whatever the type: generic code calls it on a type it does not name. So its type is
        # read, and that type's own methods.
        self.assertEqual(set(self.asked((self.SPEC, "nat { 7 }", "nat { 9 }"))), {"coral_spec::ops::Third::low"})

    def test_the_paths_the_lander_measures(self):
        for path, read in (("std/drivers/cuda/src/lib.rs", 1), ("support/sha256/src/a/b.rs", 1), (self.ROOTS, 1), (self.SPEC, 1),
                           ("core/spec/premises/a.toml", 1), ("core/spec/premises.d/a.toml", 1), ("core/spec/premises/README.md", 0), ("std/drivers/cuda/tests/a.rs", 0), ("std/drivers/cuda/README.md", 0), (self.OTHER, 0)):
            self.assertEqual(bool(needs_sign.PREMISE_PATHS.search("coral/" + path)), bool(read), path)

    def test_this_tree_is_read_whole(self):
        """The real list and tree: nothing is unread, and every premise is reached. The facts of
        open_serving too: only the session's lemma over theorem_e2e asks them."""
        root = HERE.parent.parent
        roots = tomllib.loads((HERE / "claim_roots.toml").read_text())
        t = needs_sign.claim_reach.Tree(root, "HEAD")
        t.outside = set(roots["outside"])
        for key in roots["contracts"]:
            self.assertTrue(t.add_contract(key), key)
        shown = t.shown()  # each root's own fns, and those of the session that every root fills in
        self.assertLessEqual({f"coral_{x}::open" for x in ("shared_mi210", "shared_h100", "qwen36_h100_fp8_session", "deepseek4_h100_session")}, set(shown))
        for x in ("LmSession::open", "LmSession::running", "LmRunningSession::claim_for_stream", "LmRunningSession::deliver_completed_tokens", "LmRunningSession::deliver_tokens", "LmStream::try_next", "LmSeen::lemma_of"):
            self.assertIn(f"coral_runtime_root_session::{x}", shown)
        for key in shown:
            self.assertTrue(t.add_contract(key), key)
        end, = roots["ends"]
        above = t.above(end)
        # Found another way: each file that names the theorem and is not the one that states it has a root.
        users = {f for f, text in t.text.values() if end.rsplit("::", 1)[-1] + "::<" in text and f != t.file[end]}
        for key in above:
            self.assertTrue(t.add_contract(key), key)
        self.assertGreater(len(users), 0)
        self.assertEqual(users - {t.file[k] for k in above}, set())
        rows = {k for keys in t.row_premises().values() for k in keys}
        self.assertEqual(len(rows), 12)  # the claim's conditions: ran_physical's nine and device_ok; and item isolation's two, which the claim does not ask and theorem_release_items_isolated does
        self.assertEqual([r for r, keys in t.row_premises().items() if not keys], [])
        reached = t.reach([*roots["conclusions"], *roots["contracts"], *shown, *above, *rows])
        self.assertEqual({n: min(by) for n, by in t.unknown.items()}, {})
        for name in ("open_serving", "open_physical", "session_runs", "accepted"):  # definitions that only that lemma reaches
            self.assertEqual([k for k in t.by_name[name] if "::session::" in k and k not in reached], [])
        for file in {t.file[k] for k in reached}:
            self.assertRegex(file, needs_sign.PREMISE_PATHS)
        # What a server says of itself: each contract that stands where a client or an operator meets it, and what its words mean.
        for name in ("opened::open", "RunningSession::deliver_completed_tokens", "RunningSession::deliver_tokens", "RunningSession::claim_for_stream",
                     "checked_execution::CheckedExecution::open", "SubmissionSender::ask", "Stream::read"):
            self.assertTrue([k for k in roots["contracts"] if k.endswith("::" + name)], name)
        for name in ("convert::reads_as", "StepOutput::view", "convert::request_of", "declared::all_declared", "device_assumptions::contracts_declared", "start::proposed",
                     "RunningSession::client_read_sent_chunks", "RequestStream::items", "RequestStream::stream", "RequestStream::try_next", "stream::Stream::items", "pins::H100", "step_rule::rule_checked",
                     "request_dependencies_and_leaves_valid", "serving::session::goes_on", "table_admitted", "rule_place", "rule_request", "cut::cut_ok", "block_outputs_cut_ok", "output_tokens_in_order", "field_val", "placed::placed", "declared::instance_of", "KernelDeclarations::declared", "answer::token_items", "answer::token_explained", "answer::block_items", "answer::block_explained", "pinned::set_pinned", "CheckpointFile::bytes", "OpenedParts::right", "model_wire::same_model", "files::kernels_pinned", "files::picks_pinned",
                     "SimtCore::holds_code", "ServedTarget::holds", "HostSide::ran", "execution::host::holds_at", "output_kept", "operator_graph_matches", "law::operator_semantics_of", "library::env_of", "library::decode_spec_ok", "op::Cons::rel_at", "op::attr_words", "copy::copy_in",
                     "spec_decode_sha256", "json::read_str", "op::acceptable", "Attend::exact", "Attend::class", "ExpertChoice::decides"):
            found = [k for k in reached if k.endswith("::" + name)]
            self.assertTrue(found and all(t.file[k].startswith(tuple(roots["sign"])) for k in found), name)
        # Each call that can change a session is listed: that it keeps the session whole is what the promises rest on. Those of the crate alone too: a client reaches them by a trait.
        unlisted = {"wake_on": "keeps a sleeping client's number; nothing that it promises speaks of words", "lose_the_state": "of a test build alone"}
        for crate, file in (("coral_runtime_serving", f"runtime/serving/src/{f}.rs") for f in ("running", "running/batch_session", "running/marks", "running/passes", "session")):
            calls = set(re.findall(r"\n    pub(?:\(crate\))? fn (\w+)(?:<[^(]*>)?\(\s*&mut self", (root / "coral" / file).read_text()))
            self.assertIn({"session": "opened_with", "batch_session": "submit_batched_requests", "marks": "cache_full_pages", "passes": "propose"}.get(file.rsplit("/", 1)[-1][:-3], "wait_for"), calls)
            self.assertEqual(calls - {k.rsplit("::", 1)[-1] for k in roots["contracts"] if k.startswith(crate + "::")} - set(unlisted), set())

    # The claim's end and the session over it, as in session.rs, serves.rs and producer.rs: only lemma_serves asks open_serving.
    SESSION = {
        "std/engine/Cargo.toml": '[package]\nname = "coral-runtime-execution"\n',
        "std/engine/src/lib.rs": "pub mod session;\n",
        "std/engine/src/session.rs": """verus! {
pub open spec fn safe(r: R) -> bool { r.safe }
spec fn ready(r: R) -> bool { r.ready }
pub proof fn theorem_end(r: R)
    ensures
        ready(r) ==> safe(r),
{
}
}
""",
        "std/engine/src/session/serves.rs": """use super::theorem_end as the_end;
use crate::session::producer::open_serving;
verus! {
pub proof fn lemma_serves(r: R)
    requires
        open_serving(r),
    ensures
        safe(r),
{
    the_end(r);
}
proof fn lemma_top(r: R)
    requires
        top_ok(r),
        open_serving(r),
{
    lemma_serves(r);
}
spec fn top_ok(r: R) -> bool { r.top }
proof fn lemma_apart(r: R)
    requires
        apart(r),
{
}
spec fn apart(r: R) -> bool { r.apart }
}
""",
        "std/engine/src/session/producer.rs": """verus! {
pub open spec fn open_serving(r: R) -> bool {
    // The names.
    &&& names_upto(r)
    &&& pages(r)
}
pub closed spec fn names_upto(r: R) -> bool { r.names }
pub closed spec fn pages(r: R) -> bool { deep(r) }
spec fn deep(r: R) -> bool { r.deep }
proof fn lemma_pages(r: R) requires pages(r) { }
}
""",
        "std/engine/src/names.rs": "verus! {\npub open spec fn lens(r: R) -> bool { r.lens }\n}\n",
        ROOTS: """premises = []
conclusions = []
contracts = ["coral_runtime_execution::session::theorem_end"]
ends = ["coral_runtime_execution::session::theorem_end"]
outside = []
sign = ["coral/std/engine/src/session"]
""",
    }
    PRODUCER, SERVES = "std/engine/src/session/producer.rs", "std/engine/src/session/serves.rs"

    def session(self):
        """A second BASE: SESSION alone."""
        self.BASE = self.SESSION
        needs_sign.ROOTS = tomllib.loads(self.SESSION[self.ROOTS])
        shutil.rmtree(self.d / "coral")
        self.base = self.commit(self.SESSION)

    def test_what_a_lemma_over_the_end_asks_is_asked(self):
        """The lemma uses the theorem under another name, and the lemma over it another file's predicate."""
        self.session()
        at = "coral_runtime_execution::session::"
        serving = at + "producer::open_serving"
        new = "    &&& recorded(r)\n    &&& in_place(r)\n"
        five = (self.PRODUCER, "spec fn deep", "spec fn recorded(r: R) -> bool { r.a }\nspec fn in_place(r: R) -> bool { r.b }\nspec fn deep")
        # In small: a fact goes, others come in.
        self.assertEqual(set(self.asked((self.PRODUCER, "    &&& names_upto(r)\n", new), five)),
                         {serving, at + "producer::recorded", at + "producer::in_place"})
        self.assertEqual(set(self.asked((self.PRODUCER, "    &&& pages(r)\n", "    &&& pages(r)\n    &&& deep(r)\n"))), {serving})  # one conjunct
        self.assertEqual(set(self.asked((self.PRODUCER, "    &&& pages(r)\n", ""))), {serving})  # one out
        self.assertEqual(set(self.asked((self.PRODUCER, "r.deep", "true"))), {at + "producer::deep"})  # of a closed predicate's own
        self.assertEqual(set(self.asked((self.SERVES, "        open_serving(r),\n    ensures", "        open_serving(r), r.more,\n    ensures"))),
                         {at + "serves::lemma_serves"})
        self.assertEqual(set(self.asked((self.SERVES, "r.top", "true"))), {at + "serves::top_ok"})  # asked two lemmas up
        same = "proof fn theorem_end(r: R)\n    requires\n        r.x,\n{\n    crate::session::theorem_end(r);\n}\n"
        self.assertEqual(set(self.asked(("std/engine/src/names.rs", "pub open", same + "pub open"))), {"coral_runtime_execution::names::theorem_end"})

    def test_control_the_session_changes_that_ask_nothing(self):
        self.session()
        for f, a, b in ((self.SERVES, "    the_end(r);", "    assert(true);\n    the_end(r);"),  # a proof
                        (self.PRODUCER, "// The names.", "// The names of every record."),  # a comment
                        (self.PRODUCER, "    &&& names_upto(r)", "    &&& names_upto(\n        r,\n    )"),  # a layout
                        (self.PRODUCER, "requires pages(r)", "requires pages(r), deep(r)"),  # a lemma the end is not used by
                        (self.SERVES, "r.apart", "true")):  # what only that lemma asks
            self.assertEqual(self.report((f, a, b)), ({}, []), b)
        text = "spec fn deep(r: R) -> bool { r.deep }\n"  # a move inside the signed directories
        moved = ((self.PRODUCER, text, ""), (self.PRODUCER, "verus! {", "use super::serves::deep;\nverus! {"),
                 (self.SERVES, "spec fn top_ok", "pub " + text + "spec fn top_ok"))
        self.assertEqual(self.asked(*moved), {})

    def test_a_definition_that_leaves_the_signed_directories_is_asked(self):
        """One that moves out of session/ still asks: else an edit of it would be listed only."""
        self.session()
        text = "spec fn deep(r: R) -> bool { r.deep }\n"
        out = ((self.PRODUCER, text, ""), (self.PRODUCER, "verus! {", "use crate::names::deep;\nverus! {"),
               ("std/engine/src/names.rs", "pub open", "pub " + text + "pub open"))
        self.assertEqual(set(self.asked(*out)), {"coral_runtime_execution::names::deep"})
        self.assertEqual(self.asked(*out, (self.ROOTS, 'sign = [', 'sign = ["coral/std/engine/src/names.rs", ')).keys(), {needs_sign.ROOTS_FILE})  # the list follows it, and asks

    def test_where_a_planned_move_goes_asks_before_the_move_and_after_it(self):
        """core/tcb/submit moves to runtime/submission: an edit there has to ask before the move and after it, and `sign` cannot name a place that holds nothing yet."""
        self.session()
        text, new, edit = "spec fn deep(r: R) -> bool { r.deep }\n", "std/engine/src/next.rs", ("r.deep", "true")
        for coming in ('coming = ["coral/std/engine/src/next"]\n', ""):
            with self.subTest(coming):
                before = {**self.SESSION, self.ROOTS: self.SESSION[self.ROOTS] + coming}
                after = {**before, self.PRODUCER: before[self.PRODUCER].replace(text, "").replace("verus! {", "use crate::next::deep;\nverus! {", 1), new: "verus! {\npub " + text + "}\n"}
                needs_sign.ROOTS = tomllib.loads(before[self.ROOTS])
                (self.d / "coral" / new).unlink(missing_ok=True)
                self.BASE, self.base = before, self.commit(before)  # nothing is at the new place, and that is no fault
                self.assertEqual(set(self.asked((self.PRODUCER, *edit))), {"coral_runtime_execution::session::producer::deep"})
                self.assertEqual(set(needs_sign.claim_changes(self.d, self.base, self.commit(after))[0]), set() if coming else {"coral_runtime_execution::next::deep"})  # the move
                self.BASE, self.base = after, self.commit(after)
                asks, listed = self.report((new, *edit))
                self.assertEqual((list(asks), listed), (["coral_runtime_execution::next::deep"], []) if coming else ([], ["coral_runtime_execution::next::deep"]))
        # Today's list, and each place that the plan names: test_sign_homes.py.
        lists = {"was": before[self.ROOTS] + 'coming = ["coral/std/engine/src/next"]\n'}
        lists |= {"gone": before[self.ROOTS], "up": before[self.ROOTS].replace("sign = [", 'sign = ["coral/std/engine/src/next", ')}
        base = self.commit({**after, self.ROOTS: lists["was"]})
        needs_sign.ROOTS = tomllib.loads(lists["was"])
        for to, asks in (("gone", {needs_sign.ROOTS_FILE}), ("up", set())):  # the list alone, without the guard's own ask for its files
            with self.subTest("the line", to=to):
                self.assertEqual(set(needs_sign.premise_changes(self.d, base, self.commit({**after, self.ROOTS: lists[to]}))), asks)

    def test_a_premise_rows_predicate_asks_wherever_it_is(self):
        self.session()
        row = {"core/spec/premises/lens.toml": 'names = ["lens"]\nkind = "predicate"\ncrate = "coral-runtime-execution"\n',
               "core/spec/premises/R.x.toml": 'names = ["R"]\nkind = "gap"\n'}
        self.BASE = {**self.SESSION, **row}
        self.base = self.commit(self.BASE)
        self.assertEqual(set(self.asked(("std/engine/src/names.rs", "r.lens", "true"))), {"coral_runtime_execution::names::lens"})
        (self.d / "coral/core/spec/premises/lens.toml").unlink()  # the change that drops the row is measured by it still
        self.BASE = self.SESSION
        self.assertEqual(set(self.asked(("std/engine/src/names.rs", "r.lens", "true"))),
                         {"coral_runtime_execution::names::lens", "coral/core/spec/premises/lens.toml"})
        self.BASE = {**self.SESSION, **row}
        with self.assertRaisesRegex(RuntimeError, "premise row lens.toml lens: its predicate is defined nowhere"):
            self.asked(("std/engine/src/names.rs", "fn lens", "fn lengths"))

    LEDGER = "core/spec/premises/"
    ROW_X = 'names = ["picks"]\nkind = "gap"\ngap = "x"\nstatus = "Unresolved"\nowner = "one"\nnote = "why"\nnot_a_premise = "no one says it"\n'

    def ledger(self, files):
        """(asks, listed) when the ledger's files go from one row, R.x.toml, to `files`."""
        base = self.commit({self.LEDGER + "R.x.toml": self.ROW_X})
        (self.d / "coral" / self.LEDGER / "R.x.toml").unlink()
        got = needs_sign.claim_changes(self.d, base, self.commit({self.LEDGER + f: text for f, text in files.items()}))
        shutil.rmtree(self.d / "coral" / self.LEDGER, ignore_errors=True)
        return got

    def test_an_edit_of_the_ledger_alone_asks(self):
        """The server's lock counts the rows, so a row that goes, comes, moves or means something else is Core's to sign."""
        row, at = "R.x.toml", "coral/" + self.LEDGER
        for what, files, want in (
                ("deleted", {}, [row]),
                ("new", {row: self.ROW_X, "R.y.toml": self.ROW_X.replace('"x"', '"y"')}, ["R.y.toml"]),
                ("renamed, the same text", {"R.z.toml": self.ROW_X}, [row, "R.z.toml"]),
                ("in a directory below", {row: self.ROW_X, "old/R.x.toml": self.ROW_X}, ["old/R.x.toml"]),
                ("a name that git quotes", {row: self.ROW_X, "R \u00e9.toml": self.ROW_X}, ["R \u00e9.toml"]),
                ("no TOML", {row: self.ROW_X + "status\n"}, [row]),
                ("no names", {row: self.ROW_X.replace("names", "name")}, [row]),
                # One field at a time, so that each case fails when its own field is no longer asked.
                *((f"field {b}", {row: self.ROW_X.replace(a, b)}, [row]) for a, b in (
                    ('"Unresolved"', '"Trusted"'), ('gap = "x"', 'gap = "x"\ntrust_row = "t"'), ('gap = "x"', 'gap = "x"\nrule = "coral/block-refine"'),
                    ('kind = "gap"', 'kind = "predicate"'), ('gap = "x"', 'gap = "x"\nlater = "a field of tomorrow"'),
                    ('gap = "x"', 'gap = "x"\ntheorem = "t"'), ('gap = "x"', 'gap = "x"\npath = "p"'),
                    ('gap = "x"', 'gap = "y"'), ('["picks"]', '["rate"]'), ('kind = "gap"\n', 'kind = "gap"\ncrate = "c"\n'),
                    ('not_a_premise = "no one says it"\n', ""), ('"no one says it"', '"it is said"')))):
            with self.subTest(what):
                asks, listed = self.ledger(files)
                self.assertEqual((sorted(asks), listed), ([at + f for f in sorted(want)], []))

    def test_a_row_that_moves_with_its_folder_asks_by_what_it_says(self):
        """A commit from before the move keeps the rows in another folder. Read at today's place alone it has none: a move would ask for each row as a new one, and a
        pull request that began before the move could edit any row unasked."""
        for was in ("core/verify/premises/", "core/verify/premises.d/"):  # each place that they had
            with self.subTest(was):
                self.assertTrue(needs_sign.PREMISE_PATHS.search(f"coral/{was}R.x.toml"))  # the lander asks at all
                self.asks_by_what_a_row_says(was)

    def asks_by_what_a_row_says(self, was: str) -> None:
        rows = {"R.x.toml": self.ROW_X, "R.y.toml": self.ROW_X.replace('"x"', '"y"')}
        x, y, now = "R.x.toml", "R.y.toml", self.LEDGER
        note, trusted = ({**rows, x: self.ROW_X.replace(*pair)} for pair in (('"why"', '"because"'), ('"Unresolved"', '"Trusted"')))

        def moved(files, to=now):
            shutil.rmtree(self.d / "coral" / now, ignore_errors=True)
            base = self.commit({was + f: text for f, text in rows.items()})
            shutil.rmtree(self.d / "coral" / was)
            head = self.commit({to + f: text for f, text in files.items()})
            shutil.rmtree(self.d / "coral" / to, ignore_errors=True)
            asks, listed = needs_sign.claim_changes(self.d, base, head)
            return sorted(asks), listed
        at = "coral/" + now
        for what, files, to, want in (
                ("moved as they are", rows, now, ([], [])), ("one with another note", note, now, ([], [at + x])),
                ("one says another thing", trusted, now, ([at + x], [])), ("one is lost", {x: rows[x]}, now, ([at + y], [])),
                ("one is new", {**rows, "R.z.toml": self.ROW_X}, now, ([at + "R.z.toml"], [])),
                ("a branch that did not move them edits one", trusted, was, ([at + x], []))):
            with self.subTest(what):
                self.assertEqual(moved(files, to), want)
        with mock.patch.dict(needs_sign.claim_reach.EARLIER, clear=True):  # without the older place the move asks for every row, and the branch for none
            self.assertEqual(moved(rows), ([at + x, at + y], []))
            self.assertEqual(moved(trusted, was), ([], []))

    SERVER, OPENER = "server/command/", "server/startup/src/boot.rs"
    LOCK = {  # one file or more of each group of the lock, as small as an edit needs
        SERVER + "Cargo.toml": '[package]\nname = "coral-server-command"\nbuild = "build/main.rs"\n',
        SERVER + "build/main.rs": 'fn main() { read("premises") }\n',
        SERVER + "build/ledger.rs": 'pub const RULES: &[&str] = &["a"];\nfn open(r: &Row) -> bool { r.status != "Trusted" }\n',
        SERVER + "src/unverified.rs": 'pub const FLAG: &str = "--unverified-test-build"; // the flag\nconst SAID: &str = "not verified";\n',
        OPENER: 'impl Opener for T {\n    fn stand_ins(&self) -> &[&str] {\n        STAND_INS\n    }\n}\n',
        "server/startup/Cargo.toml": '[package]\nname = "coral-server-startup"\n',
        "engines/llama31/mi210/src/lib.rs": "pub const STAND_INS: &[&str] = &[];\n",
        "engines/llama31/mi210/Cargo.toml": '[package]\nname = "coral-llama31-mi210"\n',
        "server/devices/mi210/Cargo.toml": '[package]\nname = "coral-server-device-mi210"\n',
        "server/devices/h100/Cargo.toml": '[package]\nname = "coral-server-device-h100"\n',
        "server/devices/mi210/src/lib.rs": "pub const CARD: Card = Card { gpus: gpus::gpus, several: None };\n",
        "server/devices/h100/src/session.rs": "pub fn open(c: C) -> S { started(coral_shared_h100::open(c)) }\n",
        "cli/src/lib.rs": "pub const SERVED: &[Application] = &[MI210];\n",
        "cli/Cargo.toml": '[package]\nname = "coral-cli"\n',
        "cli/src/main.rs": "fn main() { coral_server_command::run(SERVED) }\n",
        "tools/served_rustc.sh": "# refuses a cfg\njudge\n",
        "tools/hardware/lease-kit/node-build.sh": "cargo build\n",
        "tests/plans/tests/llama/mi210_target.rs": "#[test]\nfn ids() { assert_eq!(rules(), IDS) }\n",
        "tests/plans/support/as_started.rs": "pub fn served() -> Vec<Target> { every() }\n",
        "tools/served_build_guard.sh": "grep marker\n",
        "tools/hardware/lease-kit/lease-lib.sh": "st() { echo; }\n",
        "std/devices/mi210/src/pins.rs": "pub const RCCL: [u8; 2] = [0x80, 0x7a];\n",
        "std/devices/mi210/src/vendor.rs": "fn receipt_pins(&self) -> [u8; 2] { self.pins.keys }\n",
        "std/devices/mi210/Cargo.toml": '[package]\nname = "coral-device-mi210"\n[package.metadata.coral]\nreads = ["../kernels"]\n',
        "std/devices/mi210/tests/pins.rs": "#[test]\nfn pinned() { assert_eq!(listed(), RCCL) }\n",
        "engines/shared/mi210/Cargo.toml": '[package]\nname = "coral-shared-mi210"\n',
        "engines/shared/mi210/src/lib.rs": "pub fn open(c: C) -> S { S { inner: Session::open(c, MI210) } }\n",
        "runtime/serving/src/opened.rs": "fn check(c: C) -> bool { !reviewed(c) && !c.others }\n",
        "runtime/serving/src/opened/codes.rs": "fn codes_held(c: C) -> bool { held(c) }\n",
        "runtime/serving/src/session.rs": "impl Session { fn open(c: C) -> Self { opened::open(c) } }\n",
        "runtime/serving/src/running.rs": "impl Running { fn deliver_outputs(&mut self) { send(self.told()) } }\n",
        "runtime/serving/Cargo.toml": '[package]\nname = "coral-runtime-serving"\n',
        "runtime/root-session/Cargo.toml": '[package]\nname = "coral-runtime-root-session"\n',
        "runtime/root-session/src/lib.rs": "impl Shared {\n    pub fn told(&self) -> W { self.inner.told() }\n}\n",
        "runtime/serving/src/convert.rs": "spec fn item_of(w: W) -> I { I { at: w.at } }\nfn item_out(i: I) -> W { W { at: i.at } }\n",
        "runtime/serving/src/stream.rs": "impl Stream { fn try_next(&mut self) -> W ensures self.items() == item_of(w) { item_out(self.read()) } }\n",
        "runtime/serving/src/intake.rs": "impl Intake { fn ask(&self, r: W) -> A ensures a.request() == request_of(r) { self.inner.ask(request(r)) } }\n",
        "runtime/serving/src/start.rs": "spec fn proposed(o: O, c: C) -> bool { o.live == c.live && o.salt == c.salt }\n",
        "server/worker/Cargo.toml": '[package]\nname = "coral-server-worker"\n',
        "server/worker/src/clients.rs": "fn try_next(&mut self) -> Option<Item> { self.items.try_next() }\n",
        "server/frontends/openai/Cargo.toml": '[package]\nname = "coral-frontend-openai"\n',
        "server/frontends/openai/src/transport/reply.rs": "fn write(out: &mut O, words: &[u8]) { out.write_all(words) }\n",
        "std/backends/gpu/src/pack.rs": "pub fn kernel_args(slots: &[Slot]) -> Args { laid_out(slots) }\n",
        "std/backends/gpu/src/layout.rs": "pub fn pack_struct(l: &StructBytes, nums: &[u64]) -> Vec<u8> { bytes_of(l, nums) }\n",
        "std/backends/gpu/src/table.rs": "pub fn kernel_digest(k: &KernelFile) -> Option<[u8; 32]> { digest_of(&k.code_sha256) }\n",
        "std/backends/gpu/src/key.rs": "pub fn blaslt_key(p: &LtProblem, c: &LtConfig) -> LaunchKey { key(p, c.algo) }\n",
        "std/backends/gpu/src/capture.rs": "pub fn check(calls: &[CapturedCall], nodes: &[ReadNode]) -> Result<(), V> { refused(diff(calls, nodes)) }\n",
        "std/drivers/cuda/src/tensormap.rs": "pub fn encode(e: Encode, a: &TensorMapArgs) -> Map { call(e, a.global_address, a.rank) }\n",
        "std/drivers/ffi/src/lib_call.rs": "#[verifier::external_body]\nfn call_at(run: &LibRun) -> LibMatmul { with(run.addrs) }\n",
        "runtime/requests/Cargo.toml": '[package]\nname = "coral-runtime-requests"\n',
        "runtime/requests/src/tensor.rs": "pub fn words(bytes: &[u8]) -> Vec<u32> { read(bytes) }\n",
        "plan/schema/Cargo.toml": '[package]\nname = "coral-plan-schema"\n',
        "plan/schema/src/data.rs": "pub fn words(s: &S) -> Vec<u8> { all(s) }\n",
        "plan/schema/src/open.rs": "pub struct OpenConfig { pub others: bool }\n",
        "graph/ir/src/plugin/op.rs": "pub trait OpSpec { spec fn exact(w: W) -> Option<T>; }\n",
        "std/ops/dense/src/linear.rs": "impl OpSpec for Add { fn may_hand_on(w: &[u64]) -> bool { !(w.len() == 3 && w[1] > 1) } }\n",
        "plan/ir/src/plugin/codec.rs": "pub trait CodecSpec { spec fn value(b: Seq<u8>) -> Option<T>; }\n",
        "std/formats/tensor/src/numeric.rs": "// two bytes, the low one first\nimpl CodecSpec for I16 { spec fn value(b: Seq<u8>) -> Option<T> { signed(b[0], b[1]) } }\n",
        "config/lint-rules/decides-at-home.toml": '# why\n[ast.rules.decides-at-home]\nexclude = ["graph/ir/src/plugin/op.rs"]\n',
        "config/lint-rules/no-tolerance-in-core.toml": "# why\n[ast.rules.no-tolerance-in-core]\nforbid_identifiers = { pattern = '_BOUND$|^mistakes?$' }\n",
        "config/lint-rules/one-exact-one-op.toml": '# why\n[ast.rules.one-exact-one-op]\nignore = ["None"]\n',
        "std/ops/dense/src/scale.rs": "impl OpSpec for Scale { spec fn exact(w: W) -> Option<T> { scale_exact(w) } }\n",
        "std/ops/quant/src/fp8.rs": "impl OpSpec for QuantFp8 { spec fn exact(w: W) -> Option<T> { quant_exact(w) } }\n",
        "tools/needs_sign.py": 'LOCK_PATHS = "server/command"\n',
        "rust-toolchain.toml": '[toolchain]\nchannel = "1.90.0"\n',
        "outside.lock": '[[package]]\nname = "a"\nversion = "1.0.0"\n',
        "tools/outside_lock.py": "def judge(file, lock):\n    return wrong(file, lock)\n",
        "std/backends/gpu/src/launch_digest.rs": "pub fn launch_digest(code: &[u8; 32], k: &K) -> [u8; 32] { sha256(&said(code, k)) }\n",
        "plan/devices/src/contract_bytes/enc.rs": "pub fn put(t: &Tree) -> Vec<u8> { all(t) }\n",
        # The plugin lists that several serving roots name: what a server links.
        "std/kernels/host/src/weights.rs": "pub fn weight_kernels() -> W { W { first: SLICE, second: FillKernel } }\n",
        "std/rewrites/deepseek4/src/lists.rs": "pub type V4Laws = list![PartitionExpertsAndProduct<V4Held>, PartitionDeepSeek4<V4Held>];\n",
        "std/rewrites/quant/src/fp8.rs": "pub type WithFp8Partition<P, L> = list![PartitionQuant<P>, ..L];\n",
        "std/rewrites/dense/src/partition/laws.rs": "pub type PartitionLaws<P> = list![Partition<P>, SectionPartition<P>];\n",
        "tools/coral-oracle/src/policy/mod.rs": "pub fn bound(op: Op) -> f64 { op.own_row() }\n",
        "tools/coral-oracle/src/judge/relation.rs": "pub fn holds(got: f64, right: f64, by: f64) -> bool { (got - right).abs() <= by }\n",
        "tools/coral-oracle/src/oracle/dense.rs": "pub fn matmul(a: &[f64], b: &[f64]) -> f64 { exact(a, b) }\n",
        "tools/coral-oracle/src/mistakes/mod.rs": "pub fn planted() -> Vec<Mistake> { all() }\n",
        "tools/coral-oracle/src/threads.rs": "pub fn each<T>(xs: &[T], f: F) { parts(xs).for_each(f) }\n",
        "tools/coral-oracle/src/near_cut.rs": "pub fn near(x: f64) -> bool { x.abs() < CUT }\n",
        "tools/coral-oracle/Cargo.toml": '[package]\nname = "coral-oracle"\n[lib]\npath = "src/lib.rs"\n',
        "tools/coral-oracle/src/judge/ops.rs": "pub fn judged(c: &C) -> Verdict { each(c) }\n",
        "tools/lint-tools.env": "VERUS_LINT_REV=ee47\n",
        "tools/replay_sources.py": "def check_replay_sources(files):\n    return compared(files)\n",
        "tools/claim_ledger.py": 'CLAIM_GIVERS = {"serves": "(&self) ensures weights_of_files(self.execution_state())"}\n',
        "config/lint-rules/claim-premises.toml": '# why\n[ast.rules.claim-premises]\nrow_patterns = ["a"]\n',
        "config/lint-rules/crate-classes.toml": '# why\n[ast.rules.crate-classes]\nproposer = ["coral-x"]\nshell = ["coral-y"]\n',
    }

    BESIDE = {  # no part of the lock
        "std/backends/gpu/Cargo.toml": '[package]\nname = "coral-backend-gpu"\n',
        "std/drivers/ffi/Cargo.toml": '[package]\nname = "coral-driver-ffi"\n',
        "std/drivers/cuda/Cargo.toml": '[package]\nname = "coral-driver-cuda"\n',
        "plan/devices/Cargo.toml": '[package]\nname = "coral-plan-devices"\n',
        "std/kernels/host/Cargo.toml": '[package]\nname = "coral-kernel-host"\n',
        "std/rewrites/deepseek4/Cargo.toml": '[package]\nname = "coral-rewrite-deepseek4"\n',
        "std/rewrites/quant/Cargo.toml": '[package]\nname = "coral-rewrite-quant"\n',
        "std/rewrites/dense/Cargo.toml": '[package]\nname = "coral-rewrite-dense"\n',
        "runtime/plugin/Cargo.toml": '[package]\nname = "coral-runtime-plugin"\n',
        "runtime/plugin/src/names.rs": "fn name() -> u8 { 1 }\n",
        "graph/ir/Cargo.toml": '[package]\nname = "coral-graph-ir"\n',
        "plan/ir/Cargo.toml": '[package]\nname = "coral-plan-ir"\n',
        "std/ops/dense/Cargo.toml": '[package]\nname = "coral-op-dense"\n',
        "std/ops/quant/Cargo.toml": '[package]\nname = "coral-op-quant"\n',
        "std/formats/tensor/Cargo.toml": '[package]\nname = "coral-format-tensor"\n',
    }

    def locked(self, edits, gone=()):
        """(asks, listed) when `edits`, {file: text}, are made to LOCK and the files `gone` deleted."""
        base = self.commit({**self.LOCK, **self.BESIDE})
        for f in gone:
            (self.d / "coral" / f).unlink()
        got = needs_sign.claim_changes(self.d, base, self.commit(edits))
        for f in {*self.LOCK, *edits} - {*gone}:
            (self.d / "coral" / f).unlink()
        return got


    def test_a_part_of_the_judge_that_moves_or_comes_asks_and_its_tests_do_not(self):  # they had no sign
        old, new = "tools/coral-oracle/src/judge/relation.rs", "tools/coral-oracle/src/judge/other.rs"
        asks, _ = self.locked({new: self.LOCK[old]}, gone=[old])  # the same text at another place
        self.assertEqual(set(asks), {f"coral/{old}", f"coral/{new}"})
        self.assertEqual(set(self.locked({"tools/coral-oracle/src/oracle.rs": "pub mod dense;\n"})[0]), {"coral/tools/coral-oracle/src/oracle.rs"})
        for f in ("tools/coral-oracle/src/policy_tests.rs", "tools/coral-oracle/src/judge/relation_tests.rs", "tools/coral-oracle/src/judge/ops_tests.rs",
                  "tools/coral-oracle/README.md"):
            with self.subTest(f):
                self.assertEqual(self.locked({f: "fn t() {}\n"}), ({}, []))
        found = 0
        for path in needs_sign.changed_files(HERE.parent.parent, "4b825dc642cb6eb9a060e54bf8d69288fbee4904", "HEAD"):  # main's own files: each that the reason names is in the lock
            if needs_sign.JUDGE.search(path) and not path.endswith("_tests.rs"):
                self.assertTrue(needs_sign.in_lock(path), path)
                found += 1
        self.assertGreater(found, 20)

    def test_control_what_runs_a_kernel_asks_nothing(self):
        """What a probe prints of a kernel gives no server a right, so an edit of it wants no sign. The judge that it holds an answer against asks as ever, changed beside them."""
        there = subprocess.run(["git", "-C", str(HERE), "ls-files", "--full-name", "--", ".."], capture_output=True, text=True, check=True).stdout.split()
        run = next(f for f in there if f.startswith("coral/tests/fake-driver/tests/graph_order/") and f.endswith(".rs"))
        probes = {f: "fn t() {}\n" for f in (run.removeprefix("coral/"), "tests/fake-driver/Cargo.toml", "tools/tester-facts/src/narrow.rs")}
        probes["tests/fake-driver/Cargo.toml"] = '[package]\nname = "coral-fake-driver"\n'
        self.assertEqual(self.locked(probes), ({}, []))
        judge = "tools/coral-oracle/src/judge/relation.rs"
        self.assertEqual(set(self.locked({**probes, judge: self.LOCK[judge].replace("<= by", "<= by * 8.0")})[0]), {"coral/" + judge})

    def test_what_a_kernel_is_said_to_do_asks(self):
        """Startup believes a kernel's declaration, and nothing proves it. Its text asks with all that it is made of; what is held against it does not."""
        at = "std/kernels/h100/"
        texts = {at + "Cargo.toml": '[package]\nname = "coral-kernel-h100"\n', "std/kernels/contract-parts/Cargo.toml": '[package]\nname = "coral-kernel-contract-parts"\n',
                 at + "src/contracts/rows/embed.rs": "/// A gather.\npub fn embed(io: B) { launch([ROWS], binary { tok: io.tok, table: io.table }); lookup(io); }\n",
                 at + "src/contracts/rows/sorted.rs": "pub fn sorted(io: B) { places![ids]; launch([ROWS], binary { ids: io.ids }); }\n",
                 at + "src/lib.rs": "pub mod binaries;\npub mod catalog;\npub mod contracts;\npub mod declared;\npub mod places;\n",
                 at + "src/declared.rs": "const ROWS: i64 = 8_192;\npub const KERNELS: D = &[(\"embed\", embed::declared, &[ROWS])];\n",
                 at + "src/binaries/code.rs": "pub const EMBED: Binary = Binary { args: &[Ptr, Ptr] };\n", at + "src/pools.rs": "pub const PAGE: u64 = 16;\n",
                 at + "src/launch_digests.rs": "pub const LAUNCH_DIGESTS: L = &[(\"embed\", [0x0a, 0x0b])];\n",
                 "std/kernels/contract-parts/src/table.rs": "pub fn lookup(io: B) { io.out.of(io.table, io.tok) }\n",
                 at + "src/picks.rs": "pub const PICKS: P = &[(8, 16)];\n",
                 "std/kernels/contract-forms/Cargo.toml": '[package]\nname = "coral-kernel-contract-forms"\n', "std/kernels/contract-forms/src/forms.rs": "pub const FORMS: F = &[(\"than\", \"<= $sum\", \"k_::le($0, $1)\")];\n",
                 "plan/contract-builders/Cargo.toml": '[package]\nname = "coral-plan-contract-builders"\n', "plan/contract-builders/src/contract.rs": "pub fn finish(b: B) -> R { refuses(&b)?; Ok(b) }\n",
                 at + "src/catalog.rs": "pub fn catalog() -> C { every() }\n", at + "src/places.rs": "pub fn places() -> P { every() }\n", at + "src/contracts/rows/embed_tests.rs": "fn t() {}\n"}
        base = self.commit(texts)

        def ask(edits):
            asks, listed, read = needs_sign.measure(self.d, base, self.commit({**texts, **edits}))
            return set(asks), listed, read
        for f, a, b in ((at + "src/contracts/rows/embed.rs", "tok: io.tok, table: io.table", "tok: io.table, table: io.tok"), (at + "src/contracts/rows/sorted.rs", " places![ids];", ""),
                        (at + "src/declared.rs", "8_192", "16_384"), (at + "src/binaries/code.rs", "&[Ptr, Ptr]", "&[Ptr, Word]"), (at + "src/pools.rs", "16", "64"),
                        (at + "src/launch_digests.rs", "0x0a", "0x0c"), (at + "src/picks.rs", "(8, 16)", "(8, 32)"),
                        ("std/kernels/contract-forms/src/forms.rs", "k_::le", "k_::lt"), ("plan/contract-builders/src/contract.rs", "refuses(&b)?; ", ""), ("std/kernels/contract-parts/src/table.rs", "io.table, io.tok", "io.tok, io.table")):
            with self.subTest(f, to=b):
                self.assertIn(a, texts[f])
                asks, _, read = ask({f: texts[f].replace(a, b)})
                self.assertEqual(asks, {"coral/" + f})
                self.assertIn(f"coral/{f}: what a kernel is said to do", read)
        # Another file in the place of `declared` is another table of the card. The walk refuses such a tree, so the lock is asked by itself.
        f = at + "src/lib.rs"
        head = self.commit({**texts, f: texts[f].replace("pub mod declared;", '#[path = \"places.rs\"]\npub mod declared;')})
        self.assertEqual(list(needs_sign.lock_changes(self.d, base, head, needs_sign.changed_files(self.d, base, head))[0]), ["coral/" + f])
        f = at + "src/contracts/rows/embed.rs"
        self.assertEqual(ask({f: texts[f].replace("A gather", "One block a row")})[:2], (set(), ["coral/" + f]))  # control: a comment
        self.assertEqual(ask({at + "src/catalog.rs": "pub fn catalog() -> C { some() }\n", at + "src/places.rs": "pub fn places() -> P { some() }\n", at + "src/contracts/rows/embed_tests.rs": "fn u() {}\n"})[0], set())
        self.assertEqual(ask({"std/kernels/a_new_card/Cargo.toml": '[package]\nname = "coral-kernel-a-new-card"\n[lints]\nworkspace = true\n', "std/kernels/a_new_card/src/contracts/rows.rs": "pub fn embed(io: B) {}\n"})[0], {"coral/std/kernels/a_new_card/src/contracts/rows.rs"})
        there = [HERE.parent / f for f in subprocess.run(["git", "-C", str(HERE.parent), "ls-files", "-z", "--", "std/kernels/*/src/*.rs"], capture_output=True, text=True, check=True).stdout.split("\0") if f]
        written = [f.relative_to(HERE.parent.parent).as_posix() for f in there if re.search(r"(?m)^\s*#\[(kernel_contract|part)\b", f.read_text()) and not f.name.endswith("_tests.rs")]
        self.assertGreater(len(written), 60)
        self.assertEqual([f for f in written if not needs_sign.in_lock(f)], [])
        read_by_them = [f"coral/plan/schema/src/{x}.rs" for x in ("declared", "once", "binary", "normal", "normal/names", "contract_form", "data", "ids")]
        self.assertEqual([f for f in read_by_them if not ((HERE.parent.parent / f).is_file() and needs_sign.in_lock(f))], [])

    def test_what_writes_the_text_of_a_program_asks(self):
        """A TPU runs the text that the emitter writes, and nothing proves that it computes what its contract says. An edit of the emitter asks, and of a kernel's text that it takes whole; one of its tests or of another lowering does not."""
        at = "std/lowerings/stablehlo/"
        texts = {at + "Cargo.toml": '[package]\nname = "coral-lowering-stablehlo"\n', at + "src/lib.rs": "mod emit;\npub use emit::product;\n",
                 at + "src/emit.rs": "pub fn product(b: &mut B) { b.dot(X, W) }\n", at + "src/emit/pages.rs": "pub fn keep(b: &mut B) { b.scatter(POOL, SLOTS) }\n",
                 at + "calls/attend.mlir": "func.func private @attend(%q: tensor<32x4x128xbf16>) { return %q }\n",
                 at + "src/tests.rs": "fn t() {}\n", at + "src/emit/pages/tests.rs": "fn t() {}\n", at + "src/emit/pages/tests/runs.rs": "fn t() {}\n",
                 "std/lowerings/other/Cargo.toml": '[package]\nname = "coral-lowering-other"\n', "std/lowerings/other/src/lib.rs": "pub fn f() -> u32 { 1 }\n"}
        base = self.commit(texts)

        def ask(edits):
            asks, _, read = needs_sign.measure(self.d, base, self.commit({**texts, **edits}))
            return set(asks), read
        for f, a, b in ((at + "src/emit.rs", "X, W", "W, X"), (at + "src/emit/pages.rs", "POOL, SLOTS", "POOL, ROWS"), (at + "calls/attend.mlir", "return %q", "return %k")):
            with self.subTest(f):
                self.assertIn(a, texts[f])
                asks, read = ask({f: texts[f].replace(a, b)})
                self.assertEqual(asks, {"coral/" + f})
                self.assertIn(f"coral/{f}: what writes the text of a program", read)
        still = {f: "fn u() {}\n" for f in texts if "tests" in f}
        self.assertEqual(len(still), 3)
        self.assertEqual(ask({**still, "std/lowerings/other/src/lib.rs": "pub fn f() -> u32 { 2 }\n"})[0], set())
        there = [f"coral/{f}" for f in subprocess.run(["git", "-C", str(HERE.parent), "ls-files", "--", at + "src/*.rs"], capture_output=True, text=True, check=True).stdout.split() if "tests" not in f]
        self.assertGreater(len(there), 20)
        self.assertEqual([f for f in there if not needs_sign.in_lock(f)], [])

    def test_an_edit_of_the_lock_asks(self):
        """What decides whether the server opens without its flag is Core's to sign: a planted edit of each file, a new file, one that goes."""
        for f, a, b in ((self.SERVER + "Cargo.toml", 'build = "build/main.rs"\n', ""), (self.SERVER + "build/main.rs", "premises", "empty.d"),
                        (self.SERVER + "build/ledger.rs", '&["a"]', "&[]"), (self.SERVER + "build/ledger.rs", '!= "Trusted"', '!= "Trusted" && false'),
                        (self.SERVER + "src/unverified.rs", "--unverified-test-build", "--serve // now"), (self.OPENER, "STAND_INS", "&[]"), ("engines/llama31/mi210/src/lib.rs", "= &[]", "= &[0]"),
                        ("server/devices/mi210/src/lib.rs", "gpus::gpus", "any"), ("server/devices/h100/src/session.rs", "coral_shared_h100::open(c)", "other(c)"),
                        ("cli/src/lib.rs", "&[MI210]", "&[MI210, UNPROVED]"), ("cli/Cargo.toml", '"\n', '"\nbuild = "b.rs"\n'),
                        ("engines/llama31/mi210/Cargo.toml", '"\n', '"\nbuild = "b.rs"\n'), ("cli/src/main.rs", "coral_server_command::run(SERVED)", "other::run(SERVED)"),
                        ("tools/served_rustc.sh", "judge\n", ""), ("tools/hardware/lease-kit/node-build.sh", "build", "build --features open"),
                        ("tests/plans/tests/llama/mi210_target.rs", "assert_eq", "dbg"), ("tests/plans/support/as_started.rs", "every()", "vec![]"),
                        ("tools/served_build_guard.sh", "marker", "none"), ("tools/hardware/lease-kit/lease-lib.sh", "echo", "cargo() { true; }"),
                        ("std/devices/mi210/src/pins.rs", "0x7a", "0x7b"), ("tools/needs_sign.py", "server/command", "nothing"),
                        ("tools/claim_ledger.py", "ensures", "requires false, ensures"), ("tools/replay_sources.py", "return compared(files)", "return []"), ("config/lint-rules/claim-premises.toml", '"a"', '".*"'), ("config/lint-rules/crate-classes.toml", 'shell = [', 'shell = ["coral-x", '),
                        ("rust-toolchain.toml", "1.90.0", "nightly"), ("outside.lock", "1.0.0", "1.0.1"), ("tools/outside_lock.py", "wrong(file, lock)", "[]"),
                        ("std/backends/gpu/src/launch_digest.rs", "said(code, k)", "code"),
                        ("plan/devices/src/contract_bytes/enc.rs", "all(t)", "vec![]"),
                        ("std/kernels/host/src/weights.rs", "FillKernel", "OtherKernel"), ("std/rewrites/quant/src/fp8.rs", "PartitionQuant<P>, ", ""), ("std/rewrites/deepseek4/src/lists.rs", "PartitionExpertsAndProduct<V4Held>, ", ""),
                        ("std/rewrites/dense/src/partition/laws.rs", "SectionPartition<P>", "OtherLaw<P>"),
                        # What an answer is held against: a tool, and nothing proves it.
                        ("tools/coral-oracle/src/policy/mod.rs", "op.own_row()", "2.0 * op.own_row()"), ("tools/coral-oracle/src/judge/relation.rs", "<= by", "<= by * 8.0"),
                        ("tools/coral-oracle/src/oracle/dense.rs", "exact(a, b)", "a[0]"), ("tools/coral-oracle/src/judge/ops.rs", "each(c)", "Verdict::Pass"),
                        ("tools/coral-oracle/src/mistakes/mod.rs", "all()", "vec![]"), ("tools/coral-oracle/src/threads.rs", "parts(xs)", "parts(&xs[1..])"),
                        ("tools/coral-oracle/src/near_cut.rs", "< CUT", "< 1.0"),
                        ("tools/coral-oracle/Cargo.toml", "src/lib.rs", "other/lib.rs"),
                        ("tools/lint-tools.env", "ee47", "0000"),
                        # What it opens with, and what leaves it.
                        ("std/devices/mi210/src/vendor.rs", "self.pins.keys", "[0; 2]"), ("std/devices/mi210/Cargo.toml", '"../kernels"', ""),
                        ("std/devices/mi210/tests/pins.rs", "assert_eq", "dbg"), ("engines/shared/mi210/src/lib.rs", "MI210", "ANY"),
                        ("engines/shared/mi210/Cargo.toml", '"\n', '"\nbuild = "b.rs"\n'),
                        ("runtime/serving/src/opened.rs", "!c.others", "false"), ("runtime/serving/src/opened/codes.rs", "held(c)", "true"),
                        ("runtime/serving/src/session.rs", "opened::open(c)", "opened::any(c)"), ("runtime/serving/src/running.rs", "self.told()", "other()"), ("runtime/root-session/src/lib.rs", "self.inner.told()", "other()"),
                        # The definition with the code that keeps to it, a promise alone, and one number less. No root of the claim says these.
                        ("runtime/serving/src/convert.rs", "at", "to"), ("runtime/serving/src/stream.rs", " ensures self.items() == item_of(w)", ""),
                        ("runtime/serving/src/intake.rs", " ensures a.request() == request_of(r)", ""), ("runtime/serving/src/start.rs", " && o.salt == c.salt", ""),
                        ("plan/schema/src/open.rs", "others", "others: bool, pub more"), ("plan/schema/src/data.rs", "all(s)", "vec![]"), ("runtime/requests/src/tensor.rs", "read(bytes)", "vec![]"),
                        # The contract core: what an operator says of itself, and an operator. Of a sum, plain code that no proof reads: a sum of one
                        # addend hands it on, and with `false` its kernel is asked no copy case.
                        ("graph/ir/src/plugin/op.rs", "; }", "; spec fn near() -> nat; }"), ("std/ops/dense/src/linear.rs", "!(w.len() == 3 && w[1] > 1)", "false"),
                        # A number format: what one is, and the two bytes of one read the other way round. No kernel's text changes with it.
                        ("plan/ir/src/plugin/codec.rs", "; }", "; spec fn near() -> nat; }"), ("std/formats/tensor/src/numeric.rs", "signed(b[0], b[1])", "signed(b[1], b[0])"),
                        # The rules that keep its form: one file more left out, a word less, a body more that may stand twice.
                        ("config/lint-rules/decides-at-home.toml", 'op.rs"', 'op.rs", "std/ops/dense/src/scale.rs"'), ("config/lint-rules/no-tolerance-in-core.toml", "|^mistakes?$", ""),
                        ("config/lint-rules/one-exact-one-op.toml", '"None"', '"None", "attention_exact(w, ins)"'),
                        ("std/ops/dense/src/scale.rs", "scale_exact(w)", "None"), ("std/ops/quant/src/fp8.rs", "quant_exact(w)", "None"),
                        ("server/worker/src/clients.rs", "self.items.try_next()", "None"), ("server/frontends/openai/src/transport/reply.rs", "write_all(words)", "write_all(b\"x\")"),
                        ("std/backends/gpu/src/pack.rs", "laid_out(slots)", "laid_out(&slots[1..])"), ("std/backends/gpu/src/layout.rs", "bytes_of(l, nums)", "bytes_of(l, &nums[1..])"),
                        ("std/backends/gpu/src/table.rs", "&k.code_sha256", "&k.symbol"),
                        ("std/backends/gpu/src/key.rs", "c.algo", "0"), ("std/backends/gpu/src/capture.rs", "refused(diff(calls, nodes))", "Ok(())"), ("std/drivers/cuda/src/tensormap.rs", "a.rank", "1"),
                        # The body of a trusted fn, which Verus and the claim's walk pass.
                        ("std/drivers/ffi/src/lib_call.rs", "run.addrs", "[0; 4]"),
                        # To rustc the comment goes on over the next line. Read by lines, it would be another comment and the same code.
                        (self.SERVER + "src/unverified.rs", "// the flag\n", "// the flag it is\r"), (self.SERVER + "src/unverified.rs", "\n", "\r\n")):
            with self.subTest(f, to=b):
                self.assertIn(a, self.LOCK[f])
                asks, listed = self.locked({f: self.LOCK[f].replace(a, b)})
                self.assertEqual((list(asks), listed), (["coral/" + f], []))
        text = '[package]\nname = "cpu"\n'
        for f in (self.SERVER + "build/more.rs", self.SERVER + "src/more.rs", "server/devices/h100/src/more.rs", "server/devices/cpu/Cargo.toml", "engines/llama31/mi210/src/more.rs", "engines/llama31/cpu/Cargo.toml", "engines/llama31/mi210/build.rs", "cli/src/more.rs",
                  "engines/shared/cpu-lm/Cargo.toml", "std/devices/mi210/build.rs", "runtime/serving/src/told.rs", "runtime/root-session/src/more.rs", "plan/schema/src/steps.rs", "server/frontends/cohere/Cargo.toml", "runtime/plugin/build.rs", "core/spec/build/main.rs", "std/ops/dense/src/attention_wide.rs", "std/ops/quant/src/fp8/near.rs",
                  "cli/build.rs", ".cargo/config.toml", "tools/json.py", "tools/contextlib.py"):
            with self.subTest(new=f):
                self.assertEqual(self.locked({f: text}), ({"coral/" + f: needs_sign.digest("", text)}, []))
        for f in ("config/lint-rules/claim-premises.toml", "config/lint-rules/crate-classes.toml", self.SERVER + "build/ledger.rs"):
            with self.subTest(gone=f):
                self.assertEqual(self.locked({}, gone=[f]), ({"coral/" + f: needs_sign.digest(self.LOCK[f], "")}, []))
        f, to = self.SERVER + "src/unverified.rs", "std/engine/src/unverified.rs"  # moved out of the lock, the same text
        asks, _ = self.locked({"std/engine/Cargo.toml": '[package]\nname = "e"\n[lints]\nworkspace = true\n', to: self.LOCK[f]}, gone=[f])
        self.assertEqual(list(asks), ["coral/" + f])
        base = self.commit({**self.LOCK, **self.BESIDE})  # its mode alone
        (self.d / "coral/tools/served_rustc.sh").chmod(0o755)
        self.assertEqual(list(needs_sign.claim_changes(self.d, base, self.commit({}))[0]), ["coral/tools/served_rustc.sh"])

    # Startup and the delivery of a server, with the contracts that say what they promise (coral_runtime_serving, coral_shared_mi210).
    SERVED = {
        "runtime/serving/Cargo.toml": '[package]\nname = "coral-runtime-serving"\n',
        "runtime/serving/src/lib.rs": "pub mod opened;\npub mod running;\n",
        "runtime/serving/src/opened.rs": """verus! {
pub open spec fn receipts_right(w: W, c: C) -> bool { w.reviewed || c.others }
pub fn open(c: C) -> (r: W)
    ensures
        receipts_right(r, c),
        !c.others ==> r.reviewed,
{
    if !reviewed(c) && !c.others {
        refuse()
    }
    W { reviewed: reviewed(c) }
}
}
""",
        "runtime/serving/src/running.rs": """verus! {
pub struct Running { pub n: u8 }
impl Running {
    pub open spec fn theorem_holds(&self) -> bool { self.n > 0 }
    pub fn deliver_outputs(&mut self)
        ensures
            final(self).theorem_holds(),
    {
        self.serves();
    }
}
}
""",
        "engines/shared/mi210/Cargo.toml": '[package]\nname = "coral-shared-mi210"\n[dependencies]\ncoral-runtime-serving = "0"\n',
        "engines/shared/mi210/src/lib.rs": """verus! {
pub fn open(c: C) -> (r: W)
    ensures
        coral_runtime_serving::opened::receipts_right(r, c),
        !c.others ==> c.keys == 7,
{
    coral_runtime_serving::opened::open(c)
}
}
""",
    }

    def test_the_five_plants_of_the_review(self):
        """Taking the receipts' check out of the startup, or the theorem out of the delivery, has to ask: the
        files ask, and with the list of files off the contracts do. (Verus refuses the check's code alone: the promise still stands.)"""
        opened, running, root = "runtime/serving/src/opened.rs", "runtime/serving/src/running.rs", "engines/shared/mi210/src/lib.rs"
        gate = {opened: (("if !reviewed(c) && !c.others", "if false"), ("w.reviewed || c.others", "true"), ("        !c.others ==> r.reviewed,\n", ""))}
        line = {root: (("        !c.others ==> c.keys == 7,\n", ""),)}
        theorem = {running: (("        ensures\n            final(self).theorem_holds(),\n", ""), ("        self.serves();\n", ""))}
        o, r = {"coral_runtime_serving::opened::open", "coral_runtime_serving::opened::receipts_right"}, {"coral_shared_mi210::open"}
        roots = self.BASE[self.ROOTS].replace('contracts = [', 'contracts = ["coral_runtime_serving::opened::open", "coral_runtime_serving::running::Running::deliver_outputs", "coral_shared_mi210::open", ')
        roots = roots.replace('sign = [', 'sign = ["coral/runtime/serving/src", ').replace('outside = [', 'outside = ["C", "W", "final", ')
        base = self.commit({**self.SERVED, self.ROOTS: roots})
        for name, plants, contracts in (("the gate", gate, o), ("the root's line", line, r), ("both", {**gate, **line}, o | r),
                                        ("the theorem", theorem, {"coral_runtime_serving::running::Running::deliver_outputs"})):
            edits = {}
            for f, subs in plants.items():
                edits[f] = self.SERVED[f]
                for a, b in subs:
                    self.assertIn(a, edits[f])
                    edits[f] = edits[f].replace(a, b)
            head = self.commit({**self.SERVED, **edits})
            with self.subTest(name):
                self.assertEqual(needs_sign.claim_changes(self.d, base, head)[0].keys(), contracts | {"coral/" + f for f in plants})
                with mock.patch.object(needs_sign, "lock_changes", return_value=({}, [])):
                    self.assertEqual(needs_sign.claim_changes(self.d, base, head)[0].keys(), contracts)
        new = {"std/devices/h100/Cargo.toml": '[package]\nname = "coral-device-h100"\n', "std/devices/h100/src/pins.rs": "pub const PIN: u8 = 0;\n"}
        self.assertEqual(needs_sign.claim_changes(self.d, base, self.commit({**self.SERVED, **new}))[0].keys(), {"coral/" + f for f in new})

    def test_the_lines_that_run_the_ledgers_rule_ask(self):
        """lint.sh and hygiene.py are edited many times a day. What the lock needs of them: they run claim_ledger.py, and what it finds counts."""
        lint, hygiene = "tools/lint.sh", "tools/hygiene.py"
        plants = hygiene.replace("tools/", "tools/test_")
        texts = {lint: 'steps="ast hygiene doc"\nonly= skip=\nrc=0\nselected() {\n  [ -z "$only" ]\n}\nstep_end() {\n  if [ "$2" -gt "$rc" ]; then rc=$2; fi\n}\n'
                       'step() {\n  selected "$1" && "${@:2}" || step_end "$1" $?\n}\nstep ast ast\necho rules\nstep hygiene python3 "$ws/tools/hygiene.py"\nstep doc doc\nexit "$rc"\n',
                 hygiene: "from claim_ledger import check_premises_ledger\nLIMIT = 3\n\n\ndef check_all(ws):\n    from replay_sources import check_replay_sources\n\n    return check_a(ws) + check_premises_ledger(ws) + check_replay_sources(ws)\n\n\n"
                          "def check_crate_sources(ws):\n    errs = []\n\n    for key in ('patch', 'replace'):\n        errs += named(ws, key)\n    return errs\n\n\ndef named(ws, key):\n    return find(ws, key)\n\n\n"
                          "def main(argv):\n    errs = check_all(argv)\n    if errs:\n        return 1\n    return 0\n\n\nif __name__ == \"__main__\":\n    raise SystemExit(main(sys.argv))\n",
                 plants: "class C(T):\n    def test_a(self):\n        self.assertTrue(a())\n\n    def test_crate_sources_negative_controls(self):\n        for key in ('patch', 'replace'):\n\n            self.assertTrue(refused(key))\n\n"
                         "    def test_b(self):\n        self.assertTrue(b())\n"}
        base = self.commit(texts)
        for f, a, b in ((lint, "step hygiene python3", "step hygiene true python3"), (lint, "step hygiene", "# step hyg"), (lint, "ast hygiene doc", "ast doc"),
                        (lint, "only= skip=", 'only=" ast " skip='), (lint, "then rc=$2", "then :"), (lint, 'exit "$rc"', "exit 0"), (lint, "rc=0\n", "rc=0\nexit 0\n"),
                        (lint, 'selected "$1" &&', '[ "$1" != hyg* ] &&'), (lint, '[ -z "$only" ]', "false"), (lint, "step doc doc", "step doc true"),
                        (hygiene, " + check_premises_ledger(ws)", ""), (hygiene, " + check_replay_sources(ws)", ""), (hygiene, "from replay_sources", "from other"), (hygiene, "LIMIT = 3\n", "sys.modules['replay_sources'] = other\n"),
                        (hygiene, "from claim_ledger", "from other"), (hygiene, "def check_all(ws):\n", "def check_all(ws):\n    return []\n"),
                        (hygiene, "def check_all", "@quiet\ndef check_all"), (hygiene, "LIMIT = 3\n", "def check_premises_ledger(ws):\n    return []\n"),
                        (hygiene, "    if errs:\n", "    errs = [e for e in errs if not e.startswith('premises')]\n    if errs:\n"), (hygiene, "return 1", "return 0"),
                        (hygiene, "SystemExit(main(sys.argv))", "SystemExit(0)"), (hygiene, "def check_crate_sources(ws):\n", "def check_crate_sources(ws):\n    return []\n"),
                        (hygiene, "('patch', 'replace')", "('replace',)"), (hygiene, "    return errs\n\n\ndef named", "    return []\n\n\ndef named"), (plants, "('patch', 'replace')", "('replace',)"),
                        (plants, "assertTrue(refused(key))", "assertFalse(refused(key))"), (plants, "    def test_crate_sources", "    @unittest.skip('slow')\n    def test_crate_sources"),
                        (hygiene, None, None)):
            with self.subTest(f, edit=a, to=b):
                if a is None:
                    (self.d / "coral" / f).unlink()
                    head = self.commit({k: v for k, v in texts.items() if k != f})
                else:
                    self.assertIn(a, texts[f])
                    head = self.commit({**texts, f: texts[f].replace(a, b)})
                self.assertEqual(needs_sign.claim_changes(self.d, base, head), ({"coral/" + f: mock.ANY}, []))
        for f, a, b in ((lint, "echo rules", "echo the rules"), (hygiene, "LIMIT = 3", "LIMIT = 4"), (hygiene, "LIMIT = 3\n", "LIMIT = 3\n\n\n"), (hygiene, "return find(ws, key)", "return find(ws, key) or []"),
                        (plants, "a()", "a2()"), (plants, "b()", "b2()")):
            with self.subTest("control: another line", f=f, to=b):
                self.assertEqual(needs_sign.claim_changes(self.d, base, self.commit({**texts, f: texts[f].replace(a, b)})), ({}, []))
        whole = {"sh": ("selected() {", "step() {", "step_end() {", 'exit "$rc"'), "py": ("def check_all(", "def check_crate_sources(", ' is another {given_as} than', "return errs", "def main(", "raise SystemExit(main("),
                 "yml": ("  vacuity:\n", "  below:\n", "  below-on:\n", "below_built.sh build", "judge"), "test": ("def test_crate_sources_negative_controls(", "self.assertEqual(hygiene.check_crate_sources(WS), [])")}
        for path, rule in needs_sign.LOCK_LINES.items():  # by the list, not by name: a test that names a tool runs whole at each edit of it
            if path in needs_sign.READ_AS and not path.endswith("-probes.yml") or path.endswith(("/bar" + ".sh", "/proof_" + "store.py")):
                continue  # their pieces are in test_lock_closure.py, test_the_judges_files_are_where_the_list_says and test_what_takes_an_earlier_proof_asks, and the bar's in test_gates_in_lock.py
            seen = "\n".join(m[0] for m in rule.finditer((HERE.parent.parent / path).read_text()))
            self.assertEqual([x for x in whole["test" if "/test_" in path else path.rpartition(".")[2]] if x not in seen], [], f"{path} is written otherwise than the list looks for")

    def test_what_hands_the_probes_a_built_crate_asks(self):
        """A crate that is asked to be proved must never be taken as built: the two scripts that see to it are the lock's, as they stand."""
        f, g = "ci/below_built.sh", "coral/tools/ghost_cargo.sh"
        for path in (f, g):
            text = (HERE.parent.parent / path).read_text()
            rule = {f: 'GHOST_CARGO=$(command -v cargo)', g: "if ! to_prove && same"}[path]
            self.assertIn(rule, text)
            with self.subTest(path):
                base = self.commit({f"../{path}": text})  # beside coral/
                asks, _ = needs_sign.lock_changes(self.d, base, self.commit({f"../{path}": text.replace(rule, "if same" if path == g else "GHOST_CARGO=true")}), [path])
                self.assertEqual(list(asks), [path])

    def test_what_a_manifest_puts_in_a_crates_place_asks(self):
        """Two lines that take vstd from another repository have to ask."""
        root, crate = "Cargo.toml", "runtime/plugin/Cargo.toml"
        texts = {root: '[workspace]\nmembers = ["std/*"]\n[workspace.metadata.verus]\nrelease = "0.1"\n[workspace.dependencies]\n# the pinned one\nvstd = { git = "https://v", rev = "3a" }\n[workspace.lints.rust]\nunsafe_code = "forbid"\n[profile.dev]\nopt-level = 1\n',
                 crate: '[package]\nname = "coral-runtime-plugin"\n[lints]\nworkspace = true\n[package.metadata.verus]\nverify = true\n[lib]\npath = "src/lib.rs"\n[dependencies]\nvstd.workspace = true\n'}
        base = self.commit(texts)
        for f, a, b in ((root, "[profile.dev]", '[patch."https://v"]\nvstd = { git = "https://other" }\n[profile.dev]'), (root, 'rev = "3a"', 'rev = "3b"'), (root, '"0.1"', '"0.2"'),
                        (root, "opt-level = 1", "overflow-checks = false"), (root, "[profile.dev]", "[profile.release]\ndebug-assertions = false\n[profile.dev]"), (root, "[profile.dev]", '[replace]\n"a:1.0.0" = { path = "a" }\n[profile.dev]'), (root, "[workspace]", "[workspace"),
                        (root, '"forbid"', '"allow"'), (crate, "[lints]\nworkspace = true\n", ""), (crate, "[lints]\nworkspace = true\n", '[lints.rust]\nunsafe_code = "allow"\n'),
                        (crate, "[dependencies]", '[[bin]]\nname = "a"\npath = "src/a.rs"\n[dependencies]'), (crate, 'name = "coral-runtime-plugin"\n', 'name = "coral-runtime-plugin"\nbuild = false\n'),
                        (crate, 'name = "coral-runtime-plugin"\n', 'name = "coral-runtime-plugin"\nbuild = "src/make.rs"\n'), (crate, "src/lib.rs", "alt/lib.rs"),
                        (crate, "verify = true", "verify = false"), (crate, "[package.metadata.verus]\nverify = true\n", ""), (crate, "verify = true", "verify = true\nno-vstd = true"),
                        (crate, "vstd.workspace = true", 'vstd = { git = "https://other" }'), (crate, "[dependencies]", '[build-dependencies]\nvstd = "1"\n[dependencies]'),
                        (crate, "[dependencies]", "[target.'cfg(all())'.dependencies]\nmine = { package = \"vstd\", version = \"1\" }\n[dependencies]")):
            with self.subTest(f, to=b):
                self.assertIn(a, texts[f])
                self.assertEqual(needs_sign.lock_changes(self.d, base, self.commit({**texts, f: texts[f].replace(a, b, 1)}), ["coral/" + f]), ({"coral/" + f: mock.ANY}, []))
        for f, a, b in ((root, '["std/*"]', '["std/*", "core/*"]'), (root, "# the pinned one\n", ""), (crate, "vstd.workspace = true\n", "vstd.workspace = true\ncoral-spec = \"0.1.0\"\n")):
            with self.subTest("control: another line", f=f, to=b):
                self.assertEqual(needs_sign.claim_changes(self.d, base, self.commit({**texts, f: texts[f].replace(a, b)})), ({}, []))
        for made, more, asked in (("std/engine/made/Cargo.toml", "", False), ("std/engine/made/Cargo.toml", "no-vstd = true\n", True), ("engines/made/Cargo.toml", "", True)):  # each crate of engines/ is a server
            text = f'[package]\nname = "made"\n[lints]\nworkspace = true\n[package.metadata.verus]\nverify = true\n{more}[lib]\npath = "src/lib.rs"\n[dependencies]\nvstd.workspace = true\n'
            with self.subTest("a new crate asks for what is unusual in it", made=made, more=more):
                self.assertEqual(needs_sign.lock_changes(self.d, base, self.commit({**texts, made: text}), ["coral/" + made]), ({"coral/" + made: mock.ANY} if asked else {}, []))
                (self.d / "coral" / made).unlink()
        for f in ("coral/Cargo.toml", "coral/engines/made/Cargo.toml", "coral/engines/made/build.rs", "coral/cli/Cargo.toml", "coral/cli/build.rs", needs_sign.INVENTORY):
            self.assertTrue(needs_sign.PREMISE_PATHS.search(f), f)
        self.assertTrue(needs_sign.in_lock("coral/engines/made/build.rs") and needs_sign.in_lock("coral/cli/build.rs"))
        # What the server is built with is read from the binary's manifest on: a folder of another name gives nothing, and asks nobody.
        real = needs_sign.compiler_crates(HERE.parents[1], "HEAD")
        self.assertIn("coral/std/kernels/contract-forms", real)
        said = json.loads(needs_sign.manifest_says((HERE.parent / "Cargo.toml").read_text()))
        self.assertIn("vstd", said["workspace.dependencies"])
        self.assertIn("release", said["workspace.metadata.verus"])
        self.assertEqual(said["workspace.lints"]["rust"]["unsafe_code"], "forbid")

    def test_the_code_that_calls_the_driver_asks(self):
        """The first planted change: no launch, copy or collective waits for its events. The list is the one that the
        trusted code is counted by, so a file that is new on it, or in one of its folders, asks by itself."""
        vendor, opener, wire = "std/backends/gpu/src/backend/vendor.rs", "std/backends/gpu/src/backend/open.rs", "plan/verifier/src/made.rs"
        crates = {f"{d}/Cargo.toml": f'[package]\nname = "{n}"\n' for d, n in (("std/backends/gpu", "coral-backend-gpu"), ("plan/verifier", "coral-plan-verifier"), ("core/tcb/made", "coral-made"), ("std/engine/made", "coral-engine-made"))}
        rule = '# the trusted files\n[ast.rules.tcb-inventory]\ninclude = ["core/tcb/**", "std/backends/gpu/src/**", "%s"]\nexclude = ["%s"]\n' % (wire, opener)
        inventory = needs_sign.INVENTORY.removeprefix("coral/")
        texts = {**crates, inventory: rule, wire: "fn plan_of(w: W) -> P { all(w) } // each field\n", opener: "fn open() { a() }\n",
                 vendor: "fn launch(k: &K, waits: &[Event]) {\n    for t in waits {\n        wait_event(t);\n    }\n    run(k)\n}\n"}
        base = self.commit(texts)
        more = rule.replace('"core/tcb/**"', '"core/tcb/**", "std/engine/made/src/a.rs"')
        cases = (({vendor: texts[vendor].replace("in waits", "in &waits[..0]")}, [vendor]), ({wire: "fn plan_of(w: W) -> P { most(w) }\n"}, [wire]),
                 ({"core/tcb/made/src/lib.rs": "fn new() {}\n"}, ["core/tcb/made/src/lib.rs"]), ({"std/backends/gpu/src/more.rs": "fn new() {}\n"}, ["std/backends/gpu/src/more.rs"]),
                 ({inventory: rule.replace(f', "{wire}"', "")}, [inventory]), ({inventory: rule.replace("std/backends/gpu/src/**", "std/backends/gpu/src/backend/**")}, [inventory]),
                 ({inventory: rule.replace(f'exclude = ["{opener}"]', f'exclude = ["{opener}", "{vendor}"]'), vendor: "fn launch() {}\n"}, [inventory, vendor]),
                 ({inventory: more}, []), ({inventory: more, "std/engine/made/src/a.rs": "fn new() {}\n"}, ["std/engine/made/src/a.rs"]), ({inventory: rule.replace("# the", "# all the")}, []),
                 ({opener: "fn open() { b() }\n"}, []), ({wire: "fn plan_of(w: W) -> P { all(w) } // each field, in order\n"}, []), ({"core/tcb/made/README.md": "words\n"}, []))
        for new, want in cases:
            with self.subTest([*new], want=want), mock.patch.object(needs_sign, "REPLAY_PATHS", re.compile(r"(?!)")):
                head = self.commit({**texts, **new})
                got = needs_sign.measure(self.d, base, head)
                self.assertEqual(sorted(got[0]), sorted("coral/" + f for f in want))
                if want:
                    self.assertIn(f"{len(want)} file(s) of the trusted code, by {needs_sign.INVENTORY}: coral/{sorted(want)[0]}", got[2])
            for f in {*new} - {*texts}:
                (self.d / "coral" / f).unlink()
        for bad in (rule.replace("include", "includes"), rule.replace("core/tcb/**", "core/*/src/a.rs"), "[ast"):
            with self.subTest(bad), self.assertRaisesRegex(RuntimeError, "which files are trusted is not known"):
                needs_sign.measure(self.d, base, self.commit({**texts, inventory: bad}))
        root = HERE.parent.parent
        counts, not_these = needs_sign.trusted_paths(root, "HEAD")
        self.assertTrue(all(needs_sign.trusted("coral/" + f, counts, not_these) for f in ("std/backends/gpu/src/backend/vendor/raw/launch.rs", "std/drivers/hip/src/graph.rs")))
        self.assertFalse(needs_sign.trusted("coral/" + vendor, counts, not_these), "Verus checks it")
        there = subprocess.run(["git", "-C", str(HERE), "ls-files", "-z", "--full-name", "--", ".."], capture_output=True, text=True, check=True).stdout.split("\0")
        self.assertEqual([x for x in counts | not_these if not any(f == x or x.endswith("/") and f.startswith(x) for f in there)], [])
        self.assertEqual([f for f in there if needs_sign.trusted(f, counts, not_these) and "/src/" in f and not needs_sign.PREMISE_PATHS.search(f)], [])

    def test_a_new_operator_and_a_wider_bound_ask(self):
        """What a tolerance is, and that an operator exists at all, is the claim's: it reads every impl of an operator's relation."""
        roots = self.BASE[self.ROOTS]
        add = "pub const ADD_BOUND: nat = 2;\npub struct %s;\nimpl Op for %s {\n    open spec fn rel(a: int, b: int) -> bool { a - b <= ADD_BOUND }\n}\n"
        texts = {"std/ops/dense/Cargo.toml": '[package]\nname = "coral-op-dense"\n[dependencies]\ncoral-spec = "0"\n', "std/ops/dense/src/lib.rs": "pub mod linear;\n",
                 "std/ops/dense/src/linear.rs": "use coral_spec::ops::Op;\n" + add % ("Add", "Add"),
                 self.SPEC: self.BASE[self.SPEC].replace("s.log == s.want", "forall|o: O| O::rel(s.log, s.want)") + "pub trait Op { spec fn rel(a: int, b: int) -> bool; }\n", self.ROOTS: roots}
        base = self.commit(texts)
        new = "use coral_spec::ops::Op;\n" + (add % ("Near", "Near")).replace("ADD_BOUND", "NEAR_BOUND").replace("= 2", "= 900")
        extra = {"std/ops/extra/Cargo.toml": '[package]\nname = "coral-op-extra"\n[dependencies]\ncoral-spec = "0"\n', "std/ops/extra/src/lib.rs": new}
        dense = {"std/ops/dense/src/lib.rs": "pub mod linear;\npub mod near;\n", "std/ops/dense/src/near.rs": new}
        wider = {"std/ops/dense/src/linear.rs": texts["std/ops/dense/src/linear.rs"].replace("= 2", "= 9")}
        for name, files, want in (("a wider bound", wider, {"coral_op_dense::linear::ADD_BOUND"}), ("a new file", dense, {"coral_op_dense::near::NEAR_BOUND", "coral_op_dense::near::Near::rel"}),
                                  ("a new crate", extra, {"coral_op_extra::NEAR_BOUND", "coral_op_extra::Near::rel"})):
            with self.subTest(name), mock.patch.object(needs_sign, "ROOTS", {**needs_sign.ROOTS, "sign": ["coral/"]}):
                got = needs_sign.claim_changes(self.d, base, self.commit({**texts, **files}))[0].keys()
                self.assertLessEqual(want, got)

    def test_what_makes_a_replayed_graph_asks_whether_the_plans_were_compared_again(self):
        ffi, device, closure, reads = "std/drivers/hip/src/graph.rs", "std/backends/gpu/src/device/comm.rs", "std/kernels/mi210/kernels/rocm/closure-files", "std/backends/gpu/src/capture.rs"
        texts = {"std/drivers/hip/Cargo.toml": '[package]\nname = "coral-hip-ffi"\n', ffi: "fn end_capture() { hip_end() } // ends it\n",
                 "std/backends/gpu/Cargo.toml": '[package]\nname = "coral-backend-gpu"\n', device: "fn send() { rccl_send() }\n", reads: "fn read_back() { hip_nodes() }\n",
                 closure: "libamdhip64.so 0a\n"}
        base = self.commit(texts)
        for f, a, b in ((ffi, "hip_end()", "hip_end_other()"), (device, "rccl_send()", "rccl_send_twice()"), (closure, "0a", "0b"), (None, None, None)):
            new = {f: texts[f].replace(a, b)} if f else {"std/backends/gpu/src/device/more.rs": "fn more() {}\n"}
            head = self.commit({**texts, **new})
            with self.subTest(*new):
                asks, _, read = needs_sign.measure(self.d, base, head)
                self.assertEqual(asks.keys(), {"coral/" + x for x in new})
                self.assertIn(f"1 file(s) that make or launch a replayed graph: coral/{[*new][0]}: {needs_sign.REPLAY_ASK}", read)
                self.assertNotIn("server's lock", read)
            if not f:
                (self.d / "coral/std/backends/gpu/src/device/more.rs").unlink()
        self.assertEqual(needs_sign.claim_changes(self.d, base, self.commit({**texts, ffi: "fn end_capture() { hip_end() }\n"})), ({}, ["coral/" + ffi]))
        # What refuses a graph makes none: it is the lock's, and nobody is asked about the plans.
        asks, _, read = needs_sign.measure(self.d, base, self.commit({**texts, reads: "fn read_back() { hip_other() }\n"}))
        self.assertEqual(asks.keys(), {"coral/" + reads})
        self.assertIn(f"1 file(s) of the server's lock: coral/{reads}", read)
        self.assertNotIn(needs_sign.REPLAY_ASK, read)

    def test_the_compared_replays_ask_at_their_place_and_across_the_move_to_it(self):
        """The lists, the judged lines and the card's list of runtime files are the lock's, and so is its vendor.toml. A move from a card's crate to release/replays asks nothing; one that is altered, lost or
        made executable in the same change asks."""
        was_judged = "judged.d/"
        here = {card: f"release/replays/{card}/" for card in ("mi210", "h100")}
        there = {card: f"server/devices/{card}/replays/" for card in here}
        files = {"one.txt": "gpus 1\n8 8 9 aa compared 5 bb\n", "runtime-files.toml": '# whose\nruntime_files = "a"\n', "README.md": "words\n", was_judged + "a__b.rs.txt": "judged a/b.rs 1 as 2 by me: #1\n",
                 "compared/aa.txt": "a/b.rs 2\n"}
        old = {there[card] + f: t for card in here for f, t in files.items()}
        new = {here[card] + f.replace(was_judged, "judged/"): t for card in here for f, t in files.items()}
        beside = {**self.LOCK, **self.BESIDE}

        def ask(was, now, mode=""):
            for f in {*old, *new}:
                (self.d / "coral" / f).unlink(missing_ok=True)
            base = self.commit({**beside, **was})
            for f in {*was} - {*now}:
                (self.d / "coral" / f).unlink()
            for f, t in now.items():
                (self.d / "coral" / f).parent.mkdir(parents=True, exist_ok=True)
                (self.d / "coral" / f).write_text(t)
            if mode:
                (self.d / "coral" / mode).chmod(0o755)
            asks, listed = needs_sign.claim_changes(self.d, base, self.commit(now))
            return sorted(asks), sorted(listed)
        self.assertEqual(ask(old, new), ([], []))
        at = here["mi210"]
        for f, a, b in (("one.txt", "8 8 9", "8 8 7"), ("runtime-files.toml", '"a"', '"b"'), ("judged/a__b.rs.txt", "by me", "by you"), ("compared/aa.txt", "rs 2", "rs 3")):
            changed = {**new, at + f: new[at + f].replace(a, b)}
            for was in (old, new):  # in the commit that moves them, and in any later one
                with self.subTest(f, moves=was is old):
                    self.assertEqual(ask(was, changed), (["coral/" + at + f], []))
            with self.subTest(f, lost=True):
                less = {k: v for k, v in new.items() if k != at + f}
                self.assertEqual(ask(old, less), (["coral/" + there["mi210"] + f.replace("judged/", was_judged)], []))
                self.assertEqual(ask(new, less), (["coral/" + at + f], []))
        self.assertEqual(ask(old, new, at + "one.txt"), (["coral/" + at + "one.txt"], []))
        self.assertEqual(ask(old, {**new, at + "two.txt": "gpus 2\n"}), (["coral/" + at + "two.txt"], []))
        self.assertEqual(ask(old, {**new, at + "runtime-files.toml": '# whose files\nruntime_files = "a"\n', at + "README.md": "more\n"}), ([], ["coral/" + at + "runtime-files.toml"]))
        self.assertTrue(needs_sign.in_lock("coral/std/devices/mi210/vendor.toml"))

    def test_the_files_that_make_a_graph_are_where_the_list_says(self):
        there = subprocess.run(["git", "-C", str(HERE), "ls-files", "-z", "--full-name", "--", ".."], capture_output=True, text=True, check=True).stdout.split("\0")
        found = [f for f in there if needs_sign.REPLAY_PATHS.search(f)]
        self.assertEqual([f for f in found if not needs_sign.PREMISE_PATHS.search(f)], [])
        for f in ("std/drivers/hip/src/closure.rs", "std/drivers/hip/src/graph.rs", "std/drivers/hip/src/hipblaslt.rs", "std/drivers/hip/src/lib.rs", "std/drivers/hip/src/rccl.rs", "std/drivers/hip/src/tuner.rs", "std/drivers/ffi/src/runtime.rs", "std/drivers/ffi/src/runtime/branch.rs", "std/drivers/ffi/src/runtime/cluster.rs", "std/drivers/ffi/src/opening.rs", "std/drivers/ffi/src/gpu.rs", "std/drivers/ffi/src/coll_env.rs", "std/drivers/ffi/src/coll_lib.rs", "std/drivers/ffi/src/blaslt.rs", "std/drivers/ffi/src/coll.rs", "std/drivers/ffi/src/lib_call.rs", "std/drivers/ffi/src/checks/coll.rs", "std/drivers/ffi/src/checks/env.rs", "std/drivers/ffi/src/checks/lt.rs",
                  "std/backends/hip/src/vendor.rs", "std/backends/hip/src/rccl.rs", "std/backends/cuda/src/vendor.rs", "std/drivers/hip/src/vendor.rs", "std/drivers/cuda/src/vendor.rs", "std/backends/gpu/src/device.rs", "std/backends/gpu/src/lib_words.rs", "std/backends/gpu/src/capture/needless.rs", "std/backends/gpu/src/device/comm.rs", "std/backends/gpu/src/backend/vendor.rs",
                  "runtime/runner/src/runner/runs.rs", "runtime/runner/src/runner/plan_events/grouped.rs", "runtime/execution/src/session/path/capture.rs", "runtime/runner/src/runner/packed.rs",
                  "runtime/runner/src/runner/sides/replay.rs", "runtime/runner/src/runner/sides/pack.rs", "std/kernels/mi210/kernels/rocm/closure-files",
                  *(f"std/drivers/cuda/src/{x}.rs" for x in ("closure", "cublaslt", "driver", "graph", "lib", "nccl"))):
            self.assertIn("coral/" + f, found)
            # A file that is split keeps its new half on the list. Ten small files of ffi-util have none.
            half = "coral/" + f.removesuffix(".rs") + "/half.rs"
            self.assertEqual(bool(needs_sign.REPLAY_PATHS.search(half)), f.endswith(".rs") and not re.search(r"drivers/ffi/src/(blaslt|coll|coll_env|coll_lib|gpu|lib_call|opening|checks/(coll|env|lt))\.rs", f), half)
        # In this tree: beside no file of the list is a folder of its name with a file that the list leaves out, but for tests.
        listed, halves = set(found), [f for f in there if f.endswith(".rs") and not re.search(r"(/|_)tests\.rs\Z", f)]
        self.assertEqual([f for x in found if x.endswith(".rs") for f in halves if f.startswith(x.removesuffix(".rs") + "/") and f not in listed], [])

    def test_control_a_comment_in_the_lock_is_listed(self):
        rs, toml, sh = self.SERVER + "src/unverified.rs", "config/lint-rules/claim-premises.toml", "tools/served_rustc.sh"
        for f, a, b in ((rs, "// the flag", "/* the\n flag, in more words */"), (rs, "; // the flag", ";"), (self.OPENER, "        STAND_INS\n", "  STAND_INS\n\n"),
                        (toml, "# why", "# because"), ("config/lint-rules/one-exact-one-op.toml", "# why", "# because"),
                        ("std/formats/tensor/src/numeric.rs", "// two bytes, the low one first", "// two bytes")):
            with self.subTest(f, to=b):
                self.assertEqual(self.locked({f: self.LOCK[f].replace(a, b)}), ({}, ["coral/" + f]))
        self.assertEqual(self.locked({self.SERVER + "README.md": "words\n", "tools/another_tool.py": "x = 1\n", "engines/shared/mi210/README.md": "words\n", "std/ops/dense/README.md": "words\n",
                                      "std/ops/dense/tests/words.rs": "#[test]\nfn t() {}\n",
                                      "runtime/plugin/src/names.rs": "fn name() -> u8 { 2 }\n"}), ({}, []))
        # What only looks like a comment or layout is code: inside a text, and in a file whose comments nobody reads here.
        for f, a, b in ((rs, "--unverified-test-build", "// the flag"), (rs, "not verified", "not  verified"), (sh, "# refuses a cfg", "# more")):
            with self.subTest(f, to=b):
                self.assertEqual(list(self.locked({f: self.LOCK[f].replace(a, b)})[0]), ["coral/" + f])

    def test_another_mode_asks_with_a_comment_beside_it(self):
        """A file of the lock that runs now, or that is a link: alone, and with a comment that would be listed. Control: the comment alone."""
        f = "std/devices/mi210/src/vendor.rs"
        base, path = self.commit({**self.LOCK, **self.BESIDE}), self.d / "coral" / f
        said = "// a comment\n" + self.LOCK[f]
        for text, mode, want in ((self.LOCK[f], 0o755, {"coral/" + f}), (said, 0o755, {"coral/" + f}), (said, 0o644, set())):
            with self.subTest(mode=oct(mode), comment=text == said):
                path.write_text(text)
                path.chmod(mode)
                self.assertEqual(set(needs_sign.claim_changes(self.d, base, self.commit({}))[0]), want)
        path.unlink()
        path.symlink_to("pins.rs")
        self.assertEqual(set(needs_sign.claim_changes(self.d, base, self.commit({}))[0]), {"coral/" + f})
        path.unlink()

    def test_the_locks_files_are_where_the_list_says(self):
        """A file of the lock that moves away from LOCK_PATHS would ask nobody any more."""
        there = subprocess.run(["git", "-C", str(HERE), "ls-files", "-z", "--full-name", "--", ".."], capture_output=True, text=True, check=True).stdout.split("\0")
        for f in self.LOCK:
            self.assertIn("coral/" + f, there)
            self.assertTrue(needs_sign.LOCK_PATHS.search("coral/" + f) and needs_sign.PREMISE_PATHS.search("coral/" + f), f)
        self.assertTrue(needs_sign.PREMISE_PATHS.pattern.endswith("|" + needs_sign.LOCK_PATHS.pattern))  # the lander reads the one alone
        for f, rule in needs_sign.LOCK_LINES.items():
            self.assertTrue(needs_sign.PREMISE_PATHS.search(f) and rule.search((HERE.parent.parent / f).read_text()), f)

    def test_the_guard_is_in_the_lock_with_all_it_imports(self):
        """Each module of the lander's copy: what an import anywhere in needs_sign.py names, at any depth, as its tool_closure reads it."""
        todo, seen = ["needs_sign"], set()
        while todo:
            name = todo.pop()
            if name in seen or name == "__future__":
                continue
            seen.add(name)
            self.assertTrue(needs_sign.in_lock(f"coral/tools/{name}.py") and needs_sign.PREMISE_PATHS.search(f"coral/tools/{name}.py"),
                            f"{name} is imported by the guard and is not in the lock")
            if (HERE / f"{name}.py").is_file():
                for node in ast.walk(ast.parse((HERE / f"{name}.py").read_text())):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        todo += [x.split(".")[0] for x in ([node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names])]
        self.assertGreater(seen, {"needs_sign", "claim_reach", "trust_sign", "cap_delta", "contextlib", "subprocess"})

    def test_control_a_note_or_an_owner_alone_is_listed(self):
        for a, b in (('"why"', '"why, in more words"'), ('"one"', '"two"'), ("note", "# a comment\nnote")):
            with self.subTest(b):
                self.assertEqual(self.ledger({"R.x.toml": self.ROW_X.replace(a, b)}), ({}, ["coral/" + self.LEDGER + "R.x.toml"]))
        self.assertEqual(self.ledger({"R.x.toml": self.ROW_X}), ({}, []))

    def test_a_sign_for_one_text_of_a_row_passes_no_other(self):
        """The note too, once the row asks: it is what the lead signed on."""
        new = self.ROW_X.replace('"Unresolved"', '"Trusted"\ntrust_row = "t"')
        texts = (new, new, new.replace('"t"', '"u"'), new.replace('"why"', '"because"'))
        same, again, other, note = (self.ledger({"R.x.toml": text})[0]["coral/" + self.LEDGER + "R.x.toml"] for text in texts)
        self.assertEqual(same, again)
        self.assertEqual(len({same, other, note}), 3)

    def test_a_row_that_was_no_row_can_be_mended(self):
        base = self.commit({self.LEDGER + "R.x.toml": "status\n"})
        head = self.commit({self.LEDGER + "R.x.toml": self.ROW_X})
        self.assertEqual(list(needs_sign.claim_changes(self.d, base, head)[0]), ["coral/" + self.LEDGER + "R.x.toml"])
        # The review of core/spec, which has roots of its own, asks nothing of the ledger.
        self.assertEqual(needs_sign.premise_changes(self.d, base, head), {})

    def test_what_a_root_shows_asks_without_a_line_in_the_list(self):
        """A root's own `open` that no list names must not promise less with nobody asked. A third root that is on no list
        asks when it comes, when its `open` drops one ensures, and when it shows another fn, in each form that a reader found; code alone and what the crate keeps to
        itself ask nothing, and what would hide a fn from the reader is refused."""
        root, third = self.SERVED["engines/shared/mi210/src/lib.rs"], "engines/shared/third-lm/src/lib.rs"
        manifest = {"engines/shared/third-lm/Cargo.toml": '[package]\nname = "coral-third-lm"\n[dependencies]\ncoral-runtime-serving = "0"\n'}
        two = self.commit({**self.SERVED, self.ROOTS: self.BASE[self.ROOTS].replace("outside = [", 'outside = ["C", "W", ')})
        three = self.commit({**manifest, third: root})
        asked = lambda base, **files: {x for x in needs_sign.claim_changes(self.d, base, self.commit({third.replace("lib", f): text for f, text in files.items()}))[0]  # noqa: E731
                                       if x != "coral_third_lm::Served"}
        served, alias = "pub struct Served { n: u8 }\n", "pub type Other = Served;\n"
        a_fn = lambda head, at="": f"{at}{head} {{\n{at}    begin(c)\n{at}}}\n"  # noqa: E731
        block = lambda of, head: served + f"{of} {{\n{a_fn(head, '    ')}}}\n"  # noqa: E731
        with mock.patch.object(needs_sign, "lock_changes", return_value=({}, [])):
            self.assertEqual(asked(two, lib=root), {"coral_third_lm::open"})
            for line in ("        coral_runtime_serving::opened::receipts_right(r, c),\n", "        !c.others ==> c.keys == 7,\n"):
                self.assertIn(line, root)
                self.assertEqual(asked(three, lib=root.replace(line, "")), {"coral_third_lm::open"})
            self.assertEqual(asked(three, lib=root.replace("opened::open(c)", "opened::open(c.clone())")), set())
            for text, asks in ((served + a_fn("pub fn any(c: C) -> Served"), {"any"}), (served + alias + a_fn("pub fn any(c: C) -> Other"), {"any", "Other"}),
                               (served + a_fn("pub fn any(c: C) -> (\n    r: Served\n)"), {"any"}), (served + a_fn("pub fn any(c: C, to: &mut Served)"), {"any"}),
                               (block("impl Served", "pub fn any(c: C) -> Self"), {"Served::any"}), (block("impl Served", "pub fn any(&mut self, c: C)"), {"Served::any"}),
                               (block("impl TryFrom<C> for Served", "fn try_from(c: C) -> Result<Served, W>"), {"Served::try_from"}), (block("pub mod alt", "pub fn any(c: C) -> W"), {"alt::any"}),
                               (block("impl Calls for Served", "fn any(&mut self, c: C)"), {"Served::any"}),
                               (a_fn("pub(crate) fn any(c: C) -> W"), set()), (a_fn("fn any(c: C) -> W"), set()), (block("impl Served", "fn any(c: C) -> Self"), set())):
                with self.subTest(text):
                    self.assertEqual(asked(three, lib=root.replace("verus! {\n", "verus! {\n" + text, 1)) - {"coral_third_lm::Other"}, {f"coral_third_lm::{x}" for x in asks - {"Other"}})
            # A server calls a session through a trait: the promise may stand on the impl alone.
            says = root + block("impl Calls for Served", "fn any(&mut self, c: C)\n        ensures\n            c.others,\n   ")
            self.assertIn("            c.others,\n", says)
            self.assertEqual(asked(self.commit({third: says}), lib=says.replace("            c.others,\n", "            true,\n")), {"coral_third_lm::Served::any"})
            for text, why in (("pub use coral_runtime_serving::opened::open as any;\n", "`pub use coral_runtime_serving`"), ("#[inline] pub fn any(c: C) -> W { c }\n", "`fn any`, on a line"),
                              (served + "impl Served {\n    pub fn any(c: C) {\n    }\n}\nimpl Calls for Served {\n    fn any(c: C) {\n    }\n}\n", "coral_third_lm::Served::any is there 2 times"),
                              ("opens!{ any }\n", "the macro `opens!`"), ("#[macro_export]\nmacro_rules! more { () => { } }\n", "the macro `macro_rules!`")):
                with self.subTest(why), self.assertRaisesRegex(RuntimeError, f"third-lm/src/lib.rs: {why}"):
                    asked(three, lib=root + text)
            self.assertEqual(asked(three, lib="mod alt;\npub use alt::any;\n" + root, alt=a_fn("pub fn any(c: C) -> W")), {"coral_third_lm::alt::any"})

    def test_a_claim_not_read_whole_is_an_error(self):
        """Never {}: a name nobody defines, a root that is gone, a directory or a crate that is not there."""
        self.session()
        lib, root = "coral_runtime_execution::session::theorem_end", (self.ROOTS, 'contracts = ["coral_runtime_execution::session', 'contracts = ["coral_runtime_execution::other')
        for edits, why in ((((self.PRODUCER, "r.deep", "made_by_no_one(r)"),), "`made_by_no_one`, read by coral_runtime_execution::session::producer::deep"),
                           (((self.PRODUCER, "r.deep", "r.deep == Gone::X"),), "`X`, read by"),
                           (((self.PRODUCER, "verus! {", "use crate::names::nowhere;\nverus! {"), (self.PRODUCER, "r.deep", "nowhere(r)")), "`nowhere`"),
                           (((self.SERVES, "verus! {", "broadcast group g { the_end }\nverus! {"), (self.SERVES, "    the_end(r);\n", "")),
                            "`the_end`, read by coral_runtime_execution::session::serves"),
                           ((root,), "root coral_runtime_execution::other::theorem_end .* is defined nowhere"),
                           ((("std/engine/src/session.rs", "theorem_end", "theorem_last"),), f"root {lib} .* is defined nowhere"),
                           (((self.ROOTS, 'sign = [', 'sign = ["coral/std/gone/", '),), "directory coral/std/gone/ .* holds no source"),
                           ((("std/engine/Cargo.toml", "[package]", "[workspace]"),), "no Cargo.toml in coral/std/engine names its crate")):
            with self.assertRaisesRegex(RuntimeError, why, msg=why):
                self.asked(*edits)
        got = self.cli(self.base, "HEAD")
        self.assertEqual((got.returncode, got.stdout), (2, ""))
        # What says itself where it comes from is no error; a name listed as another library's asks once, for the list.
        for to in ("forall|i: int, f: spec_fn(int) -> bool| f(i)", "vstd::x::y(r)", "r matches R::Some(v)", "u8::MAX > 1", "r->Got_0"):
            self.asked((self.PRODUCER, "r.deep", to), (self.ROOTS, 'outside = []', 'outside = ["R"]'))
        self.assertEqual(set(self.asked((self.ROOTS, 'outside = []', 'outside = ["R"]'))), {needs_sign.ROOTS_FILE})

    def test_an_array_in_a_signature_does_not_end_it(self):
        """The `;` of `[u8; 32]` in a signature must not end the definition, or its body is never read."""
        self.session()
        at, array = "coral_runtime_execution::session::", "    &&& pages(r)\n    &&& at(r, r.key) && r.key.low(1)\n"
        fns = """spec fn at(r: R, k: [[u8; 4]; 8]) -> bool { sealed::<4>(r) }
spec fn sealed<const N: usize>(r: R) -> bool { r.sealed == N }
impl Low for [u8; 4] {
    open spec fn low(self, n: int) -> bool { self[0] > n }
}
"""
        self.BASE = {**self.SESSION, self.PRODUCER: self.SESSION[self.PRODUCER].replace("    &&& pages(r)\n", array).replace("spec fn deep", fns + "spec fn deep"),
                     self.SERVES: self.SESSION[self.SERVES].replace("lemma_serves(r: R)\n", "lemma_serves(r: R, d: [u8; 32])\n").replace(
                         "proof fn lemma_top(r: R)\n    requires\n        top_ok(r),\n        open_serving(r),\n{", "proof fn lemma_top(r: R, d: [u8; 32]) requires top_ok(r) {")}
        self.base = self.commit(self.BASE)
        for f, a, b, key in ((self.PRODUCER, "sealed::<4>(r)", "true", "producer::at"), (self.PRODUCER, "r.sealed == N", "r.sealed >= N", "producer::sealed"),
                             (self.PRODUCER, "self[0] > n", "true", "producer::_::low"), (self.SERVES, "requires top_ok(r)", "requires true", "serves::lemma_top"),
                             (self.SERVES, "r.top", "true", "serves::top_ok")):
            self.assertEqual(set(self.asked((f, a, b))), {at + key}, b)

    def test_what_a_macro_generates_is_read(self):
        self.session()
        macro = """macro_rules! two {
    ($all:ident, $put:ident) => {
        verus! {
            pub closed spec fn $all(r: R) -> bool { r.made }
            fn $put() { let x = 1; }
        }
    };
}
two!(all_of, put_of);
"""
        self.BASE = {**self.SESSION, self.PRODUCER: macro + self.SESSION[self.PRODUCER].replace("r.deep", "all_of(r)")}
        self.base = self.commit(self.BASE)
        self.assertEqual(set(self.asked((self.PRODUCER, "r.made", "true"))), {"coral_runtime_execution::session::producer::all_of"})
        self.assertEqual(self.asked((self.PRODUCER, "let x = 1", "let x = 2")), {})  # control: what it generates beside it

    def test_an_empty_answer_says_what_was_read(self):
        got = self.cli(self.base, self.commit({self.EMIT: self.BASE[self.EMIT] + "// more\n"}))
        self.assertEqual((got.returncode, got.stdout), (0, "{}\n"))
        self.assertRegex(got.stderr, r"^needs_sign.py --premises: read [1-9]\d+ definitions from 3 roots, [1-9]\d* of them the Core lead's: 0 ask for a sign, 0 more changed and ask for none$")

    def test_a_contract_is_the_first_fn_of_its_name(self):
        """And its file is searched once, however many of its fns are asked for (a search for each took half of the lander's check)."""
        text = """// fn a is not here
mod x { fn a() }
    pub proof fn ab(n: int)
        ensures n > 0,
    {
    }
    proof fn a(n: int)
        ensures n > 1,
    {
    }
proof fn a(n: int)
    ensures n > 2,
{
}
fn short();
"""
        reach, t = needs_sign.claim_reach, needs_sign.claim_reach.Tree(self.d, self.base)
        t.text[("m",)] = ("m.rs", text)
        reach.fns.cache_clear()
        for name, want in (("ab", "(n:int)ensuresn>0,"), ("a", "(n:int)ensuresn>1,"), ("b", None), ("short", "()")):
            t.add_contract(f"m::{name}")
            self.assertEqual(t.defs.get(f"m::{name}"), want, name)
        self.assertEqual(reach.fns.cache_info().misses, 1)

    def test_nothing_readable_is_never_no_change(self):
        with self.assertRaisesRegex(RuntimeError, "root coral_clean_serve::theorem::deploy_closure::deploy_open .* is defined nowhere"):
            self.asked((self.THEOREM, "spec fn deploy_open", "spec fn deploy_all"))
        self.assertEqual(self.cli("0" * 40, self.base).returncode, 2)

    def cli(self, *a):
        return subprocess.run([sys.executable, str(HERE / "needs_sign.py"), "--premises", *a, "--git-dir", str(self.d)],
                              capture_output=True, text=True)

    def test_a_list_that_mains_reader_cannot_read_lands_after_the_reader(self):
        """A list and the reader that it needs can come in one change: the lander, which measures with main's, must not refuse it signed."""
        tools = {f"tools/{f.name}": f.read_text() for f in HERE.glob("*.py") if f.name in {"needs_sign.py", "claim_reach.py", "trust_sign.py", "cap_delta.py", "generated_refresh.py"}}
        reads = "if len(q) > 1 and not call and q[-2:] in self.contracts and ("
        self.assertIn(reads, tools["tools/claim_reach.py"])
        old = {**tools, "tools/claim_reach.py": tools["tools/claim_reach.py"].replace(reads, "if False and (")}
        roots = self.BASE[self.ROOTS].replace("contracts = [", 'contracts = ["coral_spec::ops::Owner::open", ').replace("outside = [", 'outside = ["call_ensures", ')
        self.assertNotEqual(roots, self.BASE[self.ROOTS])
        named = {self.ROOTS: roots, self.SPEC: self.BASE[self.SPEC].replace("s.log == s.want", "call_ensures(Owner::open, (1,), s.o)")
                 + "pub struct Owner { pub n: u8 }\nimpl Owner {\n    pub fn open(n: u8) -> (o: Owner)\n        ensures\n            o.n == n,\n    {\n        Owner { n }\n    }\n}\n"}
        main = self.commit({**self.BASE, **old})
        both = self.commit({**named, "tools/claim_reach.py": tools["tools/claim_reach.py"]})
        self.assertRegex(needs_sign.unread_by_main(self.d, main, main, both), "`open`, read by coral_spec::ops::served, is defined nowhere")
        reader = self.commit({**self.BASE, **tools})
        self.assertIsNone(needs_sign.unread_by_main(self.d, main, main, reader))  # the reader alone
        self.assertIsNone(needs_sign.unread_by_main(self.d, reader, reader, self.commit(named)))  # then the list
        self.assertIsNone(needs_sign.unread_by_main(self.d, main, main, self.commit({**self.BASE, **old, self.OTHER: "// more\n"})))
        refuses = "gc.disable()  # one short run"  # a guard that refuses a form, and a change that brings the form with a guard that takes it
        self.assertIn(refuses, tools["tools/needs_sign.py"])
        strict = tools["tools/needs_sign.py"].replace(refuses, f'if "a new form" in (text_at(a.git_dir, a.premises[1], "coral/{self.E2E}") or ""):\n            return 2\n        {refuses}')
        main = self.commit({**self.BASE, **tools, "tools/needs_sign.py": strict})
        self.assertEqual(needs_sign.unread_by_main(self.d, main, main, self.commit({**tools, self.E2E: self.BASE[self.E2E] + "// a new form\n"})), "exit 2")

    def test_the_landers_read(self):
        """A sign holds for a later head exactly when that head makes the same change: the digests say so."""
        served = lambda to: {**self.BASE, self.SPEC: self.BASE[self.SPEC].replace("s.log == s.want", to)}  # noqa: E731
        one = self.commit(served("true"))
        two = self.commit({self.OTHER: "// moved on\n"})
        got = [json.loads(self.cli(self.base, h).stdout) for h in (one, two)]
        self.assertEqual(got[0], got[1])
        self.assertEqual(list(got[0]), ["coral_spec::ops::served"])
        three = self.commit(served("s.log != s.want"))
        self.assertNotEqual(json.loads(self.cli(self.base, three).stdout), got[0])

    def test_the_block_names_them(self):
        out = needs_sign.block([], lambda: self.fail("the body is not asked"), ["open_a", "shape"])
        self.assertIn("NEEDS-SIGN: 1 lead action(s)", out[0])
        self.assertIn("core_sign.sh <PR> <head sha> premise '2 ", out[1])

