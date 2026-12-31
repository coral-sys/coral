"""Lint controls: class CheckedRoots (run by tools/test_lint.py; shared harness in lint_harness.py). What a checked root is, is said by its place, engines/shared or engines/<model>/<card>-session, in three tools and three rules. They mean the same places,
every crate that implements RootPicks stands at one, and a new crate at one is judged with no edit."""

from __future__ import annotations

import re

import api_safety
import hygiene
from lint_harness import WS, Base, crate_path

PLACES = ("engines/shared/card", "engines/planted/card-session", "engines/planted/card-form-speculative-session")
BESIDE = ("engines/planted/card", "engines/planted/session", "engines/planted/card-sessions", "engines/sharedx/card", crate_path("coral-runtime-session"))


class CheckedRoots(Base):
    def test_the_three_tools_mean_the_same_places(self):
        import claim_reach  # here: the module reads the whole tree's tools as it is loaded, and the bar's plan loads this file
        a_pick = {"message": api_safety.PICKS, "spans": [{"is_primary": True, "file_name": "lib.rs", "line_start": 1, "column_start": 1}]}
        for at in (*PLACES, *BESIDE):
            with self.subTest(at):
                self.assertEqual({bool(hygiene.CHECKED_ROOT.match(at)), bool(api_safety.picked([a_pick], at, lambda f: "impl RootPicks for Planted {\n}\n")), bool(claim_reach.OF_ROOT.match(f"coral/{at}/src/lib.rs"))}, {at in PLACES})

    def test_every_crate_with_picks_stands_at_one(self):
        with_picks = {f.relative_to(WS).as_posix().split("/src/")[0] for top in ("std", "engines") for f in (WS / top).glob("**/src/**/*.rs") if re.search(r"(?m)^impl RootPicks for ", f.read_text())}
        self.assertGreaterEqual(len(with_picks), 4)
        self.assertEqual({at for at in with_picks if not hygiene.CHECKED_ROOT.match(at)}, set())
        self.assertEqual(with_picks - {f.parent.relative_to(WS).as_posix() for f in hygiene.roots(WS)}, set())

    def test_a_new_session_crate_is_judged_with_no_edit(self):  # each rule by a fault of its own
        at = "engines/planted/mi210-session"
        self.t.new_crate(at, "coral-planted-session", files={"src/lib.rs": "pub trait Planted {}\n"})
        self.only_new("serving-surface", "`pub trait Planted`")
        self.assertTrue(any(f"{at}/Cargo.toml" in e and "check-api-safety" in e for e in hygiene.check_api_safety(self.t.root)))

    def test_a_plain_crate_among_the_shared_roots_is_refused(self):
        at = "engines/shared/planted"
        self.t.new_crate(at, "coral-planted-shared")
        errs = hygiene.check_api_safety(self.t.root)
        self.assertEqual([e for e in errs if f"{at}/Cargo.toml" not in e or "check-api-safety" not in e], [])
        self.assertEqual(len(errs), 1)
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_an_application_beside_one_stays_an_application(self):
        app = crate_path("coral-llama31-mi210", "src/lib.rs")
        self.t.append(app, "vstd::prelude::verus! { proof fn planted() {} }\n")
        found = [e for e in self.new_findings(("engines-no-proof",)) if app in e]
        self.assertTrue(found)

    def test_a_root_holds_the_code_of_its_own_vendor_alone(self):  # by the card in its folder's name
        root = crate_path("coral-qwen36-h100-fp8-session")
        self.t.add_dep(root, crate_path("coral-backend-hip"))
        self.assertTrue(any(f"{root} holds `hip`'s code" in e for e in hygiene.check_own_vendor(self.t.root)))

    def test_a_root_uses_no_application_and_no_other_root(self):
        root = crate_path("coral-qwen36-h100-fp8-session")
        for other in self.cases((crate_path("coral-deepseek4-h100-session"), crate_path("coral-qwen36-h100-fp8"))):
            with self.subTest(other=other):
                self.t.add_dep(root, other)
                self.assertTrue(any("`coral-qwen36-h100-fp8-session` -> " in e for e in self.t.strata()))
