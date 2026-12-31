"""The layers, the lint rules and the planted faults move to folders of config/, and a commit from before that has them elsewhere. Run by tools/test_bar.py.

A reader that looks at today's place alone finds nothing in such a commit, and says so to nobody: it compares with an empty list, and what is lost is not seen. Each reader is
asked here about a commit with the old places beside one with the new, and about a rule that was loosened in the same move. A move is one commit: files at both places are refused by all."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import assumed_changes
import cap_delta
import claim_reach
import merged_signs
import move_rights
import needs_sign
import trust_sign

LAYERS, RULES, FAULTS = claim_reach.MOVED_FOLDERS
ROOTS = {LAYERS: "stra" + "ta.toml", RULES: "verus" + "-lint.toml", FAULTS: ".verus" + "-mutants.toml"}  # from parts: no edit of the real files runs this suite
LEDGER = json.dumps(trust_sign.ALLOWED_LEDGER["path"])
FILES = {
    f"{LAYERS}/100-core.toml": '[[layer]]\nname = "core"\ndir = "core"\nmay_depend_on = []\n',
    f"{RULES}/crate-classes.toml": '[ast.rules.crate-classes]\nproposer = []\ntrusted = ["core/bytes"]\nshell = []\n',
    f"{RULES}/tcb-inventory.toml": '[ast.rules.tcb-inventory]\ninclude = ["core/bytes/**"]\nexclude = []\n',
    f"{RULES}/tcb-words.toml": '[ast.rules.tcb-words]\nkind = "tcb_boundary"\nforbid = ["unsafe"]\nexclude = ["core/bytes/**"]\n',
    f"{RULES}/size-hard.toml": '[ast.rules.size-hard]\nmax_lines = 2000\n',
    f"{RULES}/proof-reachable.toml": '[ast.rules.proof-reachable]\nkind = "proof_reachable"\nroots = ["a"]\n',
    f"{RULES}/witness.toml": f'[ast.rules.witness]\nkind = "require_witness"\ntrusted = ["a"]\ntrusted_ledger = {{ path = {LEDGER}, columns = ["Premise"] }}\n',
    f"{FAULTS}/PF-bytes.mut-a.toml": '[planted_features.expect."PF-bytes.mut-a"]\nsite = "core/bytes/src/lib.rs::f"\n',
    "coral/core/bytes/Cargo.toml": '[package]\nname = "bytes"\n',
    "coral/core/bytes/src/lib.rs": "fn f() {}\n",
}


class FoldersThatMoved(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="folders-that-moved."))
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        self.ws = self.d / "coral"
        self.before, self.after = self.commit(old=True), self.commit()

    def commit(self, old: bool = False, copies: tuple[str, ...] = (), notes: tuple[str, ...] = (), drop: tuple[str, ...] = (), lay: dict[str, str] | None = None, **changed: str) -> str:
        """A commit of FILES, at the old places or at today's; `changed`: the text of the one file whose name has that word; `copies`: these stand as they were at the old place too;
        `notes`: these are laid beside them; `drop`: these are not at their place; `lay`: and these are laid beside all."""
        for path in self.d.iterdir():
            if path.name != ".git":
                shutil.rmtree(path)
        at = claim_reach.as_before if old else str
        files = {at(f): next((new for word, new in changed.items() if word in f), text) for f, text in FILES.items() if f not in drop}
        files |= {f"coral/{root}": f'include = ["{at(folder + "/x")[len("coral/"):-len("/x")]}"]\n' for folder, root in ROOTS.items()}
        files |= {claim_reach.as_before(f): FILES[f] for f in copies} | dict.fromkeys(notes, "notes\n") | (lay or {})
        for f, text in files.items():
            (self.d / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / f).write_text(text)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A", "-f"], check=True)
        subprocess.run([*git, "commit", "-qm", "c"], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def same(self, read) -> object:
        """What `read` finds at a commit from before the move, which is what it finds behind it, and not nothing."""
        was, now = read(self.before), read(self.after)
        self.assertTrue(was)
        self.assertEqual(was, now)
        return was

    def test_every_file_goes_there_and_back(self):
        for f in FILES:
            self.assertEqual(claim_reach.as_today(claim_reach.as_before(f)), f)
        self.assertEqual(claim_reach.as_today("coral/core/x.toml"), "coral/core/x.toml")

    def test_the_lists_that_a_moved_file_may_lose_are_read(self):
        lists = lambda rev: {f: t for f, t in move_rights.texts(self.ws, rev).items() if f.startswith((LAYERS, RULES))}  # noqa: E731
        self.assertEqual(len(self.same(lists)), 7)
        with mock.patch.dict(claim_reach.MOVED_FOLDERS, dict.fromkeys(claim_reach.MOVED_FOLDERS, "coral/nowhere")):  # negative control: without the old places the commit has no list, so none is lost
            self.assertEqual(lists(self.before), {})

    def test_the_sign_guard_reads_layers_rules_and_trusted_files(self):
        self.assertIn(("layer", "core"), self.same(lambda rev: {k: v for k, v in needs_sign.layers_at(self.d, rev)[0].items() if k[1] != "include"}))
        self.assertEqual(self.same(lambda rev: needs_sign.layers_at(self.d, rev)[1]), {"core/bytes": "trusted"})
        self.assertIn("tcb-words", self.same(lambda rev: {k: v[0] for k, v in needs_sign.rules_at(self.d, rev).items() if k != needs_sign.ALL_RULES}))
        self.assertEqual(self.same(lambda rev: needs_sign.trusted_paths(self.d, rev)), ({"coral/core/bytes/"}, set()))

    def asked(self, head: str, base: str = "") -> set[str]:
        base = base or self.before
        changed = needs_sign.changed_files(self.d, base, head)
        return set(needs_sign.lock_changes(self.d, base, head, changed)[0]) - {f"coral/{root}" for root in ROOTS.values()}  # each names its folder, so the move itself is asked there

    def test_a_move_alone_asks_nothing_and_a_rule_loosened_in_it_asks(self):
        self.assertEqual(self.asked(self.after), set())
        loose = self.commit(words=FILES[f"{RULES}/tcb-words.toml"].replace('"core/bytes/**"', '"core/bytes/**", "std/**"'))
        self.assertEqual(self.asked(loose), {f"{RULES}/tcb-words.toml"})
        less = self.commit(inventory=FILES[f"{RULES}/tcb-inventory.toml"].replace("bytes", "other"))
        self.assertIn(f"{RULES}/tcb-inventory.toml", self.asked(less))
        plain = self.commit(classes=FILES[f"{RULES}/crate-classes.toml"].replace('"core/bytes"', ""))
        self.assertIn(f"{RULES}/crate-classes.toml", self.asked(plain))

    def readers(self, folder: str, rev: str) -> dict:
        """Every reader of `folder` at commit `rev`, which is the tree on the disk too."""
        lint = {"trust_sign": lambda: trust_sign.touched_assumptions(self.ws, self.before, rev), "cap_delta": lambda: cap_delta.hard_texts_at(self.ws, rev), "cap_delta, the disk": lambda: cap_delta.hard_texts_at(self.ws, None),
                "cap_delta, one file": lambda: cap_delta.file_at(self.ws, rev), "merged_signs": lambda: merged_signs.Trusted(self.ws, [self.before, rev])}
        return {"needs_sign": lambda: needs_sign.lock_changes(self.d, self.before, rev, needs_sign.changed_files(self.d, self.before, rev)),
                **({"move_rights": lambda: move_rights.texts(self.ws, rev)} if folder != FAULTS else {}), **(lint if folder == RULES else {})}

    def test_a_folder_that_is_moved_by_half_is_refused_by_every_reader(self):
        """One file left behind, that nobody touched, or added there by a branch from before the move: the error names it and says where it goes. A copy beside the moved file is no better."""
        left = [f"{RULES}/crate-classes.toml", f"{RULES}/size-hard.toml", f"{RULES}/tcb-words.toml", f"{LAYERS}/100-core.toml", f"{FAULTS}/PF-bytes.mut-a.toml"]
        for f in left:
            folder = f.rsplit("/", 1)[0]
            for what, other in (("left", {f.replace(".toml", "-2.toml"): ""}), ("a copy", {f: FILES[f]})):
                rev = self.commit(copies=(f,), drop=(f,), lay=other)
                says = f"git mv {claim_reach.as_before(f)} {f}"
                for name, read in self.readers(folder, rev).items():
                    with self.subTest(f, what=what, reader=name), self.assertRaises(Exception) as e:
                        read()
                    self.assertIn(says, str(e.exception))

    def test_a_file_added_at_an_old_place_is_refused_whatever_else_changes(self):
        """The whole question that the lander asks. A planted fault and a rule of size are no files of the claim, so the guard has a short way out for them; it looks at the folders before."""
        for f in (f"{FAULTS}/PF-bytes.mut-a.toml", f"{RULES}/size-hard.toml", f"{LAYERS}/100-core.toml"):
            old = claim_reach.as_before(f).replace(".toml", "-new.toml")
            head = self.commit(lay={old: ""})
            with self.subTest(f), self.assertRaisesRegex(RuntimeError, f"git mv {old} "):
                needs_sign.measure(self.d, self.after, head)

    def test_a_whole_folder_at_either_place_is_refused_by_none(self):
        for rev in (self.before, self.after):
            for folder in claim_reach.MOVED_FOLDERS:
                for name, read in self.readers(folder, rev).items():
                    with self.subTest(folder, rev=rev, reader=name):
                        read()

    def test_a_file_that_is_no_rule_moves_no_folder(self):
        """A README laid at today's place before the move: were the folder taken for moved, no layer and no rule would be read, and no right that is gained would be seen."""
        head = self.commit(old=True, notes=(f"{LAYERS}/README.md", f"{RULES}/README.md"))
        for read in (lambda rev: move_rights.texts(self.ws, rev), lambda rev: needs_sign.rules_at(self.d, rev), lambda rev: needs_sign.layers_at(self.d, rev), lambda rev: needs_sign.trusted_paths(self.d, rev),
                     lambda rev: cap_delta.hard_texts_at(self.ws, rev)):
            self.assertEqual(read(head), read(self.before))
            self.assertTrue(read(head))
        self.assertEqual(cap_delta.hard_texts_at(self.ws, None), cap_delta.hard_texts_at(self.ws, head))
        self.assertEqual(self.asked(head), set())

    def test_a_ceiling_that_is_gone_from_the_moved_folder_is_named(self):
        base = cap_delta.hard_texts_at(self.ws, self.before)
        gone = self.commit(drop=(f"{RULES}/size-hard.toml",))
        for rev in (gone, None):
            self.assertIn("the rule `size-hard` is gone", "".join(cap_delta.hard_ratchet(cap_delta.hard_texts_at(self.ws, rev), base)))
        self.commit(old=True)
        (self.d / RULES).mkdir(parents=True)  # an empty folder on the disk is no place of the rules
        self.assertEqual(cap_delta.hard_texts_at(self.ws, None), base)

    def test_what_stands_at_neither_place_is_named(self):
        """Never an empty list that nothing is held against."""
        for old in (True, False):
            base = self.before if old else self.after
            for folder in claim_reach.MOVED_FOLDERS:
                with self.subTest(folder, old=old):
                    gone = self.commit(old=old, drop=tuple(f for f in FILES if f.startswith(folder)))
                    with self.assertRaisesRegex(RuntimeError, f"no .toml file stands in {folder}"):
                        self.asked(gone, base)
            some = tuple(f"{RULES}/{x}.toml" for x in ("tcb-words", "crate-classes", "tcb-inventory"))
            self.assertLessEqual({*some}, {claim_reach.as_today(f) for f in self.asked(self.commit(old=old, drop=some), base)})  # its folder stands, and it does not
            self.assertIn("witness-trusted witness", trust_sign.touched_assumptions(self.ws, base, self.commit(old=old, drop=(f"{RULES}/witness.toml",))))

    def test_a_moved_crate_that_no_layer_holds_any_more_is_named(self):
        texts, move = move_rights.texts(self.ws, self.before), [("core/bytes/src/lib.rs", "x/src/lib.rs")]
        for was, now, want in (("core/bytes", "std/bytes", True), ("core/bytes", "tests/external/bytes", True), ("tests/external/bytes", "tests/external/more/bytes", False)):
            with self.subTest(now):
                got = move_rights.gained(move, move_rights.Layers(texts, {"bytes": was}), move_rights.Layers(texts, {"bytes": now}))
                self.assertEqual(got, {"bytes": ["anything, for no layer holds it any more"]} if want else {})

    def test_the_trust_of_a_commit_is_read_once(self):
        trust_sign.config_trusted.cache_clear()
        for _ in range(3):
            trust_sign.config_trusted(self.ws, self.before)
        self.assertEqual(trust_sign.config_trusted.cache_info().misses, 1)

    def test_the_tree_on_the_disk_is_read_at_either_place(self):
        rel = f"{RULES.removeprefix('coral/')}/crate-classes.toml"
        for old in (True, False):
            with self.subTest(old=old):
                rev = self.commit(old=old)
                self.assertIn("trusted", cap_delta.file_at(self.ws, None)(rel))
                self.assertEqual(cap_delta.hard_texts_at(self.ws, None), cap_delta.hard_texts_at(self.ws, rev))
                self.assertEqual(set(cap_delta.ratchet_config_at(self.ws, None)["instances"]), {"proof-reachable"})

    def test_the_assumptions_are_read_where_a_commit_has_them(self):
        """A commit from before a move has them at an earlier place: a move alone is the same text, and a weaker one behind the move asks."""
        text = {"a": "| `a` | premise A; scope A. |\n", "b": "| `b` | premise B; only on this machine. |\n"}
        at = lambda folder, **t: {f"coral/{folder}/{n}.md": v for n, v in t.items()}  # noqa: E731
        self.assertEqual(len(trust_sign.EARLIER_ASSUMPTIONS_DIRS), 2)
        for was in trust_sign.EARLIER_ASSUMPTIONS_DIRS:
            with self.subTest(was):
                base = self.commit(lay=at(was, **text))
                moved = self.commit(lay=at(trust_sign.ASSUMPTIONS_DIR, **text))
                weaker = self.commit(lay=at(trust_sign.ASSUMPTIONS_DIR, a=text["a"], b="| `b` | premise B. |\n"))
                self.assertEqual(trust_sign.assumptions_dir(self.ws, base), was)
                self.assertEqual(trust_sign.touched_assumptions(self.ws, base, moved), [])
                self.assertEqual(trust_sign.touched_assumptions(self.ws, base, weaker), ["b"])
                self.assertEqual(trust_sign.assumption_delta(self.ws, base, moved, "b"), [])
                self.assertTrue(trust_sign.assumption_delta(self.ws, base, weaker, "b"))
                self.assertIn("coral/trust/assumptions/a.md", claim_reach.Tree._files(self.d, base))
        for folder in ("assumptions", "rows"):  # the sign's list of changed assumptions, at either place
            self.assertTrue(assumed_changes.TRUST_ASSUMPTIONS.match(f"coral/trust/{folder}/a.md"), folder)
        lost = self.commit(lay=at("trust/elsewhere", **text))
        with self.assertRaisesRegex(RuntimeError, "in none of the places"):
            trust_sign.touched_assumptions(self.ws, lost, lost)
        with self.assertRaisesRegex(RuntimeError, "in no place where the trust assumptions are read"):
            claim_reach.Tree._files(self.d, lost)

    def test_a_planted_fault_is_no_list(self):
        for rev in (self.before, self.after):
            self.assertEqual([f for f in move_rights.texts(self.ws, rev) if "PF-" in f], [])
        self.assertEqual(move_rights.lists({f"{FAULTS}/PF-bytes.mut-a.toml": '[[edit]]\nfile = "core/bytes/src/lib.rs"\n'}), {})

    def test_a_branch_that_edits_a_rule_at_its_old_place_asks(self):
        head = self.commit(old=True, words=FILES[f"{RULES}/tcb-words.toml"].replace('"unsafe"', ""))
        self.assertTrue(all(needs_sign.PREMISE_PATHS.search(f) for f in needs_sign.changed_files(self.d, self.before, head)))
        self.assertEqual(self.asked(head), {f"{RULES}/tcb-words.toml"})

    def test_the_trust_of_a_witness_is_read(self):
        self.assertEqual(set(self.same(lambda rev: trust_sign.config_trusted(self.ws, rev))), {"witness"})

    def test_the_ratchets_read_the_base(self):
        rel = f"{RULES.removeprefix('coral/')}/crate-classes.toml"
        self.assertIn("trusted", self.same(lambda rev: cap_delta.file_at(self.ws, rev)(rel)))
        self.assertEqual(set(self.same(lambda rev: cap_delta.hard_texts_at(self.ws, rev))), {"size-hard.toml"})
        self.assertEqual(set(self.same(lambda rev: cap_delta.ratchet_config_at(self.ws, rev)["instances"])), {"proof-reachable"})
        big = '[ast.rules.size-hard]\n[ast.rules.size-hard-x]\nmax_file_lines = 2400\n'
        raised = self.commit(hard=big.replace("2400", "2600"))
        self.assertIn("ceiling raised from 2400 to 2600", "".join(cap_delta.hard_ratchet(cap_delta.hard_texts_at(self.ws, raised), cap_delta.hard_texts_at(self.ws, self.commit(old=True, hard=big)))))
        configs = [cap_delta.ratchet_config_at(self.ws, rev) for rev in (self.after, self.before)]
        self.assertEqual(cap_delta.allow_ratchet(*configs), [])
        less = self.commit(reachable=FILES[f"{RULES}/proof-reachable.toml"].replace('["a"]', "[]"))
        self.assertTrue(cap_delta.allow_ratchet(cap_delta.ratchet_config_at(self.ws, less), configs[1]))
