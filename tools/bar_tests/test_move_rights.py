"""A move gains no right and loses no guard: tools/move_rights.py (lint.sh gate rights). Run by tools/test_bar.py.

Each planted control is a move of made-up files between made-up lists or layers, with the list or the right that has to be named; beside it stands the
same move with the list following. MoveRights needs no git; MoveRightsTree reads the lists of this tree. The move of a whole folder is in
test_bar_moved_paths_keep_rules.py."""

from __future__ import annotations

import re
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from bar_harness import HERE

import claim_reach
import move_rights

WS = HERE.parent
# Built from parts: a literal would have every edit of the real file, or of any file under the real folder, run this suite.
STRATA, LAYERS_IN, RULES_IN = "strata" + ".toml", "config/" + "layers", "config/" + "lint-rules"
AT_ROOT = "tests"
RULE, TOOL = f"coral/{RULES_IN}/r.toml", "coral/tools/fx.py"
OLD, NEW = "std/fx/src/a.rs", "core/fy/src/a.rs"
TESTS = {"coral/verus-lint.toml": '[ast]\ntest_files = ["*/**/tests/**", "**/tests.rs"]\n'}


def rule(more: str) -> dict[str, str]:
    return {RULE: f"[ast.rules.r]\n{more}\n"}


class JudgedBeside(unittest.TestCase):
    """A crate that moves to tests/ is spared by the `test_callers` of the server's rule. That is no loss where the instance that JUDGED_BESIDE names judges the checks in it, and only there."""

    (NAME, BESIDE), = move_rights.JUDGED_BESIDE.items()
    SAYS = 'kind = "k"\nsites = ["s"]\n'
    SERVERS = f'[ast.rules.{NAME.partition(".")[0]}]\n{SAYS}test_callers = ["tests/**"]\noverridable = true\nreport_unused_allow = true\n'
    OTHER = f'[ast.rules.{BESIDE}]\n{SAYS}include = ["tests/fy/**"]\n'

    def spared(self, text: str, file: str = "tests/fy/src/a.rs", name: str = NAME) -> bool:
        files = {RULE: text}
        return not move_rights.judged_beside(files, move_rights.lists(files), name, file)

    def test_the_named_instance_that_judges_the_file_makes_it_good(self):
        self.assertFalse(self.spared(self.SERVERS + self.OTHER))
        self.assertFalse(self.spared(self.SERVERS.replace("sites", 'level = "deny"\nsites') + self.OTHER.replace("sites", 'level = "deny"\nsites')))

    def test_control_what_does_not_judge_it_as_the_rule_does_makes_nothing_good(self):
        other = self.OTHER
        for case, text in (("none", ""), ("another instance of the same shape", other.replace(self.BESIDE, "q")), ("it takes allow comments", other + "overridable = true\n"), ("of another kind", other.replace('"k"', '"l"')),
                           ("another setting", other.replace('sites = ["s"]', "sites = []")), ("one setting less", other.replace('sites = ["s"]\n', "")), ("another level", other + 'level = "warn"\n'),
                           ("another crate", other.replace("fy", "fz")), ("all of tests/", other.replace("tests/fy/**", "tests/**")), ("everything", other.replace("tests/fy/**", "**")), ("a crate by a pattern", other.replace("tests/fy/**", "tests/*/**")),
                           ("it leaves the file out", other + 'exclude = ["tests/fy/src/a.rs"]\n'), ("it leaves another file out", other + 'exclude = ["tests/fy/src/b.rs"]\n'), ("its own test_callers", other + 'test_callers = ["tests/**"]\n'),
                           ("an allow", other + 'allow = ["tests/fy/**"]\n'), ("no include", other.replace('include = ["tests/fy/**"]\n', ""))):
            with self.subTest(case):
                self.assertTrue(self.spared(self.SERVERS + text))
        self.assertTrue(self.spared(self.SERVERS + other, "tests/fz/src/a.rs"))  # a crate beside it
        for name in ("r.test_callers", self.NAME.replace("test_callers", "allow"), self.NAME.partition(".")[0]):  # another pair, and no other list of this rule
            self.assertTrue(self.spared((self.SERVERS + other).replace("[ast.rules.planted-checks-run]", f"[ast.rules.{name.partition('.')[0]}]"), name=name))


class MoveRights(unittest.TestCase):
    def named(self, base: dict[str, str], head: dict[str, str] | None = None, old: str = OLD, new: str = NEW) -> list[str]:
        return sorted(move_rights.lost_by([(old, new)], move_rights.lists(base), move_rights.lists(base if head is None else head)))

    def test_a_rule_that_loses_a_file_is_named(self):
        for scope in ('include = ["std/**"]', 'exclude = ["core/fy/**"]', 'include = ["core/**", "std/**"]\nexclude = ["core/**"]', 'include = ["**/fx/**"]'):
            with self.subTest(scope):
                self.assertEqual(self.named(rule(scope)), ["r"])
        self.assertEqual(self.named(rule('include = ["std/**"]'), {}), ["r"])  # the rule went with the folder

    def test_control_a_rule_that_follows_or_never_read_it(self):
        for scope, after in (('include = ["std/**"]', 'include = ["std/**", "core/fy/**"]'), ('exclude = ["std/fx/**"]', 'exclude = ["core/fy/**"]'),
                             ('include = ["std/*"]', 'include = ["std/*"]'), ("max = 1", "max = 1"), ('exclude = ["std/fx/**"]', 'exclude = ["std/fx/**"]')):
            with self.subTest(scope):
                self.assertEqual(self.named(rule(scope), rule(after)), [])

    def test_the_places_of_files_in_no_crate_hold_no_guard_of_a_crates_file(self):
        """`files.places` of strata.toml may name no crate's folder (cargo-strata: place-entry), so none can follow a file that goes to a crate. What one crate may not reach is asked as ever."""
        places, reach = '[files]\nplaces = ["std"]\n', '[[crate]]\nname = "x"\ndeny_reach_dir = ["std/fx"]\n'
        self.assertEqual(self.named({f"coral/{STRATA}": places}), [])
        self.assertEqual(self.named({f"coral/{STRATA}": places + reach}), ["strata.toml:crate[x].deny_reach_dir"])

    def test_a_file_that_gains_a_right_is_named(self):
        for key in ("allow", "home", "uncounted", "revealed_in"):
            with self.subTest(key):
                self.assertEqual(self.named(rule(f'{key} = ["core/**"]')), [f"r.{key}"])
                self.assertEqual(self.named(rule(f'{key} = ["std/fx/**"]')), [])  # it loses a right
        entry = '[[ast.rules.r.allow]]\nfile = "{}"\nitem = "f"\ncount = {}'.format
        self.assertEqual(self.named({RULE: entry(OLD, 2)}, {RULE: entry(NEW, 3)}), ["r.allow[f].file"])
        self.assertEqual(self.named({RULE: entry(OLD, 2)}, {RULE: entry(NEW, 2)}), [])
        # an entry of a rule that left the file out as a whole is less than that
        self.assertEqual(self.named({RULE: '[ast.rules.r]\nexclude = ["std/fx/**"]'}, {RULE: '[ast.rules.r]\nexclude = ["std/z/**"]\n' + entry(NEW, 1)}), [])

    def test_a_rule_whose_table_has_paths_as_keys_is_read(self):  # as contract-literal's `counts`: such a table must not end the gate in a KeyError
        counts = '[ast.rules.r.counts]\n"{}" = 1'.format
        self.assertIn("r:counts", move_rights.lists({RULE: '[ast.rules.r]\nkind = "k"\n' + counts(OLD)}))
        self.assertEqual(self.named({RULE: counts(OLD)}, {RULE: counts(NEW)}), [])
        self.assertEqual(self.named({RULE: '[ast.rules.r]\ninclude = ["std/**"]\n' + counts(OLD)}), ["r"])  # the rest of the rule still names what it loses

    def test_control_a_rule_that_is_new_takes_nothing_away(self):
        """A change that brings a rule may name its new crate in the rule's `home` lists."""
        self.assertEqual(self.named({}, rule('home = ["core/**"]')), [])
        self.assertEqual(self.named({}, {RULE: '[ast.rules.r]\nconstructors = [{ name = "A::new", home = ["core/**"] }]\n'}), [])
        self.assertEqual(self.named(rule("max = 1"), rule('max = 1\nhome = ["core/**"]')), ["r.home"])  # an old rule that begins to spare

    def test_who_may_open_a_definition_is_a_permission(self):
        """`symbols` of a restrict_reveal rule: each name with the files that may open it (cut-and-written-opened). A file that leaves them
        loses a right and no guard; one that comes to stand among them, or is added there as it moves, gains it."""
        may = lambda *more: rule('kind = "restrict_reveal"\n[ast.rules.r.symbols]\ncut = [' + ", ".join(f'"{x}"' for x in ("core/**", *more)) + "]")  # noqa: E731
        self.assertEqual(self.named(may(), old=NEW, new=OLD), [])
        self.assertEqual(self.named(may()), ["r.symbols.cut"])
        self.assertEqual(self.named(may(), may("std/drivers/**"), old=OLD, new="std/drivers/hip/src/a.rs"), ["r.symbols.cut"])
        self.assertEqual(self.named(may("std/fx/src/a.rs"), may("std/drivers/hip/src/a.rs"), old=OLD, new="std/drivers/hip/src/a.rs"), [])  # it had the right

    def test_a_duty_that_ends_is_named(self):
        self.assertEqual(self.named(rule('counted = ["std/fx/src/**"]')), ["r.counted"])
        self.assertEqual(self.named(rule('counted = ["std/fx/src/**"]'), rule('counted = ["core/fy/src/**"]')), [])

    def test_a_class_of_crates_names_each_by_its_own_folder(self):
        """crate-classes: support/sha256 there is one crate, and those in folders below it have lines of their own."""
        old, new = "core/xtcb/hip-ffi/src/graph.rs", "std/drivers/hip/src/graph.rs"
        rows = lambda *more: rule('kind = "crate_classes"\ntrusted = [' + ", ".join(f'"{x}"' for x in ("core/xtcb/hip-ffi", *more)) + ']\ntrusted_verified = ["core/xtcb"]')  # noqa: E731
        self.assertEqual(self.named(rows(), old=old, new=new), ["r.trusted"])
        self.assertEqual(self.named(rows(), rows("std/drivers/hip"), old=old, new=new), [])
        lists = move_rights.lists(rows())  # a crate that Verus checks stands in no class: to go there is no loss
        self.assertEqual(move_rights.lost_by([(old, new)], lists, lists, verified=frozenset({"std/drivers/hip"})), {})
        self.assertEqual(self.named(rows(), old="core/xtcb/src/real.rs", new="core/xtcb/real-axioms/src/lib.rs"), ["r.trusted_verified"])

    def test_a_file_that_becomes_a_test_leaves_the_rules_that_judge_none(self):
        to = "std/fx/tests/a.rs"
        self.assertEqual(self.named({**TESTS, **rule('include = ["std/**"]')}, new=to), ["r"])
        self.assertEqual(self.named({**TESTS, **rule('include = ["std/**"]\ntests = true')}, new=to), [])
        # the tests of a file whose code stays, or goes to another file, were none of its code
        lists, moved = move_rights.lists({**TESTS, **rule('include = ["std/**"]')}), [(OLD, "std/fx/src/a/tests.rs")]
        self.assertEqual(move_rights.lost_by(moved, lists, lists, frozenset({OLD})), {})
        self.assertEqual(move_rights.lost_by([*moved, (OLD, "std/fx/src/a/mod.rs")], lists, lists), {})
        self.assertEqual(sorted(move_rights.lost_by(moved, lists, lists)), ["r"])
        # a test file that moves was judged by the rules for tests alone
        self.assertEqual(self.named({**TESTS, **rule('include = ["std/**"]')}, old=to, new=f"{AT_ROOT}/fx/tests/a.rs"), [])
        self.assertEqual(self.named({**TESTS, **rule('include = ["std/**"]\ntests = true')}, old=to, new=f"{AT_ROOT}/fx/tests/a.rs"), ["r"])

    def test_a_path_that_is_a_key_is_a_list(self):
        """config/consumers: which tests a changed file runs."""
        name, text = "coral/config/consumers/a.toml", '[premerge]\n"coral/{}/**" = ["tests"]\n"coral/std/z/**" = ["tests"]\n'.format
        self.assertEqual(self.named({name: text("std/fx")}), ["config/consumers/a.toml:premerge[tests]"])
        self.assertEqual(self.named({name: text("std/fx")}, {name: text("core/fy")}), [])
        two = '[premerge]\n"coral/std/**" = ["a", "b"]\n"coral/core/**" = ["a"]\n'  # another key starts one of the two
        self.assertEqual(self.named({name: two}), ["config/consumers/a.toml:premerge[b]"])
        star = {name: '[premerge]\n"coral/core/*/src/*.rs" = ["tests"]\n'}  # affected.py's `*` crosses folders
        self.assertEqual(self.named(star, old="core/xtcb/src/real.rs", new="core/xtcb/real-axioms/src/lib.rs"), [])
        self.assertEqual(self.named(star, old="core/a/b/src/c.rs", new="std/a/src/c.rs"), ["config/consumers/a.toml:premerge[tests]"])

    def test_every_place_of_the_lists_is_in_this_tree(self):
        """A folder that is not there holds no list, and a move that every list lost would pass: the places have to follow when a folder moves."""
        self.assertEqual([p for p in move_rights.READ_BY if not (WS.parent / p).exists()], [])
        read = move_rights.lists(move_rights.texts(WS.parent, "HEAD"))
        self.assertTrue(any(name.startswith("config/" + "consumers/") for name in read))

    def test_each_list_of_a_python_file_counts_by_itself(self):
        text = 'S = {{"wide": ["core/", "std/"], "narrow": ["engines/", {}]}}\n'.format
        self.assertEqual(self.named({TOOL: text('"std/"')}), ["tools/fx.py:S[narrow]"])
        self.assertEqual(self.named({TOOL: text('"std/"')}, {TOOL: text('"std/", "core/fy/"')}), [])
        self.assertEqual(self.named({TOOL: 'A = "std/fx/"\n'}), ["tools/fx.py:A"])
        self.assertEqual(self.named({TOOL: 'A = "std/fx/"\n'}, {TOOL: 'A = "core/fy/"\n'}), [])
        self.assertEqual(self.named({TOOL: 'A = ("std",)\n'}), ["tools/fx.py:A"])  # a tier by its bare name

    def test_the_binarys_folder_is_a_path(self):
        """cli/ is one crate and a tier: a list that says it is read, and one that did not follow the binary there is named."""
        at = {"old": "engines/one/src/main.rs", "new": "cli/src/main.rs"}
        for text, after in (('A = ("engines/",)\n', 'A = ("engines/", "cli/")\n'), ('A = ("engines",)\n', 'A = ("engines", "cli")\n'), ('A = "coral/engines/"\n', 'A = "coral/cli/"\n'),
                            ('A = re.compile(r"^coral/(std|engines)/.*")\n', 'A = re.compile(r"^coral/(std|engines|cli)/.*")\n')):
            with self.subTest(text):
                self.assertEqual(self.named({TOOL: text}, **at), ["tools/fx.py:A"])
                self.assertEqual(self.named({TOOL: text}, {TOOL: after}, **at), [])

    def test_each_folder_that_may_hold_a_crate_is_a_path(self):
        """A list that names a folder which PATH does not know is no list to the gate: one that followed the code there was refused, and what the code gained or lost there was not said."""
        for top in move_rights.TOPS[:4] + move_rights.WORDS:
            at, away = f"{top}/fq/src/a.rs", "std/fz/src/a.rs"
            with self.subTest(top):
                self.assertEqual(self.named(rule('counted = ["std/fx/src/**"]'), rule(f'counted = ["{top}/fq/src/**"]'), new=at), [])
                self.assertEqual(self.named(rule('allow = ["std/fw/**"]'), rule(f'allow = ["std/fw/**", "{top}/fq/**"]'), new=at), ["r.allow"])
                self.assertEqual(self.named(rule(f'counted = ["{top}/fq/src/**"]'), old=at, new=away), ["r.counted"])
                for text in (f'A = ("{top}/fq/",)\n', f'A = re.compile(r"^coral/{top}/fq/")\n', f'A = re.compile(r"^coral/({top})/fq/")\n'):
                    self.assertEqual(self.named({TOOL: text}, old=at, new=away), ["tools/fx.py:A"])

    def test_a_move_to_each_folder_leaves_the_gates_own_words_alone(self):
        """What this gate says of folders is no list of files that a rule reads: else it refuses each move into a new one, and nothing lifts that."""
        own = {move_rights.OWN: (HERE / "move_rights.py").read_text()}
        for old in ("core/fx/src/a.rs", "std/engine/fx/src/a.rs"):
            for top in move_rights.WORDS:
                with self.subTest(old=old, top=top):
                    self.assertEqual(self.named(own, old=old, new=f"{top}/fx/src/a.rs"), [])

    def test_control_a_common_word_is_no_path(self):
        words = "".join(f'A{i} = re.compile(r"the {x} of it")\nB{i} = "{x}"\n' for i, x in enumerate(move_rights.WORDS))
        self.assertEqual(move_rights.lists({TOOL: words}), {})

    def test_a_move_to_a_folder_that_no_list_can_name_is_an_error(self):
        there = [{"std/fx": {}, "extra/e": {}}, {"runtime/fy": {}, "elsewhere/fy": {}, "extra/e": {}}]
        move_rights.known_folders([(OLD, "runtime/fy/src/a.rs"), ("../sea/a.rs", "../sea/b.rs"), (OLD, "nocrate/a.rs")], there)
        for moved in ((OLD, "elsewhere/fy/src/a.rs"), ("extra/e/src/a.rs", "runtime/fy/src/a.rs")):
            with self.subTest(moved), self.assertRaisesRegex(RuntimeError, "no list that names (elsewhere|extra)/ is read, and files move from or to "):
                move_rights.known_folders([moved], there)

    def test_what_a_fn_asks_of_a_path_is_a_list(self):
        """hygiene.py and stop_list.py say in a fn which folders they judge: a crate that left these was judged no more, and no list said so."""
        for ask in ('rel.startswith(("engines/", "std/"))', 'rel.startswith("std/fx/")', 're.match(r"std/[^/]+/src/", rel)', 're.search(r"(engines|std)/", rel)'):
            text = f"def ours(rel):\n    return {ask}\n"
            with self.subTest(ask):
                self.assertEqual(self.named({TOOL: text}), ["tools/fx.py:ours()"])
                self.assertEqual(self.named({TOOL: text}, {TOOL: text.replace("std", "core")}, new="core/fx/src/a.rs"), [])

    def test_what_a_fn_leaves_out_of_a_folder_is_no_part_of_its_list(self):
        """hygiene.py's plugin kinds are std/ without std/engine/: a crate that leaves std/engine/ was none, and one that leaves another folder of std/ was."""
        text = 'def kinds(x):\n    return x.startswith("std/") and not x.startswith("std/engine/")\n'
        self.assertEqual(self.named({TOOL: text}, old="std/engine/fx/src/a.rs", new="graph/fx/src/a.rs"), [])
        self.assertEqual(self.named({TOOL: text}, old=OLD, new="graph/fx/src/a.rs"), ["tools/fx.py:kinds()"])
        self.assertEqual(self.named({TOOL: text}, {TOOL: text.replace('"std/")', '("std/", "graph/"))')}, old=OLD, new="graph/fx/src/a.rs"), [])
        alone = 'def ours(x):\n    if not x.startswith("std/"):\n        return False\n'  # what goes on is what is read
        self.assertEqual(self.named({TOOL: alone}, new="graph/fx/src/a.rs"), ["tools/fx.py:ours()"])

    def test_what_a_fn_asks_of_one_crate_of_tests_is_a_list(self):  # one that holds proofs is judged there as in std/
        for body in ('rel.startswith(("std/", "tests/fy/"))', 're.fullmatch(r"std/fx/[^/]+|tests/(fy|fz)/.*", rel)'):
            with self.subTest(body):
                base, head = ({TOOL: f"def f(rel):\n    {x}\n"} for x in (body.replace("tests/fy/", "tests/fw/").replace("(fy|", "(fw|"), body))
                self.assertEqual(self.named(base, head, new="tests/fy/src/a.rs"), [])
                self.assertEqual(self.named(base, new="tests/fy/src/a.rs"), ["tools/fx.py:f()"])

    def test_control_what_a_fn_says_or_asks_of_a_test_is_none(self):
        for body in ('print("std/fx/ is gone")', 'at = "std/fx/src"', 'rel.startswith("tests/")', 're.search(r"_?tests?$", rel)', 're.search(r"(tools|tests)/", rel)'):
            with self.subTest(body):
                self.assertEqual(move_rights.lists({TOOL: f"def f(rel):\n    {body}\n"}), {})

    def test_a_list_that_is_named_inside_another_counts_by_its_own_name(self):
        """needs_sign.py names its lock so. The outer list still reads the new place, so by that one alone the loss would be silent."""
        text = 'WIDE = re.compile(r"^coral/std/.*|" + (LOCK := re.compile(r"^coral/std/fx/src/a\\.rs\\Z")).pattern)\n'
        lists = move_rights.lists({"coral/tools/fx.py": text})
        self.assertEqual(sorted(move_rights.lost_by([("std/fx/src/a.rs", "std/fy/src/a.rs")], lists, lists)), ["tools/fx.py:LOCK", "tools/fx.py:WIDE"])
        self.assertEqual(move_rights.lost_by([("std/fx/src/b.rs", "std/fy/src/b.rs")], lists, lists), {})

    def test_control_a_list_that_also_drops_a_deleted_file_is_the_same_list(self):
        text = 'S = [["std/fx/src/a.rs", "std/fx/src/gone.rs", "std/z.rs"], ["engines/", "std/w/"], {}]\n'.format
        after = 'S = [[{}, "std/z.rs"], ["engines/", "std/w/"], ["core/", "std/y.rs"]]\n'.format
        self.assertEqual(self.named({TOOL: text('["core/", "std/y.rs"]')}, {TOOL: after(f'"{NEW}"')}), [])
        self.assertEqual(self.named({TOOL: text('["core/", "std/y.rs"]')}, {TOOL: after('"std/other.rs"')}), ["tools/fx.py:S"])  # another list has the new place
        twin = 'S = [["std/fx/", {} "std/x"], [{} "std/x", "std/z"]]\n'.format
        self.assertEqual(self.named({TOOL: twin("", "")}, {TOOL: twin("", '"core/fy/",')}), ["tools/fx.py:S"])  # the place went into the other of two alike
        self.assertEqual(self.named({TOOL: twin("", "")}, {TOOL: twin('"core/fy/",', "")}), [])
        self.assertEqual(self.named(rule(f'counted = ["{OLD}", "std/fx/src/gone.rs"]'), rule(f'counted = ["{NEW}"]')), [])

    def test_a_pair_of_lists_is_what_is_read_and_what_is_left_out(self):
        """As stop_list.py's SCOPES. A file that comes out of the second list is read more than before (runtime/submission)."""
        text = 'OUT = ("std/fx/",)\nS = {{"k": (("core/", "std/"), {})}}\n'.format
        for left in ('("std/fx/",)', "OUT"):
            with self.subTest(left):
                self.assertNotIn("tools/fx.py:S[k]", self.named({TOOL: text(left)}))
        self.assertIn("tools/fx.py:S[k]", self.named({TOOL: text('("core/fy/",)')}))

    def test_a_pattern_over_paths_is_run(self):
        text = 'import re\nP = re.compile(r"^coral/{}/.*\\.rs\\Z")\n'.format
        self.assertEqual(self.named({TOOL: text("std/fx")}), ["tools/fx.py:P"])
        for after in ("(std/fx|core/fy)", "core/fy"):
            with self.subTest(after):
                self.assertEqual(self.named({TOOL: text("std/fx")}, {TOOL: text(after)}), [])
        self.assertEqual(self.named({TOOL: text("(std|core)")}), [])

    def test_a_pattern_over_the_lines_of_a_file_names_no_path(self):
        """A word of such a pattern can be the old name of a moved file, `pins` say."""
        text = 'import re\nP = re.compile(r"^set|\\b(?:tools|fx)\\b"{})\n'.format
        self.assertEqual(self.named({TOOL: text("")}), ["tools/fx.py:P"])  # control: read over paths, it does
        for flag in (", re.M", ", re.I | re.M", ", flags=re.MULTILINE"):
            with self.subTest(flag):
                self.assertEqual(self.named({TOOL: text(flag)}), [])
        self.assertEqual(self.named({TOOL: text(", re.I")}), ["tools/fx.py:P"])

    def test_a_table_of_strata_is_its_folder_without_the_excluded_ones(self):
        table = {f"coral/{STRATA}": '[[crate]]\nname = "*"\ndir = "std/*"\nexclude_dirs = ["std/engine"]\n\n[[group]]\nname = "std/fx"\ndir = "std/fx"\n'}
        own, to, engine = "std/fx/Cargo.toml", "core/fy/Cargo.toml", "std/engine/a/Cargo.toml"
        self.assertEqual(self.named(table, old=own, new=to), ["strata.toml:crate[*]"])
        self.assertEqual(self.named(table, old=engine, new=to), [])
        self.assertEqual(self.named(table, old=engine, new=own), [])
        self.assertEqual(self.named(table), [])  # a file that goes to another crate is judged by that one

    def test_a_change_cannot_take_a_list_out_of_its_own_way(self):
        name = sorted(move_rights.NOT_READERS)[0]
        self.assertEqual(move_rights.left_out({}), move_rights.NOT_READERS)  # the change that brings the tool
        self.assertEqual(move_rights.left_out({move_rights.OWN: f"NOT_READERS = {{{name!r}, 'tools/fx.py:A'}}\n"}), {name})

    LAYERS = {  # the vendor drivers' layers, and a second set for them under std/drivers
        "coral/config/layers/1.toml": '[[layer]]\nname = "verify"\ndir = "core/xverify"\n\n[[layer]]\nname = "submit"\ndir = "core/xsubmit"\n\n[[layer]]\nname = "manifest"\ndir = "core/xmanifest"\n'
                                 '\n[[layer]]\nname = "fakes"\ndir = "tests/xfakes"\n\n[[layer]]\nname = "tcb"\ndir = "core/xtcb"\ncrates = ["coral-tcb"]\n',
        "coral/config/layers/2.toml": '[[layer]]\nname = "vendor-ffi"\ndir = "core/xtcb"\ncrates = ["hip-ffi"]\nmay_depend_on = ["tcb", "common-ffi", "vendor-ffi", "fakes"]\nexternal_allow = ["libc"]\n'
                                 '\n[[layer]]\nname = "common-ffi"\ndir = "core/xtcb/common-ffi"\nmay_depend_on = ["tcb"]\nexternal_allow = ["libc"]\n'}
    DRAFT = LAYERS | {
        "coral/config/layers/2.toml": '[[layer]]\nname = "drivers"\ndir = "std/drivers"\nexclude_dirs = ["std/drivers/ffi"]\nmay_depend_on = ["manifest", "submit", "tcb", "verify", "ffi-util", "fakes"]\n'
                                 'external_allow = ["libc", "vstd", "verus_builtin", "verus_builtin_macros"]\n\n[[layer]]\nname = "ffi-util"\ndir = "std/drivers/ffi"\nmay_depend_on = ["tcb"]\nexternal_allow = ["libc"]\n'}
    CRATES = {"coral-spec": "core/xverify", "coral-submit": "core/xsubmit", "coral-manifest": "core/xmanifest", "fakes": f"{AT_ROOT}/xfakes", "coral-tcb": "core/xtcb",
              "hip-ffi": "core/xtcb/hip-ffi", "common-ffi": "core/xtcb/common-ffi"}
    THERE = CRATES | {"hip-ffi": "std/drivers/hip", "common-ffi": "std/drivers/ffi"}

    def gained(self, head: dict[str, str], crates: dict[str, str], moved: list[tuple[str, str]] = [], base: dict[str, str] | None = None) -> dict[str, list[str]]:  # noqa: B006
        return move_rights.gained(moved, move_rights.Layers(base or self.LAYERS, self.CRATES), move_rights.Layers(head, crates))

    def test_the_draft_layer_gives_a_driver_six_rights(self):
        """Computed from both sides' layers. What it shared with the other drivers moves with it, and is no new right."""
        was, now = (tomllib.loads(side["coral/config/layers/2.toml"])["layer"][0] for side in (self.LAYERS, self.DRAFT))
        want = {f"layer {x}" for x in set(now["may_depend_on"]) - set(was["may_depend_on"]) - {"ffi-util"}} | {f"outside crate {x}" for x in set(now["external_allow"]) - set(was["external_allow"])}
        self.assertEqual(len(want), 6)
        self.assertEqual(self.gained(self.DRAFT, self.THERE), {"hip-ffi": sorted(want)})

    def test_control_the_same_move_with_the_rights_it_had(self):
        layer = self.DRAFT["coral/config/layers/2.toml"].replace('"manifest", "submit", "tcb", "verify"', '"tcb"').replace(', "vstd", "verus_builtin", "verus_builtin_macros"', "")
        self.assertEqual(self.gained(self.DRAFT | {"coral/config/layers/2.toml": layer}, self.THERE), {})
        self.assertEqual(self.gained(self.DRAFT, self.CRATES), {})  # nothing moved

    def test_a_layer_that_forbids_nothing_gives_every_outside_crate(self):
        layer = self.DRAFT["coral/config/layers/2.toml"].replace('external_allow = ["libc", "vstd", "verus_builtin", "verus_builtin_macros"]\n', "")
        self.assertIn("outside crate *", self.gained(self.DRAFT | {"coral/config/layers/2.toml": layer}, self.THERE)["hip-ffi"])

    def test_a_ban_that_does_not_follow_is_a_right(self):
        closed = self.LAYERS | {"coral/config/layers/2.toml": self.LAYERS["coral/config/layers/2.toml"].replace("crates = [", "external_build = true\ncrates = [")}
        self.assertIn("any outside crate in its build script, which `external_build` kept from it", self.gained(self.DRAFT, self.THERE, base=closed)["hip-ffi"])
        with_ban = self.LAYERS | {"coral/config/layers/2.toml": self.LAYERS["coral/config/layers/2.toml"].replace("crates = [", 'deny = ["engine-*"]\ncrates = [')}
        self.assertIn("engine-*, which `deny` kept from it", self.gained(self.DRAFT, self.THERE, base=with_ban)["hip-ffi"])

    def test_a_new_crate_may_use_what_the_crates_its_files_come_from_might(self):
        new = self.CRATES | {"hip-graph": "std/hip-graph"}
        layer = '[[layer]]\nname = "graph"\ndir = "std/hip-graph"\nmay_depend_on = [{}]\nexternal_allow = ["libc"]\n'.format
        moved = [("core/xtcb/hip-ffi/src/graph.rs", "std/hip-graph/src/lib.rs")]
        self.assertEqual(self.gained(self.LAYERS | {"coral/config/layers/3.toml": layer('"tcb", "vendor-ffi", "graph"')}, new, moved), {})
        self.assertEqual(self.gained(self.LAYERS | {"coral/config/layers/3.toml": layer('"tcb", "submit"')}, new, moved), {"hip-graph": ["layer submit"]})
        head = move_rights.Layers(self.LAYERS | {"coral/config/layers/3.toml": layer('"tcb", "submit"')}, new)
        base = move_rights.Layers(self.LAYERS, self.CRATES)
        for files, want in ((2, {"hip-graph": ["layer submit"]}), (3, {})):  # one moved file among them
            self.assertEqual(move_rights.gained(moved, base, head, {f"coral/std/hip-graph/src/f{i}.rs" for i in range(files)}), want)
        self.assertEqual(self.gained(self.LAYERS | {"coral/config/layers/3.toml": layer('"tcb", "submit"')}, new), {})  # nothing moved there: a new crate

    def test_the_report_names_each(self):
        out = move_rights.report({"r": [(OLD, NEW)] * 5}, {"hip-ffi": ["layer submit"]})
        self.assertEqual(out[0], f"error[rights]: r loses or spares 5 moved file(s): {'; '.join([f'{OLD} -> {NEW}'] * 3)}; and 2 more")
        self.assertEqual(out[1], "error[rights]: hip-ffi may use what it might not before it moved: layer submit")
        self.assertEqual(len(move_rights.report({}, {})), 1)


class MoveRightsTree(unittest.TestCase):
    def files(self) -> dict[str, str]:
        found = [*(p for now in (f"coral/{LAYERS_IN}", f"coral/{RULES_IN}") for at in (now, claim_reach.MOVED_FOLDERS[now]) for p in (WS.parent / at).glob("*.toml")), WS / "verus-lint.toml", WS / STRATA, *HERE.glob("*.toml"), *(p for p in HERE.glob("*.py") if not p.name.startswith("test_"))]
        return {claim_reach.as_today(f"coral/{p.relative_to(WS).as_posix()}"): p.read_text(encoding="utf-8") for p in found}

    def test_the_lists_of_this_tree_are_read(self):
        """One name of each kind of list: a list that got another form would be lost in silence."""
        got = move_rights.lists(self.files())
        for name in ("no-new-open-spec", "tcb-inventory", "table-send-callsite", "plain-beside-trusted.counted", "strata.toml:crate[*]", move_rights.TESTS,
                     "tools/claim_roots.toml:sign", "tools/stop_list.py:SCOPES[strdispatch]", "tools/needs_sign.py:LOCK_PATHS", "tools/needs_sign.py:STRICT", "driver-names-no-vendor", "tools/hygiene.py:check_own_vendor()", "tools/stop_list.py:census()"):
            with self.subTest(name):
                self.assertIn(name, got)
        self.assertEqual({n for n in got if n.startswith(tuple(move_rights.NOT_READERS))}, set())

    def test_each_of_the_sign_guards_five_path_lists_is_asked(self):
        """needs_sign.py's STRICT, BOUNDARY, LOCK_PATHS, PREMISE_PATHS and REPLAY_PATHS: a file that one of them knows goes where none does."""
        lists, seen = move_rights.lists(self.files()), {}
        crate = "/".join(("std", "drivers", "hip"))  # from parts: no real file is named here
        for old in (f"{crate}/src/graph.rs", "/".join(("server", "command")) + "/src/x.rs"):
            for name in move_rights.lost_by([(old, "std/nowhere/data/x.rs")], lists, lists, part=frozenset({(old, "std/nowhere/data/x.rs")})):
                seen[name.rpartition(":")[2]] = old
        self.assertLessEqual({"STRICT", "BOUNDARY", "LOCK_PATHS", "PREMISE_PATHS", "REPLAY_PATHS"}, set(seen))

    def test_the_layers_of_this_tree_place_every_crate(self):
        crates = {given["package"]["name"]: at for at, given in move_rights.manifests(WS.parent, "HEAD").items()} if (WS.parent / ".git").exists() else {}
        layers = move_rights.Layers(self.files(), crates)
        self.assertEqual({x for x, layer in layers.of.items() if layer is None and not crates[x].startswith(f"{AT_ROOT}/external/")}, set())

    def test_what_is_no_reader_is_still_there(self):
        for name in move_rights.NOT_READERS:
            file, _, top = name.partition(":")
            with self.subTest(name):
                text = (WS.parent / file if file.startswith("ci/") else WS / file).read_text(encoding="utf-8")
                self.assertIsNotNone(re.search(rf"(?m)^(?:\[\[?{top}\]\]?|(?:def )?{top}\b)", text))

    def test_what_counts_as_a_move(self):
        part = lambda n: "".join(f"pub fn f{n}_{i}(x: u64) -> u64 {{\n    x + {i}\n}}\n" for i in range(9))  # noqa: E731
        manifest = '[package]\nname = "{}"\nversion.workspace = true\nedition.workspace = true\npublish = false\n'.format
        with tempfile.TemporaryDirectory() as d:
            def commit(files: dict[str, str | None]) -> str:
                for rel, text in files.items():
                    path = Path(d) / "coral" / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.unlink() if text is None else path.write_text(text)
                git("add", "-A")
                git("commit", "-qm", "c")
                return git("rev-parse", "HEAD")

            def git(*a: str) -> str:
                return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a], capture_output=True, text=True, check=True).stdout.strip()
            git("init", "-q")
            base = commit({OLD: part(1) + part(2), "std/fx/src/b.rs": part(3), "std/fx/src/c.rs": part(4) + part(5), "std/fx/Cargo.toml": manifest("fx")})
            split, renamed, copied = (OLD, NEW), ("std/fx/src/b.rs", "core/fy/src/b.rs"), ("std/fx/src/c.rs", "core/fy/src/c.rs")
            head = commit({OLD: part(1), NEW: part(2), renamed[0]: None, renamed[1]: part(3) + "// more\n", copied[1]: part(4) + part(5) + "// more\n",
                           "std/fx/Cargo.toml": manifest("fx") + "\n[features]\n", "core/fy/Cargo.toml": manifest("fy"), "core/fy/src/new.rs": "pub struct New;\n"})
            self.assertEqual(sorted(move_rights.moves(Path(d), base, head)), sorted([split, renamed, copied]))
            # a large file cut into four, the old one left with a line: each part is far smaller than its source
            base = commit({"std/fx/src/big.rs": "".join(map(part, range(20, 32)))})
            head = commit({"std/fx/src/big.rs": "pub mod rest;\n", **{f"core/fy/src/p{k}.rs": "//! A part.\n" + "".join(part(20 + 3 * k + i) for i in range(3)) for k in range(4)},
                           "core/fy/src/own.rs": part(50) + part(51)})
            self.assertEqual(sorted(move_rights.moves(Path(d), base, head)), [("std/fx/src/big.rs", f"core/fy/src/p{k}.rs") for k in range(4)])
            self.assertEqual({at: x["package"]["name"] for at, x in move_rights.manifests(Path(d), head).items()}, {"std/fx": "fx", "core/fy": "fy"})
            # two crates' roots begin alike, on many lines in rustfmt's form: a new one is no copy of another for that, whether the other stays as it is or loses a line; one that goes to a new crate with its own words is a move
            begin = """//! **{0}.**
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items [erased) by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted (Verus negative controls: build them only with `cargo verus`"
);

{1}""".format
            stays, server, new = "std/fx/src/lib.rs", "std/fz/src/lib.rs", "core/fy/src/lib.rs"
            words = "".join(f"pub mod part_{i};\n" for i in range(6))
            base = commit({stays: begin("One", "pub mod one;\npub mod two;\n"), server: begin("Server", words)})
            self.assertEqual(move_rights.moves(Path(d), base, commit({new: begin("New", "pub mod users;\n")})), [])
            self.assertEqual(move_rights.moves(Path(d), base, commit({stays: begin("One", "pub mod one;\n")})), [])
            self.assertEqual(move_rights.moves(Path(d), base, commit({server: None, new: begin("New", words)})), [(server, new)])
            self.assertEqual(move_rights.moves(Path(d), base, commit({server: begin("Server", words)})), [(server, new)])   # a copy, the first half of a move in two steps
            commit({new: None})
            # a file outside of coral/ moves: read at its own place, no error
            base = commit({"../sea/a.rs": part(60), "../sea/b.rs": part(61)})
            head = commit({"../sea/a.rs": None, "../sea/z.rs": part(60), "../sea/b.rs": None, "std/fx/src/from_sea.rs": part(61)})
            moved = move_rights.moves(Path(d), base, head)
            self.assertEqual(sorted(moved), [("../sea/a.rs", "../sea/z.rs"), ("../sea/b.rs", "std/fx/src/from_sea.rs")])
            self.assertEqual(move_rights.in_part(Path(d), base, head, moved, frozenset()), frozenset())
            self.assertEqual(move_rights.judge(Path(d), base, head), ({}, {}))


class IntoTheClaim(unittest.TestCase):
    """A file goes from core/theorems into core/spec, in a small repository whose release claim reads it there. The rules that leave core/spec out by their own words lose nothing; each control is that move with one thing other."""

    # Long enough that the lines which a move changes are less than one of ten: else the file counts as moved in part.
    BODY = "\n".join(["pub open spec fn low(x: int) -> bool { x > 0 && x != 7 }", *(f"pub open spec fn s{i}(x: int) -> bool {{ {f's{i - 1}' if i else 'low'}(x) && x != {i + 90} }}" for i in range(40)), "pub open spec fn middle(x: int) -> bool { s39(x) && kept(x) }"])
    RULES = {"proofs-alone": 'include = ["core/theorems/**"]', "not-the-claim": 'exclude = ["std/fx/**", "core/spec/src/*.rs"]'}
    OLD_AT, NEW_AT = "core/theorems/src/alike.rs", "core/spec/src/alike.rs"

    def rs(self, body: str, uses: str = "") -> str:
        return f"//! Words.\nuse vstd::prelude::*;\n{uses}\nverus! {{\n\n{body}\n\n}} // verus!\n"

    def side(self, moved: bool, **more: str) -> dict[str, str]:
        """The repository, with the file at its old or its new place."""
        lists = "".join(f"[ast.rules.{name}]\n{more.get(name.replace('-', '_'), text)}\n" for name, text in self.RULES.items())
        serve = "pub proof fn theorem_serve(x: int)\n    requires\n        kept(x),\n    ensures\n        {} ==> kept(x),\n{{\n}}".format("middle(x)" if more.get("read", "yes") == "yes" else "kept(x)")
        body = more.get("body", self.BODY)
        alike = {self.NEW_AT: "// new place\n" + self.rs(body, more.get("uses", "use crate::top::kept;"))} if moved else {self.OLD_AT: self.rs(body, "use verify::top::kept;")}
        return {"coral/tools/claim_roots.toml": 'premises = ["verify::top::kept"]\nconclusions = []\ncontracts = ["theorems::serve::theorem_serve"]\nends = []\nsign = ["coral/core/spec/"]\nbeside = []\noutside = []\n',
                RULE: lists + more.get("rules", ""), "coral/verus-lint.toml": "[ast]\ntest_files = []\n",
                "coral/core/spec/Cargo.toml": '[package]\nname = "verify"\n\n[dependencies]\nvstd = { workspace = true }\n', "coral/core/spec/src/lib.rs": "pub mod top;\n" + "pub mod alike;\n" * moved,
                "coral/core/spec/src/top.rs": self.rs("pub open spec fn kept(x: int) -> bool { x > 1 }"),
                "coral/core/theorems/Cargo.toml": '[package]\nname = "theorems"\n\n[dependencies]\nverify = { path = "../spec" }\n', "coral/core/theorems/src/lib.rs": "pub mod serve;\n" + "pub mod alike;\n" * (not moved),
                "coral/core/theorems/src/serve.rs": self.rs(serve, "use verify::top::kept;\nuse {}::alike::middle;".format("verify" if moved else "crate"))} | {f"coral/{at}": text for at, text in alike.items()}

    def lost(self, base: dict[str, str], head: dict[str, str]) -> set[str]:
        """The lists that the move from `base` to `head` is red for."""
        with tempfile.TemporaryDirectory() as d:
            git, revs = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"], []
            subprocess.run(["git", "init", "-q", d], check=True)
            for files in (base, head):
                subprocess.run([*git, "rm", "-rqf", "--ignore-unmatch", "."], check=True)
                for rel, text in files.items():
                    (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
                    (Path(d) / rel).write_text(text)
                subprocess.run([*git, "add", "-A"], check=True)
                subprocess.run([*git, "commit", "-qm", "c"], check=True)
                revs.append(subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip())
            self.assertIn({move[0] for move in move_rights.moves(Path(d), *revs) if "alike" in move[0]}, ({self.OLD_AT}, {self.NEW_AT}))
            lost, got = move_rights.judge(Path(d), *revs)
            self.assertEqual(got, {})
            return set(lost)

    def test_a_file_that_the_claim_reads_loses_no_rule_that_leaves_core_spec_out(self):
        self.assertEqual(self.lost(self.side(False), self.side(True)), set())

    def test_control_each_other_move_is_red_for_both(self):
        for case, more in (("a definition that the claim does not read", {"read": "no"}), ("one word changed", {"body": self.BODY.replace("x != 7", "x != 8")}), ("a name that comes from another place", {"uses": "use crate::other::kept;"})):
            with self.subTest(case):
                self.assertEqual(self.lost(self.side(False), self.side(True, **more)), set(self.RULES))
        for case, body in (("one definition of three that the claim does not read", self.BODY + "\npub open spec fn alone(x: int) -> bool { x > 3 }"), ("a proof came along", self.BODY + "\npub proof fn lemma_low(x: int)\n    ensures\n        low(x) ==> low(x),\n{\n}")):
            with self.subTest(case):
                self.assertEqual(self.lost(self.side(False, body=body), self.side(True, body=body)), set(self.RULES))

    def test_control_the_way_out_of_core_spec_is_red(self):
        rules = '[ast.rules.of-the-claim]\ninclude = ["core/spec/**"]\n'
        self.assertIn("of-the-claim", self.lost(self.side(True, rules=rules), self.side(False, rules=rules)))

    def test_control_a_rule_that_does_not_leave_core_spec_out_is_red(self):
        """One that names a crate beside core/theorems, and one that the change itself narrows to it or has leave core/spec out."""
        for text in ('include = ["core/theorems/**", "std/fx/**"]', 'include = ["core/theorem*/**"]'):
            with self.subTest(text):
                rules = f"[ast.rules.fourth]\n{text}\n"
                self.assertEqual(self.lost(self.side(False, rules=rules), self.side(True, rules=rules)), {"fourth"})
        self.assertEqual(self.lost(self.side(False, proofs_alone='include = ["core/**"]'), self.side(True)), {"proofs-alone"})
        self.assertEqual(self.lost(self.side(False, not_the_claim='exclude = ["std/fx/**"]'), self.side(True)), {"not-the-claim"})

    def test_control_a_list_of_trust_is_asked_whatever_it_leaves_out(self):
        rule = move_rights.Rule(["core/theorems/**"], [])
        self.assertTrue(move_rights.spares_the_claim("r", self.NEW_AT, {"r": [rule]}))
        self.assertFalse(move_rights.spares_the_claim("tcb-inventory", self.NEW_AT, {"tcb-inventory": [rule]}))
        self.assertFalse(move_rights.spares_the_claim("tools/x.py:R", self.NEW_AT, {"tools/x.py:R": [rule]}))
        self.assertFalse(move_rights.spares_the_claim("r", self.NEW_AT, {"r": [rule]}, {}))


if __name__ == "__main__":
    unittest.main()
