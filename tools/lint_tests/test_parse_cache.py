"""Lint controls: class ParseCache (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from pathlib import Path

import lint_harness
from lint_harness import CACHE_STATS, SPEC, Base, Tree, crate_path, findings, parse_cache, pristine, tools


class ParseCache(Base):
    """The lint cache every test shares (vla_cmd) is keyed by content: after a run over this tree, a file whose bytes
    change is parsed and judged again, and a violation planted in it is still found, while every other file is read
    from the cache. A cache keyed by path or time would return the old file's facts and miss the plant. The tests that
    count hits and misses run on a private cache (self.cache, empty at the start of each test), because the shared one
    is persistent and an earlier run may already hold a planted file's entry, and on a tree of a few crates."""

    def setUp(self):
        super().setUp()
        self.cache = Path(self._tmp.name) / "cache"
        self.few = Path(self._tmp.name) / "coral"

    def run_vla(self, warnings: bool = False) -> tuple[list[str], tuple[int, int, int, int]]:
        r = self.t.vla_run(cache=self.cache)
        m = CACHE_STATS.search(r.stderr)
        self.assertTrue(m, r.stderr)
        # A count-cap finding inherited from the bar's merge base is left out, as Tree.vla does (lint_harness.EXCUSED).
        return lint_harness.own_findings(findings(r.stdout, warnings)), tuple(map(int, m.groups()))

    def test_cache_is_warmed_before_the_workers(self):
        """test_lint lints the pristine tree once before it forks (lint_harness.warm_cache): that run parsed whatever
        the shared cache did not hold yet, so the first lint in any worker reads every file from the cache instead of
        parsing the tree again, and reproduces the warm-up's findings exactly (the inherited Base.BASELINE). Both
        sides are the raw verus-lint lines: no own_findings filter on either, so the check does not depend on which
        findings main lists in lint_baseline.tsv (filtering one side only fails whenever main has a listed finding)."""
        self.assertIsNotNone(lint_harness.WARMED, "test_lint did not warm the cache before forking its workers")
        hits, misses, _, _ = lint_harness.WARMED
        self.assertGreater(hits + misses, 100)
        # Every rule over the whole tree, as the warm-up asked them (an entry's key holds the choice of rules): 25 CPU-s, too many for one thread on a busy host.
        r = self.t.vla_run(threads=4)
        m = CACHE_STATS.search(r.stderr)
        self.assertTrue(m, r.stderr)
        self.assertEqual((int(m.group(2)), int(m.group(4))), (0, 0), "the unchanged tree missed the warmed cache")
        self.assertEqual(findings(r.stdout, warnings=True), Base.BASELINE, "the warmed cache served other findings")
        print(f"  [{self._testMethodName}] warm-up parsed {misses} files ({hits} from earlier runs); this worker's "
              "run parsed none")

    def test_a_fixed_file_loses_its_finding(self):
        """The other direction: a finding cached for a file's planted bytes is not served once the file is fixed."""
        self.t = Tree.few_crates(self.few)
        self.t.append(SPEC, "pub struct PlantedThenFixed(pub u32);\n")
        errs, _ = self.run_vla()
        self.assertTrue(any("PlantedThenFixed" in e for e in errs), "\n".join(errs))  # now cached
        self.t.reset()
        errs, (hits, misses, fhits, fmisses) = self.run_vla()
        errs = [e for e in errs if "Planted" in e]
        self.assertEqual(errs, [], "a stale cached finding was served:\n" + "\n".join(errs))
        self.assertGreater(hits, 20)
        print(f"  [{self._testMethodName}] stale finding not served ({hits} hits, {misses} misses)")

    def test_a_rule_config_change_is_judged_again(self):
        """Only the rule config changes (many controls edit config/lint-rules/ with every source byte unchanged): the
        findings are judged again under the new config, with no parse miss (a parse does not depend on the config)
        and findings misses, and changing the config back drops the finding again."""
        self.t = Tree.few_crates(self.few)
        rule = "config/lint-rules/rlimit-cap.toml"
        self.t.append(SPEC, "verus! {\n#[verifier::rlimit(9)]\nproof fn planted_mid() {}\n}\n")
        found = lambda: [e for e in self.run_vla(warnings=True)[0] if "rlimit(9)" in e]
        self.assertEqual(found(), [], "rlimit(9) is under the cap of 10")  # every file now cached
        self.t.edit(rule, "max_rlimit = 10", "max_rlimit = 8")
        errs, (hits, misses, fhits, fmisses) = self.run_vla(warnings=True)
        errs = [e for e in errs if "rlimit(9)" in e]
        self.assertTrue(errs, "a finding cached under the old config was served")
        self.assertEqual(misses, 0)
        self.assertGreater(fmisses, 0)
        self.t.edit(rule, "max_rlimit = 8", "max_rlimit = 10")
        self.assertEqual(found(), [], "a finding cached under the tighter config was served")
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_crate_change_is_judged_again(self):
        """A file's crate is part of its findings key: renaming a crate (its sources unchanged) judges that crate's
        files again and no other file."""
        self.t = Tree.few_crates(self.few)
        crate = crate_path("coral-collections")
        n = sum(1 for _ in (self.t.root / crate).rglob("*.rs"))
        self.run_vla()
        self.t.edit(f"{crate}/Cargo.toml", 'name = "coral-collections"', 'name = "coral-containers-renamed"')
        _, (hits, misses, fhits, fmisses) = self.run_vla()
        self.assertEqual(misses, 0)
        self.assertEqual(fmisses, n, f"expected exactly the {n} files of {crate} to be judged again")
        self.assertGreater(fhits, 20)

    def test_cache_is_lint_sh_s(self):
        """The shared cache is lint.sh's persistent one (`lint.sh tools` prints VLA_CACHE), one directory per pinned
        verus-lint rev, outside the tree; the tree's lint run writes to it."""
        shared = tools().get("VLA_CACHE", "off")
        if shared == "off":
            self.assertEqual(parse_cache().parent, pristine().parent)  # no persistent cache: this run's own
        else:
            rev = next(ln.split("=", 1)[1].split()[0] for ln in (lint_harness.HERE / "lint-tools.env").read_text()
                       .splitlines() if ln.startswith("VERUS_LINT_REV="))
            self.assertEqual(parse_cache(), Path(shared))
            self.assertEqual(parse_cache().name, rev)
            self.assertFalse(parse_cache().resolve().is_relative_to(lint_harness.WS.parent.resolve()),
                             "the cache must live outside the checkout")
        self.t.vla_run(rules=lint_harness.siblings("vendor-symbols"))
        self.assertTrue(any(parse_cache().iterdir()), "the tree's lint run wrote nothing to the cache")
