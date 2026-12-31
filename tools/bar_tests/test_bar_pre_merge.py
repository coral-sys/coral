import re
import subprocess


class BarPreMerge:
    PART_OF = "Bar"

    # pre-merge (default)

    def test_pre_merge_checks_the_edited_crates_on_the_warm_cache(self):
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("RESULT: PASS", out)
        self.assertIn("crates expected 2, results lines seen 2", self.row(out, "verus"))
        self.assertIn("2 edited crates, 2 of them verified", self.row(out, "select"))
        self.assertIn("-p alpha -p gamma --tests", self.args("test"))  # the edited crates' own tests
        self.assertEqual(self.ran_binaries(), ["alpha/alpha", "gamma/gamma"])
        self.assertFalse((self.stub / "clean.args").exists(), "the pre-merge bar cleans nothing")
        self.assertFalse((self.stub / "run.args").exists(), "the pre-merge bar ran a control")

    def test_the_lint_cache_is_filled_again_when_the_rules_changed_or_cannot_be_told(self):
        """The stamp of a filled cache is good for one text of the lint's rules. A config whose rules bar.sh does not find gets none, or a changed rule would find an old stamp."""
        cache, filled = self.tmp / "vla", self.stub / "warm.args"
        cache.mkdir()
        git = ["git", "-C", str(self.ws), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        base = subprocess.run([*git, "rev-parse", "HEAD~1"], capture_output=True, text=True, check=True).stdout.strip()

        def fills(root: str, rule: str) -> int:
            """How often one bar fills the cache, with this `include` and this text of the one rule."""
            for path, text in (("-".join(("verus", "lint.toml")), root + "\n[ast]\n"), ("rules/one.toml", rule), ("more/two.toml", "")):
                (self.ws / path).parent.mkdir(exist_ok=True)
                (self.ws / path).write_text(text)
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-qm", "rules", "--allow-empty"], check=True)
            filled.unlink(missing_ok=True)
            self.bar(base=base, STUB_VLA_CACHE=str(cache))
            return len(filled.read_text().splitlines()) if filled.exists() else 0
        self.assertEqual([fills('include = ["rules"]', x) for x in ("# a", "# a", "# b")], [1, 0, 1])
        later = 'include = ["rules"]\n[x]\ninclude = ["more"]'  # a table's own list below is none of the config's
        self.assertEqual([fills(later, x) for x in ("# a", "# a", "# b")], [1, 0, 1])
        stamps = sorted((cache / ".bar-warm").iterdir())
        for root in ("include = ['rules']", 'include = ["rules", "more"]'):
            with self.subTest(root):
                self.assertEqual([fills(root, "# a"), fills(root, "# a")], [1, 1])
                self.assertEqual(sorted((cache / ".bar-warm").iterdir()), stamps)  # and it writes none

    def started_last(self, late: str, first: str) -> None:
        """Run the bar with `late`'s binary starting only once `first`'s has. The binaries run in parallel, so which
        starts first is a race; whichever it is, the bar's report lists them in cargo's order, alpha then gamma.
        The order is an event, not a delay: no fixed delay is long enough on a loaded pool host."""
        rc, out = self.bar(STUB_START_LAST=late, STUB_START_FIRST=first, CARGO_BUILD_JOBS="4")  # room for both: the first waits for the second
        self.assertEqual(rc, 0, out)
        started = [ln.split()[1] for ln in self.args("bins").splitlines() if " --list" not in ln]
        self.assertEqual(started[-1], late, "the stub did not set which binary started last")
        self.assertEqual(self.ran_binaries(), ["alpha/alpha", "gamma/gamma"])
        log = (self.tmp / "target").joinpath(*self.log("test.log")).read_text()
        self.assertEqual(re.findall(r"(?m)^     Running .+ \(\S+/(\w+)-[0-9a-f]+\)$", log), ["alpha", "gamma"], log)

    def test_the_test_report_keeps_cargos_order_when_alpha_starts_last(self):
        self.started_last("alpha/alpha", first="gamma/gamma")

    def test_the_test_report_keeps_cargos_order_when_gamma_starts_last(self):
        self.started_last("gamma/gamma", first="alpha/alpha")

    def test_crate_without_verus_code_may_report_zero(self):  # positive: gamma has no verus! block
        rc, out = self.bar({"gamma": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 0, out)
        self.assertIn("ok   gamma: 0 verified (no verus! code)", out)
