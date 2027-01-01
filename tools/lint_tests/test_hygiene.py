"""Lint controls: class Hygiene (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import functools
import re

from collections import Counter

from lint_harness import ENGINE, PLUGIN, STATE, Base, Tree, beyond, crate_path, pristine, pristine_all, rule_of

SERVER = crate_path("coral-server-command", "src/lib.rs")


def ceiling_of(file: str) -> str:
    """The name of the rule that holds `file`."""
    return "size-hard-" + re.sub(r"/src/|[/_]", "-", file.removesuffix(".rs"))


def ceilings(rules: dict[str, str], there) -> tuple[dict[str, tuple[str, int]], list[str]]:
    """({rule: (file, lines)} of the files held over 2,000 lines by a ceiling of their own, what is wrong with these rules), from the texts of config/lint-rules by
    name; `there(file)`: it stands in the tree. Each ceiling has one file, by whose path it is named and which size-hard itself leaves out; and size-hard leaves out no
    other. That none is added or raised is asked against the base (cap_delta.py hard_ratchet, planted in test_cap_delta.py)."""
    import tomllib
    held, wrong = {}, []
    for name, text in sorted(rules.items()):
        if name.startswith("size-hard-"):
            rule = tomllib.loads(text)["ast"]["rules"].get(name, {})
            files = rule.get("include", [])
            if len(files) != 1 or not there(files[0]):
                wrong.append(f"{name}: holds {files}, not one file of the tree")
            elif name != ceiling_of(files[0]):
                wrong.append(f"{name}: is not named by its file {files[0]}")
            else:
                held[name] = files[0], rule["max_file_lines"]
    out = tomllib.loads(rules["size-hard"])["ast"]["rules"]["size-hard"].get("exclude", [])
    return held, wrong + [f"size-hard leaves out {f}, which has no ceiling of its own" for f in out if f not in {f for f, _ in held.values()}] + [
        f"{n}: size-hard does not leave out {f}" for n, (f, _) in held.items() if f not in out]


def too_long(tree: Tree) -> list[str]:
    return [e for e in tree.vla(sizes=True, rules=("crate_hygiene",)) if rule_of(e).startswith("size-hard")]


@functools.cache
def too_long_in_the_tree() -> Counter[str]:
    """What size-hard says with nothing planted: a file that is over the cap is the tree's, and class Clean names it."""
    return Counter(too_long(Tree(pristine(), copy=False)))


class Hygiene(Base):
    def model(self, text: str) -> None:
        """A model crate written from scratch (std/models/planted) with `text` in its root."""
        self.t.new_crate("std/models/planted", "coral-planted-model", files={"src/lib.rs": "//! Planted.\n" + text})

    def test_file_over_cap_lines(self):
        self.t.write(crate_path("coral-kernel-manifest", "src/planted_big.rs"), "pub const X: u8 = 0;\n" * 1501)
        self.only_vla("size", "file has 1501 lines (cap 1500)")

    def test_file_over_2000_lines_is_refused(self):  # size-hard: level deny, where size only warns at 1,500
        self.t.write(crate_path("coral-kernel-manifest", "src/planted_big.rs"), "pub const X: u8 = 0;\n" * 2001)
        self.only_vla("size-hard", "file has 2001 lines (cap 2000)")

    def test_a_file_with_a_verus_block_has_2500_lines(self):
        """size-hard knows such a file by its block: at 2,500 lines it passes, one more is refused, and a file that only names `verus!` in a comment has 2,000."""
        block = lambda n: "verus! {\n\n" + "pub open spec fn x() -> int { 0 }\n" * (n - 4) + "\n} // verus!\n"  # noqa: E731
        path = crate_path("coral-kernel-manifest", "src/planted_big.rs")
        self.t.write(path, block(2500))
        self.assertEqual([e for e in self.t.vla(sizes=True) if rule_of(e).startswith("size-hard")], [])
        self.t.write(path, block(2501))
        self.only_vla("size-hard", "file has 2501 lines (cap 2500)")
        self.t.write(path, "// verus! { }\n" + "pub const X: u8 = 0;\n" * 2000)
        self.only_vla("size-hard", "file has 2001 lines (cap 2000)")

    def test_file_of_1600_lines_warns_without_failing(self):  # negative control for size-hard: under 2,000 only warns
        self.t.write(crate_path("coral-kernel-manifest", "src/planted_big.rs"), "pub const X: u8 = 0;\n" * 1600)
        self.only_vla("size", "file has 1600 lines (cap 1500)")
        self.assertEqual([e for e in self.t.vla(sizes=True) if rule_of(e).startswith("size")], [])

    def test_a_test_file_does_not_count_toward_the_hard_ceiling(self):
        """A 2,500-line test file (named *_tests.rs, the repository's form for a #[cfg(test)] module in its own file)
        has no size finding; the same lines in a file of shipped code fail (test_file_over_2000_lines_is_refused). An
        inline `#[cfg(test)] mod tests { .. }` block counts as the file's own lines: split it out to stay under."""
        self.t.append(crate_path("coral-kernel-manifest", "src/lib.rs"), "#[cfg(test)]\nmod planted_big_tests;\n")
        self.t.write(crate_path("coral-kernel-manifest", "src/planted_big_tests.rs"), "pub const X: u8 = 0;\n" * 2500)
        self.assertEqual([e for e in self.t.vla(warnings=True, sizes=True) if "planted_big_tests.rs" in e], [])

    def test_a_file_over_2000_lines_cannot_grow_past_its_ceiling(self):
        """Each file already over 2,000 lines is held by its own instance (size-hard-<slug>) at its size: one more line
        fails, at its ceiling it passes. The plant grows the real files (appends lines) and never replaces their text:
        the control runs every rule of size-hard's kind, and other instances of that kind exclude the
        held file by name (layer-purity's baseline excludes engines/clean/iface/src/decl.rs). With the file's text
        gone, such an exclude keeps out no finding and verus-lint refuses it (report_unused_exclude), which is a
        finding about the plant, not about size-hard."""
        planted, lines = crate_path("coral-kernel-manifest", "src/planted_held.rs"), 2050   # one of its own beside those of the tree, which may have none
        self.t.write(planted, "pub const X: u8 = 0;\n" * lines)
        self.t.write(f"config/lint-rules/{ceiling_of(planted)}.toml", f'[ast.rules.{ceiling_of(planted)}]\nlevel = "deny"\nkind = "crate_hygiene"\ntests = false\ninclude = ["{planted}"]\nmax_file_lines = {lines}\n')
        self.t.edit("config/lint-rules/size-hard.toml", "exclude = [\n", f'exclude = [\n  "{planted}",\n')
        held, wrong = ceilings({f.stem: f.read_text() for f in (self.t.root / "config/lint-rules").glob("size-hard*.toml")}, lambda f: (self.t.root / f).is_file())
        self.assertEqual(wrong, [])
        self.assertIn(ceiling_of(planted), held)
        for path, ceiling in held.values():
            text = (self.t.root / path).read_text()
            have = len(text.splitlines())
            self.assertTrue(text.endswith("\n") and have <= ceiling, f"{path}: {have} lines, ceiling {ceiling}")
            self.t.append(path, "// planted line\n" * (ceiling - have))
        found = lambda: sorted(beyond(too_long(self.t), too_long_in_the_tree))
        self.assertEqual(found(), [])
        for path, _ in held.values():
            self.t.append(path, "// planted line\n")
        errs = found()
        self.assertEqual(sorted(map(rule_of, errs)), sorted(held), "\n".join(errs))
        for e in errs:
            path, ceiling = held[rule_of(e)]
            self.assertIn(path, e)
            self.assertIn(f"file has {ceiling + 1} lines (cap {ceiling})", e)

    def test_a_ceiling_without_its_file_and_a_file_without_its_ceiling_are_named(self):
        rule = '[ast.rules.{0}]\ninclude = ["{1}"]\nmax_file_lines = 2100\n'.format
        hard = '[ast.rules.size-hard]\nmax_file_lines = 2000\nexclude = [{0}]\n'.format
        name, file = "size-hard-std-fx-big-part", "std/fx/src/big_part.rs"
        right = {"size-hard": hard(f'"{file}"'), name: rule(name, file)}
        self.assertEqual(ceilings(right, {file}.__contains__), ({name: (file, 2100)}, []))
        for why, rules, there in (("holds ['std/fx/src/big_part.rs'], not one file of the tree", right, set()),   # planted, each: the file went and its rule stayed
                                  (f"leaves out {file}, which has no ceiling", {"size-hard": right["size-hard"]}, {file}),   # the rule went, the exception stayed: no limit at all
                                  (f"does not leave out {file}", {**right, "size-hard": hard("")}, {file}),
                                  ("is not named by its file", {**right, "size-hard-other": rule("size-hard-other", file)}, {file})):
            with self.subTest(why):
                wrong = ceilings(rules, there.__contains__)[1]
                self.assertTrue(any(why in w for w in wrong), wrong)

    def test_crate_over_20k_lines(self):
        for i in range(23):
            self.t.write(crate_path("coral-kernel-manifest", f"src/planted_part{i}.rs"), "pub const X: u8 = 0;\n" * 900)
        self.only_vla("size", "crate `coral-kernel-manifest` has")

    def test_verified_crate_with_nothing_verus_sees_is_refused(self):  # planted: verify = true on plain Rust
        self.t.edit(crate_path("coral-oracle", "Cargo.toml"), "verify = false", "verify = true")
        self.only_vla("verified-crate-verifies",
                      "crate `coral-oracle` sets [package.metadata.verus] verify = true but has no `verus!` block")

    def test_model_name_in_plugin(self):
        self.t.append(PLUGIN, "pub const GEMMA3_HIDDEN: u64 = 5376;\n")
        self.only_vla("model-name", "GEMMA3_HIDDEN")

    def test_model_name_in_string(self):
        self.t.append(ENGINE, "pub const N: &str = \"DeepSeek-V2\";\n")
        self.only_vla("model-name", "DeepSeek")

    def test_model_names_in_comments_tests_and_models_pass(self):
        self.t.append(PLUGIN, "// qwen36, gemma3 and llama in a comment\n/// DeepSeek in a doc comment.\npub struct PlantedDocumented;\n")
        self.t.new_module(crate_path("coral-kernel-manifest", "src/tests.rs"), "fn llama31_fixture() {}\n")
        self.model("#![forbid(unsafe_code)]\npub const QWEN36_NAME: &str = \"qwen36\";\n")
        self.clean_vla()

    def test_milestone_names_in_crate_names(self):
        for bad in self.cases(("g1-plan", "coral-goal1", "o7-step", "state-d48", "qwen-l3")):
            with self.subTest(name=bad):
                self.t.new_crate("std/decode/extra", bad, [crate_path("coral-kernel-manifest")])
                self.only_vla("crate-name", f"crate name `{bad}`")

    def test_near_miss_crate_name(self):
        self.t.new_crate("std/decode/extra", "geom-g10-gridlike", [crate_path("coral-kernel-manifest")])
        self.clean_vla()

    def test_constant_wf(self):
        self.t.append(STATE, "pub struct PlantedW;\nimpl PlantedW { pub fn wf(&self) -> bool { true } }\n")
        self.only_vla("wf-const", "returns the constant `true`")

    def test_spec_wf_true_is_fine(self):
        self.t.append(STATE, "verus! { pub struct PlantedW2; impl PlantedW2 { pub open spec fn wf(&self) -> bool { true } } }\n")
        self.clean_vla()

    def test_ungated_mod_tests_hides_a_mint(self):
        self.t.append(ENGINE, "mod tests;\n")
        self.t.write(crate_path("coral-frontend-openai", "src/tests.rs"), "fn x() { PeerWindow::mint(); }\n")
        self.only_vla("test-gate", "`mod tests;` declares a test-only file without `#[cfg(test)]`")

    def test_ungated_path_mod_into_tests_dir(self):
        self.t.append(ENGINE, "#[path = \"tests/helper.rs\"]\nmod helper;\n")
        self.t.write(crate_path("coral-frontend-openai", "src/tests/helper.rs"), "fn h() {}\n")
        self.only_vla("test-gate", "`mod helper;`")

    def test_gated_mod_tests_passes(self):
        self.t.append(ENGINE, "#[cfg(test)]\nmod planted_tests;\n")
        beside = ENGINE.endswith(("/lib.rs", "/mod.rs"))
        self.t.write(f"{ENGINE.rsplit('/', 1)[0] if beside else ENGINE[:-3]}/planted_tests.rs", "//! Planted.\n")
        self.clean_vla()

    def test_models_have_no_proofs(self):
        self.model("#![forbid(unsafe_code)]\nverus! { proof fn lemma() {} }\n")
        errs = [e for e in self.t.vla() if e not in pristine_all()]
        self.assertEqual({rule_of(e) for e in errs}, {"models-data-only"}, errs)
        self.assertTrue(any("`verus!` in a data-only layer" in e for e in errs), errs)
        self.assertTrue(any("`proof fn lemma`" in e for e in errs), errs)

    def test_model_crate_root_deny_is_not_forbid(self):
        self.model("#![deny(unsafe_code)]\n")
        self.only_vla("models-forbid-unsafe", "forbid(unsafe_code)")

    def test_model_file_allowing_unsafe_code_is_refused(self):
        self.model("#![forbid(unsafe_code)]\n#[allow(unsafe_code)]\nfn planted() {}\n")
        self.only_vla("models-forbid-unsafe", "allow(unsafe_code)")

    def planner(self, text: str) -> None:
        """The same in a crate that builds plans (std/planners/planted)."""
        self.t.new_crate("std/planners/planted", "coral-planted-planner", files={"src/lib.rs": "//! Planted.\n" + text})

    def test_planner_crate_root_deny_is_not_forbid(self):
        self.planner("#![deny(unsafe_code)]\n")
        self.only_vla("models-forbid-unsafe", "forbid(unsafe_code)")

    def test_planner_file_allowing_unsafe_code_is_refused(self):
        self.planner("#![forbid(unsafe_code)]\n#[allow(unsafe_code)]\nfn planted() {}\n")
        self.only_vla("models-forbid-unsafe", "allow(unsafe_code)")

    def test_a_planner_names_no_model(self):
        self.planner("#![forbid(unsafe_code)]\npub const GEMMA3_HIDDEN: u64 = 5376;\n")
        self.only_vla("model-name", "GEMMA3_HIDDEN")

    def test_rlimit_above_the_default(self):
        self.t.append(STATE, "verus! {\n#[verifier::rlimit(40)]\nproof fn planted() {}\n}\n")
        self.only_vla("rlimit-cap", "`rlimit(40)` is above the cap 10")

    def test_rlimit_infinity(self):  # in a crate written from scratch
        self.t.new_crate("tests/verify/planted-probe", "coral-planted-probe", files={
            "src/lib.rs": "//! Planted.\nverus! {\n#[verifier(rlimit(infinity))]\nproof fn planted() {}\n}\n"})
        self.only_vla("rlimit-cap", "rlimit(infinity)")

    def test_no_print_in_library_layers(self):
        self.t.append(STATE, "fn report() { println!(\"step\"); }\n")
        self.only_vla("no-print", "`println!` in library code")

    def test_no_print_in_std_and_runtime_libraries(self):
        for rel, mac in self.cases(((ENGINE, "eprintln"), (STATE, "dbg"))):
            with self.subTest(rel=rel):
                self.t.append(rel, f"fn report() {{ {mac}!(\"step\"); }}\n")
                self.only_vla("no-print", f"`{mac}!` in library code")

    def test_no_print_in_the_ffi_crates_and_the_simt_backend(self):
        # `eprintln!` panics on a closed stderr, in a drop too; `coral_driver_ffi::report` does not.
        for crate in self.cases(("coral-driver-ffi", "coral-driver-hip", "coral-backend-gpu", "coral-driver-pjrt", "coral-backend-compiled", "coral-backend-pjrt")):
            with self.subTest(crate=crate):
                self.t.append(crate_path(crate, "src/lib.rs"), "fn planted_say() { eprintln!(\"step\"); }\n")
                self.only_vla("no-print", "`eprintln!` in library code")

    def test_no_print_in_the_cli_library(self):
        self.t.append(crate_path("cargo-coral", "src/lib.rs"), "fn report() { eprintln!(\"step\"); }\n")
        self.only_vla("no-print", "`eprintln!` in library code")

    def test_no_print_in_the_shared_server(self):
        # Its lines go to the writer the binary's root gives it, so the banner is always first.
        self.t.append(SERVER, "fn report() { println!(\"step\"); }\n")
        self.only_vla("no-print", SERVER)

    def test_src_bin_roots_may_print(self):
        for rel in self.cases((crate_path("coral-kernel-manifest", "src/bin/planted_check.rs"), crate_path("coral-kernel-manifest", "src/main.rs"))):
            with self.subTest(rel=rel):
                self.t.write(rel, "fn report() { println!(\"step\"); }\n")
                self.clean_vla()

    def test_src_bin_module_may_not_print(self):
        self.t.write(crate_path("coral-kernel-manifest", "src/bin/planted/report.rs"), "fn report() { println!(\"step\"); }\n")
        self.only_vla("no-print", "`println!` in library code")

    def test_a_build_script_may_not_print(self):
        # Control: a build script under the rule's layers is refused, cargo directive or not.
        for line in self.cases(("cargo:rerun-if-changed=src", "step")):
            with self.subTest(line=line):
                self.t.write(crate_path("coral-kernel-manifest", "build.rs"), f"fn report() {{ println!(\"{line}\"); }}\n")
                self.only_vla("no-print", "`println!` in library code")

    def test_cargo_coral_binary_may_print(self):
        self.t.append(crate_path("cargo-coral", "src/main.rs"), "fn report() { println!(\"step\"); }\n")
        self.clean_vla()
