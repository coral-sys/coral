"""A crate that moved is on each list of the guards that read it where it stood, and no list spares it at its new place. Run by tools/test_bar.py.

The gate `rights` (tools/move_rights.py) asks that while a crate moves; this asks it from then on, by the same reader of the lists. A row says which text of a list names the place. Its planted case is this
tree's lists with that text gone: each list of the row has to stop reading the crate, or the row says nothing."""

from __future__ import annotations

import unittest

from bar_harness import HERE

import claim_reach
import move_rights

WS = HERE.parent
# From parts: a config's whole name in a test has every edit of that file run this suite.
STRATA, LINT = "strata" + ".toml", "verus-lint"
RULES, CI = "coral/config/" + "lint-rules", WS.parent / "ci"
# (a file of the crate; the text by which the lists name it; what stands there when nobody named it; the lists)
READ = (
    ("std/kernels/contract-parts/src/table.rs", "(contract-parts|", "(", ("tools/needs_sign.py:LOCK_PATHS",)),
    ("std/kernels/contract-parts/src/table.rs", '"std/kernels/contract-parts/src/**"', '"std/nowhere/**"', ("tcb-inventory",)),
    ("std/kernels/manifest/src/lex.rs", '"std/kernels/manifest/**"', '"std/nowhere/**"', ("layer-purity", "no-blas-vendor-words", "no-decoding-vocab", "no-new-open-spec-runtime", "no-prefix-cache-vocab", "no-tolerance-in-core", "uninterp-keys")),
    ("std/kernels/manifest/src/lex.rs", '"std/kernels/manifest/"', '"std/nowhere/"', ("tools/publish.py:host_only_errors()", "tools/stop_list.py:SCOPES[intlemma]", "tools/stop_list.py:SHARED", "tools/stop_list.py:shared()")),
    ("std/kernels/manifest/src/lex.rs", '"coral/std/kernels/manifest/', '"coral/std/nowhere/', ("tools/claim_home.py:elsewhere()", "tools/claim_roots.toml:sign")),
    ("std/policies/prefix-cache/src/lib.rs", '"std/policies/**"', '"std/nowhere/**"', ("one-serving-loop",)),
    ("std/devices/h100/src/lib.rs", "coral/std/devices", "coral/std/nowhere", ("ci/named_commits.py:PLACES", "tools/claim_roots.toml:sign")),
    ("std/backends/gpu-init/src/lib.rs", "coral/std/backends/gpu-init", "coral/std/nowhere", ("ci/named_commits.py:PLACES", "tools/claim_roots.toml:sign", "config/consumers/44-kernel-files.toml:premerge[coral-contract-scaffold=sync::tests::the_generated_files_are_current]")),
    ("std/devices/h100/src/lib.rs", "|devices|", "|nowhere|", ("tools/needs_sign.py:LOCK_PATHS",)),
    ("std/devices/h100/src/collectives.rs", "coral/std/devices", "coral/std/nowhere", ("ci/named_commits.py:PLACES", "tools/claim_roots.toml:sign")),
    ("std/devices/h100/src/collectives.rs", "|devices|", "|nowhere|", ("tools/needs_sign.py:LOCK_PATHS",)),
    ("std/backends/gpu-init/src/lib.rs", "|backends/gpu-init", "|nowhere", ("tools/needs_sign.py:LOCK_PATHS",)),
    ("std/backends/gpu/src/device/comm.rs", "|std/backends/gpu/src/(device", "|std/nowhere/src/(device", ("tools/needs_sign.py:REPLAY_PATHS",)),
    ("std/drivers/ffi/src/runtime.rs", "|std/drivers/ffi/src/(coll|coll_env", "|std/nowhere/src/(coll|coll_env", ("tools/needs_sign.py:REPLAY_PATHS",)),
    ("tests/simulated-driver/src/device.rs", '"tests/simulated-driver/**"', '"tests/nowhere/**"', ("layer-purity", "no-decoding-vocab", "no-prefix-cache-vocab", "no-blas-vendor-words", "model-name", "public-surface-hidden", "public-surface-plain", "decides-at-home", "no-global-state", "no-new-open-spec", "no-module-broadcast-use", "no-writer-in-a-server", "vendor-symbols", "tcb-test-inventory")),
    ("tests/simulated-backend/src/backend.rs", '"tests/simulated-backend/**"', '"tests/nowhere/**"', ("public-surface-hidden", "public-surface-plain", "contract-literal", "decides-at-home", "last-record-callsite", "no-global-state", "no-module-broadcast-use", "no-nested-ghost-seq", "no-new-open-spec", "no-writer-in-a-server", "vendor-symbols")),
    ("tests/block-diffusion-plugins/src/lib.rs", '"tests/block-diffusion-plugins/**"', '"tests/nowhere/**"', ("public-surface-hidden", "public-surface-plain", "contract-literal", "decides-at-home", "last-record-callsite", "no-global-state", "no-module-broadcast-use", "no-nested-ghost-seq", "no-new-open-spec", "no-writer-in-a-server", "vendor-symbols")),
    *((f, '"tests/witness/**"', '"tests/**"', ("capability-hygiene", "held-session-callsite", "held-session-back-maker", "held-session-pair", "held-session-single", "held-session-place-of", "loader-env-callsite", "session-seal-callsite")) for f in ("tests/simulated-driver/src/device.rs", "tests/simulated-backend/src/backend.rs", "tests/block-diffusion-plugins/src/lib.rs")),
    ("tests/simulated-driver/src/device.rs", "tests/simulated-driver", "tests/nowhere", ("tools/needs_sign.py:STRICT", "tools/needs_sign.py:BOUNDARY", "tools/claim_roots.toml:sign", "tools/claim_reach.py:DIRS", "tools/publish.py:host_only_errors()", "tools/stop_list.py:SHARED", "tools/stop_list.py:shared()", "tools/stop_list.py:SCOPES[intlemma]")),
    *((f, "|tests/(simulated-(driver|backend)|block-diffusion-plugins)", "", ("tools/needs_sign.py:MANIFEST",)) for f in ("tests/simulated-driver/Cargo.toml", "tests/simulated-backend/Cargo.toml", "tests/block-diffusion-plugins/Cargo.toml")),
    ("tests/block-diffusion-plugins/src/lib.rs", "tests/block-diffusion-plugins", "tests/nowhere", ("tools/needs_sign.py:LOCK_PATHS", "tools/claim_roots.toml:sign", "ci/named_commits.py:PLACES")),
    *((f, '"tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/"', '"tests/nowhere/"', ("tools/hygiene.py:check_crate_sources()", "tools/stop_list.py:census()", *(f"tools/stop_list.py:SCOPES[{k}]" for k in ("arity", "lemma_def", "global", "family")))) for f in ("tests/simulated-driver/src/device.rs", "tests/simulated-backend/src/backend.rs", "tests/block-diffusion-plugins/src/lib.rs")),
    *((f, '"tests/block-diffusion-plugins", "tests/simulated-backend", "tests/simulated-driver"', '"tests/nowhere"', ("tools/hygiene.py:check_plugin_kinds()",)) for f in ("tests/simulated-driver/src/device.rs", "tests/simulated-backend/src/backend.rs", "tests/block-diffusion-plugins/src/lib.rs")),
    *((f, f'"coral/{f.split("/src/")[0]}/src/*.rs"', '"coral/tests/nowhere/src/*.rs"', tuple(f"config/consumers/43-meanings.toml:premerge[{t}]" for t in (
        "cargo-coral=meanings::tests::every_plugin_in_the_workspace_has_a_meaning", "coral-oracle=judge::ops::tests::the_pinned_meanings_are_cargo_coral_meanings"))) for f in ("tests/simulated-driver/src/device.rs", "tests/simulated-backend/src/lib.rs", "tests/block-diffusion-plugins/src/lib.rs")),
    *((f, 'dir = "' + d + '"', 'dir = "tests/nowhere"', (STRATA + ":crate[*]",)) for f, d in (("tests/simulated-driver/Cargo.toml", "tests/simulated-*"), ("tests/simulated-backend/Cargo.toml", "tests/simulated-*"), ("tests/block-diffusion-plugins/Cargo.toml", "tests/block-diffusion-plugins"))),
    ("std/drafters/eagle1/src/lib.rs", '"std/drafters/**"', '"std/nowhere/**"', ("models-data-only", "models-forbid-unsafe", "workspace-docs")),
    ("std/drafters/eagle1/src/lib.rs", "|^coral/std/drafters/", "|^coral/std/nowhere/", ("tools/needs_sign.py:PREMISE_PATHS",)),
    # the next move adds its rows above this line
)
# Every folder of std/ that holds crates, and the folder it goes with: each list that names that one names this one too. None: its code is of a kind of its own, and a list names it for what it is.
# A new folder answers here first. One that was split off another (drafters, off models) goes with it.
GOES_WITH = {
    "backends": None, "decode": None, "devices": None, "drivers": None, "formats": None, "kernels": None, "lowerings": None, "models": None, "ops": None, "planners": None, "policies": None, "rewrites": None,
    "memory": None,
    "drafters": "models",
}
# (folder, how the names of the lists begin that leave it out, their file and a colon at least): why
LEAVES_OUT = {
    ("drafters", "config/consumers/48-hand-contracts.toml:"): "these tests cut Llama's plans by hand, and Llama's drafter stands in Llama's own crate",
    ("drafters", "config/consumers/55-limit-8.toml:"): "each of these tests asks one served target, and a drafter's row names the target that it drafts for",
    ("drafters", "config/consumers/56-listed-builds.toml:"): "each row is of a model whose server has a list of files of its own; no drafter's model here is one",
    ("drafters", "config/consumers/60-steps-a-record.toml:"): "how many draft tokens a step takes is said by the server's own crate, or by the model that reads the two together; a drafter's crate names no number",
    ("drafters", "ci/main_tests_daily.py:V4_PLANS"): "what moves DeepSeek-V4's plans, and its drafter stands in its own model's crate",
    ("drafters", "ci/old_quotes.py:TEST"): "it knows a test file by its name, and a drafter's crate has none: the crate of its model tests it",
}


def guards() -> dict[str, str]:
    """The files that hold the guards' lists: their texts, by the path from the repository's top."""
    found = [*(p for at in (RULES, claim_reach.MOVED_FOLDERS[RULES]) for p in (WS.parent / at).glob("*.toml")), WS / (LINT + ".toml"), WS / STRATA, *HERE.glob("*.toml"), *(WS / "config/consumers").glob("*.toml"),
             *(p for d in (HERE, CI) for p in d.glob("*.py") if not p.name.startswith("test_"))]
    return {claim_reach.as_today(p.relative_to(WS.parent).as_posix()): p.read_text(encoding="utf-8") for p in found}


A_CRATE_THAT_NEVER_WAS = "nowhere/at-all/Cargo.toml"


def read_by(lists: move_rights.Lists, file: str) -> set[str]:
    """The lists that name `file`'s place. A table of strata.toml for every folder names none (`dir = "*"`): no crate can fall out of it, and it does
    not stand in for the row of a crate's own."""
    return {name for name, some in lists.items() if any(not x.spares and x.names(file) and not x.names(A_CRATE_THAT_NEVER_WAS) for x in some)}


def folders() -> dict[str, list[str]]:
    """The folders of std/ that hold crates: the Rust sources of each, by their paths from the workspace."""
    found: dict[str, list[str]] = {}
    for manifest in sorted((WS / "std").glob("*/**/Cargo.toml")):
        found.setdefault(manifest.relative_to(WS / "std").parts[0], []).extend(p.relative_to(WS).as_posix() for p in sorted((manifest.parent / "src").rglob("*.rs")))
    return found


def leaves_out(lists: move_rights.Lists, folder: str, other: str, files: dict[str, list[str]]) -> set[str]:
    """The lists that read a file of `other` and none of `folder`. Where the two have crates of one name (a card's, as std/devices/h100 and std/tuning/h100), `other`
    is asked by those alone: what a list says of a card without a crate in `folder` (the TPU has no band table) says nothing of `folder`."""
    crate = lambda f: f.split("/")[2]  # noqa: E731
    both = {crate(f) for f in files[folder]} & {crate(f) for f in files[other]}
    of_other = [f for f in files[other] if not both or crate(f) in both]
    reads = lambda some, all_of: any(not x.spares and x.names(f) for x in some for f in all_of)  # noqa: E731
    return {name for name, some in lists.items() if reads(some, of_other) and not reads(some, files[folder])}


def say_nothing(reasons: dict[tuple[str, str], str]) -> list[tuple[str, str]]:
    """The rows of LEAVES_OUT that excuse more than the lists of one file, or that give no reason."""
    return [(folder, begin) for (folder, begin), why in reasons.items() if not begin.partition(":")[0].strip() or ":" not in begin or len("".join(why.split())) < 10]


class MovedCratesKeepTheirLists(unittest.TestCase):
    def test_a_list_is_left_out_by_its_file_and_for_a_reason(self):
        self.assertEqual(say_nothing(LEAVES_OUT), [])
        why = "a reason of some words"
        for begin, said in (("", why), ("  ", why), (":", why), ("config/consumers", why), ("a.toml:row", ""), ("a.toml:row", " \n" * 20), ("a.toml:row", "it is so")):  # planted
            with self.subTest(begin, said=said):
                self.assertEqual(say_nothing({("drafters", begin): said}), [("drafters", begin)])
        self.assertEqual(say_nothing({("drafters", "a.toml:row"): why}), [])

    def test_every_folder_of_std_is_on_each_list_of_the_folder_it_goes_with(self):
        files, texts = folders(), guards()
        self.assertEqual(set(files), set(GOES_WITH), "a folder of std/ with crates has no answer in GOES_WITH, or an answer has no folder")
        lists, spared = move_rights.lists(texts), set()
        for folder, other in GOES_WITH.items():
            if other is None:
                continue
            with self.subTest(folder):
                begins = [begin for at, begin in LEAVES_OUT if at == folder]
                out = leaves_out(lists, folder, other, files)
                spared |= {(folder, begin) for begin in begins if any(name.startswith(begin) for name in out)}
                self.assertEqual({name for name in out if not name.startswith(tuple(begins))}, set(), f"these lists name std/{other} and not std/{folder}")
        self.assertEqual(spared, set(LEAVES_OUT), "a reason that no list needs")
        planted = {path: text.replace("std/drafters/**", "std/nowhere/**") for path, text in texts.items() if path.endswith("/models-data-only.toml")}
        self.assertIn("models-data-only", leaves_out(move_rights.lists(planted), "drafters", "models", files))  # planted: one list forgot it

    def test_each_list_names_the_new_place_by_its_own_text(self):
        texts = guards()
        for file, said, instead, names in READ:
            with self.subTest(file, said=said):
                self.assertTrue((WS / file).is_file(), "the row names a file that is not there")
                holds = {path: text for path, text in texts.items() if said in text}  # the lists that say it stand in these
                self.assertEqual(set(names) - read_by(move_rights.lists(holds), file), set())
                self.assertEqual(set(names) & read_by(move_rights.lists({path: text.replace(said, instead) for path, text in holds.items()}), file), set())  # planted: nobody named it

    def test_every_crate_of_tests_is_a_test_to_the_servers_checks_and_three_have_a_rule_of_their_own(self):
        """planted-checks-run counts who calls a planted check, and `test_callers` says who does not count. It judges no check of a crate that it names there, so simulated-checks-run judges those of the three."""
        texts, callers, rule = guards(), "planted-checks-run.test_callers", "simulated-checks-run"
        holds = {path: text for path, text in texts.items() if rule in text and path.endswith(".toml")}
        spared = lambda some, file: any(x.spares and x.names(file) for x in move_rights.lists(some).get(callers, []))  # noqa: E731
        for name in ("simple-x", "blob", "planted-program", "witness/block"):
            with self.subTest(name):
                self.assertTrue(spared(holds, f"tests/{name}/src/main.rs"))
        self.assertFalse(spared({path: text.replace('test_callers = ["tests/**"]', 'test_callers = ["tests/witness/**"]') for path, text in holds.items()}, "tests/simple-x/src/main.rs"))  # planted
        for file in ("tests/simulated-driver/src/device.rs", "tests/simulated-backend/src/backend.rs", "tests/block-diffusion-plugins/src/lib.rs"):
            with self.subTest(file):
                self.assertTrue((WS / file).is_file())
                self.assertIn(rule, read_by(move_rights.lists(holds), file))
                crate = file.split("/src/")[0]
                self.assertNotIn(rule, read_by(move_rights.lists({path: text.replace(f"{crate}/**", "tests/nowhere/**") for path, text in holds.items()}), file))  # planted


if __name__ == "__main__":
    unittest.main(verbosity=2)
