"""Lint controls: class ContractLiteral (run by tools/test_lint.py; shared harness in lint_harness.py). A kernel's contract is
written with the macro, never by hand, and no other place of std or engines writes a launch: config/lint-rules/contract-literal.toml."""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path
from unittest import mock

from lint_harness import CAP_BASE_ENV, WS, Base, crate_path, rule_config

RULE = "contract-literal"
RULE_FILE = f"config/lint-rules/{RULE}.toml"
DEVICE, MODEL = "coral-kernel-mi210", "coral-model-llama31"
SRC, MODEL_SRC = crate_path(DEVICE, "src"), crate_path(MODEL, "src")
DATA, KERNEL, PLAN_DATA = "coral_plan_schema::data", "coral_plan_schema::kernel", "coral_plan_ir::data"
LAUNCHES = {"LaunchWire": DATA, "LaunchData": PLAN_DATA}
TYPES = [f"{name}Wire" for name in (
    "Contract Event Launch Port Output BodyNode Operand View Cell Word Linear Affine Family Target Pin Arg Assert").split()]
# The whole rule but its counts and its words, written out a second time: a type or a place taken out of it, or a key that keeps
# findings out (`exclude`, `allow`, `overridable`, `read_methods`), then turns a control red.
PINNED = {
    "kind": "closed_construction",
    "level": "deny",
    "include": ["graph/**", "std/**", "runtime/**", f"{crate_path('coral-simulated-backend')}/**", f"{crate_path('coral-simulated-driver')}/**", f"{crate_path('coral-block-diffusion-plugins')}/**", "server/**", "plan/**", "engines/**", f"{crate_path('coral-cli')}/**"],
    "types": [*LAUNCHES],
    "fields": "rank device digest grid peer args comm".split(),
    "also": [{"include": ["std/kernels/**", f"{crate_path('coral-plan-kernel-declarations')}/**"], "types": TYPES}],
}
# The files that make launches as their work, with the number of places, when `counts` came in. It bounds the rule's own where the
# base has none; it is never edited.
FIRST = {
    crate_path("coral-plan-devices", "src/chunk_units.rs"): 1,
    crate_path("coral-plan-devices", "src/contract_bytes/mod.rs"): 1,
    crate_path("coral-plan-verifier", "src/from_wire.rs"): 1,
    crate_path("coral-kernel-host", "src/meets/data.rs"): 1,
    crate_path("coral-plan-schema", "src/contract_form.rs"): 5,
    crate_path("coral-plan-schema", "src/copy.rs"): 3,
    crate_path("coral-plan-schema", "src/normal.rs"): 2,
}
# The proved functions that a contract's text calls: where the macro made a launch, they do. Each promises what it says of it (`ensures`), so no reader has to believe the place. No other file ever came in.
BUILDERS = {
    crate_path("coral-plan-contract-builders", "src/launch.rs"): 1,
    crate_path("coral-plan-contract-builders", "src/ranks.rs"): 2,
    crate_path("coral-plan-contract-builders", "src/wire.rs"): 1,
}
COPIES = crate_path("coral-plan-schema", "src/copy.rs")
CATALOG = crate_path(DEVICE, "src/catalog/served.rs")
# New crates: a model, a target, a device initialization, a root, a new kind of plugin, an engine.
PLACES = ("std/drafters/planted", "std/models/planted", "std/planners/planted", "server/planted", "std/devices/planted", "std/open/planted", "engines/shared/planted", "std/planted/one", "engines/planted/mi210", "cli/planted")

# Each way to make or change a contract without the macro: its text, and words of the refusal: the type, or the field written to.
REFUSED = {
    "alias": (f"use {DATA}::*; type W = ContractWire; fn f() {{ let c = W {{ items: i, events: vec![] }}; }}", "ContractWire"),
    "argw": (f"use {DATA}::*; fn f() {{ g(ArgWire::Null) }}", "ArgWire"),
    "asserti": (f"use {DATA}::AssertWire::AllHold; fn f() {{ let e = AllHold {{ rank: 0 }}; }}", "AssertWire"),
    "assertw": (f"use {DATA}::AssertWire; fn f() {{ let e = AssertWire::AllHold {{ rank: 0 }}; }}", "AssertWire"),
    "braces": ("use coral_plan_schema::{data::*, kernel::*}; fn f() { let mut c = g(); c.events = vec![]; }", "field `events`"),
    "cellw": (f"use {DATA}::*; fn f() {{ g(CellWire {{ buffer: a, offset: b, width: 4 }}) }}", "CellWire"),
    "crateas": ("use coral_plan_schema as w; fn f() { g(w::data::ViewWire { rank: 1 }) }", "ViewWire"),
    "cratelow": ("use coral_plan_schema as w; use w::data::*; fn f() { let mut c = g(); c.events = vec![]; }", "field `events`"),
    "dflt": (f"use {DATA}::EventWire; fn f() {{ let e: EventWire = Default::default(); }}", "EventWire"),
    "event": (f"use {DATA}::*; fn f() {{ let c = EventWire {{ launches: vec![] }}; }}", "EventWire"),
    "fromstr": (f"fn f(s: &str) {{ let c = serde_json::from_str::<{DATA}::ContractWire>(s); }}", "ContractWire"),
    "glob": (f"use {DATA}::*; fn f() {{ let v = ViewWire {{ rank: 3 }}; }}", "ViewWire"),
    "launch": (f"use {DATA}::*; fn f() {{ let c = LaunchWire {{ args: vec![] }}; }}", "LaunchWire"),
    "macrod": (f"use {DATA}::*; macro_rules! m {{ () => {{ ContractWire {{ items: i, events: vec![] }} }} }}", "ContractWire"),
    "modalias": (f"use {DATA} as d; fn f() {{ let c = d::ContractWire {{ items: i, events: vec![] }}; }}", "ContractWire"),
    "multiline": (f"use {DATA}::*;\nfn f() {{\n    let c = ContractWire\n    {{\n        events: vec![],\n    }};\n}}", "ContractWire"),
    "mutfull": (f"fn f() {{ let mut c = crate::old::contract(); c.events.clear(); push(&mut c) }} use {DATA} as d;", "field `events`"),
    "mutglob": (f"use {DATA}::*; fn f() {{ let mut c = g(); c.events = vec![]; c.inputs.clear(); }}", "field `events`"),
    "mutref": (f"fn f(c: &mut {DATA}::ContractWire) {{ c.events.clear(); }}", "field `events`"),
    "plain": (f"use {DATA}::*; fn f() {{ let c = ContractWire {{ events: vec![], items: i, inputs: vec![], body: vec![], outputs: vec![] }}; }}",
              "ContractWire"),
    "portw": (f"use {DATA}::{{PortWire as P}}; fn f() {{ g(P {{ view: a }}) }}", "PortWire"),
    "qualified": (f"fn f() {{ let c = {DATA}::ContractWire {{ items: i, events: vec![] }}; }}", "ContractWire"),
    "renamed": (f"use {DATA}::ContractWire as W; fn f() {{ let c = W {{ items: i, events: vec![] }}; }}", "ContractWire"),
    "reordered": (f"use {DATA}::*; fn f() {{ let c = ContractWire {{ outputs: vec![], items: i, events: vec![], inputs: vec![], body: vec![] }}; }}",
                  "ContractWire"),
    "selfimpl": (f"use {DATA}::*; trait T {{ fn g() -> Self; }} impl T for ContractWire {{ fn g() -> Self {{ Self {{ items: i, events: vec![] }} }} }}",
                 "ContractWire"),
    "update": (f"use {DATA}::*; fn f(mut c: ContractWire) {{ c.events = vec![]; c.inputs.clear(); }}", "field `events`"),
}
# What only names a contract's type, takes a contract, takes one apart to read it, or hands on one that the macro gave.
PASSES = {
    "built": f"use {KERNEL} as k; fn f() {{ let e = k::BuiltWire {{ buffers: b, contract: c, binding: d }}; }}",
    "closure_ty": f"use {DATA}::*; fn f() {{ let g = || -> ContractWire {{ x() }}; }}",
    "destructure": f"use {DATA}::*; fn f(c: ContractWire) {{ let ContractWire {{ mut events, .. }} = c; }}",
    "generic": f"use {DATA}::*; fn f() -> Result<ContractWire, &'static str> {{ x() }}",
    "register": f"use {KERNEL}::*; fn f() {{ let e = KernelEntryWire {{ zeroes_on_overflow: false, id: x, covers: c, build: b }}; }}",
    "returns": f"use {DATA}::*; fn f(x: ContractWire) -> ContractWire {{ x }}",
    "reads": f"use {DATA}::*; fn f(c: &ContractWire) -> bool {{ c.events.iter().flat_map(|e| &e.launches).any(|l| matches!(l.args[0], ArgWire::Null)) }}",
    "comment": '/// ContractWire { events: a } in a comment and "ContractWire { x }" in a string.\nconst S: &str = "ContractWire { events }";',
    "binary": "use coral_plan_schema::binary::Binary; const X: &[&Binary] = &[];",
}
# Outside the kernels' crates: each way to write a launch, NAME, whose module is HOME.
LAUNCH_REFUSED = {
    "plain": "use HOME::NAME; pub fn f() { let l = NAME { kernel: 0, grid: vec![1, 1, 1] }; }",
    "renamed": "use HOME::NAME as RNAME; pub fn f() { let l = RNAME { kernel: 0 }; }",
    "alias": "pub type PlantedNAME = HOME::NAME; pub fn f() { let l = PlantedNAME { kernel: 0 }; }",
    "glob": "use HOME::*; pub fn f() { let l = NAME { kernel: 0 }; }",
    "module": "use HOME as d; pub fn f() { let l = d::NAME { kernel: 0 }; }",
    "raw": "pub fn f() { let l = HOME::r#NAME { kernel: 0 }; }",
    "macro_body": "macro_rules! mNAME { () => { NAME { kernel: 0 } } }",
    "as_self": "trait M { fn mk() -> Self; } impl M for HOME::NAME { fn mk() -> Self { Self { kernel: 0 } } }",
}
# Each way to change one that the file was given, whatever it is called.
LAUNCH_CHANGED = {
    "by_place": ("pub fn f() { let mut c = x::contract(); c.events[0].launches[0].grid = vec![]; }", "field `grid`"),
    "by_loop": ("pub fn f(c: &mut W) { for l in c.events.iter_mut().flat_map(|e| &mut e.launches) { l.args.clear(); } }", "field `args`"),
    "by_ref": ("pub fn f(e: &mut W) { if let Some(l) = e.launches.first_mut() { g(&mut l.digest) } }", "field `digest`"),
    "by_pair": ("pub fn f(c: &mut W) { let l = x::launch(c); (l.rank, l.peer) = (0, None); }", "field `peer`"),
    "by_loop_pattern": ("use HOME::LaunchWire; pub fn f(v: &mut Vec<LaunchWire>) { for LaunchWire { args, .. } in v.iter_mut() { args.clear() } }",
                        "`LaunchWire`"),
    "by_some_pattern": ("use HOME::LaunchWire; pub fn f(e: &mut W) { if let Some(LaunchWire { grid, .. }) = e.launches.first_mut() { grid.clear() } }",
                        "`LaunchWire`"),
    "by_parameter": ("use HOME::LaunchWire; pub fn f(LaunchWire { args, .. }: &mut LaunchWire) { args.clear() }", "`LaunchWire`"),
    "in_a_macro": ("macro_rules! m { ($l:expr) => { $l.comm = None; } }", "field `comm`"),
    "a_field_by_name": ("macro_rules! m { ($l:expr, $f:ident) => { $l.$f = 0; } }", "field `$`"),
}
# What a plan does with launches that it was given: it takes, reads and orders them, and puts them into a contract.
LAUNCH_PASSES = {
    "takes": f"use {DATA}::{{ContractWire, EventWire, LaunchWire}}; pub fn f(l: LaunchWire) -> ContractWire {{ ContractWire {{ events: vec![EventWire {{ launches: vec![l] }}] }} }}",
    "reads": f"use {DATA}::LaunchWire; pub fn f(l: &LaunchWire) -> usize {{ let LaunchWire {{ grid, .. }} = l; grid.len() + l.args.len() }}",
    "numbers": f"use {DATA}::LaunchWire; pub fn f(l: &mut LaunchWire) {{ l.kernel = 3; }}",
    # What the rule's help says of a type that only shares a field's name.
    "another_type": "struct Opts { device: u64 }\npub fn f() { let mut o: Opts = y::opts(); o.device = 1; }",
    "views": f"use {DATA}::*; pub fn f() {{ let v = ViewWire {{ rank: 1, codec: 0 }}; }}",
}
# What a file that only names contracts may export, and a new file that reaches a contract's type through it.
EXPORTS = f"""
pub use {DATA} as planted_shapes;
pub use {DATA}::ContractWire as PlantedPlan;
pub type PlantedWhole = ContractWire;
pub use {DATA}::LaunchWire as PlantedLaunch;
pub type PlantedOne = LaunchWire;
"""
THROUGH_A_NAME = {
    "a_type_alias": ("use crate::catalog::served::PlantedWhole; fn f() { let c = PlantedWhole { events: vec![] }; }", "ContractWire"),
    "a_renamed_export": ("use crate::catalog::served::PlantedPlan; fn f() { let c = PlantedPlan { events: vec![] }; }", "ContractWire"),
    "a_glob_import": ("use crate::catalog::served::*; fn f() { let c = PlantedPlan { events: vec![] }; }", "ContractWire"),
    "a_module_export": ("use crate::catalog::served::planted_shapes as s; use s::*; fn f() { let mut c = g(); c.events = vec![]; }",
                        "field `events`"),
    "a_macro_call": ("fn f() { let c = make!(ContractWire { events: vec![] }); }", "ContractWire"),
}
LAUNCH_THROUGH_A_NAME = {
    "through_alias": "use x::PlantedOne; pub fn f() { let l = PlantedOne { kernel: 0 }; }",
    "through_export": "use x::PlantedLaunch as P; pub fn f() { let l = P { kernel: 0 }; }",
    "through_path": "pub fn f() { let l = x::PlantedLaunch { kernel: 0 }; }",
    "through_self": "use x::PlantedOne; trait M { fn mk() -> Self; } impl M for PlantedOne { fn mk() -> Self { Self { kernel: 0 } } }",
}


def counts_at(base: str) -> dict[str, int] | None:
    """The rule's `counts` at revision `base`, None when that revision has none. An unreadable revision fails."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(WS), *args], capture_output=True, text=True)
    if git("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}").returncode != 0:
        raise ValueError(f"{base!r} is no revision of this checkout")
    import claim_reach  # noqa: PLC0415  (here: at the top of the file an edit of it would start every control)
    places = (RULE_FILE, claim_reach.as_before(f"coral/{RULE_FILE}").removeprefix("coral/"))  # a base from before the rules' folder moved has it at the second
    at = next((f for f in places if git("ls-tree", "--name-only", base, f"./{f}").stdout.strip()), None)
    if at is None:
        return None
    shown = git("show", f"{base}:./{at}")
    if shown.returncode != 0:
        raise ValueError(shown.stderr)
    return tomllib.loads(shown.stdout)["ast"]["rules"][RULE].get("counts")


def moved_since(base: str) -> dict[str, str]:
    """{a file of the checkout: the file of revision `base` that it was}, for each Rust file that git finds moved, by paths from the workspace."""
    said = subprocess.run(["git", "-C", str(WS), "diff", "--relative", "--name-status", "-z", "-M", "-l0", "--diff-filter=R", base, "--", "*.rs"], capture_output=True, text=True, check=True).stdout.split("\0")[:-1]
    return {new: old for old, new in zip(said[1::3], said[2::3])}


def risen(counts: dict[str, int], base: str) -> list[str]:
    """The files of `counts` with a number above the one they had, none being 0: at revision `base`, else when it came in; those of `BUILDERS` start with theirs. A file that moved had the number of its old place."""
    before = counts_at(base) if base else None
    was = {} if before is None else moved_since(base)
    before = BUILDERS | (FIRST if before is None else before)
    return sorted(f for f, n in counts.items() if n > before.get(f, before.get(was.get(f, f), 0)))


class ContractLiteral(Base):
    def refused(self) -> dict[str, list[str]]:
        """Each planted file's findings of the rule, by the file's name."""
        out: dict[str, list[str]] = {}
        for line in self.new_findings((RULE,)):
            self.assertTrue(line.startswith(f"error[{RULE}]: "), line)
            out.setdefault(line.split(": ")[1].split(":")[0].rsplit("/planted_", 1)[-1].removesuffix(".rs"), []).append(line)
        return out

    def plant(self, forms: dict[str, str], src: str = SRC) -> None:
        for name, text in forms.items():
            self.t.new_module(f"{src}/planted_{name}.rs", text + "\n")

    def judge(self, forms: dict[str, tuple[str, str]]) -> None:
        """Each planted form is refused, at the name it gives, and nothing else is."""
        found = self.refused()
        self.assertEqual(sorted(found), sorted(forms))
        for name, (_, word) in forms.items():
            with self.subTest(form=name):
                self.assertTrue(any(word in line for line in found[name]), found[name])

    def test_every_form_of_a_contract_by_hand_is_refused(self):
        self.assertEqual((len(REFUSED), len(PASSES)), (26, 9))
        self.plant({name: text for name, (text, _) in REFUSED.items()} | PASSES)
        self.judge(REFUSED)

    def test_every_type_of_the_rule_is_refused_alone(self):
        """One line for each pinned type, which no other type of the rule covers for it."""
        names = [*TYPES, "LaunchData"]
        self.assertEqual(len(names), 18)
        self.plant({"names": "\n".join(f"fn f{k}() {{ g(planted::{name} {{ x: 1 }}) }}" for k, name in enumerate(names))})
        found = self.refused()["names"]
        for k, name in enumerate(names, 1):
            with self.subTest(name=name):
                self.assertTrue(any(f"/planted_names.rs:{k}:" in e and f": `{name}` is built" in e for e in found), found)

    def test_every_launch_by_hand_in_a_model_is_refused(self):
        """By both types of a launch, and one that a contract from elsewhere brought along and the model only adjusts."""
        forms = {f"{name}_{kind.lower()}": (text.replace("HOME", home).replace("NAME", kind), f"`{kind}`")
                 for kind, home in LAUNCHES.items() for name, text in LAUNCH_REFUSED.items()}
        forms |= {name: (text.replace("HOME", DATA), words) for name, (text, words) in LAUNCH_CHANGED.items()}
        self.assertEqual((len(forms), len(LAUNCH_PASSES)), (25, 5))
        self.plant({name: text for name, (text, _) in forms.items()} | LAUNCH_PASSES, MODEL_SRC)
        self.judge(forms)

    def test_a_launch_by_hand_is_refused_everywhere(self):
        """In a new crate of each kind, and beside each file that has a count."""
        beside = sorted({os.path.dirname(f) for f in FIRST})
        files = [f"{place}/src/lib.rs" for place in PLACES] + [f"{place}/planted_beside.rs" for place in beside]
        for k, place in enumerate(PLACES):
            self.t.new_crate(place, f"coral-planted-{k}")
        text = "".join(LAUNCH_REFUSED["plain"].replace("HOME", h).replace("NAME", n).replace("fn f", f"fn {n.lower()}") + "\n"
                       for n, h in LAUNCHES.items())
        for file in files:
            self.t.write(file, text)
        found = {tuple(line.split(": ")[1].split(":")[:2]) for line in self.new_findings((RULE,))}
        self.assertEqual(found, {(file, line) for file in files for line in ("1", "2")})

    def test_a_contract_by_hand_is_refused_everywhere_in_the_kernels(self):
        """In the device's own directories, in one beside `src` that a `#[path]` brings in, in the crates the devices share, and in
        the crate of a new device."""
        shared = [crate_path(c, "src/planted_beside.rs") for c in ("coral-kernel-contract-parts", "coral-kernel-contract-forms", "coral-kernel-h100")]
        outside, new = crate_path(DEVICE, "contracts/planted_beside.rs"), "std/kernels/planted/src/lib.rs"
        files = [f"{SRC}/planted_beside.rs", f"{SRC}/catalog/planted_beside.rs", outside, *shared, new]
        self.t.new_crate("std/kernels/planted", "coral-kernel-planted")
        self.t.append(f"{SRC}/lib.rs", '#[path = "../contracts/planted_beside.rs"]\nmod planted_beside;\n')
        for file in files:
            self.t.write(file, REFUSED["plain"][0])
        self.assertEqual({line.split(": ")[1].split(":")[0] for line in self.new_findings((RULE,))}, set(files))

    def test_the_file_of_catalog_entries_names_contracts_and_builds_none(self):
        """The one that makes the entries of the macro's contracts is judged as any other."""
        self.t.append(CATALOG, f"\nfn planted_takes(c: {DATA}::ContractWire) -> {DATA}::ContractWire {{ c }}\n")
        self.assertEqual(self.new_findings((RULE,)), [])
        self.t.append(CATALOG, f"\nfn planted_builds() {{ g({DATA}::EventWire {{ launches: vec![] }}) }}\n")
        self.only_vla(RULE, "`EventWire` is built")

    def test_the_rule_is_pinned(self):
        self.assertEqual({k: v for k, v in rule_config(RULE).items() if k not in ("counts", "reason", "help")}, PINNED)

    def test_a_type_reached_through_another_files_name_is_refused(self):
        """The files outside the kernels never write the type's own name."""
        self.t.append(CATALOG, EXPORTS)
        self.plant({name: text for name, (text, _) in THROUGH_A_NAME.items()})
        self.plant(LAUNCH_THROUGH_A_NAME, MODEL_SRC)
        self.judge(THROUGH_A_NAME | {name: (text, "`LaunchWire` is built") for name, text in LAUNCH_THROUGH_A_NAME.items()})

    def test_the_types_of_a_place_open_no_way_round(self):
        """`contract_entry` gives on three types that a file of places needs. Taking them is no finding; a contract beside them
        is refused at its own name, whichever way that comes."""
        entry = "coral_plan_schema::contract_entry"
        three = f"use {entry}::{{AxisWire, EntryPlace, PartPatternWire, BatchBucketWire}};"
        body = "fn f() { let c = ContractWire { items: i, events: vec![] }; }"
        forms = {
            "named_beside": (f"{three} use {DATA}::ContractWire; {body}", "ContractWire"),
            "taken_from_there": (f"{three} use {entry}::ContractWire; {body}", "ContractWire"),
            "by_a_glob": (f"use {entry}::*; {body}", "ContractWire"),
            "renamed_from_there": (f"use {entry}::ContractWire as W; fn f() {{ let c = W {{ items: i, events: vec![] }}; }}", "ContractWire"),
        }
        self.plant({name: text for name, (text, _) in forms.items()} | {"places_only": f"{three} const P: PartPatternWire = PartPatternWire::Whole;"})
        self.judge(forms)

    def test_no_launch_comes_from_a_default_or_from_a_text(self):
        """`Default::default()` and a parse whose type is inferred write no name that a rule could see, so none of the types that
        hold a launch may have them. An `impl` outside the type's own crate does not compile."""
        whole = {"Clone", "PartialEq", "Eq", "Debug"}
        for crate, name, derives in (("coral-plan-schema", "LaunchWire", whole), ("coral-plan-schema", "EventWire", whole),
                                     ("coral-plan-schema", "ContractWire", whole), ("coral-plan-ir", "LaunchData", {"Clone"})):
            with self.subTest(type=name):
                crates = "\n".join(f.read_text() for f in sorted((WS / crate_path(crate, "src")).rglob("*.rs")))
                (got,) = re.findall(rf"((?:#\[[^\n]*\]\n)*)pub struct {name} ", crates)
                self.assertEqual(set(re.fullmatch(r"#\[derive\(([^)]*)\)\]\n", got)[1].split(", ")), derives)
                self.assertEqual(re.findall(rf"\bimpl\b[^;{{]*\bfor\s+(?:\w+::)*{name}\b", crates), [])

    def test_a_refusal_says_what_to_do(self):
        """In its first line: the macro, and a file that is there."""
        self.t.new_module(f"{SRC}/planted_plain.rs", REFUSED["plain"][0])
        line = self.refused()["plain"][0]
        self.assertIn("is written with #[kernel_contract]", line)
        named = next(w for w in line.split() if w.startswith("std/kernels/") and ":" not in w)
        self.assertTrue((WS / named).is_file(), line)
        for path in re.findall(r"std/[\w/-]+(?:\.rs)?", rule_config(RULE)["help"]):
            self.assertTrue((WS / path).exists(), path)

    def test_a_file_with_a_count_makes_no_launch_more_and_none_less_in_silence(self):
        n = rule_config(RULE)["counts"][COPIES]
        for more in self.cases((True, False)):
            with self.subTest(more=more):
                if more:
                    self.t.append(COPIES, "\nfn planted() { g(LaunchWire { kernel: 0 }) }\n")
                    found = self.new_findings((RULE,))
                    self.assertEqual(len(found), n + 1, found)
                    self.assertTrue(all(f"(the file holds {n + 1} findings, `counts` allows {n})" in line for line in found), found)
                else:
                    self.t.write(COPIES, "pub fn planted() {}\n")
                    self.only_vla(RULE, f"`counts` allows `{COPIES}` {n} finding(s)")

    def test_the_counts_name_files_and_only_fall(self):
        counts = rule_config(RULE)["counts"]
        self.assertEqual([f for f in counts if not (WS / f).is_file()], [])
        self.assertEqual(risen(counts, os.environ.get(CAP_BASE_ENV, "")), [], f"{RULE_FILE}: a number of `counts` only falls")

    def test_a_count_that_rose_or_came_back_is_refused(self):
        """At first, and against a base with lower numbers: a repository of its own, with the rule's file only."""
        new, (gone, less, *_) = f"{MODEL_SRC}/planted.rs", sorted(FIRST, key=FIRST.get)[::-1]
        self.assertEqual(risen(FIRST, ""), [])
        self.assertEqual(risen(FIRST | {new: 1, less: FIRST[less] + 1}, ""), sorted([new, less]))
        now = {f: n - (f == less) for f, n in FIRST.items() if f != gone}
        self.scratch_repo(now)
        self.assertEqual(risen(now, "HEAD"), [])
        self.assertEqual(risen(FIRST, "HEAD"), sorted([gone, less]))
        self.assertEqual(risen(FIRST, "HEAD~1"), [], "a base without the rule leaves the first numbers")
        with self.assertRaises(ValueError):
            risen(now, "no-such-revision")
        # A base from before the move of the rule's own folder: the same answers.
        import claim_reach  # noqa: PLC0415
        was = claim_reach.as_before(f"coral/{RULE_FILE}").removeprefix("coral/")
        at_repo = lambda *args: subprocess.run(["git", "-C", str(WS), "-c", "user.name=t", "-c", "user.email=t", *args], check=True, capture_output=True)  # noqa: E731
        (WS / was).parent.mkdir(parents=True)
        at_repo("mv", RULE_FILE, was)
        at_repo("commit", "-q", "-m", "as it stood before")
        self.assertEqual((risen(now, "HEAD"), risen(FIRST, "HEAD")), ([], sorted([gone, less])))
        (WS / RULE_FILE).parent.mkdir(parents=True, exist_ok=True)
        at_repo("mv", was, RULE_FILE)
        at_repo("commit", "-q", "-m", "moved")
        # A file that moves takes its number along, and no more; another new file still has none.
        old, at = next(iter(now)), "planted/moved.rs"
        for f in (old, at):
            (WS / f).parent.mkdir(parents=True, exist_ok=True)
        (WS / old).write_text("".join(f"// line {i}\n" for i in range(20)))
        git = lambda *args: subprocess.run(["git", "-C", str(WS), "-c", "user.name=t", "-c", "user.email=t", *args], check=True, capture_output=True)  # noqa: E731
        git("add", ".")
        git("commit", "-q", "-m", "its file")
        git("mv", old, at)
        rest = {f: n for f, n in now.items() if f != old}
        self.assertEqual(risen(rest | {at: now[old]}, "HEAD"), [])
        self.assertEqual(risen(rest | {at: now[old] + 1}, "HEAD"), [at])
        self.assertEqual(risen(rest | {"planted/other.rs": now[old]}, "HEAD"), ["planted/other.rs"])

    def scratch_repo(self, counts: dict[str, int]) -> None:
        """A repository whose first commit has no rule and whose second has it with `counts`; counts_at reads it instead of the
        checkout until the test ends."""
        root = Path(self._tmp.name) / "repo"
        root.mkdir()

        def git(*args: str) -> None:
            subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t", *args], check=True, capture_output=True)
        git("init", "-q")
        git("commit", "-q", "--allow-empty", "-m", "no rule")
        (root / RULE_FILE).parent.mkdir(parents=True)
        (root / RULE_FILE).write_text(f"[ast.rules.{RULE}.counts]\n" + "".join(f'"{f}" = {n}\n' for f, n in counts.items()))
        git("add", ".")
        git("commit", "-q", "-m", "the rule")
        patch = mock.patch.dict(globals(), WS=root)
        patch.start()
        self.addCleanup(patch.stop)
