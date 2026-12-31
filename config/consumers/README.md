# Consumer tests for the pre-merge bar

`tools/bar.sh` tests only the crates a change edits. Some crates' tests check data another crate defines, without
that crate being one they build on: a change there passes its own tests and breaks theirs on main. Each file here maps
repository-relative path globs (fnmatch: `*` and `**` both match across `/`) to the crates whose tests then run as
well (tests only: no Verus, no clippy). `tools/affected.py` reads every `*.toml` file here in name order and reports
them as `extra_tests=`. A crate named here must exist and every glob must match a tracked file: affected.py checks
both on every run (the bar's select step, lint.sh's `complete` gate) and fails closed.

A `[derived]` section maps a glob to code strings instead of crates: a changed path under the glob selects every crate
with a tracked .rs file containing one of the strings, less the crates any `[derived_skip]` line names (the layers
that define the items). affected.py computes this list from the tree on each run, so a crate that starts using a
kernel-contract item is selected with no edit here.

A `[premerge]` section maps a glob to `crate=test::path` or `crate/target=test` items: one named test of a crate that
checks the glob's files (a freshness test of a generated file, or a reader's check of committed data), cheap enough
(seconds) to run in every push run of main. It runs after the merge: the check before it names it as left to main (the user, 12-27: a check takes 2 to 4 minutes). affected.py refuses an item whose test ci/main_test_costs.tsv records over 60 s (coral-main-tests'
hourly heavy job runs those, as the bar leaves the edited crates' heavy tests to it). affected.py reports the matching items as `lane_tests_left=` (with --edited --lanes, beside the golden registry's tests,
ci/golden_tests.tsv), and the `[claim]` items as `lane_tests=`, of which tools/bar.sh's test lane runs each as `cargo test -p <crate> --lib -- --exact <test>`, or
`--test <target>` for the second form (the integration test tests/<target>.rs or tests/<target>/main.rs, which must exist; a
test inside an example is named by the integration test that takes the example in, since cargo runs no test of an example), unless the crate's
whole suite runs there anyway (edited, neither module-scoped nor in ci/bar_postmerge_crates.txt). A test that
compares the tree to a committed file belongs in ci/golden_tests.tsv, not here: its row is selected by its golden
files and its derived inputs, with no glob to keep. Either form may name cargo features after the crate,
`crate[feat1,feat2]=test::path` or `crate[feat1]/target=test`, for a test behind a feature: the bar then adds
`--features feat1,feat2`. Each feature must be a key of the crate's Cargo.toml `[features]`. The crate must exist and
the glob must match a tracked file, as for `[consumers]`. A library item whose path ends in `::`
(`crate[feat]=module::`) names a whole module: the bar runs it without `--exact`, so every test whose path contains
`module::` runs, and the module must have a source file (`src/module.rs` or `src/module/mod.rs`); its cost is its
recorded tests' seconds together. `crate/target=*` names every test of that integration test, and `crate/*=*` every test of the crate's integration files (those that need no
feature and are not `#[ignore]`d), read from the tree, so a new file there needs no edit here. affected.py checks all of this on every run and fails closed.

A reader (a crate whose declared `reads` or includes cover a changed file, parked crates included, or an
[exec_data] crate of it) whose whole suite ci/main_test_costs.tsv records at most 10 s, and whose code names the changed file or its directory
(`decl`, `manifests`) in a string literal, needs no [premerge] row: affected.py
derives it from the tree on each run (`reader_tests=`) and tools/bar.sh names it as left to main. Write [premerge] rows
for the costlier readers only. Nor does a test in a source file that spells a changed file's path in a string literal
(its file name, 12 or more characters, with the rest of the literal a tail of the changed path): affected.py adds every
`#[test]` of such a file, in any crate whose whole suite does not run, to `premerge_tests=` (named_file_tests; heavy
tests left out). Write [premerge] rows for a test that reads the file through a helper that names no file.

A `[claim]` section has the items of `[premerge]`, for files that the claim rests on and no proof reads (the digests of the kernels'
launches). They are the one kind that runs before the merge of an edit of such a file, each up to 60 s. The text of an
operator or a number format is one of them: its meaning stands beside it as a digest (`49-plugin-meanings.toml`).

A `[premerge_verus]` section maps a glob to `crate::module` items: one module of a verified crate's library whose
proof calls into the glob's code from outside it (a caller in a crate the change does not edit). affected.py reports
the matching items as `premerge_verus=`, and tools/bar.sh's verus step verifies each one alone (`cargo verus focus -p
<crate> --lib -- --verify-module <module>`, with the same fresh-evidence rules as `bar.sh --module`); a failure fails
the step. An item whose crate that step already verifies whole is dropped. An item whose module has no source file in
the tree (`src/a/b.rs` or `src/a/b/mod.rs` for `a::b`; not landed yet) is reported as `premerge_verus_absent=` and
skipped with a note. affected.py refuses an item whose crate's whole Verus run records over 60 s in
ci/main_verus_crate_secs.tsv: a module costs at most that, and a pre-merge item must take seconds. That figure is
the main runners' cold run; the bar's slots run 2 to 5 times slower, and a module check still pays its crate's whole
front end and its dependencies' build (12-20: coral-clean-serve::e2e, recorded at 37 s for the crate, added 88 to
169 s to the bar's verus step and was retired to coral-main-verus).

One file per row or group of rows, named `NN-<what it covers>.toml`, so parallel pull requests add files instead of
appending to one: a section line (`[consumers]`, `[derived]`, `[derived_skip]`, `[premerge]`, `[claim]` or `[premerge_verus]`),
then one line per key,
`"glob" = ["crate", ...]` (`"glob" = ["code string", ...]` under `[derived]`), with comments saying why.
No other TOML forms (affected.py reads these without tomllib). The old single file, consumers.toml beside this directory, is retired:
affected.py refuses a tree that has it beside this directory.

A `[premerge]` key `"uses:FILE FILE ..."` stands for every workspace crate that one of those files names (`coral_x`, in
a `use` line or in the code): a change under that crate's `src/` picks the items. For a test of what a generator writes,
name the generator's files; a crate that it starts to use needs no row.

An item `crate/*=uses` stands for the tests of the crate's integration files that use the row's own crate, whose directory is
the glob (`"coral/std/devices/mi210/**" = ["coral-test-plans/*=uses"]`). A file without a test that names it, a helper,
counts for its whole target.

No row is needed for a card's own lists (`std/kernels/<card>*`, `std/devices/<card>*`: catalog, contracts, declarations, builds, digests). When a request takes a row out of them, affected.py asks the tests of
those programs of `tests/plans` that name the card, by their text: each recorded at 15 s or less in `ci/main_test_costs.tsv`, up to 180 s together, the quickest first (`card_row_tests`). It names the others as main's.

Two more forms are read when a changed path matches their row. `crate/*=targets` stands for the tests that go over the
served targets: those whose text reaches `coral_cli::SERVED` or a list `TARGETS`, by itself or through what it calls in
its program. One that takes over 15 s alone (`ci/test_alone_seconds.tsv`) is left out, and so runs behind the merge.
`crate/*=quick` stands for the tests of the programs that use the row's own crate, that `ci/main_test_costs.tsv` (`bin`)
has at six seconds or less and that do not go over the targets.

An `[exec_data]` section maps a glob to crates that compile the glob's files in (`include_str!`, `include_bytes!`) or
read them at run time only from exec code with no ensures and no spec use (an `external_body` reader, say), so an
edit of one cannot change a Verus result or a dependent's build. A changed path under the glob does not select those
crates through the include or the declared read (no Verus, no clippy, no dependents); their tests run as consumer
tests (`extra_tests=`). A crate's own files still select it. Add a row only after checking every reader of the file
in that crate; a reader that gains an ensures, or a spec use of the data, must drop the row.
