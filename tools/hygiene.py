#!/usr/bin/env python3
"""Coral release-hygiene gates (Python 3 standard library; run by coral/tools/lint.sh):

  1. private-paths and private-hosts: no tracked text file under `coral/` (any type, Rust included, no file
     skipped) names a private machine path or one of our machines. Both lists live in one place,
     `ci/public_text_check.py` (PATH_RE, and HOST_HASHES: sha256 prefixes of each lowercased host name, so no
     file publishes the names), which also applies them to PR titles, bodies and squash messages. Tests build
     their planted paths at run time, so they need no exemption.
  2. (no rule of this number)
  3. docs-index: docs/README.md, which says what to read, links every page that stands beside it. A page that it does not know is none of Coral's documents.
  4. doc-paths: every path a Markdown doc under `coral/` names in backticks exists, and so does every relative
     link target. A path is checked when it starts with `coral/` (the workspace root, so a doc reads the same in
     llm-eq and in the release repository, whose root is coral/) or with a top-level directory of the workspace
     (resolved against the workspace, the repository root or the doc's own directory);
     in the docs
     every agent reads first (`README.md`, `CLAUDE.md`, `docs/`) every backticked path is checked
     (against the workspace, the repository root or the doc's own directory; in a standalone checkout, where coral/ is
     the git root, a path found nowhere in the workspace names an llm-eq file and is not checked). `<name>` and `*` segments match
     any name, `{a,b}` expands, and a name ending in a number segment (`schema/2`) is a version, not a path. A doc
     whose `Status:` line says `not yet implemented` or `in progress` (a design naming code that does not exist yet)
     is skipped, and so are the adopted kernel trees (`std/kernels/*/kernels/`), which are
     byte-for-byte copies.
  5. crate-readme: every workspace crate has a README.md (an internal crate's has `## Role`, `## Trust` and
     `## Entry points` in at most 60 lines; a published crate's links are full URLs).
  6. crate-table: every member crate needs a `package.description` and exactly one `config/layers/` layer.
     `hygiene.py --crates` prints them as a table, one row per crate, sorted by path. README.md, the front page, holds
     neither that table nor another generated block or the marker of one: it is the same text here and in public.
  7. workspace-deps: a dependency on a workspace crate is written in the dependent's own manifest, as `name = { path,
     version }` with the crate's true directory and version (a dev-dependency may leave the version out), and
     coral/Cargo.toml's `[workspace.dependencies]` holds no workspace crate: adding a crate then edits no line that
     another new crate edits. `hygiene.py --write-crates` rewrites the dependents' lines (after a move, a new version, or
     a `name.workspace = true` from before this rule).
  8. workspace-members: every crate under `coral/` (a tracked Cargo.toml with `[package]` and no `[workspace]` of its
     own) is a member of the workspace by its `members` globs minus `exclude` (Cargo's rule: an excluded path drops
     everything under it). The members are directory globs, so adding a crate edits no line of `members`; this check
     catches a crate in a directory no glob reaches, an entry listed twice, and a `[project]` table (cargo's old name of
     `[package]`, which cargo builds and no other check here sees).
  9. trust-lists: in every config/lint-rules rule of kind `tcb_boundary`, each `include` and `exclude` list is one entry per
     line, sorted, each entry followed by a `# ` comment giving its reason (its trust assumption where it has one), and the
     rule's `reason` names no listed path. What is trusted (tcb-inventory) is named in the forms alone that needs_sign.py reads. The rules
     that ask whether Verus checks all of a file that the count leaves out (uncounted-is-verified, plain-beside-trusted, plain-exec-fns) have that list itself. Adding or dropping one trusted path then edits one line of its own, so two
     independent edits conflict only when their entries are neighbors.
 10. pdl-wait-first: no committed kernel manifest (`*.manifest`) has a `pdl` line (`pdl wait-first`, trust assumption
     `pdl-wait-first`) unless tools/pdl_wait_first_evidence.toml lists it with a receipt file that exists. The line
     is generated from the spec's `pdl` field (kbuild cuda_rebuild.py); the receipt is generated evidence of the
     pinned object (coral-sass-pdl --receipt: a walk of the entry's SASS control flow; its content is checked by
     coral-offline-litmus-isa's committed_pdl_evidence test).
 11. third-party: THIRD_PARTY.md holds the third-party table's marker line (THIRD_PARTY_MARKER) once and no
     committed table (no line starting with `|`): the table is generated from the `UPSTREAM.toml` files, never
     committed, so two pull requests that vendor files edit no shared line. `hygiene.py --third-party` prints it (one
     row per UPSTREAM.toml directory, repository and pin, with the license expressions and the file count per kind),
     and tools/export_release.py puts it in place of the marker. Every `[[file]]` entry of every tracked
     UPSTREAM.toml names a file that exists, has `path`, `kind`, `repo`, `commit` or `release`, `upstream_path` and
     `license`, and a verbatim entry's `sha256` equals our bytes' (a `ported` entry has `changes` instead).
 12. merge-leftover: no tracked file under `coral/` is a merge or patch backup (`*.orig`, `*.rej`, the files
     `git mergetool` and `patch` leave behind); such a file is a stale copy, never source. No tracked text file
     holds a conflict marker line (seven < and a space, or seven > and a space, at a line start): an unresolved
     merge committed as text.
 13. (no rule of this number)
 14. doc-assumptions: every trust assumption a Markdown doc under `coral/` cites names a file of trust/assumptions/. A citation is
     `row `X``, `rows `X`, `Y` and `Z`` (backticked names) or `(rows x-y, z-w)` (bare names in parentheses); only a
     row-shaped name (one with `-` or `/`) is judged, so `row `i`` of a matrix is not. An assumption is a file of trust/assumptions
     (its path without `.md`: `code-pin`, `support/sha256`) or a premise a row file defines, as the claim rule's
     `row_patterns` (config/lint-rules/claim-premises.toml, their one definition) capture it (`net-adapter`,
     `cuda-vendor`). A name that is a clause or hypothesis of docs/guarantee/50-trust.md (`H`, `TC`,
     `K`, ...: the bold first cells of its tables) is refused too: a clause is not a row. Fenced code is skipped.

 15. rule-refs: a config/lint-rules rule names live files, so a rule whose target moved or was deleted fails at once
     instead of judging nothing. Each `include` and `exclude` glob (verus-lint's glob: `*` stays in one directory)
     matches a tracked file (a rule with `report_unused_exclude` leaves its `exclude` to verus-lint, which refuses an
     entry that keeps out no finding; a glob or path under a tier strata.toml marks `allow_empty` is
     not judged: a rule for a tier is written before its first crate); every path the file names anywhere (comments, `reason`, `help`, parameters)
     whose first segment is a top-level directory of the workspace, or `coral/`, exists (`<name>` and `*` match any
     name, `{a,b}` expands); and a backticked identifier named with such a file (`path.rs::item`, or the items of a
     parenthetical right after it: `path.rs (`a`, `B::c`)`), and the `item` of a `{ file = .., item = .. }`
     entry (an allowlist's), appears as a word in that file. verus-lint.toml is read the same way, with its `test_files`
     globs. The names a rule's own parameters hold (functions, types, features) are verus-lint's to resolve (its rule
     `rule_names`, config/lint-rules/rule-names.toml), never checked here. RULE_REFS_KNOWN lists the references dead today for a
     reason (`reason` for a rule file's whole `reason` line, which tools/lint_baseline.tsv keys its findings by); each
     must still be a finding, and the list only shrinks.

 16. dangling-deletion (only with `--base REV`, which lint.sh passes: judged against merge-base(REV, HEAD), so only what
     this change leaves dangling fails): a file the change deletes or moves (or a directory it leaves empty) that a path
     in any tracked text file of the repository still resolves to (beside that file, against its ancestors, the
     repository root or coral/, and no head file matches it): "deleted file X is still named by Y". And a name the
     change's removed lines define (a Rust item line, a Python def, class, top-level assignment or dict key, a shell
     function, a TOML `id`; a module whose file stays is not deleted), name-shaped (6+ characters with `_`, `-` or
     camelCase), with no definition of that family left anywhere at head, that a .toml, .tsv, .py, .yml, .yaml or .sh
     file the change did not already edit for it still names: outside full-line comments; in Python, shell and TOML only
     as a quoted word (`r["MLA_DECODE"]`, `"crate=module::test"`), a Rust item only by its path (`module::item`); unless
     the line names a head file that holds the name; never in a regenerated table (DANGLING_GENERATED). Only a reference
     that can break a build or a test refuses: never a doc (.md) or text record (.txt), a comment line, a manifest's `provenance` line, a record of a run (RUN_RECORDS), a constant EARLIER_x or MOVED_x of a Python file, a verus-lint
     rule file (rule 15 judges those); never a path
     that is not a whole value (in JSON, TOML, Python and Rust the whole quoted string, elsewhere a field set off by
     blanks), so a sentence that mentions a path passes; never a Python test, harness or fixtures/testdata file's paths
     or Rust names (its data builds scratch trees); a Python or shell key only where it is read by subscript or `.get`.
     Protected, never judged (DANGLING_PROTECTED_PATHS, DANGLING_PROTECTED_NAMES): the kernel verifiers tree
     (tools/offline/kernel-verifiers/) as a referrer, and a line naming a kernel discharge interface (KernelDischarge,
     SentryWardDischarge, TensorLeanDischarge). Inside Rust the compiler finds the rest after merge. `--head REV` judges
     a commit instead of the working tree.
 17. wall-clock-bound: no Python test puts a new upper bound on a time read from the wall clock (tools/wall_clock.py,
     which holds the per-file counts that stand; they only fall).
 18. trust-archive: no `archive/` string in trust/README.md or any file under trust/assumptions/. A trust assumption on
     main says what is true on main: a site or a test that is gone reads `none on main` or `no test on
     main` with what the porting change adds, never a path into the archive tag. Elsewhere the tag form
     `archive/pre-v11-cutover:coral/<path>` stays allowed (rule-refs skips it).
 19. trust-callsites: every function a trust assumption restricts is checked. An assumption of trust/assumptions/ with an `Authorized
     call sites` cell promises that no other production file calls its functions; the promise holds only if a
     `restricted_constructors` rule of config/lint-rules/ that reads the ledger names the function (a deleted
     rule file would leave its rows unchecked). A row whose File cell says `none on main` is skipped. The rules read only the
     first name of a Function cell, so each ruled function has a line of its own (verus-lint refuses a rule with no
     such line). CALLSITE_UNRULED lists the entries no rule covers, with the reason; it may only shrink.
 20. no-exceptions: the structural rules have no exception list: zero tolerance, no first-party allow
     list. Each verus-lint instance in STRUCTURAL_RULES is `level = "deny"`, has exactly its pinned `include` and
     `exclude` (only no-blas-vendor-words has one: the trusted crates of support/), and carries none of
     EXCEPTION_KEYS (`allow`, `baseline`, `pending`, `alias_allow`, `overridable`, `exempt`). strata.toml's zone groups
     have no `crates` or `exclude`, and no `exclude_dirs` beyond the carve-outs that keep the zones apart
     (ZONE_CARVE_OUTS). STRUCTURAL_RULES only grows; a pin moves only by an edit here that a lead signs.
 21. crate-features: no crate declares a Cargo feature other than `mutant` (the switch of the planted controls), but for one
     name (FEATURE_OF): `unverified-test-build` of coral-server-command, with which `coral serve` takes the flag of that name and starts a server for tests, whatever is open,
     and of the binary, which hands it on to that crate. No application, no card, no root and no library has one, so what they open is the same in every build (of a root tools/api_safety.py asks it too). Their public
     items are the same in both builds, and a served build refuses it in every crate (tools/served_rustc.sh). And `only-by-run-sh` of tests/fake-driver, a test crate that is denied
     to every other: it compiles nothing in or out, turns nothing on, and keeps cargo from running programs that are empty without the flag of that crate's run.sh. A feature
     changes what a build compiles, so any other feature would give one public API per feature set (public-surface-plain
     refuses a feature-gated pub item; this refuses the feature itself). A dependency
     with `optional = true`, in any dependency table, is refused too: cargo makes a feature of its name. One crate has features and optional dependencies, the
     facade of the standard library (coral-std), which holds no code: a feature there chooses which crates are linked, and each of them has one API in every build. Asked of it: `default` is
     empty; a feature turns on only `dep:<name>` and other features of it; `full` turns on all of them; every dependency is optional, in `[dependencies]`, and a path of the workspace that asks no
     feature of that crate; and its library file is its only source file and holds only `pub mod` and `pub use` of those crates, by name. What else lies in its folder is in a crate below it or in a folder that is named there. No crate of the workspace may reach it (strata.toml). And nothing in the tree sets `coral_mut`, the cfg
     whose value names a control: no manifest, build script or Cargo config file (`--cfg`, `rustc-cfg=`). Only the control
     runner sets it; the lint tables that declare it (`check-cfg`) do not.
 22. premises-ledger: the rows of core/spec/premises/ and the conditions of the claim (`release_claim`) pair both ways. A condition
     is a call left of an implication in it, in its `run_serves` or in a group that they are written with (a named set stands for its conjuncts), so one with no row is refused, and a statement written in any form that could hide one is
     refused too. A verified function that runs must ensure the claim of its own state and require nothing, so no condition can move into a
     `requires`. Every row is a condition, or says in `not_a_premise` why it is kept and names a predicate its crate still
     defines; a gap row (a missing witness, or data nothing checks) names a core item and stands for no condition; a
     `Trusted` row names its trust assumption; only a `reachable` row names the rule family that it is about
     (`rule`). It compares a ledger with one statement, which no verus-lint rule kind does. What a definition named in the
     statement says is not read here: tools/needs_sign.py lists each change of one for the Core lead.
 23. trust-defined: every function or type a trust assumption's Function cell names (outside parentheses) is defined in a file
     its File cell names, or the File cell says `none on main`. A row that outlives its code claims a premise for nothing.
 24. plugin-kinds: which layer may use which is said once, by the layer's own file in config/layers/. This rule holds what every such file has to keep. Each
     layer under std/ is its folder without the layers inside it, lists no crates, and says `report_unused = false` (its list is a rule, not
     an inventory); no other layer says so. The layers of server/, which stands beside the kinds, the applications' and the binary's (cli) are held to the same, but that their lists are exact, and
     a layer under engines/ is one application. It holds checked crates or plain ones, by config/lint-rules/crate-classes.toml, and never both. Between the two sides only the pairs of
     KIND_BORDER stand: so plain Rust reaches checked code by Layer 1 (plan/schema, runtime/requests), the texts of contracts by the words that they are written with (plan/contract-builders), a card's kernels
     by the one crate that asks for them (std/kernels/<card>-declarations, through plan/kernel-declarations), and an application (engines/<model>/<card>) or a card (server/devices/<card>) alone by the roots (engines/shared). No checked layer uses itself: no
     plugin another of its kind. A layer of macros uses nothing.
 25. trust-names: a name of code that a trust assumption (trust/assumptions/) or a page of the guarantee (docs/guarantee/)
     writes in backticks exists on main. A text that names code main lacks asks people to believe something nothing
     checks. Every identifier inside a backticked span that looks like a
     definition (`snake_case` or `CamelCase`, 4 characters or more), or stands beside `::`, must be written in a tracked
     file that is not prose (.md, .txt), under docs/ or release/, or data. A path in a trust assumption must be a tracked file or directory (a page's
     paths: doc-paths). A path into the archive tag (`archive/pre-v11-cutover:...`) is refused: that code is not main's.
     A row whose File cell says `none on main` is not read. GUARANTEE_NOTATION holds the specification's own names and
     VENDOR_NAMES the vendors' that no code of ours writes, each with its reason; an entry that no text writes is a
     finding. Not seen: a one-word lowercase name (`finalize`), a name only a comment still writes, a name that now means
     something else, a fenced block, two names joined by `/` with no space, a family (`gone_*`), a one-word capital name
     (`Busy`) and a hyphenated crate name.
 26. fake-driver-cfg: no file under `coral/` outside `coral/tests/` sets the compiler cfg that compiles the fake-driver
     constructors (`LiveHipFfi::with_syms`, `LiveCudaFfi::with_syms`, both `with_entries`, `Gpu::open_fake`): no build script,
     cargo config, manifest, shell, Python or workflow file there passes it to rustc (`--cfg` or `cargo:rustc-cfg`). A
     cfg is set only by the build that names it, never unified in by another crate, so the one job that runs the fake
     driver (under `coral/tests/`) is the only place it can appear; tools/served_rustc.sh refuses a served build that
     sets it, tools/served_build_guard.sh a served binary that was not built so or holds its marker.
 27. example-tests: every example of a workspace crate has a test target of its name (`tests/<x>` for `examples/<x>`), which
     takes the example's file in with `#[path]`. `cargo test` builds an example and never runs its tests, so neither the
     bar nor coral-main-tests does, and a failing one leaves every workflow of main green.
 28. row-refs: every gap or row the trust text cites exists, so deleting a row while a note still names it is refused.
     Read: the premise rows (core/spec/premises/),
     the trust assumptions (trust/assumptions/, trust/README.md) and the guarantee (docs/guarantee/); a citation may wrap over
     lines. `gap X` must name a gap row (its `gap`, or its file's name without `.toml`); `row X`, `rows X, Y and Z` a
     trust assumption or a premise row (by predicate or file name). A name needs no backticks but is judged only if it holds
     `_`, `-` or `/`. Rule 14 judges the trust assumptions other Markdown cites. Not read: Rust comments (no script here reads
     Rust source; that half needs a verus-lint rule kind that reads comments), a name written before the word (`the X
     trust assumption`), names in double quotes, and the comments of config/lint-rules/.
 29. flush-flags: every build flag in a kernel manifest's `provenance compiler` line that makes arithmetic flush
     subnormal numbers to zero (FLUSH_FLAG: fast-math and flush-to-zero flags) is named in backticks by trust assumption
     `number-formats`, which says what a kernel may do with such numbers. Only what a manifest records is seen: the
     MI210's manifests and vendor libraries record no mode.
 30. api-safety: every crate under PLAIN_CALLERS_MAY_USE (engines/shared, engines/*/*-session, runtime/executor, runtime/root-session), at any depth, asks for `check-api-safety` in its
     Cargo.toml (`true`, beside `verify = true`), so tools/api_safety.py checks what plain Rust can call; without the key
     nothing asks and nothing would fail. Places and no list of names: a new root is judged with no edit here. No crate in one
     is an error, and so is a symbolic link: neither this search nor verus-lint follows one, and rustc does. The first two are the only verified crates that plain
     server code may depend on (KIND_BORDER); it has the third one's types through a root. `--roots` prints their names: tools/bar.sh asks tools/api_safety.py for the
     same crates when what they rest on is edited.
 31. pipe-into-grep-q: no shell script under coral/tools/ or ci/, and no workflow (.github/workflows/), that sets `pipefail`
     (a workflow also by `shell: bash`) pipes into `grep -q`. grep -q leaves at
     its first match, a writer that has more to write (from about 4 KB on) can die of SIGPIPE, and pipefail turns "found" into "not
     found": an input takes the wrong branch, now and then, and nothing is printed (a pull request of 940 files counts as one
     without code, a package's controls are skipped, the largest requests are asked no bar). Write `grep -q PATTERN <<< "$(command)"`. A writer of one line
     (`head -n 1`, `tail -n 1`) may stay. Not seen: a script that inherits pipefail and does not name it.
 32. plain-names: every tracked file under coral/, ci/ and .github/workflows/ has a name of letters, digits and
     `._/@+,=[]-` alone. The tools read `git diff --name-only` and its like in over 100 places, and git writes any other
     name in quotes (a quote, a backslash, a letter with an accent), while a blank cuts it in two: such a file would be lost
     to a selection, a sign or a hold. Only these trees: a change of them always needs a bar, so no such name comes to main past this rule.
 33. crate-sources: no Cargo.toml has a `[patch]` or `[replace]` table, and no cargo config one of these, a `paths` list or a `[source]`
     table. Each puts another crate in the place of one that a manifest names: vstd, whose axioms every proof uses, too.
     And under core/, std/, engines/ and cli/ a crate that `[workspace.dependencies]` names is
     taken from there (`workspace = true`), under its own name or another, so no crate has a vstd of its own; elsewhere a vstd is that or
     names the workspace's version (tests/external, which is built outside it). And there a build script is `build.rs` or `build/main.rs`,
     where needs_sign.py sees it.
 34. cfg-built: every compiler cfg that a lint table declares (`check-cfg` in a Cargo.toml) has one line in CFG_BUILT, which names the
     file that compiles with it and the workflow that runs that file, or says who else sets it (`set by <tool>: ..`) or why no job does
     (`by hand: ..`). Code behind a cfg that no job sets is compiled by nobody, and a change of what it calls breaks it unseen.
     The file must write the name outside a comment, and the workflow the command. A line for a cfg that
     nothing declares is refused. Not seen: code that needs two cfgs at once, or one without the other.
39. card-links: no symbolic link in one card's folder points into another card's. A folder is a card's when a part of its path is the card's name (std/devices/<card>/vendor.toml), or begins with it
     and a dash; what both take stands where no card owns it.
Rust and Verus source rules are verus-lint rule instances (config/lint-rules/), never checks here.
 36. witness-assumptions: every recorded card run that a trust assumption rests on (a `[witness.<name>]` of release/hardware-witnesses.toml) names in
     `row` a file of trust/assumptions/ (the key of release/hardware-witnesses.toml). So a trust assumption cannot go while a run still stands for it.
     Also witness-drivers: each run on an NVIDIA card names the driver build that servers open, or says that it is not shown on that one.
 35. own-vendor: what opens a GPU holds no other vendor's code. In the whole dependency tree of each std/devices/<card>, server/devices/<card> and application (engines/<model>/<card>), manifest
     by manifest, a vendor's backend (std/backends/<v>) or driver (std/drivers/<v>) is only of the vendor that the card's
     std/devices/<card>/vendor.toml says, and an application is of the one server/devices/<card> that it uses: two are refused. A tree with vendors' code and no vendor.toml is refused too; a vendor's own crate holds that vendor's alone. A new vendor, card or application adds its own files and edits nothing here. The `coral` binary (cli) links every target, so it
     is not asked. What serves one vendor and links the other's driver loads it, and nobody compared its replays with that.
 37. plain-data: a crate at a place of plain data (tools/api_safety.py, LAYER_1), whose types a root may show, is judged as plain data: the rule wire-data-only
     (config/lint-rules/) names its folder, and its layer in config/layers/ stands at such a place, uses only layers that do, and takes no outside crate.
 38. trusted-counted: every .rs file of a crate that crate-classes.toml has among `trusted` is counted by config/lint-rules/tcb-inventory.toml (or tcb-test-inventory.toml, for tests alone) or left out there by name, wherever the crate stands: a class
     alone makes no trusted code, and no folder is trusted by its place. Not asked are files under tests/ and vendor/. TRUSTED_IN_PART names the crates that hold more than trusted text, with
     their folders of it and how many files besides nobody counts: one more is a finding, and one less too.
 39. named-paths: a path that any tracked text of the repository writes from its top or from the top of coral/ is a file or a folder: in a document, a comment, a script, a workflow, a
     manifest or a program, and where a link leads. So what a move or a deletion leaves behind is refused with no list of what is gone, whoever wrote it and whenever. The tops are the folders that
     stand there today, and any `<name>.d/`; also a quoted `"<name>.d"`. A path may leave its ending out, stop where a pattern or a placeholder begins (`<card>`, `*`, `{a,b}`, NAME, a single letter),
     begin behind a variable (`$ws/tools/lint.sh`) or at a folder above the file, or be one inside a crate (`tests/feed.rs`). Rule 4 stays stricter for documents.
     Not asked, each by its kind: a record of a past run or build (NAMED_RECORDS, a manifest's `provenance` line), the tests of the tools, whose paths build scratch trees (NAMED_SCRATCH: of 1,475 paths there that name nothing 1,304 never stood on main, `coral/a.rs`, `coral/deps`, `tools/x/src/stages.rs`), an upstream's
     own text (a `verbatim` entry of an UPSTREAM.toml, an `#include` line), a constant EARLIER_x or MOVED_x of a Python file, which says where an older commit has a file, what git ignores, and
     the kernel verifiers. sea_lion/ is asked for paths from `coral/` alone.
     In a Python program a path joined from pieces is read too, from the piece that begins at the top (`_joined`).
     Not seen: a relative path (`../submit`), a path that a call joins (`os.path.join`) or another language, one behind a colon (`REV:coral/x`) or two variables, a folder's bare name (`strata`), and one whose first folder is
     itself gone, unless `coral/` stands before it.
 40. verify-command: what the verification guide (GUIDE, which README.md links) tells a reader to run under "Verify with Verus" checks what the page claims. The crates that its `cargo verus build` and
     `cargo verus verify` commands name reach, through their dependencies (a dev-dependency is none), the crate of the one theorem to read first and every
     serving root (engines/shared, engines/*/*-session). The theorem and its file are those that the guarantee's page says (THEOREM). Not seen: whether that file still holds the theorem,
     how long the command takes, and whether Verus passes.
 41. agent-folder: of `.claude` at the top of the workspace git holds one thing alone, the link `.claude/skills` to `../.agents/skills`, a folder with files (skills_link). An agent's settings can run
     programs on the machine of whoever opens the repository, so none comes in by a pull request. What git does not track is a reader's own and is not asked. Where the workspace is a folder of a larger
     repository, a `.claude` above it is not asked either.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import contextlib
import fnmatch
import functools
import hashlib
import io
import itertools
import importlib.util
import multiprocessing
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Collection
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claim_ledger import PREMISES_DIR, ROW_RULE, ASSUMPTIONS_DIR, _load_toml, built_with, check_premises_ledger, reached, trust_assumption_names, workspace_crates  # noqa: E402
import rust_items  # noqa: E402
import trust_sign  # noqa: E402
from wall_clock import check_wall_clock  # noqa: E402 (its own directory, however this file is loaded)

CORAL = Path(__file__).resolve().parents[1]


def load_public_text(coral: Path):
    """(module, skip reason) for llm-eq's ci/public_text_check.py, the one source of the private host and path lists:
      1. `coral/../ci/` exists (an llm-eq checkout or archive): import it; a missing file is an error;
      2. else, if coral/ is its own git top level (the release repository) or sits in no git repository: no module,
         and the reason the private-text rule is skipped (tools/export_release.py applies the same list to the
         release tree before it ships; the hash list itself never ships);
      3. else (a git repository above coral/ with no ci/): an error."""
    ci = coral.parent / "ci"
    if ci.is_dir():
        path = ci / "public_text_check.py"
        if not path.is_file():
            raise SystemExit(f"hygiene: {path} not found: the private host and path lists live there")
        spec = importlib.util.spec_from_file_location("public_text_check", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, None
    top = subprocess.run(["git", "-C", str(coral), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        return None, "no git repository and no ../ci/ (an unpacked coral/ tree)"
    if Path(top.stdout.strip()).resolve() == coral.resolve():
        return None, "coral/ is its own git top level (the release repository)"
    raise SystemExit(f"hygiene: {coral.parent} is a git repository without ci/public_text_check.py")


public_text_check, PRIVATE_TEXT_SKIP = load_public_text(CORAL)


def alone(ws: Path) -> bool:
    """Whether `ws` is a tree of coral/ alone, as the release repository is one: llm-eq's ci/ is not beside it. Such a tree carries the generated tables, for a reader there has no other place to
    see them; in llm-eq they are never committed."""
    return not (ws.parent / "ci").is_dir()


def put_table(ws: Path, text: str, marker: str, table: list[str]) -> str | None:
    """`text` with `table` in place of its one marker line, and in a tree of coral/ alone also in place of the table that stands there already. None where neither stands there once."""
    lines = text.split("\n")
    if lines.count(marker) == 1:
        at = to = lines.index(marker)
        to += 1
    elif alone(ws) and marker not in lines and lines.count(table[0]) == 1:
        at = to = lines.index(table[0])
        while to < len(lines) and lines[to].startswith("|"):
            to += 1
        rest = [x for x in table if not x.startswith("|")]
        if [re.sub(r"\d+", "0", x) for x in lines[to:to + len(rest)]] == [re.sub(r"\d+", "0", x) for x in rest]:
            to += len(rest)
    else:
        return None
    return "\n".join([*lines[:at], *table, *lines[to:]])

SKIP_DIRS = {"target", ".git", "__pycache__"}


class CleanCache:
    """Which tracked files a per-line text rule already found clean, by git blob id (the file's content), so an
    unchanged file is not read and judged again (private-text reads every tracked file: about 19 s of hygiene's 26 s on a build host).

    An entry is a blob id the rule found no finding in, stored in one file per rule and salt: the salt is this
    file's bytes, plus the rule's other inputs (`extra`: public_text_check.py's bytes and the host hash list), so a
    changed rule or list is a new, empty cache. A file is looked up only when its working-tree content is its index
    blob: a regular tracked file (no symlink) that `git diff-files` does not list (a stat-dirty file is listed too,
    and so judged again). Only the per-file judgment is cached; the path filters and every finding's message are
    computed each run, and a file with a finding is never an entry. A missing, unreadable or racing cache file is a
    miss, never an error. Directory: CORAL_HYGIENE_CACHE (`off`: no cache), else hygiene-cache under CI_CACHE_DIR,
    else under ~/.cache/coral-stack. Files of other salts unused for 2 days are deleted."""

    def __init__(self, ws: Path, rule: str, extra: list[bytes] | None):
        self.ids: dict[str, str] = {}
        self.known: set[str] = set()
        self.new: set[str] = set()
        self.path: Path | None = None
        where = os.environ.get("CORAL_HYGIENE_CACHE", "")
        if where == "off" or extra is None:
            return
        if not where:
            root = os.environ.get("CI_CACHE_DIR") or os.path.join(
                os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "coral-stack")
            where = os.path.join(root, "hygiene-cache")
        self.ids = _blob_ids(ws)
        if not self.ids:
            return
        salt = hashlib.sha256(Path(__file__).read_bytes())
        for part in extra:
            salt.update(hashlib.sha256(part).digest())
        self.path = Path(where) / f"{rule}-{salt.hexdigest()[:16]}.ids"
        try:
            self.known = set(self.path.read_text(encoding="ascii").split())
        except (OSError, UnicodeDecodeError):
            self.known = set()

    def clean(self, rel: str) -> bool:
        oid = self.ids.get(rel)
        if oid is not None and oid in self.known:
            self.new.add(oid)
            return True
        return False

    def mark(self, rel: str) -> None:
        oid = self.ids.get(rel)
        if oid is not None:
            self.new.add(oid)

    def save(self) -> None:
        """Write this run's clean ids, with the earlier ones while the file stays under 200,000 entries."""
        if self.path is None or self.new <= self.known:
            return
        keep = self.new | self.known if len(self.new | self.known) <= 200_000 else self.new
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text("".join(f"{i}\n" for i in sorted(keep)), encoding="ascii")
            os.replace(tmp, self.path)
            rule = self.path.name.rsplit("-", 1)[0]
            for old in self.path.parent.glob(f"{rule}-*"):
                if old != self.path and time.time() - old.stat().st_mtime > 2 * 86400:
                    old.unlink()
        except OSError:
            pass


def _blob_ids(ws: Path) -> dict[str, str]:
    """{path relative to ws: blob id} of the regular tracked files whose working-tree content is their index blob
    (`git diff-files` lists the others); {} when git fails or ws is no checkout."""
    ls = subprocess.run(["git", "-C", str(ws), "ls-files", "-s", "-z", "."], capture_output=True)
    dirty = subprocess.run(["git", "-C", str(ws), "diff-files", "--name-only", "--relative", "-z"], capture_output=True)
    if ls.returncode != 0 or dirty.returncode != 0:
        return {}
    skip = {raw.decode("utf-8", errors="replace") for raw in dirty.stdout.split(b"\0") if raw}
    ids: dict[str, str] = {}
    for raw in ls.stdout.split(b"\0"):
        if not raw:
            continue
        meta, _, path = raw.partition(b"\t")
        mode, oid, stage = meta.split(b" ")
        rel = path.decode("utf-8", errors="replace")
        if mode in (b"100644", b"100755") and stage == b"0" and rel not in skip:
            ids[rel] = oid.decode()
    return ids


# One check_all run's tracked file list per workspace: (rel, path) of each tracked file outside SKIP_DIRS that is a
# file on disk. check_all clears it first; its 13 rules walk the tree 8 times (about 4 of hygiene's 6 warm seconds).
_TRACKED: dict[str, list[tuple[str, Path]]] = {}


def _tracked_files(ws: Path) -> list[tuple[str, Path]] | None:
    """None when git fails or tracks nothing here (a test's scratch tree: walk_files walks the disk; never kept)."""
    key = str(ws)
    if key not in _TRACKED:
        git = subprocess.run(["git", "-C", key, "ls-files", "-z", "."], capture_output=True)
        if git.returncode != 0 or not git.stdout:
            return None
        out: list[tuple[str, Path]] = []
        for raw in git.stdout.split(b"\0"):
            if not raw:
                continue
            rel = raw.decode("utf-8", errors="replace")
            p = ws / rel
            if not any(part in SKIP_DIRS for part in rel.split("/")) and p.is_file():
                out.append((rel, p))
        _TRACKED[key] = out
    return _TRACKED[key]


def walk_files(ws: Path, exts: set[str] | None):
    # In a git checkout, scan tracked files so untracked local scratch notes do not cause false positives.
    # In temporary test workspaces (no .git), scan all files on disk.
    tracked = _tracked_files(ws)
    if tracked is not None:
        for rel, p in tracked:
            if exts is None or p.suffix in exts:
                yield rel, p
        return
    for p in sorted(ws.rglob("*")):
        if not p.is_file() or (exts is not None and p.suffix not in exts):
            continue
        rel = p.relative_to(ws)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        yield rel.as_posix(), p


def check_private_text(ws: Path, hashes: frozenset[str] | None = None) -> list[str]:
    if public_text_check is None:
        print(f"hygiene: private-hosts and private-paths skipped: {PRIVATE_TEXT_SKIP}; tools/release_prepare.py "
              "applies them to the release tree", file=sys.stderr)
        return []
    hashes = public_text_check.HOST_HASHES if hashes is None else hashes
    errs: list[str] = []
    mod_file = getattr(public_text_check, "__file__", None)
    cache = CleanCache(ws, "private-text", [Path(mod_file).read_bytes(), "\n".join(sorted(hashes)).encode()]
                       if mod_file and Path(mod_file).is_file() else None)
    for rel, p in walk_files(ws, None):
        if cache.clean(rel):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary files (cubins, weights) carry no prose
        found = public_text_check.findings(text, hashes)
        if not found:
            cache.mark(rel)
        for lineno, why in found:
            if why == "names a private host":
                errs.append(f"private-hosts: {rel}:{lineno}: names a private machine (write `the build host` or "
                            "`the H100 host`)")
            else:
                errs.append(f"private-paths: {rel}:{lineno}: names a private path (take it as an argument or "
                            "environment variable)")
    cache.save()
    return errs


MERGE_LEFTOVER_SUFFIXES = (".orig", ".rej")


CONFLICT_MARKER = re.compile(r"^(<{7}|>{7})( |$)")


def check_merge_leftovers(ws: Path) -> list[str]:
    errs = [f"merge-leftover: {rel}: a merge or patch backup is committed; delete it (git rm)"
            for rel, _ in walk_files(ws, set(MERGE_LEFTOVER_SUFFIXES))]
    # A conflict marker line (seven < and a space, or seven > and a space, at a line start) in any tracked text file: an
    # unresolved merge that git committed as text. Seven = alone are not checked (a Markdown heading underline).
    cache = CleanCache(ws, "conflict-markers", [])
    for rel, p in walk_files(ws, None):
        if rel == "tools/hygiene.py" or rel.startswith("tools/test_") or cache.clean(rel):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary files carry no merge text
        hits = [n for n, line in enumerate(text.splitlines(), 1) if CONFLICT_MARKER.match(line)]
        if not hits:
            cache.mark(rel)
        errs += [f"merge-leftover: {rel}:{n}: an unresolved merge conflict marker is committed; resolve it"
                 for n in hits]
    cache.save()
    return errs


GREP_PIPE = re.compile(r"(?<!\|)\|&?\s*[({]?\s*(?:(?:command|env|[A-Z_]+=\S*)\s+)*(?:/usr/bin/|/bin/)?[ef]?grep\s([^|;&]*)")
GREP_QUIET = re.compile(r"(?:^|\s)(?:-[A-Za-z]*q[A-Za-z]*|--quiet|--silent)(?=\s|$)")
YAML_BLOCK = re.compile(r"^\s*(?:- )?[A-Za-z-]+: \|[+-]?\s*$")  # `run: |` opens a block, it pipes nothing
WORKFLOW_BASH = re.compile(r"^\s+shell: bash\s*$", re.M)  # GitHub runs it with -eo pipefail
ONE_LINE_WRITER = re.compile(r"\b(?:head|tail)\s+(?:-n\s*1|-1)\b[^|]*$")


def pipes_into_grep_q(text: str) -> list[int]:
    """The lines (from 1) of a shell script that sets pipefail where a pipe ends in `grep -q`. A pipe may break its line."""
    if "pipefail" not in text and not WORKFLOW_BASH.search(text):
        return []
    out, start, part = [], 0, ""
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#") or YAML_BLOCK.match(line):
            continue
        start = start or n
        part += line.rstrip().removesuffix("\\") + " "
        if line.rstrip().endswith(("\\", "|")):
            continue
        for m in GREP_PIPE.finditer(part):
            if GREP_QUIET.search(m[1]) and not ONE_LINE_WRITER.search(part[:m.start()]):
                out.append(start)
                break
        start, part = 0, ""
    return out


PLAIN_NAME = re.compile(rb"[A-Za-z0-9._/@+,=\[\]-]+")


def check_plain_names(ws: Path) -> list[str]:
    git = subprocess.run(["git", "-C", str(ws), "ls-files", "-z", "--full-name", "--", ":(top)coral", ":(top)ci",
                          ":(top).github/workflows"], capture_output=True)
    if git.returncode != 0:  # a tree outside git (a test's, an exported base) tracks nothing; a repository git cannot read is no pass
        return [f"plain-names: git cannot list the tracked files: {git.stderr.decode('utf-8', 'replace').strip()[:200]}"
                ] if any((d / ".git").exists() for d in (ws.resolve(), *ws.resolve().parents)) else []
    return [f"plain-names: {ascii(name.decode('utf-8', 'replace'))}: a tracked file's name holds only letters, digits and "
            "`._/@+,=[]-`: git quotes any other name, or a tool cuts it at the blank, and the file is lost to them; rename it"
            for name in git.stdout.split(b"\0") if name and not PLAIN_NAME.fullmatch(name)]


def check_pipe_into_grep_q(ws: Path) -> list[str]:
    files = [(f"coral/{rel}", p) for rel, p in walk_files(ws, {".sh"}) if rel.startswith("tools/")]
    ci = ws.parent / "ci"  # absent in a standalone checkout
    files += [(f"ci/{p.relative_to(ci).as_posix()}", p) for p in sorted(ci.rglob("*"))
              if p.is_file() and (p.suffix == ".sh" or p.parent.name == "hooks" and not p.suffix)]
    files += [(f".github/workflows/{p.name}", p) for p in sorted((ws.parent / ".github" / "workflows").glob("*.y*ml"))]
    return [f"pipe-into-grep-q: {rel}:{n}: a pipe into `grep -q` under pipefail: a large input that matches counts as no "
            'match; write `grep -q PATTERN <<< "$(command)"`'
            for rel, p in files for n in pipes_into_grep_q(p.read_text(encoding="utf-8", errors="replace"))]


DOC_PATH = re.compile(r"`([A-Za-z0-9_.][A-Za-z0-9_.{},*<>/-]*/[A-Za-z0-9_.{},*<>/-]*)(?:::[A-Za-z0-9_:]*)?`")
DOC_LINK = re.compile(r"\]\(([^)\s]+)\)")
DOC_FENCE = re.compile(r"^\s*```")
STRICT_DOCS = ("README.md", "CLAUDE.md")


def _expand_braces(s: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", s)
    if not m:
        return [s]
    return [x for alt in m.group(1).split(",") for x in _expand_braces(s[: m.start()] + alt + s[m.end() :])]


def _path_exists(base: Path, rel: str) -> bool:
    pattern = re.sub(r"<[^>/]*>", "*", rel).rstrip("/")
    if any(c in pattern for c in "*?["):
        return any(True for _ in base.glob(pattern))
    return (base / pattern).exists()


def check_doc_paths_text(ws: Path, rel: str, text: str) -> list[str]:
    """`doc-paths` findings for Markdown file `rel` (relative to the workspace `ws`) with contents `text`."""
    errs: list[str] = []
    head = "\n".join(text.splitlines()[:5])
    if re.search(r"^Status:.*(not yet implemented|in progress)", head, re.M):
        return errs
    roots = {p.name for p in ws.iterdir() if p.is_dir() and not p.name.startswith(".")}
    # In a standalone checkout (the release repository, whose root is coral/) the llm-eq files a doc names outside
    # the workspace (`.github/...`, `ci/...`) are not there to check.
    standalone = (ws / ".git").exists()
    strict = rel in STRICT_DOCS or rel.startswith("docs/")
    here = (ws / rel).parent
    waiting = empty_tier_dirs(ws)
    fenced = False
    for lineno, line in enumerate(text.splitlines(), 1):
        if DOC_FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        for m in DOC_PATH.finditer(line):
            if _under(m.group(1).removeprefix("coral/"), waiting):
                continue  # a tier with no crate yet (empty_tier_dirs)
            for path in _expand_braces(m.group(1)):
                if path.rsplit("/", 1)[-1].isdigit():
                    continue  # a versioned name such as `schema/2`, not a path
                first, shown = path.split("/", 1)[0], path
                if first == "coral":  # the workspace root, in llm-eq and in the release repository alike
                    path, bases = path[len("coral/"):] or ".", [ws]
                elif first in roots:
                    bases = [ws, ws.parent, here]  # a crate README may name its own `tests/` or `src/`
                elif strict:
                    bases = [ws, here] if standalone else [ws, ws.parent, here]
                    if standalone and not any(_path_exists(b, path) for b in bases):
                        continue  # names an llm-eq file outside the workspace
                else:
                    continue
                if not any(_path_exists(b, path) for b in bases):
                    errs.append(f"doc-paths: {rel}:{lineno}: `{shown}` names no file or directory")
        for m in DOC_LINK.finditer(line):
            target = m.group(1).split("#", 1)[0]
            if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target):
                continue
            if not (here / target).exists():
                errs.append(f"doc-paths: {rel}:{lineno}: link target `{target}` does not exist")
    return errs


def check_doc_paths(ws: Path) -> list[str]:
    errs: list[str] = []
    for rel, p in walk_files(ws, {".md"}):
        if re.match(r"std/kernels/[^/]+/kernels/", rel):
            continue  # adopted kernel trees are byte-for-byte copies (std/kernels/README.md)
        errs.extend(check_doc_paths_text(ws, rel, p.read_text(encoding="utf-8", errors="replace")))
    return errs


def check_docs_index(ws: Path) -> list[str]:
    index = ws / "docs/README.md"
    if not index.is_file():
        return []
    linked = {posixpath.normpath(m[1].split("#")[0]) for m in DOC_LINK.finditer(index.read_text(encoding="utf-8"))}
    return [f"docs-index: {rel}: docs/README.md does not link this page: link it, with what it is for, or move it to the folder of its subject"
            for rel, _ in walk_files(ws, {".md"}) if re.fullmatch(r"docs/[^/]+", rel) and rel != "docs/README.md" and rel[5:] not in linked]


TRUST_DOC = "docs/guarantee/50-trust.md"
_ROW_NAME = r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)+"
_SEP = r"(?:,? and |,? or |, )"
_BT = r"`[A-Za-z0-9_./-]+`"
# `assumption `X``, `rows `X`, `Y` and `Z``: every backticked name of the list.
DOC_ASSUMPTION_BT = re.compile(rf"\b(?:[Rr]ows?|[Aa]ssumptions?) ({_BT}(?:{_SEP}{_BT})*)")
# `(assumptions x-y, z-w)`: bare names with - or /, only inside parentheses (in running prose "row" is often a table row).
DOC_ASSUMPTION_PAREN = re.compile(rf"\((?:trust )?(?:[Rr]ows?|[Aa]ssumptions?) ({_ROW_NAME}(?:{_SEP}{_ROW_NAME})*)\)")
ROW_SHAPED = re.compile(rf"^{_ROW_NAME}$")


def trust_clauses(ws: Path) -> set[str]:
    """The clauses and hypotheses of docs/guarantee/50-trust.md (`H`, `TC`, `K`, ...): the bold first cell of each line of
    its tables."""
    p = ws / TRUST_DOC
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    return set(re.findall(r"^\|\s*\*\*([A-Za-z0-9-]+)\*\*", text, re.M))


def _is_clause(name: str, clauses: set[str]) -> bool:
    """`name` is a clause: exactly, or in any case for a name of two letters or more (`tc`); a lone lowercase letter
    (`row `k`` of a matrix) is not taken for clause `K`."""
    return name in clauses or (len(name) > 1 and name.upper() in {c.upper() for c in clauses})


def check_doc_assumptions_text(rel: str, text: str, rows: set[str], clauses: set[str]) -> list[str]:
    """`doc-assumptions` findings for Markdown file `rel` with contents `text`, against the row names `rows` and the clause
    names `clauses`."""
    errs: list[str] = []
    fenced = False
    for lineno, line in enumerate(text.splitlines(), 1):
        if DOC_FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        said = [(m, re.findall(r"`([^`]+)`", m.group(1))) for m in DOC_ASSUMPTION_BT.finditer(line)]
        said += [(m, re.split(_SEP, m.group(1))) for m in DOC_ASSUMPTION_PAREN.finditer(line)]
        for m, name in ((m, n) for m, names in said for n in names):
            if name in rows and re.match(r"\(?(?:trust )?[Rr]ow", m.group(0)):
                errs.append(f"doc-assumptions: {rel}:{lineno}: `{name}` is a trust assumption: cite it as `assumption`, not as a row")
            if _is_clause(name, clauses):
                errs.append(f"doc-assumptions: {rel}:{lineno}: `{name}` is a clause of guarantee section 5, not an assumption")
            elif ROW_SHAPED.match(name) and name not in rows:
                errs.append(f"doc-assumptions: {rel}:{lineno}: `{name}` is no file of {ASSUMPTIONS_DIR}/ and no premise an assumption defines")
    return errs


def check_doc_assumptions(ws: Path) -> list[str]:
    rows, clauses = trust_assumption_names(ws), trust_clauses(ws)
    errs: list[str] = []
    for rel, p in walk_files(ws, {".md"}):
        if re.match(r"std/kernels/[^/]+/kernels/", rel):
            continue  # adopted kernel trees are byte-for-byte copies (std/kernels/README.md)
        errs.extend(check_doc_assumptions_text(rel, p.read_text(encoding="utf-8", errors="replace"), rows, clauses))
    return errs


REL_MD_LINK = re.compile(r"\]\(((?!https?://|#|mailto:)[^)]+)\)")


def check_moved_folders(ws: Path) -> list[str]:
    """moved-folders: each folder of claim_reach.MOVED_FOLDERS stands at one place, its new one or its earlier one, and one that its config names is not empty. No tool reads a file at the
    other place, so a layer, a lint rule or a planted fault left there would be passed over in silence."""
    import claim_reach  # noqa: PLC0415  (here: a copy of this file that runs no check has no other file of it)
    files, errs = [f"coral/{rel}" for rel, _ in walk_files(ws, {".toml"})], []
    for now, was in claim_reach.MOVED_FOLDERS.items():
        root = ws / claim_reach.ROOTS_OF[now].removeprefix("coral/")
        named = [x for x in _load_toml(root).get("include", []) if f"coral/{x}" in (now, was)] if root.is_file() else []
        try:
            at = claim_reach.home(now, files, f"{root.name} names {named[0]}" if named else "")
            errs += [f"moved-folders: {root.name} names {x}, and the files stand in {at}: its tool would read none of them" for x in named if f"coral/{x}" != at]
        except RuntimeError as e:
            errs.append(f"moved-folders: {e}")
    return errs


def check_crate_readmes(ws: Path) -> list[str]:
    """Every workspace crate has a README.md (internal: ## Role/## Trust/## Entry points, <=60 lines; published: full URLs)."""
    if not (ws / "Cargo.toml").is_file():
        return []
    errs: list[str] = []
    for toml in sorted(ws.rglob("Cargo.toml")):
        if toml == ws / "Cargo.toml":
            continue
        rel_dir = toml.parent.relative_to(ws)
        if any(part in SKIP_DIRS for part in rel_dir.parts):
            continue
        readme = toml.parent / "README.md"
        rel = rel_dir.as_posix()
        if not readme.is_file():
            errs.append(f"crate-readme: {rel}: missing README.md")
            continue
        rtxt = readme.read_text(encoding="utf-8", errors="replace")
        is_published = bool(re.search(r"^publish\s*=\s*true\b", toml.read_text(encoding="utf-8", errors="replace"), re.M))
        if is_published:
            for m in REL_MD_LINK.finditer(rtxt):
                errs.append(f"crate-readme: {rel}/README.md: published crate README has relative link `{m.group(1)}` (use full GitHub URL)")
        else:
            lines = rtxt.splitlines()
            if len(lines) > 60:
                errs.append(f"crate-readme: {rel}/README.md: internal crate README has {len(lines)} lines (cap 60)")
            for heading in ("## Role", "## Trust", "## Entry points"):
                if heading not in rtxt:
                    errs.append(f"crate-readme: {rel}/README.md: missing required section `{heading}`")
    return errs


CRATES_HEADER = "| Crate | Path | Layer | Description |"
# A line of the front page that belongs to a generated block, or that marks the place for one.
GENERATED_LINE = re.compile(r"<!-- /?(?:crates|toolchain-pins|third-party)\b|<!--.*\bgenerated by\b|" + re.escape(CRATES_HEADER))


def strata_layers(ws: Path) -> list[dict]:
    """The `[[layer]]` tables of strata.toml and of every file its top-level `include` names (a directory: each
    `*.toml` in it, in name order)."""
    top = ws / "strata.toml"
    if not top.is_file():
        return []
    cfg = _load_toml(top)
    layers = list(cfg.get("layer", []))
    for inc in cfg.get("include", []):
        p = ws / inc
        for f in sorted(p.glob("*.toml")) if p.is_dir() else [p]:
            layers.extend(_load_toml(f).get("layer", []))
    return layers


def _globs(patterns: list[str], name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, g) for g in patterns)


def layer_of(layers: list[dict], path: str, name: str) -> list[str]:
    """The layers that hold crate `name` at `path`, by cargo-strata's rule: the layer's `crates` globs (if any) match
    the name, its `dir` contains the crate, its `names` (if any) match, and neither `names_exclude`, `exclude` nor
    `exclude_dirs` does. cargo-strata requires exactly one."""
    def under(d: str) -> bool:
        return path == d or path.startswith(d.rstrip("/") + "/")

    held = []
    for layer in layers:
        d = layer.get("dir")
        if d is None or not under(d) or any(under(x) for x in layer.get("exclude_dirs", [])):
            continue
        if "crates" in layer and not _globs(layer["crates"], name):
            continue
        if "names" in layer and not _globs(layer["names"], name):
            continue
        if _globs(layer.get("names_exclude", []) + layer.get("exclude", []), name):
            continue
        held.append(layer["name"])
    return held


def _cell(text: str) -> str:
    """`text` as one Markdown table cell: `|` and `<` escaped, so a description never splits the row or reads as HTML."""
    return text.replace("|", "\\|").replace("<", "\\<")


def package_name(folder: str) -> str:
    """Derive each workspace package from its directory, preserving published and Cargo command names."""
    parts = folder.split("/")
    zone, leaf = parts[0], parts[-1]
    if folder == "tools/cli":
        return "cargo-coral"
    if folder == "support/sha256":
        return "coral-tcb"
    if zone == "std" and len(parts) >= 3:
        kind = parts[1]
        category = "policy" if kind == "policies" else kind.removesuffix("s")
        return f"coral-{category}-{leaf}"
    if zone in ("graph", "plan", "runtime"):
        return f"coral-{zone}-{leaf}"
    if zone == "engines" or parts[:2] == ["tests", "witness"]:
        return f"coral-{parts[1]}-{leaf}"
    if zone == "server" and len(parts) >= 2:
        prefix = {"frontends": "frontend", "devices": "server-device"}.get(parts[1], "server")
        return f"coral-{prefix}-{leaf}"
    if zone == "tests" and (leaf.startswith("contract-") or leaf in ("plans", "planted-texts")):
        return f"coral-test-{leaf}"
    if folder.startswith("tools/offline/") and leaf != "token-compare":
        return f"coral-offline-{leaf}"
    return "coral-" + leaf.removeprefix("coral-")


def crate_table(ws: Path) -> tuple[list[str], list[str]]:
    """(the table's lines, findings): a crate without a description, or not in exactly one layer, is a finding."""
    layers = strata_layers(ws)
    lines = [CRATES_HEADER, "| --- | --- | --- | --- |"]
    errs = []
    for path, name, desc in workspace_crates(ws):
        expected = package_name(path)
        if name != expected:
            errs.append(f"crate-table: {path}/Cargo.toml: expected package `{expected}`, found `{name}`")
        lib = _load_toml(ws / path / "Cargo.toml").get("lib", {})
        # The registry name coral belongs to another project. Only the SDK imports as coral.
        rust_name = "coral" if path == "sdk" else expected.replace("-", "_")
        if lib.get("name", name.replace("-", "_")) != rust_name:
            errs.append(f"crate-table: {path}/Cargo.toml: expected library `{rust_name}`")
        held = layer_of(layers, path, name)
        if len(held) != 1:
            errs.append(f"crate-table: {path}: crate `{name}` is held by {len(held)} strata layers "
                        f"({', '.join(held) or 'none'}), need exactly one")
        if not desc:
            errs.append(f"crate-table: {path}/Cargo.toml: crate `{name}` has no `package.description`, the crate "
                        "table's source")
        lines.append(f"| `{name}` | `{path}` | {', '.join(held)} | {_cell(desc)} |")
    return lines, errs


def check_crate_table(ws: Path) -> list[str]:
    """The crate table's sources are complete (see crate_table), and README.md holds no generated block or its marker."""
    if not (ws / "Cargo.toml").is_file():
        return []
    readme = ws / "README.md"
    lines = readme.read_text(encoding="utf-8").splitlines() if readme.is_file() else []
    return [f"crate-table: README.md:{n}: a generated block or its marker; delete it: nothing puts a table into the front page "
            "(`tools/hygiene.py --crates` prints the crates)" for n, line in enumerate(lines, 1) if GENERATED_LINE.search(line)] + crate_table(ws)[1]


def _member_version(ws: Path, path: str, default: str) -> str:
    v = _load_toml(ws / path / "Cargo.toml")["package"].get("version", default)
    return default if isinstance(v, dict) else str(v)


DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")
_DEP_HEADER = re.compile(r"^\s*\[(?:target\..+\.)?(dependencies|dev-dependencies|build-dependencies)\]\s*(?:#.*)?$")
_DEP_INHERITED = re.compile(r"^([A-Za-z0-9_-]+)\.workspace\s*=\s*true\s*(#.*)?$")
_DEP_INLINE = re.compile(r"^([A-Za-z0-9_-]+)\s*=\s*\{(.*)\}\s*(#.*)?$")
_DEP_LOCATION = re.compile(r'(?:workspace\s*=\s*true|(?:path|version)\s*=\s*"[^"]*")\s*(?:,\s*|$)')


def _crate_places(ws: Path) -> dict[str, tuple[str, str]]:
    """{name: (path, version)} of every member crate."""
    default = str(_load_toml(ws / "Cargo.toml").get("workspace", {}).get("package", {}).get("version", "0.0.0"))
    return {name: (path, _member_version(ws, path, default)) for path, name, _ in workspace_crates(ws)}


def _up(crate: str, path: str) -> str:
    return posixpath.relpath(path, crate)


def check_workspace_deps(ws: Path) -> list[str]:
    """Every dependency on a member crate is a path dependency in the dependent's manifest, with the crate's directory
    and version, and the root manifest's `[workspace.dependencies]` names none."""
    toml = ws / "Cargo.toml"
    if not toml.is_file() or "workspace" not in _load_toml(toml):
        return []
    crates = _crate_places(ws)
    errs = [f"workspace-deps: Cargo.toml: `[workspace.dependencies]` names the workspace crate `{key}` (delete the line, then "
            "run `tools/hygiene.py --write-crates`: a dependent names a workspace crate by path in its own manifest)"
            for key, dep in sorted(_load_toml(toml)["workspace"].get("dependencies", {}).items())
            if key in crates or (isinstance(dep, dict) and "path" in dep)]
    if re.search(r"^# (?:BEGIN|END) workspace crates\b", toml.read_text(encoding="utf-8"), re.M):
        errs.append("workspace-deps: Cargo.toml holds a marker line of the crate block that is gone (delete the block)")
    for crate, _ in sorted(crates.values()):
        manifest = _load_toml(ws / crate / "Cargo.toml")
        for table in [manifest, *manifest.get("target", {}).values()]:
            for kind in DEP_TABLES:
                for key, dep in table.get(kind, {}).items():
                    name = dep.get("package", key) if isinstance(dep, dict) else key
                    if name not in crates:
                        continue
                    path, version = crates[name]
                    got = dep if isinstance(dep, dict) else {}
                    if (posixpath.normpath(posixpath.join(crate, got.get("path", "/"))) == path
                            and got.get("version", version if kind == "dev-dependencies" else None) == version):
                        continue
                    errs.append(f"workspace-deps: {crate}/Cargo.toml: `{key}` in [{kind}] is not "
                                f'`{{ path = "{_up(crate, path)}", version = "{version}" }}` (run `tools/hygiene.py '
                                "--write-crates`)")
    return errs


def write_workspace_deps(ws: Path) -> list[str]:
    """Rewrite every member's one-line dependencies on member crates to the form check_workspace_deps wants, the other
    fields and the comment kept. Returns the findings left (a dependency table of its own, a root entry)."""
    crates = _crate_places(ws)
    for crate, _ in crates.values():
        toml = ws / crate / "Cargo.toml"
        text = toml.read_text(encoding="utf-8")
        out, kind = [], None
        for line in text.split("\n"):
            if line.lstrip().startswith("["):
                h = _DEP_HEADER.match(line)
                kind = h.group(1) if h else None
            bare = _DEP_INHERITED.match(line) if kind else None
            inline = _DEP_INLINE.match(line) if kind and not bare else None
            m = bare or inline
            fields = inline.group(2).strip() if inline else ""
            package = re.search(r'\bpackage\s*=\s*"([^"]+)"', fields)
            name = package.group(1) if package else m.group(1) if m else ""
            if name in crates:
                path, version = crates[name]
                versioned = kind != "dev-dependencies" or bare or re.search(r"\b(?:version|workspace)\s*=", fields)
                rest = _DEP_LOCATION.sub("", fields).strip().rstrip(",").strip()
                parts = [f'path = "{_up(crate, path)}"'] + [f'version = "{version}"'] * bool(versioned) + [rest] * bool(rest)
                note = m.group(m.re.groups)
                line = f"{m.group(1)} = {{ {', '.join(parts)} }}" + (f"  {note}" if note else "")
            out.append(line)
        new = "\n".join(out)
        if new != text:
            toml.write_text(new, encoding="utf-8")
    return check_workspace_deps(ws)


def check_workspace_members(ws: Path) -> list[str]:
    """Every package under the workspace is a member: each tracked Cargo.toml with a `[package]` table, other than a
    standalone package (its own `[workspace]` table) or a member of a nested standalone workspace (tests/external), lives where a `members` glob or
    entry of the root Cargo.toml reaches it and no `exclude` entry drops it, and none names itself `[project]`. Cargo itself would still build a missed
    crate that some member depends on by path (it joins the workspace implicitly), so the crate table would
    silently lack it. No entry of `members` or `exclude` is listed twice."""
    toml = ws / "Cargo.toml"
    if not toml.is_file() or "workspace" not in _load_toml(toml):
        return []
    members = {path for path, _, _ in workspace_crates(ws)}
    errs = []
    root = _load_toml(toml)["workspace"]
    for key in ("members", "exclude"):
        entries = [e.rstrip("/") for e in root.get(key, [])]
        errs += [f'workspace-members: Cargo.toml: `{key}` lists "{e}" twice: keep one line (two pull requests that add '
                 "the same line merge to both)" for e in sorted({e for e in entries if entries.count(e) > 1})]
    for rel, p in walk_files(ws, {".toml"}):
        if p.name != "Cargo.toml" or rel == "Cargo.toml":
            continue
        manifest = _load_toml(p)
        if "project" in manifest:
            errs.append(f"workspace-members: {rel}: `[project]`, cargo's old name of `[package]`: the crate table and "
                        "verus-lint do not see such a crate, and cargo builds it (write `[package]`)")
        crate = Path(rel).parent.as_posix()
        # a member of a nested standalone workspace (an ancestor directory's Cargo.toml has `[workspace]`, such as
        # tests/external) belongs to that workspace, not this one
        nested = any((ws / a / "Cargo.toml").is_file() and "workspace" in _load_toml(ws / a / "Cargo.toml")
                     for a in Path(crate).parents if a.as_posix() != ".")
        if "package" in manifest and "workspace" not in manifest and crate not in members and not nested:
            errs.append(f"workspace-members: {rel}: crate `{manifest['package'].get('name', '')}` is not a workspace "
                        "member: no `members` glob or entry of Cargo.toml reaches it, or an `exclude` entry drops it "
                        "(add a glob for its directory, one line, sorted)")
    return errs


TRUST_LIST_KEYS = ("include", "exclude")
_ENTRY_LINE = re.compile(r'^\s+"((?:[^"\\]|\\.)*)",\s+#\s+\S')


def check_trust_lists_text(rel: str, text: str) -> list[str]:
    """trust-lists findings of one config/lint-rules file `rel` with contents `text` (only its `tcb_boundary` rules)."""
    data = tomllib.loads(text)
    rules = (data.get("ast") or {}).get("rules") or {}
    if not any(r.get("kind") == "tcb_boundary" for r in rules.values()):
        return []
    errs = []
    lines = text.splitlines()
    for key in TRUST_LIST_KEYS:
        for i, line in enumerate(lines):
            if not re.match(rf"^{key}\s*=", line):
                continue
            if line.rstrip() != f"{key} = [":
                errs.append(f"trust-lists: {rel}:{i + 1}: `{key}` is not one entry per line (open it with "
                            f"`{key} = [` alone on its line)")
                continue
            entries = []
            for j in range(i + 1, len(lines)):
                if lines[j].strip() == "]":
                    break
                m = _ENTRY_LINE.match(lines[j])
                if m is None:
                    errs.append(f"trust-lists: {rel}:{j + 1}: a `{key}` entry is not `\"<path>\",  # <reason>` on a "
                                "line of its own")
                    continue
                entries.append(m.group(1))
            else:
                errs.append(f"trust-lists: {rel}:{i + 1}: `{key}` has no closing `]` line")
            if entries != sorted(entries):
                errs.append(f"trust-lists: {rel}:{i + 1}: `{key}` entries are not sorted")
    for name, r in rules.items():
        if r.get("kind") != "tcb_boundary":
            continue
        listed = [p for k in TRUST_LIST_KEYS for p in r.get(k) or []]
        # A path counts as named with or without its trailing glob (`support/sha256` names `support/sha256/**`).
        named = [p for p in listed if p.removesuffix("/**").removesuffix("/*") in str(r.get("reason", ""))]
        if named:
            errs.append(f"trust-lists: {rel}: rule {name}'s `reason` names listed paths {named}: say why beside each "
                        "entry instead")
        if name == "tcb-inventory" and (unread := [p for k in TRUST_LIST_KEYS for p in r.get(k) or [] if "*" in (p.removesuffix("/**") if k == "include" else p)]):
            errs.append(f"trust-lists: {rel}: {unread}: needs_sign.py reads a file, or in `include` a folder with `/**` at its end, and with another form it knows of no file whether it is trusted")
    return errs


def check_trust_lists_watched(rules: dict[str, dict]) -> list[str]:
    """A file that the trusted count leaves out is looked at by the three rules that ask whether Verus checks all of it: their lists are
    tcb-inventory's own. verus-lint reads each rule's list from its own file, so they are held alike here, where every lint asks."""
    inv, tests = rules.get("tcb-inventory"), rules.get("tcb-test-inventory") or {}
    if inv is None:
        return [f"trust-lists: config/lint-rules/{name}.toml: there is no rule tcb-inventory to hold its list against"
                for name in ("uncounted-is-verified", "plain-beside-trusted", "plain-exec-fns") if name in rules]
    out, counted = inv.get("exclude") or [], [*inv["include"], *(tests.get("include") or [])]
    of_out, of_counted = "`exclude`", "`include` and then tcb-test-inventory's"
    errs = []
    for name, key, want, of in (("uncounted-is-verified", "include", out, of_out), ("plain-beside-trusted", "uncounted", out, of_out),
                                ("plain-exec-fns", "uncounted", out, of_out), ("plain-beside-trusted", "counted", counted, of_counted),
                                ("plain-exec-fns", "counted", counted, of_counted)):
        have = (rules.get(name) or {}).get(key) or []
        if have != want:
            unseen, more = sorted(set(want) - set(have)), sorted(set(have) - set(want))
            errs.append(f"trust-lists: config/lint-rules/{name}.toml: `{key}` is not tcb-inventory's {of}: {len(unseen)} file(s) that do not stand "
                        f"there {unseen[:3]}, {len(more)} that the inventory does not name {more[:3]}, or another order; make it the same list")
    return errs


def check_trust_lists(ws: Path) -> list[str]:
    errs, rules = [], {}
    for f in sorted((ws / "config/lint-rules").glob("*.toml")):
        text = f.read_text(encoding="utf-8")
        errs += check_trust_lists_text(f.relative_to(ws).as_posix(), text)
        rules.update((tomllib.loads(text).get("ast") or {}).get("rules") or {})
    return errs + check_trust_lists_watched(rules)


# rule-refs: a config/lint-rules rule names live files. RULE_REFS_KNOWN holds (rule file, reference) pairs that are dead today
# for a reason; each must still be a finding, so the list only shrinks.
RULE_DIR = "config/lint-rules"
# The pairs live in tools/rule_refs_known.tsv (data, not code: a .rs glob here would read as a Rust-source scan).
RULE_REFS_KNOWN = frozenset(
    tuple(line.split("\t")[:2]) for line in
    (Path(__file__).resolve().parent / "rule_refs_known.tsv").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#"))
_RULE_IDENT = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)(?:\([^`]*\))?`")
_RULE_COMMENT = re.compile(r"\n[ \t]*#[ \t]?")


@functools.cache  # the rules name the same few hundred globs, and each brace of one asks again
def _glob_regex(glob: str) -> str:
    """verus-lint's glob (globset with literal_separator: `*` stays inside one directory, `**` crosses them) as a
    regex over workspace-relative paths."""
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        elif glob[i] == "{" and "}" in glob[i:]:
            j = glob.index("}", i)
            out.append("(?:" + "|".join(_glob_regex(alt) for alt in glob[i + 1 : j].split(",")) + ")")
            i = j + 1
        elif glob[i] == "[" and "]" in glob[i:]:
            j = glob.index("]", i)
            out.append(glob[i : j + 1].replace("[!", "[^"))
            i = j + 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return "".join(out)


def _paren_idents(rest: str) -> list[str]:
    """The backticked identifiers that open the items of the parenthetical `rest` starts with (`path (`a`, `b::c`)`),
    so prose inside it (`(see test_x: `y` passes)`) names none."""
    m = re.match(r"\s*\(", rest)
    if not m:
        return []
    depth, item, items = 0, "", []
    for c in rest[m.end() :]:
        if c == "(":
            depth += 1
        elif c == ")":
            if depth == 0:
                break
            depth -= 1
        if depth == 0 and c in ",;":
            items.append(item)
            item = ""
        else:
            item += c
    items.append(item)
    return [m.group(1) for m in (_RULE_IDENT.match(x.strip()) for x in items) if m]


def _file_items(rules: dict) -> list[tuple[str, str, str]]:
    """(rule, file, item) of every `{ file = .., item = .. }` table a rule's parameters hold (allowlists, baselines)."""
    out: list[tuple[str, str, str]] = []

    def walk(name: str, x: object) -> None:
        if isinstance(x, dict):
            if isinstance(x.get("file"), str) and isinstance(x.get("item"), str):
                out.append((name, x["file"], x["item"]))
            for v in x.values():
                walk(name, v)
        elif isinstance(x, list):
            for v in x:
                walk(name, v)

    for name, r in rules.items():
        walk(name, r)
    return out


# A path written as git's `<rev>:<path>` (the tag form `archive/pre-v11-cutover:coral/core/spec/`) names a file of that
# revision, not of this tree: matched as the text right before the path.
REV_PATH = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*:\Z")


def empty_tier_dirs(ws: Path) -> tuple[str, ...]:
    """The directories of strata.toml's tiers that may hold no crate yet (a `[[group]]` or `[[layer]]` with
    `allow_empty = true`). A rule for such a tier is written before its first file lands, so its
    globs and paths under one of these directories are not refused for naming nothing (rule-refs)."""
    cfg = ws / "strata.toml"
    return _waiting_tiers(cfg.read_text(encoding="utf-8")) if cfg.is_file() else ()


@functools.lru_cache(maxsize=4)  # each page and each rule file asks
def _waiting_tiers(text: str) -> tuple[str, ...]:
    t = tomllib.loads(text)
    def literal(d: str) -> str:  # the part before the first capture or glob segment (`engines/{root}`: engines)
        return "/".join(itertools.takewhile(lambda g: not re.search(r"[*?{\[]", g), d.rstrip("/").split("/")))
    return tuple(sorted({lit for key in ("group", "layer") for e in t.get(key) or []
                         if e.get("allow_empty") and isinstance(e.get("dir"), str) and (lit := literal(e["dir"]))}))


def _under(path: str, dirs: tuple[str, ...]) -> bool:
    """`path` is a waiting tier's directory itself or a pattern over all of it (`engines/**`, `engines/**/src/claim.rs`): a path naming one crate there (`cli/...`) is judged as any other."""
    return any(path.rstrip("/") == d or (path.startswith(d + "/") and path[len(d) + 1 : len(d) + 2] in ("*", "{", "<"))
               for d in dirs)


# Rules that judge no file today: no application has a claim of its own, and claim-premises stands for its `row_patterns`, by which this file reads a row.
WAITING_RULES = {"claim-premises"}


class _Names:
    """The tree's file names, for the question whether a glob meets one: only those that begin as the glob does are matched."""

    def __init__(self, files: list[str]):
        self.all, self.sorted = frozenset(files), sorted(files)

    def some(self, glob: str) -> bool:
        start = re.match(r"[^*?{\[]*", glob)[0]
        if start == glob:
            return glob in self.all
        rx, i = re.compile(_glob_regex(glob) + r"\Z"), bisect.bisect_left(self.sorted, start)
        return any(rx.match(f) for f in itertools.takewhile(lambda f: f.startswith(start), itertools.islice(self.sorted, i, None)))


def check_rule_refs_text(ws: Path, rel: str, text: str, files: "list[str] | _Names") -> list[str]:
    """rule-refs findings of one config/lint-rules file `rel` with contents `text`; `files` is the tree's file list."""
    names = files if isinstance(files, _Names) else _Names(files)
    rules = (tomllib.loads(text).get("ast") or {}).get("rules") or {}
    waiting = empty_tier_dirs(ws)
    errs: list[tuple[str, str]] = []
    globs: set[str] = set()
    for g in (tomllib.loads(text).get("ast") or {}).get("test_files") or []:  # verus-lint.toml's own globs
        globs.add(g)
        if not names.some(g):
            errs.append((g, f"rule-refs: {rel}: test_files glob `{g}` matches no file"))
    for name, r in rules.items():
        for key in ("include", "exclude"):
            entries = [g for g in r.get(key) or [] if isinstance(g, str)]
            globs.update(entries)
            if key == "exclude" and r.get("report_unused_exclude"):
                continue  # verus-lint reports each exclude entry that keeps out no finding
            for g in entries:
                if _under(g, waiting) or name in WAITING_RULES:
                    continue  # a tier with no crate yet (empty_tier_dirs)
                if not names.some(g):
                    errs.append((g, f"rule-refs: {rel}: rule {name}'s {key} glob `{g}` matches no file"))
    roots = {p.name for p in ws.iterdir() if p.is_dir() and not p.name.startswith(".")} | {"coral"}
    path_re = re.compile(r"(?<![A-Za-z0-9_./-])((?:%s)/[A-Za-z0-9_.{},*<>/-]*[A-Za-z0-9_*}>/])((?:::[A-Za-z_]\w*)*)"
                         % "|".join(sorted(map(re.escape, roots))))
    flat = _RULE_COMMENT.sub("\n", "\n" + text)[1:]  # comment lines run on, so a parenthetical may wrap
    bodies: dict[Path, str] = {}
    for m in path_re.finditer(flat):
        if flat[max(0, m.start() - 1):m.start()] == ":" and REV_PATH.search(flat, 0, m.start()):  # the search is over all that stands before
            continue  # git's `<rev>:<path>`: a file of another revision (archive/pre-v11-cutover:coral/...)
        shown = m.group(1).rstrip(".")
        if shown in globs or shown.rsplit("/", 1)[-1].isdigit():
            continue  # a glob is judged above; `schema/2` is a version, not a path
        line = flat.count("\n", 0, m.start()) + 1
        path = shown.removeprefix("coral/")
        if _under(path, waiting):
            continue
        if not any(_path_exists(ws, p) for p in _expand_braces(path)):
            in_reason = flat.splitlines()[line - 1].startswith("reason =")
            errs.append(("reason" if in_reason and (rel, "reason") in RULE_REFS_KNOWN else shown,
                         f"rule-refs: {rel}:{line}: `{shown}` names no file or directory"))
            continue
        target = ws / path
        if not target.is_file():
            continue
        if target not in bodies:
            bodies[target] = target.read_text(encoding="utf-8", errors="replace")
        idents = [s for s in m.group(2).split("::") if s] + _paren_idents(flat[m.end() :])
        for ident in idents:
            missing = [s for s in ident.split("::") if not re.search(rf"\b{re.escape(s)}\b", bodies[target])]
            if missing:
                errs.append((ident, f"rule-refs: {rel}:{line}: `{ident}` is not in `{shown}` (no `{missing[0]}`)"))
    for name, file, item in _file_items(rules):
        target = ws / file.removeprefix("coral/")
        if target.is_file():  # a missing file is a path finding above
            if target not in bodies:
                bodies[target] = target.read_text(encoding="utf-8", errors="replace")
            missing = [s for s in re.findall(r"[A-Za-z_]\w*", item) if not re.search(rf"\b{s}\b", bodies[target])]
            if missing:
                errs.append((item, f"rule-refs: {rel}: rule {name}'s entry {{ file = \"{file}\", item = \"{item}\" }}: "
                                   f"`{item}` is not in that file (no `{missing[0]}`)"))
    out = [e for ref, e in errs if (rel, ref) not in RULE_REFS_KNOWN]
    hit = {ref for ref, _ in errs}
    out += [f"rule-refs: {rel}: `{ref}` is in RULE_REFS_KNOWN but has no finding; drop it from the list"
            for (f, ref) in sorted(RULE_REFS_KNOWN) if f == rel and ref not in hit]
    return out


def check_rule_refs(ws: Path) -> list[str]:
    files = _Names([rel for rel, _ in walk_files(ws, None)])
    errs: list[str] = []
    for f in [*sorted((ws / RULE_DIR).glob("*.toml")), *(f for f in [ws / "verus-lint.toml"] if f.is_file())]:
        errs += check_rule_refs_text(ws, f.relative_to(ws).as_posix(), f.read_text(encoding="utf-8"), files)
    known_files = {f for f, _ in RULE_REFS_KNOWN}
    errs += [f"rule-refs: {f}: in RULE_REFS_KNOWN but no such rule file; drop it from the list"
             for f in sorted(known_files) if not (ws / f).is_file()]
    return errs


PDL_EVIDENCE = "tools/pdl_wait_first_evidence.toml"


PDL_FORMS = re.compile(r"pdl wait-first(?: trigger-after-wait|-after \S+)?")


def check_pdl_wait_first(ws: Path) -> list[str]:
    """A committed manifest's `pdl` line has one of three forms (PDL_FORMS) and needs an evidence entry: its trust
    assumption's premise, that the kernel waits on its programmatic dependency before its first global access on every path,
    is checked through that entry's receipt (coral-offline-litmus-isa tests/committed_pdl_evidence.rs). Any first token `pdl` counts,
    so a misspelled value is refused here too, not only by the loader. The loader (std/backends/gpu/src/files/facts.rs) takes the same three; of
    `wait-first-after <name>`, whose kernel reads memory before it waits, it knows no early start. Each entry must name a manifest that has the
    line and a receipt file that exists."""
    listed: dict = {}
    path = ws / PDL_EVIDENCE
    if path.exists():
        try:
            listed = _load_toml(path).get("evidence", {})
        except (tomllib.TOMLDecodeError, OSError) as e:
            return [f"pdl-wait-first: {PDL_EVIDENCE}: unreadable: {e}"]
    errs: list[str] = []
    with_line = set()
    for rel, p in walk_files(ws, {".manifest"}):
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, ln in enumerate(lines, 1):
            if ln.split()[:1] == ["pdl"]:
                with_line.add(rel)
                if not PDL_FORMS.fullmatch(ln):
                    errs.append(f"pdl-wait-first: {rel}:{lineno}: `{ln.strip()}` is not `pdl wait-first`, `pdl wait-first trigger-after-wait` or "
                                "`pdl wait-first-after <name>`")
                if rel not in listed:
                    errs.append(f"pdl-wait-first: {rel}:{lineno}: `{ln.strip()}` has no evidence entry in "
                                f"{PDL_EVIDENCE} (nothing checks the line yet; drop it until the kernel has a receipt)")
    for rel, receipt in sorted(listed.items()):
        if not isinstance(receipt, str) or not (ws / receipt).is_file():
            errs.append(f"pdl-wait-first: {PDL_EVIDENCE}: `{rel}`: its receipt `{receipt}` is not a file")
        if rel not in with_line:
            errs.append(f"pdl-wait-first: {PDL_EVIDENCE}: `{rel}` is not a committed manifest with a `pdl` line "
                        "(remove the entry)")
    return errs


THIRD_PARTY_MARKER = ("<!-- third-party: the table is put here at export time by coral/tools/publish.py --fill from "
                      "every UPSTREAM.toml; print it with `python3 tools/hygiene.py --third-party` -->")
UPSTREAM_KINDS = ("verbatim", "verbatim-gzip", "ported")


def _upstream_files(ws: Path) -> list[tuple[str, dict, list[str]]]:
    """(the directory of each tracked UPSTREAM.toml relative to `ws`, its parsed text, findings), sorted by directory."""
    out = []
    for rel, path in sorted(walk_files(ws, {".toml"})):
        if path.name != "UPSTREAM.toml":
            continue
        d = Path(rel).parent.as_posix()
        try:
            out.append((d, tomllib.loads(path.read_text(encoding="utf-8")), []))
        except (tomllib.TOMLDecodeError, OSError) as e:
            out.append((d, {}, [f"third-party: {rel}: unreadable ({e})"]))
    return out


def _upstream_entry_errors(ws: Path, d: str, i: int, f: dict) -> list[str]:
    where = f"third-party: {d}/UPSTREAM.toml: file entry {i + 1} ({f.get('path', '?')})"
    errs = [f"{where}: no `{k}`" for k in ("path", "kind", "repo", "upstream_path", "license") if not f.get(k)]
    if not f.get("commit") and not f.get("release"):
        errs.append(f"{where}: no `commit` or `release`")
    if f.get("kind") and f["kind"] not in UPSTREAM_KINDS:
        errs.append(f"{where}: kind {f['kind']!r} is not one of {', '.join(UPSTREAM_KINDS)}")
    if not f.get("path"):
        return errs
    file = ws / d / f["path"]
    if not file.is_file():
        return errs + [f"{where}: the file does not exist (drop the entry with the file)"]
    if f.get("kind") == "ported":
        if not f.get("changes"):
            errs.append(f"{where}: a ported entry needs `changes`")
    elif not f.get("sha256"):
        errs.append(f"{where}: a verbatim entry needs `sha256` (of our bytes)")
    elif hashlib.sha256(file.read_bytes()).hexdigest() != f["sha256"]:
        errs.append(f"{where}: `sha256` is not our bytes' (a vendored file is never edited; re-vendor it and "
                    "update the entry)")
    return errs


def _pin(f: dict) -> str:
    """The upstream version an entry names: a 40-hex commit as its 12-hex prefix in code, else the `release` text."""
    c = f.get("commit")
    if isinstance(c, str) and re.fullmatch(r"[0-9a-f]{40}", c):
        return f"`{c[:12]}`"
    return _cell(str(c or f.get("release", "")))


def third_party_table(ws: Path) -> tuple[list[str], list[str]]:
    """(the table's lines, findings): one row per UPSTREAM.toml directory, repository and pin, in that order."""
    lines = ["| Directory (its `UPSTREAM.toml`) | Repository | Version | License | Files |", "| --- | --- | --- | --- | --- |"]
    errs, total = [], 0
    for d, data, read_errs in _upstream_files(ws):
        errs += read_errs
        rows: dict[tuple[str, str], tuple[dict[str, int], dict[str, int]]] = {}
        for i, f in enumerate(data.get("file", [])):
            errs += _upstream_entry_errors(ws, d, i, f)
            kinds, licenses = rows.setdefault((str(f.get("repo", "")), _pin(f)), ({}, {}))
            kinds[str(f.get("kind", ""))] = kinds.get(str(f.get("kind", "")), 0) + 1
            licenses[str(f.get("license", ""))] = licenses.get(str(f.get("license", "")), 0) + 1
        for (repo, pin), (kinds, licenses) in sorted(rows.items()):
            n = sum(kinds.values())
            total += n
            lic = (_cell(next(iter(licenses))) if len(licenses) == 1 else
                   "; ".join(f"{_cell(k)} ({v})" for k, v in sorted(licenses.items())))
            files = ", ".join(f"{v} {k}" for k, v in sorted(kinds.items()))
            lines.append(f"| `{d}` | {repo} | {pin} | {lic} | {files} |")
    lines += ["", f"{total} third-party files, every one listed in the `UPSTREAM.toml` of its directory."]
    return lines, errs


def check_third_party(ws: Path) -> list[str]:
    """THIRD_PARTY.md holds the table's marker line once and no committed table; the UPSTREAM.toml entries the table
    is built from are whole and match the files (see _upstream_entry_errors)."""
    doc = ws / "THIRD_PARTY.md"
    if not doc.is_file():
        return []
    text = doc.read_text(encoding="utf-8")
    lines, errs = text.splitlines(), []
    if alone(ws) and inject_third_party(ws, text) == text:
        return third_party_table(ws)[1]
    if lines.count(THIRD_PARTY_MARKER) != 1:
        errs.append(f"third-party: THIRD_PARTY.md needs the table's marker line once, on a line of its own: "
                    f"{THIRD_PARTY_MARKER!r}")
    rows = [n for n, line in enumerate(lines, 1) if line.lstrip().startswith("|")]
    if rows:
        errs.append(f"third-party: THIRD_PARTY.md:{rows[0]}: a committed table row; delete it. The table is generated "
                    "from each directory's UPSTREAM.toml (`python3 tools/hygiene.py --third-party` prints it): a "
                    "vendoring PR edits only its own UPSTREAM.toml, never THIRD_PARTY.md")
    return errs + third_party_table(ws)[1]


def inject_third_party(ws: Path, text: str) -> str | None:
    """`text` (THIRD_PARTY.md) with the table put in (put_table)."""
    return put_table(ws, text, THIRD_PARTY_MARKER, third_party_table(ws)[0])


# --- 16. dangling-deletions (only with --base: judged against the merge base) ------------------------------------
# A file or a name the change deletes that tracked text still names. The compiler finds the rest inside Rust; the
# text that tooling reads by path or by name is checked only after merge otherwise.
DANGLING_NAME_EXTS = (".toml", ".tsv", ".py", ".yml", ".yaml", ".sh")
# Definitions per family, matched on the change's removed lines and on the head tree: group 1 is the name.
DANGLING_DEFS = {
    "rs": [re.compile(r"\b(?:fn|struct|enum|const|static|type|trait|union|mod)\s+([A-Za-z_]\w*)"),
           re.compile(r"\bmacro_rules!\s*([A-Za-z_]\w*)")],
    "py": [re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)"),
           re.compile(r"^([A-Za-z_]\w*)\s*(?::[^=]*)?=(?!=)"),
           re.compile(r"""["']([A-Za-z_][\w-]*)["']\s*:""")],
    # (a shell variable assignment is no definition: it is as often a read of an environment variable or a field)
    "sh": [re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\)")],
    "toml": [re.compile(r"""^\s*id\s*=\s*["']([^"']+)["']""")],
}
# The file kinds the rule reads (tools/dangling_families.tsv): suffix -> definition family, and the quoted formats.
_DANGLING_KINDS = [ln.split("\t") for ln in
                   (Path(__file__).resolve().parent / "dangling_families.tsv").read_text(encoding="utf-8").splitlines()
                   if ln.strip() and not ln.startswith("#")]
DANGLING_FAMILY = {k[0]: k[1] for k in _DANGLING_KINDS if k[1] != "-"}
# A Rust item the change deletes: its definition line (not a doc comment that mentions `fn x`).
DANGLING_RS_ITEM = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:open|closed|uninterp|spec|proof|exec|const|unsafe|async|"
                              r"broadcast|default)\s+)*(?:fn|struct|enum|const|static|type|trait|union|mod)\s+"
                              r"([A-Za-z_]\w*)")
# Recorded tables a tool regenerates (never edited by hand): a row of a deleted test leaves at the next refresh.
DANGLING_GENERATED = {"ci/main_test_costs.tsv", "ci/bar_test_costs.tsv", "coral/tools/control_shards.tsv"}
# Only a reference that can break a build or a test refuses. Never one of these:
#   - prose: a doc (.md) or a text record (.txt: notes, records, goldens the regenerators rewrite), or a comment line;
#   - a test's or fixture's data: a Python test file or harness, or a file under fixtures/ or testdata/ (a path or a
#     Rust name it spells builds a scratch tree as often as it reads the real one);
#   - a verus-lint rule file (config/lint-rules/): a stale entry there judges nothing and fails nothing; rule 15 (rule-refs)
#     refuses the references in it that matter.
DANGLING_PROSE_EXTS = {".md", ".txt"}
# Formats whose values are quoted: a path refuses only as a whole quoted string (`file = "x/y.rs"`,
# `include_str!("../x.txt")`), never inside a quoted sentence (a spec's "reason").
DANGLING_QUOTED_EXTS = {k[0] for k in _DANGLING_KINDS if k[2] == "yes"}


# Protected: no residue sweep or dangling-deletion rule flags, deletes or strips these. The kernel
# verifiers tree (the SentryWard PTX pipeline, its certificates, schemas and evidence) is never judged as a referrer,
# and the kernel discharge interfaces (the generic KernelDischarge and the planned SentryWardDischarge and
# TensorLeanDischarge) are never judged as a deleted name nor on a line that names one.
DANGLING_PROTECTED_PATHS = ("coral/tools/offline/kernel-verifiers/",)
DANGLING_PROTECTED_NAMES = re.compile(r"\b(?:KernelDischarge|SentryWardDischarge|TensorLeanDischarge)\b")


def _protected(rel: str, line: str = "") -> bool:
    return rel.startswith(DANGLING_PROTECTED_PATHS) or bool(DANGLING_PROTECTED_NAMES.search(line))


def _dangling_exempt(rel: str) -> bool:
    return Path(rel).suffix in DANGLING_PROSE_EXTS or _protected(rel) or \
        rel.startswith(("config/lint-rules/", "coral/config/lint-rules/"))


def _says_the_past(tree: _Tree, rel: str, lineno: int, line: str) -> bool:
    """Whether this line says where a file was: a record, what a manifest says of its build, or a constant for older commits."""
    return bool(RUN_RECORDS.match(rel)) or rel.endswith(".manifest") and line.startswith("provenance ") or rel.endswith(".py") and lineno in _earlier_lines(tree.text(rel))


def _is_test_data(rel: str) -> bool:
    name, parts = Path(rel).name, Path(rel).parts
    return (name.endswith(".py") and (name.startswith("test_") or name.endswith(("_test.py", "_tests.py",
                                                                                   "_harness.py"))))\
        or "fixtures" in parts or "testdata" in parts


def _is_comment(line: str) -> bool:
    t = line.lstrip()
    return t.startswith(("//", "/*", "*", "<!--", "--")) or t == "#" or t.startswith(("# ", "#!", "##"))
PATH_TOKEN = re.compile(r"[\w.-]+(?:/[\w.-]+)+")


def _name_like(n: str) -> bool:
    """A name tooling reads (`view_census_is_current`, `MLA_DECODE`, `M-lower-x`), not a word (`main`, `rows`)."""
    return len(n) >= 6 and not n.startswith("__") and bool(re.search(r"[A-Za-z]", n)) and \
        bool(re.search(r"[_-]|[a-z][A-Z]", n))


_WORD = re.compile(r"\w+", re.A)
_WORDS = re.compile(r"\w+(?:-\w+)*", re.A)


class _Tree:
    """The head side: the working tree (head None: tracked files as on disk) or a commit."""

    def __init__(self, root: Path, head: str | None):
        self.root, self.head = root, head
        if head is None:
            out = _git_out(root, "ls-files", "-z")
            self.files = {p for p in out.split("\0") if p and (root / p).is_file()}
        else:
            out = _git_out(root, "ls-tree", "-r", "-z", "--name-only", head)
            self.files = {p for p in out.split("\0") if p}
        self.dirs: set[str] = set()
        for p in self.files:
            d = os.path.dirname(p)
            while d and d not in self.dirs:
                self.dirs.add(d)
                d = os.path.dirname(d)
        self._text: dict[str, str] = {}

    def text(self, rel: str) -> str:
        if rel not in self._text:
            if self.head is None:
                try:
                    self._text[rel] = (self.root / rel).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    self._text[rel] = ""
            else:
                r = subprocess.run(["git", "-C", str(self.root), "show", f"{self.head}:{rel}"], capture_output=True)
                self._text[rel] = r.stdout.decode("utf-8", errors="replace") if r.returncode == 0 else ""
        return self._text[rel]

    def grep(self, needles: set[str], pathspecs: list[str], word: bool = False) -> list[tuple[str, int, str]]:
        """(path, line number, line) of each tracked text line holding one of `needles` (fixed strings)."""
        if not needles:
            return []
        if self.head is None:
            words = {n for n in needles if word and _WORDS.fullmatch(n)}
            rest = needles - words
            return self._grep_words(words, pathspecs) + (self._grep_files(rest, pathspecs, word) if rest else [])
        args = ["git", "-C", str(self.root), "grep", "-n", "-I", "-z", "--no-color", "-F", "-f", "-"]
        args += ["-w"] if word else []
        args += [self.head] if self.head else []
        r = subprocess.run(args + ["--", *pathspecs], input=("\n".join(sorted(needles)) + "\n").encode(), capture_output=True)
        if r.returncode not in (0, 1):
            raise RuntimeError(r.stderr.decode(errors="replace").strip())
        hits = []
        for raw in r.stdout.decode("utf-8", errors="replace").splitlines():
            parts = raw.split("\0", 2)
            if len(parts) != 3:
                continue
            path = parts[0][len(self.head) + 1:] if self.head and parts[0].startswith(self.head + ":") else parts[0]
            hits.append((path, int(parts[1]), parts[2]))
        return hits


    def _regular(self, pathspecs: list[str]) -> list[str]:
        """The tracked regular files under `pathspecs`: a link (AGENTS.md) or a submodule is not read, as by git grep."""
        out = _git_out(self.root, "ls-files", "-s", "-z", "--", *pathspecs)
        return [e.split("\t", 1)[1] for e in out.split("\0") if e.startswith("100")]

    def _grep_words(self, names: set[str], pathspecs: list[str]) -> list[tuple[str, int, str]]:
        """The lines holding one of `names` (words joined by `-`) as whole words, as `grep -w` reads one: each line's own
        words and runs of words are looked up, so the time does not grow with the number of names."""
        if not names:
            return []
        first = {n.split("-", 1)[0] for n in names}
        hits = []
        for rel in self._regular(pathspecs):
            text = self.text(rel)
            if "\0" in text or first.isdisjoint(_WORD.findall(text)):
                continue
            for lineno, line in enumerate(text.split("\n"), 1):
                for run in _WORDS.findall(line):
                    seg = run.split("-")
                    if any(seg[a] in first and "-".join(seg[a:b]) in names
                           for a in range(len(seg)) for b in range(a + 1, len(seg) + 1)):
                        hits.append((rel, lineno, line))
                        break
        return hits

    def _grep_files(self, needles: set[str], pathspecs: list[str], word: bool) -> list[tuple[str, int, str]]:
        """grep over the working tree with GNU grep, which reads a line once for all the needles; `git grep` searches it
        for each (a change deleting 4,200 files gives thousands of needles and takes over 10 minutes so)."""
        files = "".join(f"{f}\0" for f in self._regular(pathspecs)).encode()
        with tempfile.NamedTemporaryFile("w", suffix=".needles") as f:
            f.write("\n".join(sorted(needles)) + "\n")
            f.flush()
            r = subprocess.run(["xargs", "-0", "-r", "grep", "-n", "-I", "-H", "-Z", "-s", "--color=never", "-F",
                                *(["-w"] if word else []), "-f", f.name, "--"], input=files, capture_output=True, cwd=self.root,
                               env={**os.environ, "LC_ALL": "C"})
        # xargs exits 123 when a grep matched nothing or read a file the working tree no longer has (-s: no message); any
        # other failure of grep writes one.
        if r.returncode not in (0, 123) or r.stderr:
            raise RuntimeError(r.stderr.decode(errors="replace").strip() or f"grep: exit {r.returncode}")
        hits = []
        for raw in r.stdout.decode("utf-8", errors="replace").split("\n"):
            path, sep, rest = raw.partition("\0")
            lineno, colon, text = rest.partition(":")
            if sep and colon:
                hits.append((path, int(lineno), text))
        return hits


def _git_out(root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout.decode("utf-8", errors="replace")


def _resolve(referrer: str, token: str) -> list[str]:
    """The repository paths `token`, written in file `referrer`, can name: beside the referrer (a bare name only
    there), else against each of its ancestor directories, the repository root and coral/."""
    tok = token[2:] if token.startswith("./") else token
    here = Path(referrer).parent
    bases = [here] if "/" not in tok else [here, *here.parents, Path("coral")]
    out = []
    for b in bases:
        p = os.path.normpath(str(b / tok))
        if not p.startswith("..") and p not in out:
            out.append(p)
    return out


def deleted_file_hits(tree: _Tree, gone: Collection[str]) -> dict[tuple[str, str], list[int]]:
    """(deleted path, referrer) -> the lines of tracked text at `tree` naming one of `gone`, repository paths of files
    (or directories) the tree no longer has: the first finding of dangling_deletions(). The lander's train calls it
    too, on a merged tree, for the files that any side deleted."""
    by_base: dict[str, list[str]] = {}
    needles: set[str] = set()
    for g in gone:
        by_base.setdefault(Path(g).name, []).append(g)
        # The text searched for: a distinctive file name alone (a reference beside the file may spell only it); a short
        # one (`mod.rs`) or a directory (`src`) with its parent, or the search would return every line of the tree.
        name = Path(g).name
        needles.add(name if "." in name and len(name) >= 10 else "/".join(Path(g).parts[-2:]))
    file_hits: dict[tuple[str, str], list[int]] = {}  # (deleted path, referrer) -> line numbers
    for rel, lineno, line in tree.grep(needles, ["."]):
        if _dangling_exempt(rel) or _is_test_data(rel) or _is_comment(line) or _protected(rel, line):
            continue
        quoted = Path(rel).suffix in DANGLING_QUOTED_EXTS
        for name in [n for n in by_base if n in line]:
            for m in re.finditer(rf"(?<![\w./-])((?:[\w.-]+/)*{re.escape(name)})/?(?![\w-]|\.[A-Za-z0-9]|/[\w.])",
                                 line):
                if "/" not in m.group(1) and "." not in name:
                    continue  # a bare word (`mla` in `ops::mla::Mla`) is no path; a directory is named with a `/`
                # A whole value: the quoted string itself, or (in an unquoted format: a manifest, a table, a script)
                # a field set off by blanks or quotes; a path inside a sentence reads as prose.
                before, after = line[:m.start()], line[m.end():]
                if quoted:
                    if not (before[-1:] in "\"'" and before[-1:] and after[:1] == before[-1:]):
                        continue
                elif not ((not before or before[-1] in " \t\"'=([,") and (not after or after[0] in " \t\"'),]:")):
                    continue
                cands = _resolve(rel, m.group(1))
                hit = next((c for c in cands if c in gone), None)
                if hit is None or any(c in tree.files or c in tree.dirs for c in cands):
                    continue
                if _says_the_past(tree, rel, lineno, line):
                    continue
                lines = file_hits.setdefault((hit, rel), [])
                if lineno not in lines:
                    lines.append(lineno)
    return file_hits


def dangling_deletions(root: Path, base: str, head: str | None = None) -> list[str]:
    """Findings for what the change from merge-base(base, head) to head (None: the working tree) deletes and tracked
    text at head still names:
      - a deleted or moved file (or a directory left with no file) that a path in any tracked text file resolves to
        (beside the file, against its ancestors, the repository root or coral/), when no head file matches the path;
      - a name the change's removed lines define (a Rust item, unless a planted control's own file still plants it; a
        Python def, class, top-level assignment or dict key, a shell function, a TOML `id`), name-shaped (6+ characters with `_`, `-` or camelCase), of which
        no definition of that family is left at head, and that a .toml, .tsv, .py, .yml, .yaml or .sh file still
        names outside a full-line comment, unless the same line names a head file that holds it."""
    mb = _git_out(root, "merge-base", base, head or "HEAD").strip()
    span = [mb] + ([head] if head else [])
    tree = _Tree(root, head)
    errs: list[str] = []

    # Files and directories the change deletes or moves (old path -> new path or None).
    gone: dict[str, str | None] = {}
    fields = _git_out(root, "diff", "--name-status", "-z", "-M", "--no-color", *span).split("\0")
    i = 0
    while i < len(fields) - 1:
        st = fields[i]
        if st.startswith("R") or st.startswith("C"):
            old, new = fields[i + 1], fields[i + 2]
            i += 3
            if st.startswith("R") and old not in tree.files:
                gone[old] = new
        else:
            if st.startswith("D") and fields[i + 1] not in tree.files:
                gone[fields[i + 1]] = None
            i += 2
    for d in sorted({str(a) for p in gone for a in Path(p).parents if str(a) != "."} - tree.dirs):
        gone[d] = None
    file_hits = deleted_file_hits(tree, gone)
    by_file: dict[str, list[str]] = {}
    for (hit, rel), lines in sorted(file_hits.items()):
        by_file.setdefault(hit, []).append(f"{rel}:{','.join(map(str, lines))}")
    for hit, refs in by_file.items():
        more = f" and {len(refs) - 5} more files" if len(refs) > 5 else ""
        fix = f"it moved to {gone[hit]}: name the new path" if gone[hit] else \
            "keep or move the file if a reference is live, else delete the references with it"
        errs.append(f"dangling-deletion: deleted file {hit} is still named by {', '.join(refs[:5])}{more} ({fix})")

    # Names whose definitions the change deletes.
    removed: dict[str, dict[str, str]] = {}  # name -> family -> a file it was removed from
    edited: dict[str, set[str]] = {}  # name -> every file the change removed a definition of it from
    path, new, header, rows = None, "", False, set()
    for ln in _git_out(root, "diff", "-U0", "--no-color", "--no-ext-diff", "-M", *span).splitlines():
        if ln.startswith("diff --git "):
            path, new, header = None, "", True
        elif header:  # the file's header lines, up to its first hunk: `--- a/<old path>` names the old side
            if ln.startswith("--- a/"):
                path = ln[6:]
            elif ln.startswith("+++ b/"):
                new = ln[6:]
            header = not ln.startswith("@@")
        elif ln.startswith("-") and path:
            fam = DANGLING_FAMILY.get(Path(path).suffix)
            for rx in [DANGLING_RS_ITEM] if fam == "rs" else DANGLING_DEFS.get(fam, []):
                for m in rx.finditer(ln[1:]):
                    if _name_like(m.group(1)):
                        removed.setdefault(m.group(1), {}).setdefault(fam, path)
                        edited.setdefault(m.group(1), set()).add(path)
        elif ln.startswith("+") and new.endswith(".tsv"):
            rows.add(ln[1:].partition("\t")[0])
    # A row key the change adds to a table: a Python name (a map's key) it also takes out was moved there as data, not
    # deleted (affected.py's exempt crates to unverified_crates.tsv). Not a Rust name: a cost table's row keeps no item.
    removed = {n: kept for n, fams in removed.items()
               if (kept := {f: p for f, p in fams.items() if f != "py" or n not in rows})}
    if not removed:
        return errs
    left: set[tuple[str, str]] = set()
    for rel, _, line in tree.grep(set(removed), [f"*{x}" for x in DANGLING_FAMILY], word=True):
        fam = DANGLING_FAMILY.get(Path(rel).suffix)
        for rx in DANGLING_DEFS.get(fam, []):
            for m in rx.finditer(line):
                left.add((m.group(1), fam))
    # A planted control kept outside the source: its own file holds the function that it plants.
    for rel, _, line in tree.grep(set(removed), ["*.toml"], word=True):
        if Path(rel).parent.as_posix().endswith(("config/planted-faults", "tests/external/planted-faults")):
            left.update((m.group(1), "rs") for m in DANGLING_DEFS["rs"][0].finditer(line))
    # A module's own file at head keeps its name defined, however the module is declared (coral-clean-boot-tests'
    # build.rs declares each of its files; no `mod` line names them): `<name>` or `<name>/mod` in the Rust family.
    for rel in tree.files:
        q = Path(rel)
        if DANGLING_FAMILY.get(q.suffix) == "rs":
            name = q.parent.name if q.stem == "mod" else q.stem
            if name in removed:
                left.add((name, "rs"))
    lost = {n: next(f for f in fams if (n, f) not in left) for n, fams in removed.items()
            if any((n, f) not in left for f in fams)}
    name_hits: dict[tuple[str, str], list[int]] = {}  # (referrer, name) -> line numbers
    for rel, lineno, line in tree.grep(set(lost), [f"*{e}" for e in DANGLING_NAME_EXTS], word=True):
        if line.lstrip().startswith("#") or rel in DANGLING_GENERATED or _dangling_exempt(rel) or \
                _protected(rel, line):
            continue
        own = DANGLING_FAMILY.get(Path(rel).suffix)
        words = set(re.findall(r"[\w-]+", line))
        words |= {w for t in list(words) for w in t.split("-")} | {w for t in list(words) for w in t.split("_")}
        for n in sorted(words & lost.keys() | {n for n in lost if "-" in n and n in line}):
            fam = lost[n]
            if (n, own) in left or rel in edited[n] or (fam == "rs" and _is_test_data(rel)):
                continue  # its own family's live `n` (a local `page_stride`), or a file the change already edits there
            word = rf"(?<![\w/-]){re.escape(n)}(?![\w-])"
            if fam == "rs":
                # Tooling names a Rust item by its path (`view_census_tests::view_census_is_current`, a mutant's
                # `mla_tests::...` filter, a rule's `arg_layout::gdn_window`); a bare word is some other `out_tok`.
                word = rf"(?:::{word}|{word}::)"
            elif not any(Path(f).name in tree.text(rel) for f in edited[n]):
                # A Python, shell or TOML name (a key, a variable) is this one only where the file names a file it
                # was defined in (a test that runs a script which reads lease_kit.py's MLA_DECODE); elsewhere a
                # `HEAD_SHA` or `test_a` is another of the same spelling.
                continue
            # In Python, shell and TOML a name is read by name as a quoted word of its own (`r["MLA_DECODE"]`,
            # `"crate=module::test"`), not in prose, a docstring or a command line's environment.
            if not re.search(rf"""["'][^"'\s]*{word}[^"'\s]*["']""" if own else word, line):
                continue
            # A Python or shell file reads a key it no longer gets by subscript or .get (`r["MLA_DECODE"]`); a quoted
            # name elsewhere is a message, a field it prints or a test that the name is gone (`hasattr(m, "x")`).
            if fam != "rs" and own in ("py", "sh") and not re.search(rf"""(?:\[|get\()\s*["']{word}["']""", line):
                continue
            held = any(c in tree.files and re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", tree.text(c))
                       for tok in PATH_TOKEN.findall(line) for c in _resolve(rel, tok))
            if not held:
                name_hits.setdefault((rel, n), []).append(lineno)
    for (rel, n), lines in sorted(name_hits.items()):
        fam = lost[n]
        errs.append(f"dangling-deletion: {rel}:{','.join(map(str, lines))} names `{n}`, whose last {fam} definition "
                    f"this change deletes (from {removed[n][fam]}); delete or update the reference")
    return errs


def check_dangling_deletions(ws: Path, base: str | None, head: str | None = None) -> list[str]:
    if not base:
        return []
    try:
        root = Path(_git_out(ws, "rev-parse", "--show-toplevel").strip())
        return dangling_deletions(root, base, head)
    except RuntimeError as e:  # fail closed: a change that cannot be judged is a finding
        return [f"dangling-deletion: cannot judge the change against {base}: {e}"]


# --- 39. named-paths ----------------------------------------------------------------------------------------------
# A path that a tracked text writes from the top of the repository or of coral/ exists. It says what is right, so it needs no list of what is gone.
# What a past run read or wrote, and what one said: it names the places of that day.
RUN_RECORDS = re.compile(r"coral/release/(?:witness-runs|recorded-runs|replays/[^/]+/(?:judged|compared))/|coral/release/hardware-witnesses\.toml\Z|.*\.log\Z")
NAMED_RECORDS = re.compile(RUN_RECORDS.pattern + r"|coral/std/kernels/[^/]+/(?:kernels|images)/.*\.(?:hip|cu|cuh)\Z")  # a kernel's source: the manifests pin its bytes, so its comments say what was built
# The tests of the tools: the paths in them build scratch trees. A path there that reads the real tree fails when the test runs, and ci/named_paths.py selects it.
NAMED_SCRATCH = re.compile(r"(?:coral/tools|ci|tools)/(?:.*/)?(?:tests?_[^/]*|[^/]*_(?:tests?|harness)\.[a-z]+|tests\.[a-z]+|(?:tests|[a-z_]+_tests)/.*)\Z|(?:.*/)?(?:fixtures|testdata)/")
# A constant of a program that reads earlier commits says where they have a file.
NAMED_EARLIER = re.compile(r"(?:EARLIER|MOVED)(?=_|\W|\Z)")
NAMED_HOLE = "*<{$([\\?%|…"  # a path that one of these cuts short is the beginning of a name


def _earlier_lines(text: str) -> set[int]:
    """The lines of a Python file that bind a constant named NAMED_EARLIER."""
    if not re.search(rf"^{NAMED_EARLIER.pattern}", text, re.M):
        return set()
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError):
        return set()
    return {n for s in body if isinstance(s, (ast.Assign, ast.AnnAssign)) for t in (s.targets if isinstance(s, ast.Assign) else [s.target])
            if isinstance(t, ast.Name) and NAMED_EARLIER.match(t.id) for n in range(s.lineno, s.end_lineno + 1)}


class _Places:
    """The files and folders of a tree, and whether a written path is one of them."""

    def __init__(self, files: Collection[str]):
        self.all = set(files)
        for f in files:
            while (f := os.path.dirname(f)) and f not in self.all:
                self.all.add(f)
        self.sorted = sorted(self.all)
        self.names = {os.path.basename(p) for p in self.all}
        # What stands in a crate, as another crate's text names it: a file from the crate's folder, and a module without the src/ before it.
        self.in_crates = {p[len(c) + 1:] for c in {os.path.dirname(f) for f in files if f.endswith("/Cargo.toml")} for p in self.below(c)} | {p[m.end():] for p in self.all for m in re.finditer(r"/src/", p)}
        self.tops = {p for p in self.all if "/" not in p and p not in files} | {p[6:] for p in self.all if re.fullmatch(r"coral/[^/]+", p) and p not in files}

    def below(self, folder: str) -> list[str]:
        """Everything in `folder`: what sorts between `folder/` and `folder0`, the character after `/`."""
        return self.sorted[bisect.bisect_left(self.sorted, f"{folder}/"):bisect.bisect_left(self.sorted, f"{folder}0")]

    def begins(self, p: str) -> bool:
        i = bisect.bisect_left(self.sorted, p)
        return i < len(self.sorted) and self.sorted[i].startswith(p)

    def has(self, by: str, path: str, hole: bool) -> bool:
        """Whether `path`, written in file `by`, is a place from the top, from coral/ or from a folder above `by`. It may leave the ending out (`src/runs` of runs.rs)
        and be the beginning of a name, when a `hole` or a number cuts it (`config/layers/399`)."""
        if "/" not in path:
            return path in self.names
        if re.search(r"(?:^|/)(?:NAME|[A-Za-z])(?:\.\w+)?(?=/|$)", path):  # made up: tests/x.rs, tests/NAME.rs
            path, hole = re.split(r"(?:^|(?<=/))(?:NAME|[A-Za-z])(?:\.\w+)?(?=/|$)", path)[0], True
        hole = hole or path[-1] in "-_" or path.rsplit("/", 1)[1].isdigit()
        here, bases = os.path.dirname(by), ["", "coral"]
        while here:
            bases.append(here)
            here = os.path.dirname(here)
        for b in bases:
            p = os.path.normpath(os.path.join(b, path))
            if p in self.all or self.begins(p + ".") or hole and self.begins(p):
                return True
            crate, name = os.path.split(p)
            for q in (f"{crate}/tests/{name}", os.path.normpath(os.path.join(b, "tests", path))):  # a test by its crate and its name, and a file beside a crate's tests
                if q in self.all or self.begins(q + "."):
                    return True
        return path in self.in_crates or hole and path.startswith("tests/") and any(x.startswith(path) for x in self.in_crates)


def _verbatim(root: Path, places: _Places) -> set[str]:
    """The files that an UPSTREAM.toml calls a verbatim copy."""
    out: set[str] = set()
    for f in sorted(p for p in places.all if p.endswith("/UPSTREAM.toml")):
        try:
            out |= {posixpath.normpath(posixpath.join(posixpath.dirname(f), x["path"])) for x in _load_toml(root / f).get("file", []) if x.get("kind") == "verbatim" and "path" in x}
        except (tomllib.TOMLDecodeError, TypeError):
            continue  # check_third_party says so
    return out


def _joined(root: Path, places: _Places) -> list[tuple[str, int, str]]:
    """(file, line, path) of each path that a Python program joins from pieces (`"core/" + x`, `ROOT / "core" / "x"`, an f-string) where every piece from the top on is
    written there or in a constant of the file, and that nothing is. ci/named_paths.py reads the pieces; one that nobody can work out ends the path."""
    sys.path.insert(0, str(CORAL.parent / "ci"))
    import named_paths as pieces  # noqa: PLC0415  (llm-eq's alone; this rule is asked nowhere else)
    tops = "|".join(re.escape(t) for t in sorted(places.tops))
    # What a file has to hold for one, so that few are read whole: a piece that is a top alone or goes on behind a joint, a brace or an escape.
    piece = re.compile(rf"""["'](?:\./)?(?:coral/)?(?:{tops})/?["']|["'](?:\./)?(?:{tops})/[^"'\s]*["']\s*[/+%]|["'](?:{tops})/[^"'\n]*(?:\{{|\\[xuN0-7])|\}}/?(?:coral/)?(?:{tops})/""")
    out, cache = [], CleanCache(root, "joined-paths", [Path(pieces.__file__).read_bytes(), tops.encode()])  # a file that joins no path at all: that is in its text alone
    for by in sorted(p for p in places.all if p.endswith(".py")):
        if NAMED_SCRATCH.match(by) or _protected(by) or by.startswith("sea_lion/") or cache.clean(by) or not (root / by).is_file():
            continue
        text = (root / by).read_text(encoding="utf-8", errors="replace")
        said = {(p.rstrip("./"), n) for p, alone, n in pieces.named(text) if alone} if piece.search(text) else set()
        said = {(p, n) for p, n in said if not any(n == m and q.startswith(f"{p}/") for q, m in said)}  # of a path and its beginnings the whole one
        said = {(p, n) for p, n in said if "/" in p and p.split("/")[0] in places.tops | {"coral"} and p not in text and not re.fullmatch(r"coral/(?:[\w-]+|[\w-]+/\d+)", p)}
        if not said:
            cache.mark(by)
            continue
        lines, earlier = text.split("\n"), _earlier_lines(text)
        out += [(by, n, p) for p, n in said if n not in earlier and not re.search(rf"\b{NAMED_EARLIER.pattern}", lines[n - 1]) and not places.has(by, p, False)]
    cache.save()
    return out


def named_paths(root: Path) -> list[tuple[str, int, str]]:
    """(file, line, path) of each path that a tracked text of the work tree at `root` writes from the top, and that no tracked file or folder is."""
    links = {e.split("\t", 1)[1]: os.readlink(root / e.split("\t", 1)[1]) for e in _git_out(root, "ls-files", "-s", "-z").split("\0") if e.startswith("120000 ") and (root / e.split("\t", 1)[1]).is_symlink()}
    places = _Places(set(_git_out(root, "ls-files", "-z").split("\0")) - set(_git_out(root, "ls-files", "-d", "-z").split("\0")) - {""})
    tops = "|".join(re.escape(t) for t in sorted(places.tops))
    path = rf"(?:(?<![\w./$}}>~@:*)|+-])(?:\./)?|\$\{{?\w+\}}?/)(?:{tops}|\.?[\w-]+\.d)/[\w.@+-]+(?:/[\w.@+-]+)*/?.?.?" "|" r"""(?<=["'`])\.?[\w-]{3,}\.d(?=/?["'`])"""
    r = subprocess.run(["git", "-C", str(root), "grep", "-n", "-I", "-o", "-z", "-P", "-e", path], capture_output=True)
    if r.returncode not in (0, 1):
        raise RuntimeError(r.stderr.decode(errors="replace").strip())
    found, texts, stands = [], {}, {}
    for raw in r.stdout.decode("utf-8", errors="replace").split("\n"):
        if raw.count("\0") < 2:
            continue
        by, n, said = raw.split("\0", 2)
        if NAMED_RECORDS.match(by) or NAMED_SCRATCH.match(by) or _protected(by):
            continue
        m = re.match(r"(?:\./|\$\{?\w+\}?/)?((?:[\w.@+-]+/)*[\w.@+-]*)(.?)", said)
        what, after = m[1], m[2]
        hole = after in NAMED_HOLE and after != "" or said[m.end(1):].startswith(")\\")
        if after in tuple("*+?") or what.endswith("+"):  # the `.+` and `.*` of a pattern
            what, hole = what.rstrip("+."), True
        first = re.split(r"/\.[+*](?=/|\Z)", what)[0]  # `coral/.+/Cargo.toml`
        what, hole = first.rstrip("./"), hole or first != what
        if re.fullmatch(r"coral/(?:[\w-]+|[\w-]+/\d+)", what) or by.startswith("sea_lion/") and not what.startswith("coral/"):
            continue  # the name of an operator or a version (`coral/matmul`, `coral/launch/1`); sea_lion's own folders
        key = os.path.dirname(by), what, hole
        if key not in stands:
            stands[key] = places.has(by, what, hole)
        if stands[key] or "/" not in what and not by.endswith((".toml", ".py", ".sh", ".yml", ".yaml", ".md")):
            continue  # there `a.d` is a field
        if by not in texts:
            text = (root / by).read_text(encoding="utf-8", errors="replace")
            texts[by] = text.split("\n"), _earlier_lines(text) if by.endswith(".py") else set()
        lines, earlier = texts[by]
        line = lines[int(n) - 1]
        if int(n) in earlier or re.match(r"\s*#\s*include\b", line) or by.endswith(".manifest") and line.startswith("provenance "):
            continue
        found.append((by, int(n), what))
    found += _joined(root, places)
    upstream = _verbatim(root, places) if found else set()
    found = [x for x in found if x[0] not in upstream]
    ask = sorted({x for _, _, p in found for x in (p, f"coral/{p}", f"{p}/", f"coral/{p}/")})
    made = {x.rstrip("/") for x in subprocess.run(["git", "-C", str(root), "check-ignore", "--no-index", "--stdin"], input="\n".join(ask).encode(), capture_output=True).stdout.decode().splitlines()}
    out = {x for x in found if x[2] not in made and f"coral/{x[2]}" not in made}  # what a build makes (coral/target)
    for by, to in links.items():
        at = posixpath.normpath(posixpath.join(posixpath.dirname(by), to))
        if not at.startswith("..") and at not in places.all and not _protected(by):
            out.add((by, 0, at))
    return sorted(out)


NAMED_AS_WRITTEN = r"(?<![\w.-])%s(?![\w-])"


def _text_at(root: Path, rev: str, file: str) -> str:
    """The text of `file` at `rev`, empty where it has none."""
    return _git_out(root, "show", f"{rev}:{file}") if _git_out(root, "ls-tree", "--name-only", rev, "--", file) else ""


def check_named_paths(ws: Path, base: str | None) -> list[str]:
    """Rule 39. No path is excused. Before a merge (CORAL_LINT_NEW_FINDINGS_ONLY), what the merge base says too is main's."""
    top = subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode or Path(top.stdout.strip()).resolve() == ws.resolve():
        return []  # a scratch tree, or the release repository, whose texts llm-eq has judged
    root = Path(top.stdout.strip())
    try:
        new = named_paths(root)
        if new and base and os.environ.get("CORAL_LINT_NEW_FINDINGS_ONLY") == "1":  # lint_basediff.py's archive holds no repository
            mb = _git_out(root, "merge-base", base, "HEAD").strip()
            before = _Places(set(_git_out(root, "ls-tree", "-r", "-z", "--name-only", mb).split("\0")) - {""})
            mains = {(f, p) for f, _, p in new if f in before.all and not before.has(f, p, False)
                     and re.search(NAMED_AS_WRITTEN % re.escape(p), _text_at(root, mb, f))}
            for f, p in sorted(mains):
                print(f"note[named-paths]: {f} names `{p}` on the merge base too: main's, not judged here", file=sys.stderr)
            new = [x for x in new if (x[0], x[2]) not in mains]
        return [f"named-paths: {f}{f':{n}' if n else ' (a link)'}: `{p}` is no file and no folder" for f, n, p in new]
    except RuntimeError as e:  # fail closed
        return [f"named-paths: cannot judge the tree: {e}"]


# no-exceptions: the structural rules, which take no exception (rule 20). Each pins its include and exclude, or what
# names its crates and what they may hold (None: the key is absent); level is always deny.
STRUCTURAL_RULES: dict[str, dict[str, list[str] | None]] = {
    "engines-no-proof": {"include": ["engines/**", "cli/**", "server/**"], "exclude": ["server/frontends/**", "server/scheduling-policy/**", "engines/shared/**", "engines/*/*-session/**"]},
    "model-pins-no-code": {"include": ["engines/deepseek4/h100-pins/**", "engines/qwen36/h100-fp8-pins/**"], "exclude": None},
    "engines-size": {"include": ["engines/**", "cli/**"], "exclude": ["engines/shared/**", "engines/*/*-session/**"]},
    "layer-purity": {"include": ["core/**", "runtime/**", "std/memory/**", "std/kernels/manifest/**", "support/**", "plan/**", "graph/**", "std/drivers/**", "tests/simulated-driver/**", "server/**", "cli/**", "std/backends/gpu/tests/image_manifests/**"], "exclude": ["server/frontends/openai/src/render/chat.*", "server/frontends/openai/src/render/errors.*"]},
    "models-data-only": {"include": ["std/drafters/**", "std/models/**", "std/planners/**"], "exclude": None},
    "no-blas-vendor-words": {"include": ["core/**", "runtime/submission/**", "std/kernels/manifest/**", "support/**", "graph/ir/**", "plan/ir/**", "tests/simulated-driver/**", "std/backends/gpu/tests/image_manifests/**"], "exclude": ["support/sha256/**", "support/real-axioms/**"]},
    "driver-names-no-vendor": {"include": ["std/drivers/ffi/**"], "exclude": None},
    "cuda-driver-names-no-other": {"include": ["std/drivers/cuda/**"], "exclude": None},
    "hip-driver-names-no-other": {"include": ["std/drivers/hip/**"], "exclude": None},
    "no-decoding-vocab": {"include": ["core/**", "runtime/**", "std/memory/**", "std/kernels/manifest/**", "support/**", "plan/**", "graph/**", "std/drivers/**", "tests/simulated-driver/**", "server/frontends/traits/**"], "exclude": None},
    "no-prefix-cache-vocab": {
        "include": ["core/**", "runtime/**", "std/memory/**", "std/kernels/manifest/**", "support/**", "plan/**", "graph/**", "std/drivers/**", "tests/simulated-driver/**", "server/frontends/traits/**"],
        "exclude": [*(f"runtime/execution/src/session/control{f}.*" for f in ("", "/full", "/prefix_cache")), "runtime/execution/src/session/control/prefix_cache/**", *(f"runtime/session/src/execution_state/{f}.*" for f in (
            "copies_filled", "copies_held", "copies_restored", "copies_restored/submitted", "decides", "marks", "checked_execution/host_offload", "checked_execution/host_offload/submit_offload", "checked_execution/marks", "proved/copies_kept", "proved/out_there", "proved/pages_came",
            "proved/passed", "restore_has_no_users", "steps/propose"))],
    },
    "permanent-names": {"include": None, "exclude": None},
    "public-surface-hidden": {"include": ["core/**", "runtime/**", "support/**", "plan/**", "graph/**", "std/**", "tests/simulated-backend/**", "tests/simulated-driver/**", "tests/block-diffusion-plugins/**", "server/**", "engines/**", "cli/**"], "exclude": None},
    "public-surface-plain": {"include": ["core/**", "runtime/**", "support/**", "plan/**", "graph/**", "std/**", "tests/simulated-backend/**", "tests/simulated-driver/**", "tests/block-diffusion-plugins/**", "server/**", "engines/**", "cli/**"], "exclude": [rust_items.FACADE_LIB]},
    "unread-mod": {"include": None, "exclude": None},
    "wire-data-only": {
        "crates": ["runtime/requests", "runtime/requests/**", "server/frontends/traits", "server/frontends/traits/**", "plan/schema", "plan/schema/**"], "include": None, "exclude": None,
        "derives": ["Clone", "Copy", "Debug", "Default", "Eq", "Hash", "Ord", "PartialEq", "PartialOrd"],
        "types": ["std::boxed::Box", "std::collections::BTreeMap", "std::collections::BTreeSet", "std::option::Option",
                  "std::result::Result", "std::string::String", "std::vec::Vec"],
    },
}
EXCEPTION_KEYS = ("allow", "baseline", "pending", "alias_allow", "overridable", "exempt")
ZONE_CARVE_OUTS = {
    "std/<kind>": ["std/memory/pools"],
    "runtime": ["runtime/requests"],
    "plan": ["plan/ir", "plan/schema"],
    "engines": ["engines/shared", "engines/*/*-session", "engines/deepseek4/h100-pins", "engines/qwen36/h100-fp8-pins"],
}
# crate-features (rule 21): the only Cargo features a crate may declare, and the one that these crates may beside them, by their manifests.
FEATURE_OK = ("mutant",)
TEST_BUILD = ("unverified-test-build",)
FEATURE_OF = {**{f"{crate}/Cargo.toml": TEST_BUILD for crate in ("cli", "server/command")}, "tests/fake-driver/Cargo.toml": ("only-by-run-sh",)}
# Why that crate may have it: it compiles nothing in or out. So it turns nothing on (asked here), and the crate's sources name it once, where they refuse it without the flag of run.sh
# (tests/fake-driver/tests/which_run_here.rs).
BY_RUN_SH = "only-by-run-sh"
# What sets the cfg whose value names a planted control (.verus-mutants.toml, cfg_key; `coral_mutant_check` is another
# cfg), and the files cargo takes flags from: manifests, build scripts (`build.rs`, what
# stands under a `build/` directory, and what `package.build` names), configs.
CONTROL_SET = re.compile(r"""(?:--cfg[\s="',]+|rustc-cfg=)coral_mut\b""")
CONTROL_SET_FILES = re.compile(r"(^|/)(Cargo\.toml|build\.rs|build/.+\.rs|\.cargo/config(\.toml)?)$")


def check_no_exceptions(ws: Path) -> list[str]:
    errs: list[str] = []
    rules: dict[str, dict] = {}
    for f in sorted((ws / RULE_DIR).glob("*.toml")):
        for rid, r in ((tomllib.loads(f.read_text(encoding="utf-8")).get("ast") or {}).get("rules") or {}).items():
            rules[rid] = r
    for rid in STRUCTURAL_RULES:
        r = rules.get(rid)
        if r is None:
            errs.append(f"no-exceptions: structural rule `{rid}` is missing from {RULE_DIR}/")
            continue
        keys = [k for k in EXCEPTION_KEYS if k in r]
        keys += [f"forbid_identifiers.{k}" for k in ("alias_allow",) if k in (r.get("forbid_identifiers") or {})]
        if keys:
            errs.append(f"no-exceptions: structural rule `{rid}` has an exception list ({', '.join(keys)}); it takes none")
        if r.get("level") != "deny":
            errs.append(f"no-exceptions: structural rule `{rid}` has level {r.get('level')!r}; it is pinned to \"deny\"")
        for key, want in STRUCTURAL_RULES[rid].items():
            if r.get(key) != want:
                errs.append(f"no-exceptions: structural rule `{rid}` has {key} = {r.get(key)!r}; it is pinned to {want!r} "
                            "(tools/hygiene.py STRUCTURAL_RULES)")
    cfg = ws / "strata.toml"
    if cfg.is_file():
        for g in tomllib.loads(cfg.read_text(encoding="utf-8")).get("group") or []:
            name = g.get("name", "?")
            bad = [k for k in ("crates", "exclude") if k in g]
            if g.get("exclude_dirs", []) != ZONE_CARVE_OUTS.get(name, []):
                bad.append("exclude_dirs")
            if bad:
                errs.append(f"no-exceptions: strata.toml zone `{name}` has {', '.join(bad)}; a zone is its directory, "
                            "with no per-crate exception")
    return errs


# plugin-kinds (rule 24): where checked crates and plain ones meet. Between a layer of the one and a layer of the other these pairs alone stand (`/*`: each layer inside); each
# layer's list is its file in config/layers/, and nothing here names a layer for a new crate's sake.
CHECKED_ROOT = re.compile(r"engines/(?:shared|[^/*{}]+/[^/*{}]+-session)(?=/|\Z)")  # a root by its place: api_safety.py and claim_reach.py ask the same, and test_checked_roots.py holds them together
KIND_BORDER = (
    ("std/backends", "std/drivers"), ("std/backends", "std/drivers/*"), ("std/backends/gpu", "std/drivers/ffi"), ("std/backends/compiled", "std/drivers/ffi"),  # the devices on the vendors' calls; the last for its watch alone, which ends the process
    ("std/backends/compiled", "tests/driver-arguments"),  # for its tests alone: what their drivers ask of an execution's arguments (strata.toml denies it through normal dependencies)
    ("std/drivers", "support/sha256"), ("std/drivers/*", "support/sha256"),
    ("std/drivers", "std/drivers/ffi"), ("cli", "std/drivers/ffi"), ("std/drivers/ffi", "tests/control-evidence"),  # trusted, with what it decides before a vendor call checked; the last for its tests alone
    *((f"std/kernels/{card}-declarations", x) for card in ("h100", "mi210", "tpu") for x in (f"std/kernels/{card}", "plan/kernel-declarations")),  # what a card's kernels are said to do, trusted
    ("plan/kernel-declarations", "plan/schema"),  # what is declared, which it hands to a startup, proved
    ("runtime/plugin", "plan/schema"),  # the programs that a handle was opened with, as plain data
    ("std/lowerings", "plan/schema"),  # the plan that is lowered, as plain data
    ("plan/ir", "plan/schema"),  # the types of a compiled program, which it describes to Verus and does nothing else with: rule plan-schema-at-home holds it to one file
    ("plan/program-head", "plan/schema"),  # what a program takes and gives, as plain data, which the first lines of its text say
    *((f"std/kernels/{x}", "plan/contract-builders") for x in ("contract-parts", "h100", "h100-attention", "h100-entries", "h100-experts", "h100-experts-fp8", "h100-products", "h100-recurrent", "h100-rows", "mi210", "tpu")),  # a contract's text is plain, and each word that it calls is proved to say what it promises
    ("std/backends/gpu-init", "plan/schema"), ("std/backends/gpu", "plan/schema"),  # the rows of a card's tables, held by checked code against the opened manifests; the second for one type that Verus sees none of
    ("std/backends/compiled", "plan/schema"), ("std/backends/compiled-driver", "plan/schema"), ("std/backends/compiled-fit", "plan/schema"),  # what a program takes and gives, as plain data
    ("std/backends/compiled-texts", "plan/schema"),  # the same data, which its lemma says that the two sides share
    ("std/devices/h100", "plan/schema"), ("std/devices/mi210", "plan/schema"), ("std/devices/h100", "runtime/requests"), ("std/devices/mi210", "runtime/requests"),
    ("std/devices/tpu", "plan/schema"), ("std/devices/tpu-vendor", "plan/schema"),
    ("std/devices/tpu-vendor", "std/kernels/tpu"),  # for its tests alone: they ask the vendor's table for the programs of the served list
    ("std/devices", "plan/schema"), ("engines/shared/*", "plan/schema"), ("engines/*/*-session", "plan/schema"), ("runtime/root-session", "plan/schema"),  # Layer 1 is plain data
    ("std/devices", "runtime/requests"), ("engines/shared/*", "runtime/requests"), ("engines/*/*-session", "runtime/requests"), ("runtime/root-session", "runtime/requests"),
    ("server/worker", "runtime/executor"),
    ("server/devices/h100", "engines/shared/h100"), ("server/devices/mi210", "engines/shared/mi210"), ("server/devices/tpu", "engines/shared/tpu"), ("server/devices/tpu", "engines/shared/tpu-v6e"),  # what a card gives its applications calls the card's root
)


def roots_of_its_card(name: str, x: str, layers: set[str]) -> bool:
    """Whether the application's layer `name` may use the roots' layer `x`, with a session of its own or in its tests: the one way from a server to the checked session. By the names alone, so a new
    model or format of weights edits nothing here, and a new card only its pair in KIND_BORDER. An application may use the session beside it that has its own name, `<name>-session`; one that has none uses engines/shared/<card>, the root of 16-bit weights,
    when it names no format (`engines/<model>/<card>`). So no server gets another model's plugins by a line in its layer. A card is what KIND_BORDER lets use the
    roots as server/devices/<card>, so a folder of another name opens nothing: engines/<model>/defaults, or one called as the shared start, server/startup."""
    app = re.fullmatch(r"engines/[^/]+/([^/-]+)(-[^/]+)?", name)
    if not app or (f"server/devices/{app[1]}", f"engines/shared/{app[1]}") not in KIND_BORDER:
        return False
    own = f"{name}-session"
    return x == own or not app[2] and own not in layers and x == f"engines/shared/{app[1]}"


def check_plugin_kinds(ws: Path) -> list[str]:
    d = ws / "config/layers"
    if not d.is_dir():
        return []
    layers = [(f.relative_to(ws).as_posix(), layer) for f in sorted(d.glob("*.toml")) for layer in _load_toml(f).get("layer") or []]
    # Which crates are plain is said in one file, and verus-lint's rule crate-classes holds it against each manifest: a crate that no list there names is checked.
    said = _load_toml(ws / "config/lint-rules/crate-classes.toml")["ast"]["rules"]["crate-classes"]
    plain = {x for key in ("proposer", "trusted", "shell") for x in said[key]} - set(said["trusted_verified"])
    # Which layers hold checked crates, plain ones and macros. One without a crate is neither: nothing can use it or be used by it, and it is
    # judged when its first crate comes. One outside std/ may hold both (tests/, tools/): it counts as each.
    checked: dict[str, set[bool]] = {}
    macros: set[str] = set()
    for rel, p in walk_files(ws, {".toml"}):
        if rel.endswith("/Cargo.toml") and (pkg := _load_toml(p).get("package")):
            for name in layer_of([layer for _, layer in layers], rel.removesuffix("/Cargo.toml"), pkg.get("name", "")):
                checked.setdefault(name, set()).add(rel.removesuffix("/Cargo.toml") not in plain)
                lib = _load_toml(p).get("lib") or {}
                if True in (lib.get("proc-macro"), lib.get("proc_macro")):  # cargo takes both spellings
                    macros.add(name)
    meet = lambda pairs, name, x: any(_globs([a], name) and _globs([b], x) for a, b in pairs)  # noqa: E731
    errs: list[str] = []
    for rel, layer in layers:
        name, at = layer.get("name", "?"), str(layer.get("dir"))
        # By the folder too: a layer of std/ under another name is one all the same. So is plan/schema, plain data as runtime/requests is, and plan/kernel-declarations, which reads it.
        kind_of_std = any(x.startswith(("runtime/root-session", "std/", "tests/block-diffusion-plugins", "tests/simulated-backend", "tests/simulated-driver", "plan/schema", "plan/program-head", "plan/kernel-declarations", "runtime/requests", "engines/")) and (not x.startswith("engines/") or CHECKED_ROOT.match(x)) for x in (name, at))  # the session that the roots fill in is judged as they are
        if not kind_of_std and "report_unused" in layer:
            errs.append(f"plugin-kinds: {rel}: layer `{name}` sets report_unused; only the plugin-kind layers may")
        if not kind_of_std and not any(re.match(r"(engines|cli|server)(/|\Z)", x) for x in (name, at)):
            continue
        if any(re.match(r"engines(/|\Z)", x) for x in (name, at)) and not re.fullmatch(r"engines/[^/*{}]+/[^/*{}]+", at):
            errs.append(f"plugin-kinds: {rel}: layer `{name}` is `{at}`; under engines/ a layer is one application, `engines/<model>/<card>`, so that its card and roots are named")
        uses = layer.get("may_depend_on")
        if not isinstance(uses, list):
            errs.append(f"plugin-kinds: {rel}: layer `{name}` has no list `may_depend_on`: without one cargo-strata lets it use every layer")
            uses = []
        errs += [f"plugin-kinds: {rel}: layer `{name}` may use `{x}`, which is no layer's name" for x in uses if x not in {y.get("name") for _, y in layers}]
        # The layers inside this one's folder, but for those inside another of them.
        inside = {x["dir"] for _, x in layers if str(x.get("dir")).startswith(f"{at}/")}
        inside = sorted(x for x in inside if not any(x.startswith(f"{y}/") for y in inside))
        out = [k for k in ("crates", "exclude") if k in layer]
        if at != name or out or sorted(layer.get("exclude_dirs", [])) != inside:
            errs.append(f"plugin-kinds: {rel}: layer `{name}` holds its kind by directory (`dir = \"{name}\"`, no `crates`, no `exclude`, "
                        f"`exclude_dirs` {inside}, the layers inside it)")
        if kind_of_std and layer.get("report_unused") is not False:
            errs.append(f"plugin-kinds: {rel}: layer `{name}` needs `report_unused = false` (its list is a rule)")
        kind = checked.get(name, set())
        if len(kind) > 1:
            errs.append(f"plugin-kinds: {rel}: layer `{name}` holds checked crates and plain ones; each has a layer of its own")
        if name in macros and uses:
            errs.append(f"plugin-kinds: {rel}: layer `{name}` holds macros, which run in the compiler, and may use {sorted(uses)}; it uses nothing of ours")
        if kind == {True} and name in uses:
            errs.append(f"plugin-kinds: {rel}: layer `{name}` may use itself; no checked plugin uses another of its kind")
        words = {True: "checked", False: "plain"}
        errs += [f"plugin-kinds: {rel}: layer `{name}` ({words[k]}) may use `{x}` ({words[not k]}); between checked and plain crates only the pairs of KIND_BORDER stand, and an application with the roots of its card (tools/hygiene.py)"
                 for x in sorted(uses) for k in kind if len(kind) == 1 and (not k) in checked.get(x, ()) and not meet(KIND_BORDER, name, x) and not roots_of_its_card(name, x, {str(y.get('name')) for _, y in layers})]
    return errs


# Where a vendor's crates stand, `{}` its word, and who stands at the same places and is no vendor's.
VENDOR_HOMES = (re.compile(r"std/(?:backends|drivers)/([^/]+)"), re.compile(r"tests/(simulated-(?:backend|driver))"))
# `compiled` drives any device that runs compiled programs, by the trait of `compiled-driver`, its check of a program against a launch (`compiled-fit`), its map of ranges (`compiled-ranges`) and its one writer of records (`compiled-records`); `compiled-model`, `compiled-skeleton` and `compiled-texts` are what is proved of any such device and of its programs. `pjrt` binds an interface that is published for every vendor's plugin: whose plugin it opens, the vendor's backend says.
# A vendor's backend that is called after the interface that it drives, and its vendor: std/backends/pjrt opens libtpu.
VENDOR_OF = {"std/backends/pjrt": "tpu"}
NO_VENDOR = {"common", "compiled", "compiled-driver", "compiled-fit", "compiled-model", "compiled-ranges", "compiled-records", "compiled-skeleton", "compiled-texts", "ffi", "gpu", "gpu-init", "pjrt", "simulated-backend", "simulated-driver"}


def model_pins(ws: Path) -> set[str]:
    """The crates of what a server of one model opens, pinned: those that config/lint-rules/model-pins-no-code.toml names, one by one."""
    rule = ws / "config/lint-rules/model-pins-no-code.toml"
    return {x.removesuffix("/**") for x in _load_toml(rule)["ast"]["rules"]["model-pins-no-code"]["include"]} if rule.is_file() else set()


def check_own_vendor(ws: Path) -> list[str]:
    pins = model_pins(ws)
    by_folder = lambda at: bool(CHECKED_ROOT.match(at)) or at in pins  # noqa: E731
    crates = built_with({rel.removesuffix("/Cargo.toml"): given for rel, p in walk_files(ws, {".toml"}) if rel.endswith("/Cargo.toml") and (given := _load_toml(p)).get("package")})
    vendor = lambda at: VENDOR_OF.get(at) or next((m[1] for r in VENDOR_HOMES if (m := r.fullmatch(at)) and m[1] not in NO_VENDOR), None)  # noqa: E731
    errs = []
    vendor_file = lambda at: ws / "std/devices" / (at.rsplit("/", 1)[1].split("-")[0] if by_folder(at) else at.rsplit("/", 1)[1]) / "vendor.toml"  # noqa: E731
    cards = {at for at in crates if at.startswith("server/") and vendor_file(at).is_file()}
    if not cards and any(vendor(at) for at in crates):
        errs.append("own-vendor: no std/devices/<card>/vendor.toml says whose GPU a card is, so no opening and no application can be judged")
    for start in sorted(at for at in crates if vendor(at) or re.fullmatch(r"std/backends/gpu-init|tests/(simulated-(backend|driver)|block-diffusion-plugins)|std/(devices|open)/[^/]+|plan/program-head|server/(devices/)?[^/]+|engines/[^/]+/[^/]+", at)):
        came = reached(crates, start)
        # An application is of the card that it uses, and of one alone.
        used = sorted(cards & came.keys()) if start.startswith("engines/") else []
        if len(used) > 1:
            errs.append(f"own-vendor: {start} uses {len(used)} cards ({', '.join(used)}); an application is of one card")
            continue
        says = vendor_file(used[0] if used else start)
        own = vendor(start) or (_load_toml(says).get("vendor") if says.is_file() and (used or by_folder(start) or not start.startswith("engines/")) else None)
        # of each other vendor, the crate that is reached first
        for v in sorted({vendor(at) for at in came} - {None, own}):
            at = next(x for x in came if vendor(x) == v)
            way = [at]
            while came[way[-1]]:
                way.append(came[way[-1]])
            says_it = f"{says.relative_to(ws).as_posix()} says"
            why = f"and stands among `{own}`'s crates" if vendor(start) else f"and {says_it} `{own}`" if own else "and uses no card (server/devices/<card>) that says whose GPU it opens" if start.startswith("engines/") and not by_folder(start) else f"and no {says_it} whose GPU it opens"
            errs.append(f"own-vendor: {start} holds `{v}`'s code ({' <- '.join(way)}), {why}")
    return errs


def check_card_links(ws: Path) -> list[str]:
    cards = sorted(p.parent.name for p in ws.glob("std/devices/*/vendor.toml"))
    of = lambda rel: next((c for part in rel.split("/") for c in cards if part == c or part.startswith(c + "-")), None)  # noqa: E731
    ls = subprocess.run(["git", "-C", str(ws), "ls-files", "-s", "-z", "."], capture_output=True)
    if ls.returncode == 0 and ls.stdout:
        links = [raw.partition(b"\t")[2].decode("utf-8", errors="replace") for raw in ls.stdout.split(b"\0") if raw.startswith(b"120000 ")]
    else:  # a test's scratch tree
        links = [p.relative_to(ws).as_posix() for p in ws.rglob("*") if p.is_symlink()]
    errs = []
    for rel in sorted(links):
        to = os.path.relpath(os.path.realpath(ws / rel), os.path.realpath(ws))
        if of(rel) and of(to) and of(to) != of(rel):
            errs.append(f"card-links: {rel} is a link from `{of(rel)}`'s folder into `{of(to)}`'s ({to}); what both take stands where no card owns it (std/kernels/stand-ins)")
    return errs


def check_crate_sources(ws: Path) -> list[str]:
    errs = []
    root = ws / "Cargo.toml"
    shared = (((_load_toml(root) if root.is_file() else {}).get("workspace") or {}).get("dependencies") or {})
    pin = lambda dep: {"version": dep} if isinstance(dep, str) else {k: v for k, v in (dep or {}).items() if k not in ("features", "default-features", "optional") and (k, v) != ("package", "vstd")}  # noqa: E731
    configs = [(f"../.cargo/{n}", ws.parent / ".cargo" / n) for n in ("config", "config.toml")]
    for rel, p in [*walk_files(ws, None), *configs]:
        config = re.search(r"(^|/)\.cargo/config(\.toml)?$", rel) is not None
        if not (config or rel.rsplit("/", 1)[-1] == "Cargo.toml") or not p.is_file():
            continue
        try:
            given = tomllib.loads(p.read_text(encoding="utf-8", errors="replace"))
        except tomllib.TOMLDecodeError:
            errs.append(f"crate-sources: {rel}: cannot be read as TOML, so what it puts in a crate's place is not known")
            continue
        for key in ("patch", "replace", *(("paths", "source") if config else ())):
            if key in given:
                errs.append(f"crate-sources: {rel}: `{key}` puts another crate in the place of one that a manifest names (vstd too, which every "
                            "proof rests on): name the crate that is meant where it is used")
        if config or rel == "Cargo.toml":
            continue
        ours = rel.startswith(("core/", "tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/", "std/", "engines/", "cli/", "support/", "graph/", "plan/", "runtime/", "server/"))
        for table in (given, given.get("workspace") or {}, *(given.get("target") or {}).values()):  # a workspace of its own: tests/external
            for key in ("dependencies", "dev-dependencies", "build-dependencies", "dev_dependencies", "build_dependencies"):  # cargo takes both spellings
                for name, dep in (table.get(key) or {}).items():
                    given_as = dep.get("package", name) if isinstance(dep, dict) else name
                    if isinstance(dep, dict) and dep.get("workspace") is True or not {name, given_as} & ({"vstd", *shared} if ours else {"vstd"}):
                        continue
                    if ours or pin(dep) != pin(shared.get("vstd")):
                        errs.append(f"crate-sources: {rel}: `{name}` in [{key}] is another {given_as} than the workspace's: write `workspace = true`, "
                                    "and change the version in coral/Cargo.toml for every crate at once"
                                    + ("" if ours else " (a crate built outside the workspace: name its version)"))
        script = (given.get("package") or {}).get("build")
        if ours and isinstance(script, str) and not re.fullmatch(r"build(/main)?\.rs", script):
            errs.append(f"crate-sources: {rel}: the build script `{script}` is not `build.rs` or `build/main.rs`: an edit of it would ask nobody's sign")
    return errs


# The facade's folder (std/Cargo.toml, check_crate_features), and what stands there beside the crates below it: a folder, or with `/**` below it too. cargo-strata counts such a file as the facade's, and its `[files]` judges none.
FACADE_HOME = (("std/",), ("std/kernels", "std/kernels/cpu-ref/**", "std/kernels/receipts/**", "std/kernels/stand-ins/**", "std/models/configs"))


def check_crate_features(ws: Path) -> list[str]:
    errs: list[str] = []
    of_facade = "std/Cargo.toml"  # the one crate with features of its own: it holds names of other crates and no code
    home, beside_facade = FACADE_HOME

    def facade(manifest: dict) -> list[str]:
        """What the facade (of_facade) says that it may not: its features, its dependencies, its one source file and what lies beside it."""
        out, at, feats = [], (ws / of_facade).parent, manifest.get("features") or {}
        deps = manifest.get("dependencies") or {}
        if feats.get("default") != []:
            out.append("`default` is not `[]`: a user names what they need")
        for name, on in feats.items():
            out += [f"feature `{name}` turns on `{x}`; it may turn on `dep:` with an optional dependency, and features of this crate" for x in on
                    if x not in feats and not (x.startswith("dep:") and x[4:] in deps)]
        seen, todo = set(), ["full"]
        while todo:
            x = todo.pop()
            if x not in seen:
                seen.add(x)
                todo += feats.get(x, [])
        out += [f"feature `full` does not turn on `{x}`: what lints this crate would not see it"
                for x in sorted({*(set(feats) - {"default"}), *(f"dep:{d}" for d in deps)} - seen | ({"full"} - set(feats)))]
        for name, dep in deps.items():
            path = dep.get("path") if isinstance(dep, dict) else None
            to = Path(os.path.normpath(at / path)) if path else None
            if not to or dep.get("optional") is not True or set(dep) - {"path", "version", "optional"}:
                out.append(f"dependency `{name}` is not `{{ path, version, optional = true }}` and no more")
            elif ws not in to.parents or not (to / "Cargo.toml").is_file():
                out.append(f"dependency `{name}` is at `{path}`, which is no crate of the workspace")
        tables = ("dev-dependencies", "build-dependencies", "build_dependencies", "dev_dependencies", "target", "bin", "example", "test", "bench")
        out += [f"it has a table `{t}`; it has a library and optional dependencies alone" for t in tables if t in manifest]
        out += [f"it names `{k}` for its {t}; its one source file stands where cargo looks for it" for t, k in (("lib", "path"), ("package", "build")) if k in (manifest.get(t) or {})]
        below = tuple(f"{d.parent.relative_to(ws).as_posix()}/" for d in at.rglob("Cargo.toml") if d.parent != at)
        own = [rel for rel, _ in walk_files(ws, None) if rel.startswith(home) and not rel.startswith(below)]
        out += rust_items.facade_findings(ws, own, {d.replace("-", "_") for d in deps})  # its source is read there, by the one reader of Rust that this file asks
        out += [f"{rel} stands in no crate below it and in no folder that is named here" for rel in own
                if rel not in ("std/Cargo.toml", "std/LICENSE", "std/README.md") and not rust_items.is_source(rel)
                and not any(posixpath.dirname(rel) == p or p.endswith("/**") and rel.startswith(p[:-2]) for p in beside_facade)]
        return [f"crate-features: {of_facade}: {x} (the one crate with features holds names of others and no code)" for x in out]

    scripts: set[str] = set()  # the build scripts that manifests name (`package.build`)
    for toml in sorted(ws.rglob("Cargo.toml")):
        rel = toml.relative_to(ws)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        try:
            manifest = tomllib.loads(toml.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue  # crate-table and cargo report a manifest that does not parse
        if rel.as_posix() == of_facade:
            errs += facade(manifest)
            continue
        for name in manifest.get("features") or {}:
            if name not in (*FEATURE_OK, *FEATURE_OF.get(rel.as_posix(), ())):
                errs.append(f"crate-features: {rel.as_posix()}: feature `{name}`; a crate declares only "
                            "`mutant` (one public API for every build); a planted control is a value of the cfg "
                            "`coral_mut`, not a feature (.verus-mutants.toml)")
        if BY_RUN_SH in FEATURE_OF.get(rel.as_posix(), ()) and BY_RUN_SH in (manifest.get("features") or {}):
            if manifest["features"][BY_RUN_SH]:
                errs.append(f"crate-features: {rel.as_posix()}: feature `{BY_RUN_SH}` turns something on; it may only keep cargo from running a program")
        for table in (manifest, *(manifest.get("target") or {}).values()):
            for key in ("dependencies", "build-dependencies", "build_dependencies"):  # cargo takes both spellings
                for name, dep in (table.get(key) or {}).items():
                    if isinstance(dep, dict) and dep.get("optional"):
                        errs.append(f"crate-features: {rel.as_posix()}: dependency `{name}` is `optional = true`, which makes "
                                    "it a feature; a crate declares only `mutant` (one public API for every build)")
        script = (manifest.get("package") or {}).get("build")
        if isinstance(script, str):
            scripts.add(posixpath.normpath(posixpath.join(rel.parent.as_posix(), script)))
    for rel, p in [*walk_files(ws, None), *((f"../.cargo/{n}", ws.parent / ".cargo" / n) for n in ("config", "config.toml"))]:
        if (rel in scripts or CONTROL_SET_FILES.search(rel)) and p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
            errs += [f"crate-features: {rel}:{text.count(chr(10), 0, m.start()) + 1}: sets the cfg `coral_mut`; only the "
                     "control runner sets it (cargo coral mutate)" for m in CONTROL_SET.finditer(text)]
    return errs


TRUST_FILES = ("trust/README.md", "trust/assumptions")


def check_trust_archive_text(rel: str, text: str) -> list[str]:
    """`trust-archive` findings of trust file `rel` with contents `text`: each line naming `archive/`."""
    return [f"trust-archive: {rel}:{n}: names `archive/`; a trust assumption says what is true on main (`none on main` or "
            "`no test on main` with what the porting change adds), never a path into the archive tag"
            for n, line in enumerate(text.splitlines(), 1) if "archive/" in line]


def check_trust_archive(ws: Path) -> list[str]:
    errs: list[str] = []
    files = [ws / TRUST_FILES[0], *sorted((ws / TRUST_FILES[1]).rglob("*"))]
    for f in files:
        if f.is_file():
            errs += check_trust_archive_text(f.relative_to(ws).as_posix(), f.read_text(encoding="utf-8", errors="replace"))
    return errs


# (trust assumption, entry of its Function cell) -> why no call-site rule names it. Shrink-only: an entry with no finding fails.
CALLSITE_UNRULED = {
    ("device-store", "DeviceBuffer"): "a type, not a function: only the runtime's allocation makes one",
    ("mapped-store", "MappedHostAlloc"): "a type; its `read`, `to_vec` and `write` share their names with std's methods",
}
SITES_COLUMN = "Authorized call sites"


def restricted_entries(ws: Path) -> list[tuple[str, int, str, str]]:
    """function_entries of the rows with a call-sites column."""
    return function_entries(ws, SITES_COLUMN)


def function_entries(ws: Path, *columns: str) -> list[tuple[str, int, str, str]]:
    """(row file, line, File cell, one Function entry) of every trust assumption whose table has the File and Function columns
    and each of `columns`. An entry is a backticked name outside parentheses (a type's method list in parentheses belongs
    to the type's entry)."""
    out = []
    for f in sorted((ws / ASSUMPTIONS_DIR).rglob("*.md")):
        head: list[str] = []
        for n, line in trust_sign.logical_lines(f.read_text(encoding="utf-8")):  # a row may go on over lines indented deeper than it
            if not line.startswith("|"):
                head = []
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not head:
                head = cells
            elif {"File", "Function", *columns} <= set(head) and not set(line) <= set("|-: "):
                row = dict(zip(head, cells))
                for name in re.findall(r"`([^`]+)`", re.sub(r"\([^()]*\)", "", row["Function"])):
                    out.append((f.relative_to(ws).as_posix(), n, row["File"], name))
    return out


def ruled_functions(ws: Path) -> set[str]:
    """The names every ledger-reading `restricted_constructors` rule pins (each a key of the ledger's Function column)."""
    out: set[str] = set()
    for f in sorted((ws / RULE_DIR).glob("*.toml")):
        for r in (_load_toml(f).get("ast") or {}).get("rules", {}).values():
            if r.get("kind") == "restricted_constructors" and (r.get("ledger") or {}).get("file") == ASSUMPTIONS_DIR:
                out |= {c["name"] for c in r.get("constructors", [])}
    return out


def check_trust_callsites(ws: Path) -> list[str]:
    ruled, errs, unruled = ruled_functions(ws), [], set()
    for rel, n, file_cell, name in restricted_entries(ws):
        if file_cell == "none on main":
            continue
        if name not in ruled:
            key = (rel.removeprefix(f"{ASSUMPTIONS_DIR}/").removesuffix(".md"), name)
            unruled.add(key)
            if key not in CALLSITE_UNRULED:
                errs.append(f"trust-callsites: {rel}:{n}: `{name}` has restricted call sites but no restricted_constructors "
                            f"rule of {RULE_DIR}/ names it, so any crate may call it; give it a line of its own (the "
                            "rules read a cell's first name only) and add it to a *-callsite.toml")
    return errs + [f"trust-callsites: CALLSITE_UNRULED lists `{name}` (assumption {row}), which has no finding; drop the entry"
                   for row, name in sorted(set(CALLSITE_UNRULED) - unruled)]


# row-refs (rule 28).
ROW_REF_TEXT = ("trust/README.md", "trust/assumptions/", "docs/guarantee/", PREMISES_DIR + "/")
_WS1 = r"(?:[ \t]+|[ \t]*\n[ \t]*)"  # a blank, or one line end
_REF_NAME = r"[A-Za-z][\w./-]*\w"
_REF_BARE = rf"(?:`{_REF_NAME}`|\*\*{_REF_NAME}\*\*|(?=[\w.]*[_/-]\w){_REF_NAME})"  # bare: only with `_`, `-` or `/`
_REF_SEP = rf"(?:,?{_WS1}(?:and|or){_WS1}|,{_WS1})"
ROW_REF = re.compile(rf"\b(gaps?(?:{_WS1}rows?)?|rows?|assumptions?){_WS1}({_REF_BARE}(?:{_REF_SEP}{_REF_BARE})*)", re.I)


def premise_row_names(files: dict[str, str]) -> tuple[set[str], set[str]]:
    """The names of the gap rows, and those of every premise row, of a ledger given as file name -> contents."""
    gaps: set[str] = set()
    rows: set[str] = set()
    for file, text in files.items():
        r, stem = tomllib.loads(text), file.removesuffix(".toml")
        rows.add(stem)
        if r.get("kind") == "gap":
            gaps |= {stem, r.get("gap", "")}
        else:
            for n in r.get("names", []):
                rows |= {n, n.split("::")[-1]}
    return gaps, rows | gaps


def row_refs(text: str) -> list[tuple[int, str, str]]:
    """(line, `gap`, `assumption` or `row`, name) of each citation in `text`. A line of a fenced block becomes a NUL, which no citation
    crosses."""
    out, lines, fenced = [], [], False
    for line in text.splitlines():
        fence = DOC_FENCE.match(line)
        lines.append("\0" if fenced or fence else line)
        fenced ^= bool(fence)
    body = "\n".join(lines)
    for m in ROW_REF.finditer(body):
        kind = m.group(1).lower()
        kind = "gap" if kind.startswith("gap") else "assumption" if kind.startswith("assumption") else "row"
        for n in re.finditer(_REF_BARE, m.group(2)):
            line = body.count("\n", 0, m.start(2) + n.start()) + 1
            name = n.group(0).strip("`*").removeprefix(PREMISES_DIR + "/").removesuffix(".toml")
            out.append((line, kind, name))
    return out


def check_row_refs(ws: Path) -> list[str]:
    ledger = {f.name: f.read_text(encoding="utf-8") for f in (ws / PREMISES_DIR).glob("*.toml")}
    if not ledger:
        return []
    gaps, rows = premise_row_names(ledger)
    rows |= trust_assumption_names(ws) | trust_clauses(ws)  # a clause (`ROPE-T`) is a row of the guarantee's own table
    errs = []
    for rel, p in walk_files(ws, {".md", ".toml"}):
        if not rel.startswith(ROW_REF_TEXT):
            continue
        for line, kind, name in row_refs(p.read_text(encoding="utf-8", errors="replace")):
            if name not in (gaps if kind == "gap" else rows) and re.search(r"[_/-]", name):
                errs.append(f"row-refs: {rel}:{line}: {kind} `{name}` does not exist: no {kind} of that name is in "
                            f"{PREMISES_DIR}/" + ("" if kind == "gap" else f" or {ASSUMPTIONS_DIR}/"))
    return errs


# flush-flags (rule 29): a compiler flag that lets arithmetic replace a subnormal number by zero.
FLUSH_ASSUMPTION = "trust/assumptions/number-formats.md"
FLUSH_FLAG = re.compile(r"(?<![\w-])-{0,2}((?:[\w-]*(?:fast[_-](?:relaxed-)?math|ftz|daz|denorm|subnormal|flush|unsafe-math)"
                        r"[\w-]*|Ofast)(?: (?:on|off)\b|=[\w.,-]+)?)", re.I)
FLUSH_OFF = re.compile(r"^no-|^fno-|=(?:false|0|off|ieee.*)$| off$", re.I)


def check_flush_flags(ws: Path) -> list[str]:
    row = ws / FLUSH_ASSUMPTION
    named = set(re.findall(r"`([^`]+)`", row.read_text(encoding="utf-8"))) if row.is_file() else set()
    errs = []
    for rel, p in walk_files(ws, {".manifest"}):
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.startswith("provenance compiler "):
                for flag in dict.fromkeys(m.group(1) for m in FLUSH_FLAG.finditer(line)):
                    if flag not in named and not FLUSH_OFF.search(flag):
                        errs.append(f"flush-flags: {rel}:{n}: build flag `{flag}` can flush subnormal numbers to zero, and "
                                    f"{FLUSH_ASSUMPTION} does not name it: say there what a kernel built with it does")
    return errs


WITNESSES = "release/hardware-witnesses.toml"


def check_witness_assumptions(ws: Path) -> list[str]:
    path = ws / WITNESSES
    listed = _load_toml(path).get("witness", {}) if path.is_file() else {}
    return [f"witness-assumptions: {WITNESSES}: witness `{name}` is for the trust assumption `{w.get('row')}`, and {ASSUMPTIONS_DIR}/ has no file of that "
            "name: take the witness out with its run file, or name the assumption that it tests"
            for name, w in listed.items() if not (w.get("row") and (ws / ASSUMPTIONS_DIR / f"{w['row']}.md").is_file())]


NVIDIA_DRIVER = "std/devices/h100/served-driver.toml"  # held to the pins by a test of std/devices/h100
NOT_SHOWN = "not shown on the served driver"


def check_witness_drivers(ws: Path) -> list[str]:
    path, driver = ws / WITNESSES, ws / NVIDIA_DRIVER
    listed = _load_toml(path).get("witness", {}) if path.is_file() else {}
    served = _load_toml(driver).get("build", "") if driver.is_file() else ""
    return [f"witness-drivers: {WITNESSES}: witness `{name}` ran on driver `{w.get('driver')}`, and servers open `{served}` alone ({NVIDIA_DRIVER}): "
            f"`driver` names that build, or says \"{NOT_SHOWN}\", or \"none: \" and why it needs no driver"
            for name, w in listed.items() if w.get("vendor") == "cuda"
            and not ((served and w.get("driver") == served) or w.get("driver", "").endswith(f": {NOT_SHOWN}") or re.match(r"none: \w", w.get("driver", "")))]


def check_trust_defined(ws: Path) -> list[str]:
    errs = []
    for rel, n, file_cell, name in function_entries(ws):
        if file_cell == "none on main":
            continue
        files = [p for p in (ws / f for f in re.findall(r"`([^`]+)`", file_cell)) if p.is_file()]
        *owner, last = (re.escape(s) for s in name.split("::"))
        rxs = [re.compile(rf"\b(?:fn|struct|enum|union|trait|type|const|static)\s+{last}\b")]
        if owner:  # `T::new`: beside a `fn new`, the file has an `impl` or the definition of `T` (many files have a `fn new`)
            rxs.append(re.compile(rf"\b(?:impl\b[^{{;]*|struct\s+|enum\s+|union\s+|trait\s+)\b{owner[-1]}\b"))
        texts = [p.read_text(encoding="utf-8", errors="replace") for p in files]
        if not any(all(rx.search(t) for rx in rxs) for t in texts):
            errs.append(f"trust-defined: {rel}:{n}: `{name}` is defined in no file its File cell names ({file_cell}): "
                        "name the file that defines it, or say `none on main` if the code is gone")
    return errs


TRUST_ASSUMPTIONS_DIR = "trust/assumptions"
TRUST_NAMES_NOT_USES = ("trust/README.md", "tools/claim_ledger.py", "tools/hygiene.py", "tools/test_hygiene.py")


GUARANTEE_DIR = "docs/guarantee"
_EVENT = "an event of the log (section 3.1), which no code defines"
_PROPERTY = "a stronger property (section 4.5), which no code defines or claims"
GUARANTEE_NOTATION = {
    "CancelIn": _EVENT, "StopIn": _EVENT, "ShutdownIn": _EVENT,
    "L_max": "the request size bound, a parameter of the statement (section 4)",
    "param_q": "a request's reference parameter (section 7.7)",
    "server_fail_stop": _PROPERTY, "no_arbitrary_fail": _PROPERTY, "per_segment": _PROPERTY,
    "bounded_starvation": _PROPERTY, "bounded_wait": _PROPERTY, "oldest_first": _PROPERTY,
    "bounded_cancel": _PROPERTY, "tenant_isolated_prefix": _PROPERTY, "verified_usage": _PROPERTY,
}
_VENDOR = "a name of the vendor's, which the row describes and no code of ours writes"
VENDOR_NAMES = {
    "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE": _VENDOR, "EnqueueBatchCommands": _VENDOR, "LD_DEBUG": "a variable of the system's loader", "RCCL_TREES": _VENDOR, "WidthInBytes": _VENDOR,
    "hipblasLtHandle_t": _VENDOR, "hipblasLtMatmulDesc_t": _VENDOR, "hipblasLtMatrixLayout_t": _VENDOR,
    "result_index": "a word of StableHLO's specification of `scatter`, in a sentence quoted from it",
}
ARCHIVE_PATH = "archive/pre-v11-cutover:"
_CODE_LIKE = re.compile(r"(?=\w{4,}$)(?!\d)(?:\w*_\w*|[A-Z]+[a-z0-9]+[A-Z]\w*|[A-Z]{2,}[a-z]\w*)", re.ASCII)
# A code span. Markdown lets one wrap inside its block; a blank line, a table row, a heading and a list item start another.
_SPAN = re.compile(r"`((?:[^`\n]|\n(?![ \t]*(?:\n|[|#]|[-*+] |\d+\. )))+)`")
_NO_CODE = re.compile(r"^(?:docs|release)/|\.(?:md|txt|jsonl|rec|key)$")


def _tree_words(ws: Path) -> tuple[set[str], set[str]]:
    """The tracked files, and every word the code among them writes (this check's own files are no use of a name)."""
    pairs = list(walk_files(ws, None))
    code: set[str] = set()
    for rel, path in pairs:
        if rel in TRUST_NAMES_NOT_USES or _NO_CODE.search(rel):
            continue
        try:
            if path.stat().st_size > 1_000_000:
                continue  # data (references, receipts), not code
            code.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", path.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            continue
    return {rel for rel, _ in pairs}, code


def _gone_names(rel: str, text: str, files: set[str], code: set[str], known: dict[str, str], written: set[str]) -> list[str]:
    """A finding for each name of code in `text`'s code spans that neither `code` nor `known` has; every name it reads
    goes into `written`."""
    errs = []
    for s in _SPAN.finditer(text):
        span, at = s.group(1), f"{rel}:{text.count(chr(10), 0, s.start()) + 1}"
        if ARCHIVE_PATH in span:
            errs.append(f"trust-names: {at}: `{span}` is a path into the archive tag: say what the code on main does")
            continue
        if "/" in span and not re.search(r"\s", span):
            span = span.partition("::")[2]  # a path, then the name in that file, if any
        if span in files:
            continue  # a file written without its folder
        for m in re.finditer(r"\w+(?!\w*\*)", span):  # `act8_*` names a family, not one definition
            name = m.group(0)
            written.add(name)
            part = span[:m.start()].endswith("::") or span.startswith("::", m.end())
            if (part or _CODE_LIKE.fullmatch(name)) and name not in code and name not in known:
                errs.append(f"trust-names: {at}: `{name}` names code main does not have: say what the code on main does, "
                            "or, for a name that is the specification's or a vendor's own, list it in GUARANTEE_NOTATION "
                            "or VENDOR_NAMES with the reason")
    return errs


def _unused(name_list: str, known: dict[str, str], written: set[str]) -> list[str]:
    return [f"trust-names: {name_list} lists `{name}`, which no text writes: drop it" for name in sorted(known.keys() - written)]


def check_guarantee_names(ws: Path, tree: tuple[set[str], set[str]] | None = None) -> list[str]:
    pages = sorted((ws / GUARANTEE_DIR).glob("*.md"))
    if not pages:
        return []
    files, code = tree or _tree_words(ws)
    names, errs, written = {rel.rsplit("/", 1)[-1] for rel in files}, [], set()
    for page in pages:
        fenced, prose = False, []
        for line in page.read_text(encoding="utf-8", errors="replace").splitlines():
            fence = bool(DOC_FENCE.match(line))
            fenced ^= fence
            prose.append("" if fenced or fence else line)
        errs += _gone_names(page.relative_to(ws).as_posix(), "\n".join(prose), names, code, GUARANTEE_NOTATION, written)
    return errs + _unused("GUARANTEE_NOTATION", GUARANTEE_NOTATION, written)


def check_trust_names(ws: Path, tree: tuple[set[str], set[str]] | None = None) -> list[str]:
    rows = sorted((ws / TRUST_ASSUMPTIONS_DIR).rglob("*.md"))
    if not rows:
        return []
    files, code = tree or _tree_words(ws)
    names = {rel.rsplit("/", 1)[-1] for rel in files}
    dirs = {"/".join(rel.split("/")[:k]) for rel in files for k in range(1, rel.count("/") + 1)}
    errs, written = [], set()
    for row in rows:
        rel = row.relative_to(ws).as_posix()
        lines = ["" if line.split("|")[2:3] == [" none on main "] else line
                 for line in row.read_text(encoding="utf-8", errors="replace").splitlines()]
        for n, line in enumerate(lines, 1):
            for t in re.findall(r"`([\w./*-]*/[\w./*-]*)(?:::[^`]*|:\d+)?`", line):
                p = t.rstrip("/")
                if p.startswith("/") or "*" in p or not re.search(r"[a-z.]", p):
                    continue  # a system path, a glob, or vendor CONSTANT/NAMES joined by slashes
                if p not in files and p not in dirs:
                    errs.append(f"trust-names: {rel}:{n}: `{t}` is a path main does not have: name what is on main, or "
                                "delete the row if its code is gone")
        errs += _gone_names(rel, "\n".join(lines), names, code, VENDOR_NAMES, written)
    return errs + _unused("VENDOR_NAMES", VENDOR_NAMES, written)


# fake-driver-cfg (rule 26): the cfg, built at run time so this file never matches itself.
FAKE_CFG = "coral_" + "fake_driver"
FAKE_CFG_SET = re.compile(r"--cfg[\s=\"',]+" + FAKE_CFG + r"\b|rustc-cfg=" + FAKE_CFG + r"\b")
# The files that can pass flags to rustc: build scripts, cargo configs and manifests, scripts and workflows.
FAKE_CFG_FILES = re.compile(r"(^|/)(build\.rs|Cargo\.toml|config(\.toml)?|Makefile)$|\.(sh|py|ya?ml|mk|toml)$")


def check_fake_driver_cfg(ws: Path) -> list[str]:
    errs: list[str] = []
    for rel, p in walk_files(ws, None):
        if rel.startswith("tests/") and not rel.startswith(("tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/")) or not FAKE_CFG_FILES.search(rel):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        errs += [f"fake-driver-cfg: {rel}:{n}: sets the fake-driver cfg outside coral/tests/; only the fake-driver job "
                 "under coral/tests/ may build with it (a served build must never compile the fake constructors)"
                 for n, line in enumerate(text.splitlines(), 1) if FAKE_CFG_SET.search(line)]
    return errs


# cfg-built (rule 34): cfg -> (the file under coral/ that compiles with it, the workflow, the command in it), `set by <tool>: ..` or `by hand: <why>`.
_PLANTED = "set by cargo coral mutate: lint.sh's gate `mutate` compiles every planted control"
_FAKED = ("tests/fake-driver/run.sh", "coral-main-fake-driver.yml", "tests/fake-driver/run.sh")
CFG_BUILT: dict[str, tuple[str, str, str] | str] = {
    "verus_keep_ghost": "set by Verus: every build of its own",
    "verus_keep_ghost_body": "set by Verus: every build of its own",
    "coral_mut": _PLANTED,
    "coral_mutant_check": _PLANTED,
    FAKE_CFG: _FAKED,
    "coral_graph_probe": _FAKED,
    "coral_event_times": _FAKED,
    "coral_record_calls": _FAKED,
}


def declared_cfgs(ws: Path) -> dict[str, str]:
    """Each cfg that a `check-cfg` list declares, with the first manifest that does."""
    found: dict[str, str] = {}
    for rel, p in walk_files(ws, {".toml"}):
        if rel.rsplit("/", 1)[-1] != "Cargo.toml":
            continue
        man = _load_toml(p)
        for lints in (man.get("lints", {}), man.get("workspace", {}).get("lints", {})):
            entry = lints.get("rust", {}).get("unexpected_cfgs", {}) if isinstance(lints, dict) else {}
            for item in entry.get("check-cfg", []) if isinstance(entry, dict) else []:
                for name in re.findall(r"[(,]\s*([A-Za-z_]\w*)\s*(?=[,)])", re.sub(r"values\(.*\)", "", item)):
                    found.setdefault(name, rel)
    return found


def _writes(p: Path, word: str) -> bool:
    """Whether a line of `p` that is no comment holds `word`."""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines() if p.is_file() else []
    return any(re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", x) for x in lines if not x.lstrip().startswith(("#", "//")))


def skills_link(path: str, mode: str, target: str, skills: bool) -> bool:
    """Whether an entry of `.claude` is the one that a tree may hold: the link from where an agent looks for skills to where they stand. SKILLS: that folder is there. release_prepare.py asks it too."""
    return (path, mode, target) == (".claude/skills", "120000", "../.agents/skills") and skills


def check_agent_folder(ws: Path) -> list[str]:
    """Rule 41, by git's index and not by the disk. A tree out of git tracks nothing (release_prepare.py asks a staged one)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, check=True).stdout.decode("utf-8", errors="surrogateescape")
    if subprocess.run(["git", "-C", str(ws), "rev-parse", "--git-dir"], capture_output=True).returncode:
        return []
    errs = []
    for entry in filter(None, git("ls-files", "--stage", "-z", "--", ":(literal).claude").split("\0")):
        (mode, blob, _), path = entry.split("\t", 1)[0].split(), entry.split("\t", 1)[1]
        if not skills_link(path, mode, git("cat-file", "blob", blob) if mode == "120000" else "", bool(git("ls-files", "-z", "--", ":(literal).agents/skills/"))):
            errs.append(f"agent-folder: {path}: git holds nothing of `.claude` but `.claude/skills`, a link to `../.agents/skills`, where the skills stand; take it out (`git rm --cached`), your own copy stays")
    return errs


def check_cfg_built(ws: Path, table: dict[str, tuple[str, str, str] | str] | None = None) -> list[str]:
    table = CFG_BUILT if table is None else table
    declared = declared_cfgs(ws)
    no_jobs = alone(ws) and not (ws.parent / ".github/workflows").is_dir()
    if no_jobs:
        print("hygiene: cfg-built: not asked which job compiles with each cfg: no .github is beside this tree of coral/ alone")
    errs = [f"cfg-built: {rel}: declares the cfg `{name}`, and nothing says which job compiles with it: name the file and the workflow in "
            "CFG_BUILT (tools/hygiene.py), or write `by hand: <why>` there" for name, rel in sorted(declared.items()) if name not in table]
    for name, how in table.items():
        if name not in declared:
            errs.append(f"cfg-built: CFG_BUILT has `{name}`, which no `check-cfg` list declares: delete the line")
        elif isinstance(how, str):
            if not re.match(r"(by hand|set by [^:]+): \S", how):
                errs.append(f"cfg-built: CFG_BUILT: `{name}` names no job and does not say `set by <tool>: ..` or `by hand: <why>`")
        else:
            file, flow, command = how
            if not _writes(ws / file, name):
                errs.append(f"cfg-built: `{name}`: {file} does not name it (CFG_BUILT says that it compiles with it)")
            if not no_jobs and not _writes(ws.parent / ".github/workflows" / flow, command):
                errs.append(f"cfg-built: `{name}`: the workflow {flow} does not run `{command}` (CFG_BUILT says so)")
    return errs


def check_example_tests(ws: Path) -> list[str]:
    targets: dict[str, set[tuple[str, str]]] = {"examples": set(), "tests": set()}  # (crate directory, target name)
    for rel, _ in walk_files(ws, None):
        for kind, found in targets.items():
            crate, sep, sub = rel.partition(f"/{kind}/")
            if sep and (ws / crate / "Cargo.toml").is_file():
                found.add((crate, sub.split("/", 1)[0].split(".", 1)[0]))
    return [f"example-tests: {crate}/examples: no test target `tests/{name}` runs the tests of example `{name}`; add it with "
            f"`#[path]` naming the example's file" for crate, name in sorted(targets["examples"] - targets["tests"])]


PLAIN_CALLERS_MAY_USE = ("engines/shared", "engines/*/*-session", "runtime/executor", "runtime/root-session")  # every crate under them: places, not a list


def roots(ws: Path) -> list[Path]:
    """The manifest of every crate under PLAIN_CALLERS_MAY_USE, at any depth. No link is followed: check_api_safety
    refuses them."""
    return [f for place in PLAIN_CALLERS_MAY_USE for top in sorted(ws.glob(place)) for f in sorted(top.rglob("Cargo.toml"))]


def empty_places(ws: Path) -> list[str]:
    """The places of PLAIN_CALLERS_MAY_USE that hold no crate."""
    return [place for place in PLAIN_CALLERS_MAY_USE if not any(f for top in ws.glob(place) for f in top.rglob("Cargo.toml"))]


THEOREM = "docs/guarantee/05-what-is-claimed.md", re.compile(r"\*\*The one theorem to read first is `(\w+)`\*\* \(`([^`]+)`\)")  # the page that names it and its file, and in which words


# The page that tells a reader how to check the proofs.
GUIDE = "docs/verification.md"


def check_verify_command(ws: Path) -> list[str]:
    page, words = THEOREM
    places = {crate: at for crate, (at, _) in _crate_places(ws).items()}
    said = words.search((ws / page).read_text(encoding="utf-8")) if (ws / page).is_file() else None
    home = next((at for at in places.values() if said and said[2].startswith(f"{at}/")), None)
    if said is None or home is None:
        return [f"verify-command: {page} does not name the one theorem to read first and its file in a crate, in the words of THEOREM (tools/hygiene.py); correct the page or the words"]
    if f"]({GUIDE})" not in (ws / "README.md").read_text(encoding="utf-8"):
        return [f"verify-command: README.md does not link {GUIDE}, which tells a reader how to check the proofs"]
    guide = (ws / GUIDE).read_text(encoding="utf-8") if (ws / GUIDE).is_file() else ""
    part = re.search(r"^## Verify with Verus$(.*?)(?=^#{1,2} |\Z)", guide, re.M | re.S)
    text = "\n".join(re.findall(r"^```\w*\n(.*?)^```", part[1], re.M | re.S)).replace("\\\n", " ") if part else ""
    named = [n for line in re.findall(r"^\s*cargo verus (?:build|verify)\b([^#\n]*)", text, re.M) for n in re.findall(r"(?:^|\s)(?:-p|--package)[ =]([\w-]+)", line)]
    if not named:
        return [f"verify-command: {GUIDE} has no `cargo verus build -p <crate>` in a code block under `## Verify with Verus`"]
    errs = [f"verify-command: {GUIDE} tells the reader to verify `{n}`, which is no crate of the workspace" for n in named if n not in places]
    reached, todo = set(), [n for n in named if n in places]
    while todo:
        if (crate := todo.pop()) in reached:
            continue
        reached.add(crate)
        manifest = _load_toml(ws / places[crate] / "Cargo.toml")
        todo += [n for table in [manifest, *manifest.get("target", {}).values()] for kind in ("dependencies", "build-dependencies")
                 for key, dep in table.get(kind, {}).items() if (n := dep.get("package", key) if isinstance(dep, dict) else key) in places]
    held = {places[n] for n in reached}
    wanted = {home: f"which holds `{said[1]}`"} | {f.parent.relative_to(ws).as_posix(): "a serving root" for f in roots(ws) if f.is_relative_to(ws / "engines")}
    return errs + [f"verify-command: the commands of {GUIDE} under `## Verify with Verus` do not reach {at}, {why}: name it there, or a crate that depends on it"
                   for at, why in wanted.items() if at not in held]


def check_plain_data(ws: Path) -> list[str]:
    from api_safety import is_plain_data  # noqa: PLC0415  (as in check_all)

    plain = lambda folder: is_plain_data({"manifest_path": ws / folder / "Cargo.toml"}, ws.resolve())  # noqa: E731
    named = _load_toml(ws / "config/lint-rules/wire-data-only.toml")["ast"]["rules"]["wire-data-only"]["crates"]
    layers = strata_layers(ws)
    places = {x["name"] for x in layers if x.get("dir") and plain(x["dir"])}
    data = {x["name"] for x in layers if x["name"] in places and x.get("external_allow") == [] and set(x.get("may_depend_on", ["any"])) <= places}
    errs = []
    for at, name, _ in workspace_crates(ws):
        if not plain(at):
            continue
        if not any(at == g or g.endswith("/**") and at.startswith(g[:-2]) for g in named):
            errs.append(f"plain-data: `{name}` stands at {at}, a place of plain data (tools/api_safety.py, LAYER_1), and config/lint-rules/wire-data-only.toml does not name its folder")
        if not (held := layer_of(layers, at, name)) or not set(held) <= data:
            errs.append(f"plain-data: `{name}` stands at {at}, a place of plain data (tools/api_safety.py, LAYER_1), and no layer of config/layers/ holds it as plain data: one whose `dir` "
                        "is at such a place, that uses only layers there, with `external_allow = []`")
    return errs


# trusted-counted: the trusted crates whose files are not all trusted, each with the folders and files that hold no trusted text, how many more files nobody counts, and why.
TRUSTED_IN_PART: dict[str, tuple[tuple[str, ...], int, str]] = {
    "plan/schema": ((), 49, "the wire types beside the trusted texts: checked code judges what a plan says in them"),
    "std/kernels/h100": (("src/catalog.*", "src/catalog/**"), 3, "the catalog proposes kernels and checked code judges them, so a new file of it asks nobody; of the three more two say where a kernel's files are, and one is the generated launch digests: a start holds each that a plan uses against the pinned manifest (std/backends/gpu-init/src/tables.rs)"),
    "std/kernels/h100-attention": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/h100-builds": ((), 4, "a piece of std/kernels/h100; the four are its generated tables and lists: a start holds each row that a plan uses against the pinned manifest (std/backends/gpu-init/src/tables.rs)"),
    "std/kernels/h100-entries": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/h100-experts": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/h100-experts-fp8": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/h100-products": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/h100-recurrent": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/h100-rows": ((), 0, "a piece of std/kernels/h100, trusted whole: no file of it stands uncounted"),
    "std/kernels/mi210": (("src/catalog.*", "src/catalog_tests.*", "src/catalog/**"), 5, "the same for the MI210; of the five more one has the rules that its lists share, and the four others are its generated tables, lists and launch digests: a start holds each row that a plan uses against the pinned manifest (std/backends/gpu-init/src/tables.rs)"),
    "std/kernels/tpu": (("src/catalog.*", "src/catalog_tests.*", "src/catalog/**"), 0, "the catalog proposes programs and checked code judges them, as for the MI210; every other file is counted"),
}


def check_trusted_counted(ws: Path, files: Collection[str] | None = None) -> list[str]:
    rules = lambda name: _load_toml(ws / f"config/lint-rules/{name}.toml")["ast"]["rules"][name]  # noqa: E731
    trusted, inventory = rules("crate-classes")["trusted"], rules("tcb-inventory")
    of_tests = rules("tcb-test-inventory")["include"]
    named = [re.compile(_glob_regex(g)) for g in inventory["include"] + inventory.get("exclude", []) + of_tests]
    files = [rel for rel, _ in walk_files(ws, None) if rel.rpartition(".")[2] == "rs"] if files is None else files
    errs = [f"trusted-counted: {at} stands in TRUSTED_IN_PART (tools/hygiene.py) and is no trusted crate" for at in TRUSTED_IN_PART if at not in trusted]
    errs += [f"trusted-counted: {g} stands in config/lint-rules/tcb-test-inventory.toml, the code that is believed in tests alone, and not under tests/: count it in tcb-inventory.toml" for g in of_tests if not g.startswith("tests/")]
    for at in trusted:
        own = [f for f in files if f.startswith(f"{at}/") and not re.search(r"/(tests|vendor)/", f[len(at):])]
        apart, may, _ = TRUSTED_IN_PART.get(at, ((), 0, ""))
        known = named + [re.compile(_glob_regex(f"{at}/{g}")) for g in apart]
        left = sorted(f for f in own if not any(r.fullmatch(f) for r in known))
        if not own or len(left) != may:
            errs.append(f"trusted-counted: {at} is trusted (config/lint-rules/crate-classes.toml), and {len(left)} of its {len(own)} files are neither counted nor left out by name in "
                        f"config/lint-rules/tcb-inventory.toml, not {may}: {', '.join(left[:3]) or 'none'}{' ..' if len(left) > 3 else ''}. Count the file there; TRUSTED_IN_PART (tools/hygiene.py) is for a crate that holds more than trusted text")
    return errs


def check_api_safety(ws: Path) -> list[str]:
    tops = [top for place in PLAIN_CALLERS_MAY_USE for top in sorted(ws.glob(place))]
    over = {a: None for top in tops for a in reversed(top.parents) if a != ws and a.is_relative_to(ws)}  # a glob goes through a link at engines/<model>, and says nothing of it
    errs = [f"api-safety: {p.relative_to(ws).as_posix()} is a symbolic link: neither the search for the crates plain Rust "
            "calls nor verus-lint follows it, so nothing judges a crate or a source file behind it" for p in dict.fromkeys([*over, *(p for top in tops for p in [top, *sorted(top.rglob("*"))])])
            if p.is_symlink()]
    for place in empty_places(ws):
        errs.append(f"api-safety: {place}/ holds no crate (moved or renamed?), so nothing shows that what plain Rust "
                    "calls asks for check-api-safety; correct PLAIN_CALLERS_MAY_USE in the same change")
    for f in roots(ws):
        pkg = _load_toml(f).get("package", {})
        meta = pkg.get("metadata", {})
        if meta.get("coral", {}).get("check-api-safety") is not True or meta.get("verus", {}).get("verify") is not True:
            errs.append(f"api-safety: {f.relative_to(ws).as_posix()}: `{pkg.get('name')}` is called by plain Rust and must have "
                        "`check-api-safety = true` under [package.metadata.coral] and `verify = true` under [package.metadata.verus]")
    return errs


def check_all(ws: Path, base: str | None = None, head: str | None = None) -> list[str]:
    from replay_sources import check_replay_sources  # noqa: PLC0415  (here: a copy of this file that runs no check has no other file of it)

    _TRACKED.clear()
    files = _tracked_files(ws) or ()  # before the rules begin, for all of them

    def named() -> list[str]:
        tree = _tree_words(ws)
        return check_trust_names(ws, tree) + check_guarantee_names(ws, tree)
    return side_by_side([
        lambda: check_private_text(ws),
        lambda: check_merge_leftovers(ws),
        lambda: check_pipe_into_grep_q(ws),
        lambda: check_plain_names(ws),
        lambda: check_doc_paths(ws),
        lambda: check_docs_index(ws),
        lambda: check_doc_assumptions(ws),
        lambda: check_moved_folders(ws),
        lambda: check_crate_readmes(ws),
        lambda: check_crate_table(ws),
        lambda: check_workspace_deps(ws),
        lambda: check_workspace_members(ws),
        lambda: check_trust_lists(ws),
        lambda: check_rule_refs(ws),
        lambda: check_pdl_wait_first(ws),
        lambda: check_third_party(ws),
        lambda: check_dangling_deletions(ws, base, head),
        lambda: check_named_paths(ws, base),
        lambda: check_wall_clock(ws),
        lambda: check_trust_archive(ws),
        lambda: check_trust_callsites(ws),
        lambda: check_premises_ledger(ws),
        lambda: check_no_exceptions(ws),
        lambda: check_crate_features(ws),
        lambda: check_crate_sources(ws),
        lambda: check_api_safety(ws),
        lambda: check_verify_command(ws),
        lambda: check_trusted_counted(ws),
        lambda: check_plain_data(ws),
        lambda: check_trust_defined(ws),
        lambda: check_plugin_kinds(ws),
        lambda: check_own_vendor(ws),
        lambda: check_card_links(ws),
        named,
        lambda: check_fake_driver_cfg(ws),
        lambda: check_cfg_built(ws),
        lambda: check_agent_folder(ws),
        lambda: check_example_tests(ws),
        lambda: check_flush_flags(ws),
        lambda: check_row_refs(ws),
        lambda: check_witness_assumptions(ws),
        lambda: check_witness_drivers(ws),
        lambda: check_replay_sources(walk_files(ws, None)),
    ], LANES if len(files) > SMALL else 1)


LANES = max(1, min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
SMALL = 2000  # a tree with fewer files is a test's: its rules take less than the processes
_RULES: list[Callable[[], list[str]]] = []


def _one(i: int) -> tuple[list[str], str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        found = _RULES[i]()
    return found, out.getvalue(), err.getvalue()


def side_by_side(rules: list[Callable[[], list[str]]], lanes: int) -> list[str]:
    """The findings of the rules in their order. No rule reads what another one finds, so they run in `lanes` processes: one behind the other they took 20 s, in every check and at each push of a page. What a rule prints comes in their order too."""
    if lanes < 2:
        return [e for rule in rules for e in rule()]
    _RULES[:] = rules
    with multiprocessing.get_context("fork").Pool(lanes) as pool:
        asked = [pool.apply_async(_one, (i,)) for i in range(len(rules))]
        got = [a.get() for a in asked]
    for _, out, err in got:
        print(out, end="")
        print(err, end="", file=sys.stderr)
    return [e for found, _, _ in got for e in found]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run Coral release-hygiene checks.")
    ap.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--write-crates", action="store_true",
                    help="first rewrite the crates' dependency lines on workspace crates")
    ap.add_argument("--crates", action="store_true", help="print the crate table (Markdown) and exit")
    ap.add_argument("--third-party", action="store_true", help="print the third-party table (Markdown) and exit")
    ap.add_argument("--roots", action="store_true", help=f"print the name of every crate under {' and '.join(PLAIN_CALLERS_MAY_USE)} and exit "
                    "(1 when there is none)")
    ap.add_argument("--base", help="judge the change since merge-base(BASE, HEAD) too (dangling-deletion)")
    ap.add_argument("--head", help="with --base: the change's head commit instead of the working tree")
    ap.add_argument("--only-dangling", action="store_true", help="with --base: only the dangling-deletion rule")
    args = ap.parse_args(argv)
    if args.crates:
        print("\n".join(crate_table(args.workspace.resolve())[0]))
        return 0
    if args.third_party:
        print("\n".join(third_party_table(args.workspace.resolve())[0]))
        return 0
    if args.roots:
        names = [_load_toml(f)["package"]["name"] for f in roots(args.workspace.resolve())]
        print("\n".join(names or [f"hygiene: {place}/ holds no crate" for place in PLAIN_CALLERS_MAY_USE]), file=sys.stdout if names else sys.stderr)
        return 0 if names else 1  # that no place of them is empty is check_api_safety's
    if args.write_crates:
        blocked = write_workspace_deps(args.workspace.resolve())
        for e in blocked:
            print(f"error[workspace-deps]: {e.split(':', 1)[1].lstrip()}", file=sys.stderr)
        if blocked:
            return 1
        print("hygiene: wrote the dependency lines on workspace crates")
    if args.only_dangling:
        errs = check_dangling_deletions(args.workspace.resolve(), args.base, args.head)
    else:
        errs = check_all(args.workspace.resolve(), args.base, args.head)
    for e in errs:
        print(f"error[{e.split(':', 1)[0]}]: {e.split(':', 1)[1].lstrip()}", file=sys.stderr)
    if errs:
        print(f"hygiene: {len(errs)} finding(s)", file=sys.stderr)
        return 1
    print("hygiene: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
