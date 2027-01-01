#!/usr/bin/env python3
"""NEEDS-SIGN: what a lead must sign, or arm by hand, before a pull request can land, printed on its first bar.

Usage: needs_sign.py --workspace WS --base REV   (the checked-out HEAD; body: CORAL_PR with gh or GH_TOKEN, else CORAL_PR_BODY)
       needs_sign.py --premises BASE HEAD --git-dir DIR   (the open-premise ask alone, two commits of any git directory)

tools/bar.sh runs it pre-merge beside its first steps and prints its block just above the summary, so a lead is asked
on the first bar, not at arm time. It never fails the bar, and nothing before the merge waits on these asks: the
sign checks (trust_sign.py, cap_delta.py) only print DISCLOSE lines pre-merge, which the
Velocity lander logs when the pull request merges. The open-premise ask is the exception: the lander runs this file's
`--premises` from main on every head and arms none without Core's recorded sign. In a check's block an open premise asks when assumed_changes.py
says that what the claim assumes changes, the rule by which the lander holds a request; the rest of what this file finds is counted there and read behind the landing. Four asks, each from the change's own diff, measured from its merge base raised to the newest
main HEAD contains (trust_sign.change_base):

  trust assumptions
                  files of trust/assumptions/, rows of a trust ledger
                  (`trust-premise <name>`) and require_witness `trusted` lists and ledgers (`witness-trusted <rule>`)
                  it adds or edits (trust_sign.touched_assumptions): the Core lead's line
                  `Core lead: <name> <CLASS>, signed at <sha>`.
  open premises   what the release claim says (every definition its premises and its conclusion read, across the crates,
                  from the roots in claim_roots.toml, every lemma over its `ends` and every premise row) that it adds or redefines (measure): the Core lead's record,
                  core_sign.sh kind `premise`, with their count. Asked for the places that `sign` of
                  claim_roots.toml names; a changed definition elsewhere is only counted (`--all` names it). A definition whose text is the same asks when a name in it
                  stands for another thing now. When nothing asks, a file of the claim that changed in a way no rule
                  names asks itself. A proof, a comment, a move or a layout asks nothing. A claim that was not read
                  whole is an error, never an empty answer.
  the ledger      in the same ask, each file of core/spec/premises/ that is new, deleted, renamed or cannot be read as a row,
                  and each whose row changes in any field but `note` and `owner`, which are only counted. The server's lock counts
                  these rows, so an edit here can open a server.
  the lock        in the same ask, each file that decides whether `coral serve` opens without the test-build flag, what it opens
                  with and what leaves it (LOCK_PATHS), new and deleted ones too. A change of comments or layout alone is listed: seen in
                  Rust, TOML and Python, asked in any other file. Its inputs too, by what they say and with the reason (INPUTS, MANIFEST_SAYS):
                  the toolchain, what a manifest puts in a crate's place, build scripts and proc macros (`in_compiler`), the judge of vacuous
                  lemmas with its lists and what runs it, which crates a sweep of main has to verify, and the image that Verus runs in (LOCK_LINES).
                  And the reference model that the claim is about, without its plan builders.
                  And what says which crate may use which (LAYERS) and who may make a trusted call or write a trusted word (RULES), where an edit
                  gives a right or takes a refusal away.
  trusted code    in the same ask, each Rust file of the one list of trusted files (config/lint-rules/tcb-inventory.toml), whose bodies nothing
                  proves, and that list where a path leaves it. Comments and layout as for the lock.
  the replays     in the same ask, each file that decides how a replayed graph is made and launched (REPLAY_PATHS), with the question
                  whether the listed plans were compared again. Comments and layout as for the lock.

For the body line it reports whether the body already has one of the right shape: the assumptions it names. Whether the signed
commit is right stays the gate's check. Output: one block, the line `NEEDS-SIGN: ...` and one
indented line per ask. Exit 0, or 2 on a tool error (the block then says `unknown`).
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import posixpath
import re
import signal
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_reach  # noqa: E402
import trust_sign  # noqa: E402

# The trusted base and the pages of the top-level claim. A check asks for no sign by a path: what waits for one is what assumed_changes.py finds and a changed trust assumption; a page is told behind the landing with
# its old and new lines. The lander starts the trust measurement of a request that edits one of these, and the arm script reads
# STRICT and BOUNDARY from this file on main (its needs_sign_paths.py evaluates the two assignments alone, with only `re`
# in scope, so each is its own literal); both hold exactly this list (test_path_lists checks they match). Paths are
# from the repository root.
STRICT = re.compile(r"^coral/(trust|runtime/submission|support/(sha256|real-axioms)|std/drivers|tests/simulated-driver)/|(^|/)guarantee(\.d)?/(05|50)[a-z]?-[^/]*\.md$"
                    r"|(^|/)RELEASE_ALLOWLIST[^/]*$")
BOUNDARY = re.compile(r"^coral/(trust|runtime/submission|support/(sha256|real-axioms)|std/drivers|tests/simulated-driver)/|(^|/)guarantee(\.d)?/(05|50)[a-z]?-[^/]*\.md$"
                      r"|(^|/)RELEASE_ALLOWLIST[^/]*$")
ROOTS_FILE = "coral/tools/claim_roots.toml"
# Every file whose edit can change premise_changes' answer. The lander evaluates this assignment alone, from main, to know
# which heads to measure: every source file and manifest of the crates claim_reach reads, since a root is found wherever it is, the
# premise rows and the list (test_this_tree_is_read_whole).
# The lock: the crate that counts what is open and refuses, the targets with their stand-ins and rules, the list of targets, how the
# served binary is built, what holds the proof's row and the rule ids, the rules that keep the ledger to the claim and the compared replays to their code, the Rust toolchain (rustup takes a
# file `rust-toolchain` before the .toml beside it, and the one nearest to where it runs), the pins of the lint and planted-fault tools,
# what decides that a lemma whose requires prove false is red (ci/), each build script, by which bytes a contract is told from another (plan-devices), what each kernel of a card is said to do (std/kernels: its contracts, with
# the parts, builds, picks and tables that they are made of, and the macros that read them; plan/schema, which holds what they say, goes by its folder. A catalog and the places say nothing that is believed), and what a right answer is
# (the crate coral-oracle). Then what an open server is: the target that checks
# what a GPU loads against its pins, the root, the plan and the config as they come in and are compared, and the session
# as a client meets it: startup, what the config asks of the engine, and how a request comes in and its words go out, down to the
# bytes of the reply, through plain Rust that nothing proves; and the arguments of a launch and of a library's product (gpu/src/pack.rs, layout.rs,
# cuda's tensormap.rs, ffi's lib_call.rs), which code runs for a digest and what goes to hipBLASLt beside it (gpu's table.rs, key.rs), and what refuses a captured graph
# (gpu's capture.rs), as plain. Then the reference model, which the claim is about and nothing proves: every source file and config of std/models
# but what builds a plan from the graph, by its path (verify_plan checks each plan), and of std/drafters, which the models join. By folder where it can be, so that a new file asks. A cargo config can put another crate in the place of one of these.
# The list of which crates are proved, plain or trusted (crate-classes.toml): a crate that changes its class changes what is asked of its code. Which
# are plain data that a proved one may use (wire-data-only.toml), and who may call the checked execution (held-session-callsite.toml),
# what may stand in core/spec (claim-home-*.toml), and what coral-runtime-serving shows of the checked execution (serving-shows.toml).
# Last, this guard: its files, and its list of roots (one that is replaced by another place's of the same name asks nothing in `measure`,
# and the next change would not be measured from it), and the gates of lint.sh that hold what stands where: what a move may lose or gain (move_rights.py),
# what core/spec holds (claim_home.py), the forms that may not grow (stop_list.py, with its reader of Rust, rust_items.py),
# and what a server's root may ask of its caller (api_safety.py). in_lock adds what cannot be listed.
# Beside it the contract core: what an operator and a number format are (graph/ir's op.rs with the ids that a graph is written in, plan/ir's codec.rs), and each of them (std/ops, std/formats): a kernel's
# declaration names both and means what they say today, so who changes a meaning reads the declarations that name it. What a contract is (core/spec's contract.rs) asks by
# itself, since the claim reads it. A new model or kernel edits none of them, so an edit there asks what the claim gains by it. The three rules
# that keep its form are asked with it: decides-at-home, no-tolerance-in-core, one-exact-one-op.
# And the lists of laws and host kernels that several serving roots name, each a file of its own in the crate that has the entries: what a server links.
# LOCK_PATHS is named inside PREMISE_PATHS, so that there is one list: the lander evaluates the assignment of PREMISE_PATHS alone, with only `re` in scope,
# and a name from outside it would be an error there. A pull request that began before the folder of the premise rows moved changes them at an old place, so
# each place is measured (claim_reach.EARLIER).
PREMISE_PATHS = re.compile(r"^coral/Cargo\.toml$|^coral/((core|std|support|graph|plan|runtime|server|tests/witness/tpu-root|tests/(simulated-(driver|backend)|block-diffusion-plugins))/(.*/)?(src/.*\.rs|Cargo\.toml)|(engines|cli)/(.*/)?Cargo\.toml|(config/lint-rules|verus-lint\.d)/tcb-inventory\.toml|core/(spec|verify)/premises(\.d)?/.*\.toml|tools/claim_roots\.toml)$"
                        r"|^coral/std/kernels/[^/]+/kernels/[^/]+/closure-files\Z"  # for REPLAY_PATHS
                        r"|^coral/(verus-lint|(config/lint-rules|verus-lint\.d)/([^/]+-callsite|tcb-[^/]+|simt-device-makers|choose|axioms-at-home|ends|no-(assume-new|self-trust|verifier-external)|type-invariant-construction|uninterp-outside-tcb|[^/]+-in-text|counted-places))\.toml\Z"  # for RULES
                        r"|^coral/(strata\.toml|(config/layers|strata\.d)/[^/]+\.toml)\Z|^coral/tools/([^/]+\.py|(lint|bar)\.sh)\Z|^ci/mutants_(not_in_build|undecided)\.tsv\Z|^coral/\.verus-mutants\.toml\Z|^\.github/workflows/coral-(main-probes|vacuity-judged)\.yml\Z"
                        r"|^\.github/workflows/coral-main-verus\.yml\Z|^ci/(main_verus_plan\.py|proof_store\.py|select_crates\.py|verus-oracle/Dockerfile|(in-)?image\.sh)\Z|"  # for in_lock, LOCK_LINES, EXCUSES and PROBES
                        + (LOCK_PATHS := re.compile(r"^coral/(std/(open|devices|backends/gpu-init)|runtime/(serving|executor|root-session|requests)|server/(command|devices|frontends|startup|worker)|engines|cli|release/replays|tests/block-diffusion-plugins)/(?!.*\.md\Z)|(^|/)\.cargo/config(\.toml)?\Z"
                        r"|^coral/plan/(schema|program-head)/(?!.*\.md\Z)|^coral/std/models/(?!llama31/src/(plans|tp2)\.rs\Z).+\.(rs|json)\Z|^coral/std/drafters/.+\.(rs|json)\Z"
                        r"|^coral/std/planners/(?!(lm/src/(plan/.+|walk)|block-diffusion/src/plan)\.rs\Z).+\.(rs|json)\Z"  # what stands beside the plan builders
                        r"|^coral/(graph/ir/src/(ids|plugin/op)|plan/ir/src/plugin/codec|std/(ops|formats)/(.+/)?src/.+)\.rs\Z"  # the contract core
                        r"|^coral/(core|std|engines|cli|support|graph|plan|runtime|server|tests/(simulated-(driver|backend)|block-diffusion-plugins))/(?!(.*/)?src/)(.*/)?build(\.rs|/.+)\Z|^(coral/(.*/)?)?rust-toolchain(\.toml)?\Z|^ci/((vacuity|mutants)_verdict|vacuity_judged|standing_faults)\.py\Z|^(ci/(prove_crates|below_built)|coral/tools/ghost_cargo)\.sh\Z|^\.github/workflows/coral-main-whole\.yml\Z"
                        r"|^coral/(tools/(served_rustc|served_build_guard|hardware/lease-kit/(node-build|lease-lib))\.sh"
                        r"|(config/lint-rules|verus-lint\.d)/(claim-premises|crate-classes|wire-data-only|held-session-callsite|claim-home-[^/]+|decides-at-home|no-tolerance-in-core|one-exact-one-op|serving-shows)\.toml|tests/plans/(tests/llama/mi210_target|support/as_started)\.rs|std/backends/gpu/src/(pack|layout|table|key|launch_digest|capture)(/.+)?\.rs|(std/drivers/ffi/src/(blaslt|lib_call)|std/drivers/[^/]+/src/tensormap)(/.+)?\.rs"
                        r"|std/kernels/(?!.*_tests\.rs)([^/]+/src/(contracts|binaries|declared|lib|pools|picks|launch_digests)|(contract-parts|contract-forms)/src)(/.+)?\.rs|plan/(kernel-declarations|contract-builders)/(?!.*_tests\.rs)src(/.+)?\.rs"
                        r"|std/lowerings/stablehlo/(src/(?!(.+/)?tests(/|\.rs\Z)).+\.rs|calls/.+)"  # the emitter, and the kernels' texts that it takes whole: the text of each program of a TPU, which nothing proves to be its contract's
                        r"|plan/devices/src/(declared|contract_bytes)(/.+)?\.rs"
                        r"|std/(kernels/host/src/weights|rewrites/quant/src/fp8|rewrites/deepseek4/src/lists|rewrites/dense/src/partition/laws)\.rs"  # the shared plugin lists
                        r"|tools/(?!.*_tests\.rs)coral-oracle/src(/.+)?\.rs"
                        r"|tools/(needs_sign|assumed_changes|claim_reach|claim_ledger|trust_sign|cap_delta|generated_refresh|outside_lock|replay_sources|move_rights|claim_home|stop_list|rust_items|api_safety|sign_same|rust_form|could_be_proved)\.py|tools/coral-oracle/(Cargo\.toml|src/.+\.txt)|tools/claim_roots\.toml|tools/lint-tools\.env|outside\.lock)\Z")).pattern)
# The functions of main_verus_plan.py that say which crates a sweep owes and which are proved, and those of affected.py that its `select` reaches. LOCK_LINES has each whole,
# and each line at the top of the file that begins with its name: one that binds it anew.
OWES = "|".join(("named job_verdict history complete pick_full_base verified proved_functions unproved sweep_lines bad_shards plan_verdict judge steps_of told proofs owed_now "
                 "named_files removed dep_reads all_reads own_text git_files manifest_dirs record_sweep write_plan load_sweeps open_crates verdict take_records whole_verdict refused_crates "
                 "closure build_deps _git _in_history shim_texts write_shim field owing_of").split())
SEES = "|".join(("EARLIER_CONSUMERS _consumer_table _contexts _dep_fields _include_re _main_consumer_files _main_copy _merge_base_or _own_reads _parked_scope _parse_workspace_inputs "
                 "_scan_included _workspace_inputs build_inert build_pins changed_files crates deleted_crates exec_data_crates has_verus has_verus_macro included_files inert "
                 "manifest_include packaged packages_line parked_dirs parse_consumer_file_tables parse_consumer_table reverse_dependencies root_manifest_changed "
                 "root_manifest_lines root_manifest_scope root_manifest_texts rust_files select string_literals tools_build_read unpackaged verus_code_line verus_line "
                 "without_parked").split())
# Files that many changes edit, and in which only what runs the ledger's rule (claim_ledger.py) and the compared replays' (replay_sources.py) and makes their findings count is the lock's, and
# the rule that no crate or manifest puts another crate in the place of a judged one. hygiene.py: the lines that name these two rules, all of
# the fn that calls both, all of the second, and `main` with all behind it. test_hygiene.py: the second rule's planted faults. lint.sh: the lines that name hygiene.py, which
# steps run, how a step's exit code is kept, and the exit; what the steps compare with, and each line that starts one, with what decides whether move_rights.py, claim_home.py and stop_list.py
# run. Of hygiene.py, too: the fn that move_rights.py reads a rule's paths with, the rules
# that may have no exception with the fn that holds them, and which cargo features a crate may have, and who may set a planted control's switch, with theirs. bar.sh: the lines
# that say which steps of lint.sh a bar runs, make_shim, through which each run of Verus goes, a sweep of main's too, and what is asked of a run
# that passed: of a server's root (api_check), and that Verus judged each impl (impls_check); and which crates count as proved by what an earlier run said of the same texts
# (proofs_take, proofs_keep, with ci/proof_store.py whole).
# coral-main-probes.yml: what holds for each step of the file (`defaults`, `env`, and a line that sets the environment of later steps), and the jobs `plan`,
# `below`, `below-on`, `vacuity` and `next` whole, but for the disk guard: a step can write over the files that judge, `below` and `below-on` build what the parts of `vacuity` take from, and `next` starts coral-vacuity-judged. The controls' jobs are left out: the daily whole run of all controls does
# not go through them, and coral-vacuity-judged is red without it. That check is read whole.
# main_verus_plan.py: which crates a sweep of main owes (`owed_now`: until a proof on record takes one out, and what a record has to say for that), that its plan
# loses none (`sweep_lines`), which count as verified, when a sweep and the daily proof of everything are red, and what a broken plan is. affected.py, the first of the two judges
# of a change: all that `select` reaches, by which it says what a build sees; the choice of tests and controls is left out. The prices, which
# say only when a crate's turn comes, are left out. The image that Verus runs in: all of its recipe and of the script that names it, and of
# in-image.sh the lines that name the image, the tools and the PATH in it, and how the call ends.
LOCK_LINES = {"coral/tools/hygiene.py": re.compile(r"^(?:@.*\n)*def (?:check_all|check_crate_sources|_glob_regex|check_no_exceptions|check_crate_features|named_paths|check_named_paths)\b.*\n(?:[ )].*\n|\n)*|^(?:@.*\n)*def main\b[\s\S]*\Z|^.*(?:claim_ledger|check_premises_ledger|replay_sources|\bcheck_all\b).*$"
                                                        r"|^(?:STRUCTURAL_RULES|ZONE_CARVE_OUTS|FEATURE_OK|FEATURE_OF|TEST_BUILD|CONTROL_SET\w*|NAMED_\w+)\b.*\n(?:[ })\]].*\n)*", re.M),
              "coral/tools/test_hygiene.py": re.compile(r"^    (?:@.*\n    )*def test_crate_sources_negative_controls\b.*\n(?:        .*\n|\n)*", re.M),
              "coral/tools/lint.sh": re.compile(r"^(?:selected|step|step_end|default_base)\(\) \{\n[\s\S]*?^\}$|^.*(?:\bhygiene\b|\bonly=).*$|^(?:rc=|exit\b|default_base$).*$"
                                                     r"|^(?![ \t]*#).*(?:\bstep [a-z]+\b|\b(?:stop_list|move_rights|claim_home)\.py\b|(?:^|[ \t;])(?:base|skip|here|ws)=).*$", re.M),
              "coral/tools/bar.sh": re.compile(r"^(?:make_shim|proofs_beside|proof_beside|api_plan|api_check|impls_check|proofs_take|proofs_keep)\(\) \{\n[\s\S]*?^\}$|^(?![ \t]*#).*(?:\blint\.sh\" (?:--|tools)|\b(?:lint_scoped|LINT_GATES)\+?=|\b(?:api_plan|api_check|api_asks|api_rc|impls_check|impls_tool|im_rc|taken|proofs_take|proofs_keep|beside_pid)\b).*$", re.M),
              ".github/workflows/coral-main-probes.yml": re.compile(r"^  (?:plan|below(?:-on)?|vacuity|next):\n(?:    .*\n|\n)*|^(?:defaults|env):.*\n(?:[ ].*\n|\n)*"
                                                                      r"|^.*\b(?:GITHUB_ENV|GITHUB_PATH|BASH_ENV)\b.*$", re.M),
              ".github/workflows/coral-vacuity-judged.yml": re.compile(r"[\s\S]+"),
              "ci/main_verus_plan.py": re.compile(rf"^(?:@.*\n)*def (?:{OWES})\b.*\n(?:[ ].*\n|\n)*"
                                                  r"|^class (?:Texts|Owing)\b.*\n(?:[ ].*\n|\n)*|^.*\b(?:owing|verus_results)\b.*$|^(?:WIDE_TEXTS|WIDE_WORKSPACE_TEXTS|PINS|_WHERE|_NO_VERUS|_NO_STEPS|BAR_SH|SHIM_DOC|SHIM_NAMES|WORKFLOW)\b.*$|^.*\b(?:owed_now|proofs|Texts|all_reads|write_plan)\(.*$"
                                                  rf"|^(?:RED|COMPLETE_STEP|PLAN_STEPS|Texts|Owing|{OWES})\b.*$" r"|'verus_full_base': [^,}]*(?:,[^,}']*)?|^.*\bsweep_lines\(.*$|^ +def field\b.*\n(?: {12}.*\n)*"
                                                  r"|^    if a\.cmd (?:== '(?:check-plan|verified|complete|record-sweep|proved-at|take-records|whole-plan|refused)'|in \('verdict', 'whole'\)):\n(?: {8}.*\n)*", re.M),
              "coral/tools/affected.py": re.compile(rf"^(?:@.*\n)*def (?:{SEES})\b.*\n(?:[ ].*\n|\n)*|^(?:{SEES})\b.*$"
                                              r"|^(?:BUILD_ENV|COMMENT|CONSUMERS|CONSUMERS_DIR|CONSUMERS_FROM_MAIN|CONSUMER_SECTIONS|DECLARED_READS|DECLARED_READS_FROM_MAIN|"
                                              r"DECLARED_READS_MISSING|INCLUDE|PARKED_TOOL|RAW_STR|REPO_WIDE|VERUS_MACRO|WORKSPACE_WIDE|NO_BUILD_PIN|_ARRAY_OPEN|_BUILD_READ|_CONSUMER_LINE|_DEP|_FIELD|"
                                              r"_HEADER|_INCLUDED|_MEMBER|_OWN_READS|_PACKAGE_PROFILE|_PKG_INCLUDE|_PKG_TABLE|_WORKSPACE_INPUTS)\b.*$|^ +(?:\w+, *)*changed\b[^=(\n]*=[^=].*$|^ +if a\.build_inputs:\n(?: {12}.*\n)*", re.M),
              ".github/workflows/coral-main-verus.yml": re.compile(r"^(?:defaults|env):.*\n(?:[ ].*\n|\n)*|^      - name: (?:Every (?:affected crate verified|output present)|Verus \(this shard's owed crates\)|The reader of impls|Select affected crates|This job's record).*\n(?:(?:        .*)?\n)*"
                                                                     r"|^.*\b(?:GITHUB_ENV|GITHUB_PATH|BASH_ENV|(?:VERUS_|verus_)?(?:FULL_BASE|full_base)|planned|PLANNED|VSHARDS|verus_(?:shards|left|code|standing)|continue-on-error|select_crates\.py|build-inputs|main_verus_plan\.py)\b.*$"
                                                                     r"|^  verdict:\n(?:    .*\n|\n)*|^ +(?:all=|aff \W).*$"
                                                                     r"|^ +(?:PATH|LD_\w+|PYTHON\w+):.*$", re.M),
              "ci/select_crates.py": re.compile(r"[\s\S]+"), "ci/proof_store.py": re.compile(r"[\s\S]+"), "coral/tools/verus_results.py": re.compile(r"[\s\S]+"),
              "ci/verus-oracle/Dockerfile": re.compile(r"[\s\S]+"), "ci/image.sh": re.compile(r"[\s\S]+"),
              "ci/in-image.sh": re.compile(r"^set\b.*$|^.*(?:\b(?:tag|tools|pins|PATH|RUSTUP_HOME)\b|--entrypoint|/opt/|/usr/|\bLD_).*$|^ *(?:exec )?docker run\b|^.*(?:\brc=|\bexit\b).*$", re.M)}
# What a manifest says that can put another program in the place of the one that was judged: (table, key ..). The workspace's names vstd, the
# Verus release, the profiles and the lints that every crate takes (`unsafe_code = "forbid"`); a crate's names its build script, the files that
# it and its programs are built from, whether Verus reads it, that it runs inside the compiler (a proc macro), a library
# name that is not its own, and its lints where they are not the workspace's, and may name a vstd of its own (hygiene.py refuses that). Other edits of a manifest ask nothing.
MANIFEST = re.compile(r"^coral/(Cargo\.toml|(core|std|engines|cli|support|graph|plan|runtime|server|tests/witness/tpu-root|tests/(simulated-(driver|backend)|block-diffusion-plugins))/(.*/)?Cargo\.toml)\Z")
MANIFEST_SAYS = (("patch",), ("replace",), ("profile",), ("workspace", "dependencies"), ("workspace", "metadata", "verus"), ("workspace", "lints"),
                 ("package", "build"), ("package", "metadata", "verus"), ("lib", "path"), ("lib", "name"), ("lib", "proc-macro"),
                 ("lib", "proc_macro"), ("bin",), ("lints",))
# Which crate may use which. It asks where a right is added to a crate that is proved or trusted, not at every edit (`layer_asks`): many changes a day edit these files.
LAYERS = re.compile(r"^coral/(strata\.toml|(config/layers|strata\.d)/[^/]+\.toml)\Z")
CLASSES = "coral/config/lint-rules/crate-classes.toml"
# The keys of cargo-strata's tables that give a right: without the list everything may be used (OPEN), or nothing more. TIGHT: true is the stricter value of these.
# A key that is named nowhere here asks at any change.
GIVES, OPEN = ("may_depend_on", "external_allow", "allow", "allow_dev", "path_deps", "path_deps_exempt"), {"may_depend_on", "external_allow", "allow", "path_deps"}
TAKES = ("external_deny", "deny_reach", "deny_reach_dir")
TIGHT = {"external_build", "report_unused_edges", "check_dev", "check_build", "check_optional", "layer_dev", "group_dev", "require_layer", "tests",
         "report_unused_exclude", "guarded_fields"}
OF_TESTS = ("tests/block-diffusion-plugins", "tests/simulated-backend", "tests/simulated-driver")  # the crates of tests/ that hold proofs or trusted code: a right of theirs asks as one of std/ does
LEAF = {"vstd", "verus_builtin", "verus_builtin_macros"}  # Verus's own, which are no right
# The rules that say who may call a function that is trusted or makes a device, and where a word may stand that tells Verus something (`external_body`, `unsafe`, `choose`), or takes something as given.
# So are the rules that hold every name written in a text to one that the code has (`*-in-text`): they are all that refuses an old name there. And so are the two that refuse an old word which the code could take up again.
# Each asks where an edit of it lets something through that it refused (`rule_asks`), not at every edit. Two of that name are the lock's or INVENTORY, whole.
# So does the file above them (ALL_RULES), which says what every rule skips (`test_files`) and where the rules are.
ALL_RULES = "coral/verus-lint.toml"
RULES = re.compile(r"^coral/(verus-lint|(config/lint-rules|verus-lint\.d)/(?!(tcb-inventory|held-session-callsite)\.toml)([^/]+-callsite|tcb-[^/]+|simt-device-makers|choose|axioms-at-home|ends|no-(assume-new|self-trust|verifier-external)|type-invariant-construction|uninterp-outside-tcb|[^/]+-in-text|counted-places))\.toml\Z")
# The keys of such a rule: lists of what it spares, lists of what it judges (without one of PLACES it judges every place), and what only a reader reads.
# A key that is named nowhere here asks at any change, but for one of TIGHT that becomes true and one of WIDE that becomes false: `verified_only`, and a rule skips each
# crate that Verus does not check.
WIDE = {"verified_only"}
SPARES, JUDGES, PLACES, SAYS = {"exclude", "allow", "home", "baseline", "test_files", "read_methods", "known", "skip"}, {"forbid", "absent", "constructors", "patterns", "paths", "include", "modes", "files", "names", "beside", "fields", "not_code"}, {"include", "modes"}, {"reason", "help"}
# The one list of trusted files. Each Rust file on it asks, by its code (`trusted`); the list itself where a path leaves it.
INVENTORY = "coral/config/lint-rules/tcb-inventory.toml"
# Two lists of functions whose vacuity probe may end without a verdict, each with the column that says how much a row excuses: how many functions
# of its name, and its last day. A row that comes, or excuses more, asks (`excused`).
EXCUSES = {"ci/mutants_not_in_build.tsv": 1, "ci/mutants_undecided.tsv": 2}
# The config of the tool that asks the vacuity probes: of it the commands that a probe runs, what no probe looks at, and who is asked early.
PROBES = "coral/.verus-mutants.toml"
# The crate of the program that serves (`coral serve`; node-build.sh builds it). What it is built with, its applications (engines/) too, is read from the manifests (`in_compiler`).
SERVED = "coral/cli/"
# What says when a kernel's answer is right: the exact result, the bound beside it, and who holds the one against the other. What a probe says of a kernel is worth no more.
# With them the planted mistakes, how the work is parted among threads, the near cut, and the manifest that names the crate's folder.
JUDGE = re.compile(r"^coral/tools/coral-oracle/(src/|Cargo\.toml\Z)")
JUDGE_ASK = "it says what the right result of a kernel is, how far one may be from it, or which outputs are held against it: can an answer that was refused pass now?"
# What the build and the judge take in, and why a change of it asks.
INPUTS = ((re.compile(r"(^|/)rust-toolchain(\.toml)?\Z"), "the compiler that builds the server and that Verus runs in"),
          (re.compile(r"(^|/)\.cargo/config(\.toml)?\Z"), "cargo reads it on every build: it can change flags and put another crate in one's place"),
          (re.compile(r"^coral/(?!(.*/)?src/)(.*/)?build(\.rs|/.+)\Z"), "a build script: it runs at build time, and can set a cfg or write code"),
          (re.compile(r"^coral/std/lowerings/"), "what writes the text of a program that the chips run; nothing proves that the text computes what its contract says: is it right?"),
          (re.compile(r"^coral/(std/kernels|plan/(kernel-declarations|contract-builders))/"), "what a kernel is said to do, and up to which sizes; nothing proves it, and startup believes it: is the text right?"),
          (re.compile(r"^coral/(std/(models/|planners/)|plan/schema/src/graph\.rs\Z)"), "the reference model: its graph, op words, tensor names and settings are what the claim says the server runs, and nothing proves them"),
          (re.compile(r"^ci/(vacuity|mutants)_verdict\.py\Z"), "it decides whether a lemma whose requires prove false is red"),
          (re.compile(r"^(ci/below_built|coral/tools/ghost_cargo)\.sh\Z"), "it runs the vacuity probes, and decides which crates they build themselves and which they take built with nothing proved"),
          (re.compile(r"^ci/standing_faults\.py\Z"), "it says which planted faults were refused as they stand, and when one that was not is red"),
          (re.compile(r"vacuity[_-]judged\."), "it is red when the vacuity probes judged nothing, or the planted controls' whole run is old: what is asked nowhere else rests on it"),
          (re.compile("|".join(map(re.escape, EXCUSES))), "a row more, a larger number or a later day: no probe has to judge that function"),
          (re.compile(re.escape(PROBES) + r"|coral-main-probes"), "it runs the probe that finds a lemma whose requires prove false, and its judge"),
          (re.compile(r"^ci/(main_verus_plan|select_crates)\.py\Z|coral-main-(verus|whole)\.yml\Z|^ci/prove_crates\.sh\Z|^coral/tools/(affected|verus_results)\.py\Z"), "it decides which crates a sweep of main has to verify, and which count as verified"),
          (JUDGE, JUDGE_ASK),
          (re.compile(r"^ci/(verus-oracle/Dockerfile|(in-)?image\.sh)\Z"), "it makes or starts the image that Verus runs in"))
# How the graph of a replayed plan is captured, made and launched, and the vendor's runtime files that do it. A server opens the plans that a committed
# list names by a hash of the plan (release/replays/*), and none of these is in the hash: after a change here the list still names plans
# that were compared as they ran before it. replay_sources.py holds each list to a digest of these files, and refuses another that nobody judged;
# whoever signs is asked with REPLAY_ASK. Test files are left out. What reads a graph back and refuses it is
# left out (gpu/src/capture.rs), but for ffi's runtime/, which goes by folder: its cluster.rs makes a launch's attributes and its branch.rs the waits inside a capture. The files of hipBLASLt, RCCL and its tuner are in the digests that the plan names; how
# hip calls them is not, and a call that is recorded may go another way than one that is not; its closure.rs, with ffi's opening.rs, sets variables that the runtime reads before a capture. ffi's checks/lt.rs, checks/coll.rs and checks/env.rs hold what lib_call.rs, both vendors' calls of a collective,
# coll_env.rs and opening.rs decide of such a call and of those variables, and coll_lib.rs and coll.rs make the collective's call; the rest of checks/ is off the list. lib_call.rs is the lock's too, as the files below. cuda's files are here for the
# same reasons, but for tensormap.rs, which lays out an argument as pack.rs does and is the lock's; and a card's lists are held to its own vendor's alone (std/devices/*/vendor.toml).
# The startup calls of gpu's vendor.rs are asked for at their old place and at the one that they move to, the vendor's own folder of
# std/backends. There it goes by folder, so another vendor's files are asked for from their first day. peer.rs (which cards see each other) and fake.rs (a test build's stand-in for the driver) make no graph.
# gpu's lib_words.rs says which word of a launch is which operand of a library's call.
# gpu/src/pack.rs lays out a launch's arguments with layout.rs, and cuda's tensormap.rs a tensor map. Both sides of a
# comparison are made by them, so another comparison would not show their change: they are the lock's, and for the same reason gpu's table.rs and
# key.rs, which find the code of a launch. So is gpu's capture.rs: a change of it may refuse less. Of its folder needless.rs is here too: it names the edges that hip's driver takes out of a
# graph before it is made, so a change of it gives another graph, which no check refuses while the order stands.
REPLAY_PATHS = re.compile(r"^coral/(?!.*(/|_)tests\.rs\Z)" r"((std/drivers/(?!ffi/)[^/]+/src/(?!(fake|peer|tensormap)\.rs\Z).+|std/backends/(?!(gpu|gpu-init)/)[^/]+/src/.+"
                          r"|std/drivers/ffi/src/(coll|coll_env|coll_lib|gpu|blaslt|lib_call|opening|checks/(coll|env|lt)|runtime(/.+)?))\.rs"
                          r"|std/backends/gpu/src/(device(\.rs|/.+\.rs)|(backend/vendor|lib_words|capture/needless)(/.+)?\.rs)|runtime/execution/src/session/path/capture(/.+)?\.rs"
                          r"|runtime/runner/src/runner/(packed|runs|plan_events/grouped|sides/(replay|pack))(/.+)?\.rs"
                          r"|plan/ir/src/program_types\.rs"  # what Verus is told of a program's data: it stood with the driver of compiled programs
                          r"|std/kernels/[^/]+/kernels/[^/]+/closure-files)\Z")
REPLAY_ASK = "were the plans that release/replays/* names compared again, or why need they not be?"
ROOTS = tomllib.loads((Path(__file__).resolve().parent / "claim_roots.toml").read_text())
LISTS = ("premises", "believed", "conclusions", "contracts", "ends", "sign", "coming", "outside")  # its lists; `believed` is followed by assumed_changes.py alone; `outside` last: only it asks when it grows
MAX_LISTED = 8  # names shown per ask; the rest are counted
UNASKED = {"note", "owner"}  # the fields of a premise row that nothing but a reader reads; a field not named here asks


def changed_files(ws: Path, base: str, head: str) -> list[str]:
    """The files the change adds, edits or deletes, as paths from the repository root."""
    # -z: without it git quotes a name with a space or an accent, and the path lists would not know it.
    p = trust_sign.git(ws, "diff", "--no-renames", "--no-relative", "--name-only", "-z", base, head)
    if p.returncode != 0:
        raise RuntimeError(f"git diff {base} {head} failed: {p.stderr.strip()}")
    return sorted(filter(None, p.stdout.split("\0")))


def roots_at(git_dir: Path, rev: str) -> dict[str, list[str]]:
    """claim_roots.toml at `rev`; {} when it has none."""
    p = trust_sign.git(git_dir, "show", f"{rev}:{ROOTS_FILE}")
    return tomllib.loads(p.stdout) if p.returncode == 0 else {}


def row_of(text: str) -> dict | None:
    """The premise row that a file of the ledger holds; None when it is no TOML or does not name what the row is about."""
    try:
        row = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    given = row.get("names")
    return row if isinstance(given, list) and given and all(isinstance(x, str) for x in given) else None


def ledger_changes(was: dict[str, str], now: dict[str, str]) -> tuple[dict[str, str], list[str], list[str]]:
    """({ledger file that needs the Core lead's sign: a digest of both sides' whole text}, [files changed only in what is not
    asked], what changed in each that asks), between the ledger's files `was` and `now`, {path: text}. A renamed file is one
    deleted and one new."""
    asks, listed, why = {}, [], []
    for path in sorted({*was, *now}):
        old, new = was.get(path), now.get(path)
        if old == new:
            continue
        a, b = (None if x is None else row_of(x) for x in (old, new))
        if old is None or new is None:
            what = "new" if old is None else "deleted"
        elif a is None or b is None:
            what = "cannot be read as a row" if b is None else "could not be read as a row"
        else:
            what = ", ".join(k for k in sorted({*a, *b} - UNASKED) if repr(a.get(k)) != repr(b.get(k)))
        if what:
            asks[path] = digest(old or "", new or "")
            why.append(f"{path[len(claim_reach.ROWS):]}: {what}")
        else:
            listed.append(path)
    return asks, listed, why


def in_lock(path: str) -> bool:
    """Whether `path` is a file of the lock: one of LOCK_PATHS, or a tools/<name>.py with the name of a module of Python's own. The lander
    runs a copy of the guard with every tools/*.py that an import in it names, and there it would stand for that module."""
    name = re.fullmatch(r"coral/tools/([^/]+)\.py", path)
    return bool(LOCK_PATHS.search(path) or name and name[1] in sys.stdlib_module_names)


def trusted_paths(git_dir: Path, rev: str) -> tuple[set[str], set[str]]:
    """What INVENTORY at `rev` counts and what it leaves out, as paths from the repository root; a folder ends with a slash. Empty when there
    is no such file; RuntimeError when it is not read, since then nobody would be asked."""
    if (text := text_at(git_dir, rev, kept_at(git_dir, rev, INVENTORY))) is None:
        return set(), set()
    try:
        rule = tomllib.loads(text)["ast"]["rules"]["tcb-inventory"]
        counts, not_these = ({"coral/" + x.removesuffix("**") for x in rule.get(k, [])} for k in ("include", "exclude"))
        if not counts or any("*" in x for x in counts | not_these) or any(x.endswith("/") for x in not_these):
            raise ValueError("`include` is empty, or a path has a form that the guard does not read")
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise RuntimeError(f"{INVENTORY} at {rev}: {e!r}: which files are trusted is not known") from e
    return counts, not_these


def trusted(path: str, counts: set[str], not_these: set[str]) -> bool:
    """Whether the Rust file `path` is on the list of trusted files."""
    return path.endswith(".rs") and path not in not_these and any(path == x or x.endswith("/") and path.startswith(x) for x in counts)


def text_at(git_dir: Path, rev: str, path: str) -> str | None:
    """The file `path` at `rev`, each byte of it: a text read by lines would lose a CR. None when it has none."""
    try:
        return trust_sign.git_bytes(git_dir, "cat-file", "blob", f"{rev}:{path}").decode()
    except RuntimeError:
        return None


@lru_cache(maxsize=64)
def rules_home(git_dir: Path, rev: str) -> str | None:
    """Where `rev` has the folder of the lint rules (claim_reach.home)."""
    return claim_reach.homes(git_dir, rev)["coral/config/lint-rules"]


def kept_at(git_dir: Path, rev: str, path: str) -> str:
    """Where `rev` keeps the file `path`: a commit whose compared replays stand with their card's crate has a file of release/replays there, and one from before the
    lint rules moved has a rule at its place of then. Any other path is its own."""
    if path.startswith("coral/config/lint-rules/"):
        return claim_reach.as_before(path) if rules_home(git_dir, rev) == claim_reach.MOVED_FOLDERS["coral/config/lint-rules"] else path
    m = re.fullmatch(r"coral/release/replays/([^/]+)/(judged/)?(.+)", path)
    if m is None or text_at(git_dir, rev, path) is not None:
        return path
    return f"coral/server/devices/{m[1]}/replays/{(m[2] or '').replace('/', '.d/')}{m[3]}"


def mode_at(git_dir: Path, rev: str, path: str) -> str:
    """The mode of the file `path` at `rev`: whether it runs, and whether it is a link."""
    return trust_sign.git_bytes(git_dir, "ls-tree", "--full-tree", rev, "--", path).decode().split(" ", 1)[0]


def compared_source(path: str, text: str, restore: dict[str, str], out: list[str]) -> str:
    """Translate whole identifiers only. A diagnostic or other string remains part of the evidence."""
    if not restore or not path.endswith(".rs"):
        return text
    previous = set(restore.values())

    def token(m: re.Match) -> str:
        if m[0] in previous:
            out.append(f"{path}: replay-sources: old identifier {m[0]} remains")
        return restore.get(m[0], m[0])

    def restore_token(m: re.Match) -> str:
        # Rust examples in doc attributes use library paths, just as ordinary Rust does.
        if m[0].startswith('"') and text[:m.start()].endswith(('#![doc = ', '#[doc = ')):
            return re.sub(r"\bcoral_\w+\b(?=::)", token, m[0])
        if m[0].startswith("use "):
            # A longer library name makes rustfmt wrap a previously single-line import and add a trailing comma.
            before = re.sub(r"\bcoral_\w+\b", token, m[0])
            flat = before.replace("{\n    ", "{").replace(",\n};", "};")
            return flat if len(before) < len(m[0]) and path.endswith(("/runner/packed.rs", "/runner/runs.rs")) else before
        return token(m)

    noise = claim_reach.NOISE
    wrapped = r"^use coral_\w+::(?:\w+::)*\{\n    \w+(?:, \w+)*,\n\};$"
    return re.sub(noise.pattern + "|" + wrapped + r"|\bcoral_\w+\b", restore_token, text, flags=noise.flags | re.M)


def code_of(path: str, text: str) -> str:
    """What `text` says without its comments and layout: Rust with each literal kept as it is, TOML as its values (its keys have no order),
    Python as its syntax tree, read as Python reads the file (a comment can name another encoding), with its first line if that names what runs
    it; a docstring counts, since a program can print or read it. Any other file, and one that cannot be read, is its text. So is one with
    a CR: an editor shows a new line there, and to rustc a comment goes on."""
    if "\r" in text:
        return text
    if path.endswith(".rs"):
        kept = claim_reach.NOISE.sub(lambda m: " " if m[0].startswith("/") else m[0].encode("unicode_escape").decode().replace(" ", "\0"), text)
        return " ".join(kept.split())
    if path.endswith(".toml"):
        try:
            return json.dumps(tomllib.loads(text), sort_keys=True, default=repr)
        except tomllib.TOMLDecodeError:
            pass
    if path.endswith(".py"):
        try:
            return (text.split("\n", 1)[0] if text.startswith("#!") else "") + "\n" + ast.dump(ast.parse(text.encode()))
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            pass
    return text


# What counts in a line of a script, by the quote that is open: an escape, what opens or closes one, a comment.
QUOTES = {"": r"""\\.|\$'|['"]|(?<![^\s;&|(])#""", "'": "'", '"': r"""\\.|\"""", "$'": r"""\\.|'"""}


def bare(text: str) -> str:
    """A workflow, a shell script or a Dockerfile without its lines that are only a comment. Such a line stays where it may be more: after a line
    that goes on, since there it ends the command; in a script, where a quote is open; in a workflow, whose scripts stand in quotes (`bash -c '..'`), with a mark that
    can close the quote and run a command, or that GitHub fills in, but not at the first column, where no script is; and one that names what runs the file or, in a
    Dockerfile, what reads it. All of a file with a here-document, a CR, or a folded block (`run: >`), whose lines are one."""
    lines = text.split("\n")
    if "\r" in text or re.search(r":[ \t]*>[-+0-9]*[ \t]*$", text, re.M) or any("<<" in ln.replace("<<<", "") for ln in lines if not ln.lstrip().startswith("#")):
        return text
    kept, goes_on, script, quote = [], False, text.startswith("#!"), ""
    for ln in lines:
        code = quote if script else ln[:1].isspace() and re.search(r"""['"`]|\$\(|\$\{\{""", ln)
        if goes_on or code or not re.match(r"\s*(#(?!!|\s*(syntax|escape|check)\s*=)|\Z)", ln):
            kept.append(ln)
            at = 0  # which quote is open at the end of the line; inside '..' a backslash is no escape, inside $'..' it is one
            while m := re.compile(QUOTES[quote]).search(ln, at):
                at = m.end()
                if m[0] == "#":
                    break
                if not quote and m[0] in QUOTES:
                    quote = m[0]
                elif quote and m[0] == quote[-1]:
                    quote = ""
        goes_on = ln.endswith("\\")
    return "\n".join(kept) + "\n"


def workflow(text: str) -> str:
    """A workflow as `bare` reads it, without the steps that guard the disk, as long as they are the ones of today; without the numbers that say how long and on how many
    CPUs a job runs (a part that is cut keeps its files owed, and one that judged nothing is red in coral-vacuity-judged); and without what the job `plan` hands to the
    controls alone."""
    disk = r"^      - name: Disk guard.*\n(?:        (?:env:|  GH_TOKEN: \$\{\{ github\.token \}\}|if: always\(\)|run: python3 \"\$GITHUB_WORKSPACE/ci/disk_guard\.py\"(?: --end)?)\n)+"
    text = re.sub(disk, "", bare(text), flags=re.M)
    return re.sub(r"^ +(?:(?:timeout-minutes|DEADLINE_S|CARGO_BUILD_JOBS|RUNNER_DOCKER_CPUS): *'?[0-9]+'? *(?:#.*)?|(?:shards|prices|controls_cut): \$\{\{ steps\.plan\.outputs\.\w+ \}\})\n",
                  "", text, flags=re.M)


def statements(text: str) -> str:
    """A Python file as its statements, one a line, in one layout, without its comments and the docstrings of its functions; its whole text when it cannot be read."""
    try:
        tree = ast.parse(text.encode())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:] or [ast.Pass()]
        return ast.unparse(tree) + "\n"
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return text


# How a file of LOCK_LINES is read before its lines are picked; one that is not here, as it stands.
READ_AS = {".github/workflows/coral-main-probes.yml": workflow, ".github/workflows/coral-main-verus.yml": workflow, ".github/workflows/coral-vacuity-judged.yml": workflow, "ci/select_crates.py": statements, "ci/proof_store.py": statements, "coral/tools/verus_results.py": statements, "coral/tools/affected.py": statements, "ci/main_verus_plan.py": statements, "ci/verus-oracle/Dockerfile": bare, "ci/image.sh": bare, "ci/in-image.sh": bare}


def manifest_says(text: str, new: bool = False) -> str:
    """What the manifest `text` says of MANIFEST_SAYS, the usual file of a library and the workspace's lints left out; its whole text when it is no TOML. That a `new`
    crate is verified, or is not, takes nothing back."""
    try:
        given = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return text
    said = {}
    for keys in MANIFEST_SAYS:
        at = given
        for key in keys:
            at = at.get(key) if isinstance(at, dict) else None
        if at is not None:
            said[".".join(keys)] = at
    if said.get("lib.path") == "src/lib.rs":
        del said["lib.path"]
    if isinstance(given.get("package"), dict) and said.get("lib.name") == str(given["package"].get("name")).replace("-", "_"):
        del said["lib.name"]
    said = {key: at for key, at in said.items() if key not in ("lib.proc-macro", "lib.proc_macro") or at is not False}
    if "package" in given and said.pop("lints", None) != {"workspace": True}:
        said["lints"] = given.get("lints")  # None too: a crate that names none takes none, not the workspace's
    if new and set(said.get("package.metadata.verus") or {}) <= {"verify"}:
        said.pop("package.metadata.verus", None)
    for table in (given, *(given.get("target") or {}).values()):
        for key, deps in table.items():
            for name, dep in deps.items() if key.endswith("dependencies") and isinstance(deps, dict) else ():
                if "vstd" in (name, dep.get("package") if isinstance(dep, dict) else None) and not (isinstance(dep, dict) and dep.get("workspace") is True):
                    said.setdefault("a vstd of its own", []).append([key, name, dep])
    return json.dumps(said, sort_keys=True, default=str)


def early_more(git_dir: Path, head: str, old: str, new: str) -> list[str]:
    """The functions that `new` has asked `early` and `old` had not, without one whose row only followed it: a row of the same name went, and the file that this row
    names has no such fn at `head`."""
    had, has = early(old), early(new)
    def followed(row: str) -> bool:
        name = row.rsplit("::", 1)[-1]
        return any(not re.search(rf"\bfn {re.escape(name)}\b", text_at(git_dir, head, "coral/" + x.split("::", 1)[0]) or "") for x in had - has if x.rsplit("::", 1)[-1] == name)
    return sorted(row for row in has - had if not followed(row))


def excused(path: str, text: str) -> dict[str, int | str]:
    """{the function that a row of the list `path` of EXCUSES names: how much it excuses}: a number, or a last day, where none is later than any
    (a row of three cells). The owner and the reason are left out: only a reader reads them. A row of another form is itself."""
    out = {}
    for ln in text.splitlines():
        if ln.strip() and not ln.startswith("#"):
            row = [x.strip() for x in ln.split("\t")]
            much = row[EXCUSES[path]] if len(row) == 4 else "none" if EXCUSES[path] == 2 and len(row) == 3 else ""
            if EXCUSES[path] == 1 and re.fullmatch("[0-9]+", much):
                much = int(much)
            elif EXCUSES[path] == 1 or not re.fullmatch("[0-9]{4}-[0-9]{2}-[0-9]{2}|none", much):
                row, much = [f"not a row: {ln}"], ""
            out[row[0]] = max(much, out.get(row[0], much))
    return out


def probes_run(text: str) -> str:
    """The commands that PROBES gives a vacuity probe, and its table `project`, which can leave functions, files and crates out of all probes; the whole text
    when it is no TOML."""
    try:
        whole = tomllib.loads(text)
        said = {k: v for k, v in (whole.get("verification") or {}).items() if k.startswith("vacuity") and k.endswith("command")}
        return json.dumps(said | ({"project": whole["project"]} if whole.get("project") else {}), sort_keys=True, default=repr)
    except (tomllib.TOMLDecodeError, AttributeError):
        return text


def early(text: str) -> set[str]:
    """The functions (`path::name`) that PROBES has asked before their first `reveal`s: requires that are false only by what these unfold are then not found."""
    try:
        return set(map(str, (tomllib.loads(text).get("verification") or {}).get("vacuity_before_reveals") or []))
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        return set()  # no TOML: probes_run gives the whole text


def blobs_of(git_dir: Path, blobs: dict[str, str]) -> dict[str, str]:
    """{name: the text of its blob}, by one read of them all: a git run for each takes over ten seconds."""
    raw = subprocess.run(["git", "-C", str(git_dir), "cat-file", "--batch"], input="".join(f"{b}\n" for b in blobs.values()).encode(), capture_output=True, check=True).stdout
    texts, at = {}, 0
    for name in blobs:
        eol = raw.index(b"\n", at)
        end = eol + 1 + int(raw[at:eol].split()[2])
        texts[name], at = raw[eol + 1:end].decode(), end + 1
    return texts


@lru_cache(maxsize=8)
def compiler_crates(git_dir: Path, tree: str) -> dict[str, str]:
    """{folder of a crate whose code runs inside the compiler when a crate of SERVED is built: the crate that needs it}, in the git tree `tree`: each proc
    macro and each build dependency on the way from one of these, with what they need. By `path`, as cargo takes a crate of our own, an optional one
    too; a dependency for tests is none. {} without any; RuntimeError when one of the manifests on the way is not there."""
    listed = (row.split("\t", 1) for row in trust_sign.git_bytes(git_dir, "ls-tree", "-r", "-z", "--full-tree", tree, "--", "coral").decode().split("\0") if row)
    blobs = {path.removesuffix("/Cargo.toml"): meta.split()[2] for meta, path in listed if path.endswith("/Cargo.toml")}
    if not (roots := sorted(x for x in blobs if f"{x}/".startswith(SERVED))):
        return {}
    texts = blobs_of(git_dir, blobs)

    def read(folder: str) -> dict:
        if folder not in texts:
            raise RuntimeError(f"what the server is built with is not known: {folder}/Cargo.toml is not there")
        return tomllib.loads(texts[folder])
    found, seen, todo, shared = {}, set(), [(x, x, False) for x in roots], None
    while todo:
        folder, by, inside = todo.pop()
        if (folder, inside) in seen:
            continue
        seen.add((folder, inside))
        given = read(folder)
        lib = given.get("lib") or {}
        inside = inside or bool(lib.get("proc-macro") or lib.get("proc_macro"))
        if inside:
            found.setdefault(folder, by)
        for table in (given, *(given.get("target") or {}).values()):
            for kind in ("dependencies", "build-dependencies", "build_dependencies"):
                for name, dep in (table.get(kind) or {}).items():
                    beside = folder
                    if isinstance(dep, dict) and dep.get("workspace") is True:
                        shared = (read("coral").get("workspace") or {}).get("dependencies") or {} if shared is None else shared
                        dep, beside = shared.get(name), "coral"
                    if isinstance(dep, dict) and "path" in dep:
                        todo.append((posixpath.normpath(f"{beside}/{dep['path']}"), folder, inside or kind != "dependencies"))
    return found


def in_compiler(git_dir: Path, base: str, head: str) -> tuple[dict[str, str], set[str]]:
    """(the compiler_crates of `head` that are none at `base`, those of both). The first ask once, with all they hold, when they come in: until
    then the server was not built with them, and their edits asked nobody. Of the others each source file asks."""
    trees = trust_sign.git_bytes(git_dir, "rev-parse", f"{base}^{{tree}}", f"{head}^{{tree}}").decode().split()
    was, now = (compiler_crates(git_dir, tree) for tree in trees)
    return {k: by for k, by in now.items() if k not in was}, was.keys() & now.keys()


def verus_reads(manifest: str) -> bool:
    """Whether a crate's manifest says `verify = true` where Verus reads it, in [package.metadata.verus]: the same line in another table, or in a text, is no proof."""
    try:
        at = tomllib.loads(manifest)
        for key in ("package", "metadata", "verus", "verify"):
            at = at[key]
    except (tomllib.TOMLDecodeError, KeyError, TypeError):
        return False
    return at is True


@lru_cache(maxsize=8)
def layers_at(git_dir: Path, tree: str) -> tuple[dict, dict[str, str]]:
    """({(kind, name): (file, table)} of strata.toml and config/layers/ in the git tree `tree`, with what stands outside a table under ("", key); {folder of a crate,
    from coral/: "plain" when no proof rests on it, "trusted", "proved" when Verus reads it, or "" }, by CLASSES and the manifests)."""
    rows = [row.split("\t", 1) for row in trust_sign.git_bytes(git_dir, "ls-tree", "-r", "-z", "--full-tree", tree, "--", "coral").decode().split("\0") if row]
    texts = blobs_of(git_dir, {claim_reach.as_today(path): meta.split()[2] for meta, path in rows if LAYERS.search(path) or claim_reach.as_today(path) == CLASSES or path.endswith("/Cargo.toml")})
    out = {}
    for path, text in texts.items():
        if LAYERS.search(path):
            try:
                given = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                given = {"cannot be read as TOML": digest("", text)}
            for kind, at in given.items():
                tables = at if isinstance(at, list) and at and all(isinstance(t, dict) for t in at) else None
                for n, t in enumerate(tables or ()):
                    key = (kind, f"{t.get('name')} in {t['dir']}" if kind == "crate" and "dir" in t else t.get("name", n))
                    out[key if key not in out else (*key, path, n)] = path, t
                if tables is None:
                    out["", kind] = path, at
    try:
        rule = tomllib.loads(texts.get(CLASSES, ""))["ast"]["rules"]["crate-classes"]
    except (tomllib.TOMLDecodeError, KeyError, TypeError):
        rule = {}
    crates = {}
    for path, text in texts.items():
        if path.endswith("/Cargo.toml") and path != "coral/Cargo.toml":
            at = path[len("coral/"):-len("/Cargo.toml")]
            crates[at] = ("plain" if at in (*rule.get("proposer", []), *rule.get("shell", [])) or at.startswith(("tests/", "tools/")) and at not in OF_TESTS else "trusted" if at in rule.get("trusted", []) else
                          "proved" if verus_reads(text) else "")
    return out, crates


def another(key: str, old: object, new: object) -> str:
    """That `key` says something else, with a digest of both: the lander carries a sign to each head that asks in the same words."""
    return f"`{key}` is another one ({digest(*(json.dumps(v, sort_keys=True, default=str) for v in (old, new)))[:8]})"


def held(layer: dict, crates: dict[str, str]) -> dict[str, str]:
    """The crates that live where `layer` says, with their class."""
    def under(place: str, crate: str) -> bool:
        return bool(re.match("/".join("[^/]+" if re.search(r"[*{]", part) else re.escape(part) for part in place.split("/")) + r"(/|\Z)", crate))
    return {c: how for c, how in crates.items() if under(layer.get("dir", ""), c) and not any(under(x, c) for x in layer.get("exclude_dirs", []))}


def loosened(kind: str, old: dict, new: dict, free: set[str]) -> list[str]:
    """What the table `new` allows, or no longer checks, that `old` did not. To use a layer or an outside crate of `free` is no right."""
    said = []
    for key in sorted({*old, *new}):
        a, b = old.get(key), new.get(key)
        if a == b or key == "allow_empty" or key == "report_unused" and b is not False:
            continue
        if key in GIVES or key == "exclude_dirs" and kind == "crate":
            if b is None:
                said += [f"no `{key}`: everything may be used"] if key in OPEN else []
            elif not (a is None and key in OPEN):
                said += [f"`{key}` has {x}" for x in sorted({*b} - {*(a or ())} - (free if key in ("may_depend_on", "external_allow") else set()))]
        elif key in TAKES or key == "exclude_dirs" and kind == "layer":
            said += [f"`{key}` has {x} no more" for x in sorted({*(a or ())} - {*(b or ())})]
        elif key in TIGHT:
            said += [f"`{key}` is not true any more"] if a is True else []
        elif not (key == "dir" and kind == "layer" and a and b and b.startswith(a + "/")):
            said.append(another(key, a, b))
    return said


@lru_cache(maxsize=8)
def layer_asks(git_dir: Path, base: str, head: str) -> dict[str, list[str]]:
    """{file of LAYERS: each right that it gives at `head` and not at `base`, and each check that is gone}, for the layers on whose crates a proof rests, and for
    every rule that is no layer. That a proved crate may use another proved one is no right: Verus reads both."""
    (was, crates0), (now, crates1) = (layers_at(git_dir, rev) for rev in (base, head))
    free = LEAF | {key[1] for key, (_, t) in now.items() if key[0] == "layer" and {*held(t, crates1).values()} == {"proved"}}
    out = defaultdict(list)
    for key in sorted({*was, *now}, key=str):
        kind, name = key[:2]
        (path, new), (path0, old) = now.get(key, (None, None)), was.get(key, (None, None))
        if new == old:
            continue
        if kind == "":
            out[path or path0] += [] if name in TIGHT and new is True else [another(str(name), old, new)]
        elif kind == "layer" and all({*held(t, crates).values()} == {"plain"} or t.get("dir", "").startswith(("tests", "tools")) and t.get("dir") not in OF_TESTS for t, crates in ((old, crates0), (new, crates1)) if t):
            continue
        elif new is None:  # not when its crates went too
            out[path0] += [f"{kind} {name} is gone"] if kind != "layer" or held(old, crates1) else []
        elif old is None and kind == "layer":
            own = {k: new[k] for k in ("name", "dir", "report_unused") if k in new} | {"may_depend_on": [name], "external_allow": [], "external_build": True}
            out[path] += [f"{kind} {name}, new: {x}" for x in loosened(kind, own, new, free)]
        elif old is None:
            out[path] += [f"{kind} {name} is new ({digest('', json.dumps(new, sort_keys=True, default=str))[:8]})"] if kind not in ("crate", "workspace") else []
        else:
            out[path] += [f"{kind} {name}: {x}" for x in loosened(kind, old, new, free)]
    return {path: why for path, why in out.items() if why}


def rules_at(git_dir: Path, tree: str) -> dict[str, tuple[str, dict]]:
    """{name of a rule: (its file, the rule)} of the files of RULES in the git tree `tree`."""
    rows = [row.split("\t", 1) for row in trust_sign.git_bytes(git_dir, "ls-tree", "-z", "--full-tree", tree, "--", "coral/config/lint-rules/", claim_reach.MOVED_FOLDERS["coral/config/lint-rules"] + "/", ALL_RULES).decode().split("\0") if row]
    out = {}
    for path, text in blobs_of(git_dir, {claim_reach.as_today(path): meta.split()[2] for meta, path in rows if RULES.search(path)}).items():
        try:
            given = tomllib.loads(text)
            if path == ALL_RULES:
                out[path] = path, {"include": given.pop("include", []), **given.pop("ast", {}), **given}
                continue
            rules = given["ast"].pop("rules")
            if any(given.pop("ast")) or given or not all(isinstance(r, dict) for r in rules.values()):
                raise ValueError
            out |= {name: (path, rule) for name, rule in rules.items()}
        except (tomllib.TOMLDecodeError, KeyError, TypeError, AttributeError, ValueError):
            out[path] = path, {"has a form that the guard does not read": digest("", text)}
    return out


def defined(git_dir: Path, rev: str, name: str, path: str = "coral") -> bool:
    """Whether a fn `name` stands in a Rust file under `path` at `rev`."""
    got = subprocess.run(["git", "-C", str(git_dir), "grep", "-qE", rf"\bfn +{re.escape(name)}\b", rev, "--", f":(top,glob){path}" if path.endswith(".rs") else f":(top,glob){path}/**/*.rs"], capture_output=True)
    if got.returncode > 1:
        raise RuntimeError(f"git grep at {rev}: {got.stderr.decode().strip()}: whether `{name}` is still there is not known")
    return not got.returncode


def one_of(some: Counter, name: object) -> bool:
    """Takes one `name` out of `some`, if there is one: a fn that moved explains one row and not each of its name."""
    some[name] -= (got := some[name] > 0)
    return got


def lets_through(old: dict, new: dict, asked: Callable[[str], bool], there: Callable[..., bool]) -> list[str]:
    """What the rule `new` lets through and `old` did not. A file whose own text asks (`asked`) may be spared: what it does with that is asked there. A
    function that is defined nowhere any more (`there`) needs no rule, and a function that moved with its line has no right more."""
    said = []
    for key in sorted({*old, *new} - SAYS):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        if key in SPARES | JUDGES and all(isinstance(v, list | None) for v in (a, b)):
            rows = lambda v: {json.dumps(e.get("name", e) if isinstance(e, dict) else e, sort_keys=True): e for e in v or ()}  # noqa: E731
            was, now = rows(a), rows(b)
            if key in PLACES and None in (a, b):
                said += [f"`{key}` is new: it judges {', '.join(map(str, b))} alone"] if a is None else []
            elif key in JUDGES:
                said += [f"`{key}` has {k.strip(chr(34))} no more" for k, e in was.items() if k not in now and not (key == "constructors" and isinstance(e, dict) and e.get("function") and not there(e["function"]))]
                said += [f"{k.strip(chr(34))}: {x}" for k in was.keys() & now.keys() if was[k] != now[k] for x in (lets_through(was[k], now[k], asked, there) if isinstance(was[k], dict) and isinstance(now[k], dict) else [another("row", was[k], now[k])])]
            else:
                moved = Counter(e["item"] for k, e in was.items() if k not in now and isinstance(e, dict) and {"item", "file"} <= e.keys() and not there(e["item"], f"coral/{e['file']}"))
                said += [f"`{key}` has {k.strip(chr(34))}" for k, e in now.items() if k not in was and not (isinstance(e, dict) and one_of(moved, e.get("item"))) and not asked(str(e.get("file") if isinstance(e, dict) else e))]
            if len(rows(b)) != len(b or ()):
                said.append(f"`{key}` has two of one name: {another(key, a, b)}")
        elif not (key in TIGHT and b is True or key in WIDE and b is False):
            said.append(another(key, a, b))
    return said


@lru_cache(maxsize=8)
def rule_asks(git_dir: Path, base: str, head: str) -> dict[str, list[str]]:
    """{file of RULES: what a rule of it lets through at `head` and not at `base`}. A new rule refuses more; one that goes lets through all that it judged."""
    was, now = rules_at(git_dir, base), rules_at(git_dir, head)
    listed = trusted_paths(git_dir, head)
    asked = lambda at: bool(in_lock(f"coral/{at}") or REPLAY_PATHS.search(f"coral/{at}") or trusted(f"coral/{at}", *listed)) and not re.search(r"[*?{\[]", at)  # noqa: E731

    def there(name: str, path: str = "coral") -> bool:  # a fn that the base has not either is not ours: its line guards calls all the same
        return defined(git_dir, head, name, path) or path == "coral" and not defined(git_dir, base, name)
    out = defaultdict(list)
    for name in sorted({*was, *now}):
        (path0, old), (path, new) = was.get(name, (None, None)), now.get(name, (None, None))
        if new == old:
            continue
        if old is None:
            out[path] += [f"{name}: {k} ({new[k]})" for k in new if " " in k]
        elif new is None and "constructors" not in old:
            out[path0].append(f"rule {name} is gone")
        else:
            gone = {**old, "constructors": []} if new is None else new
            out[path or path0] += [f"{name}: {x}" for x in lets_through(old, gone, asked if name != ALL_RULES else lambda at: False, there)]
    return {path: why for path, why in out.items() if why}


def input_why(git_dir: Path, base: str, head: str, path: str) -> str | None:
    """Why the change of `path` asks, when it is an input of the build or of the judge; None for any other file."""
    if LAYERS.search(path):
        return "; ".join(layer_asks(git_dir, base, head).get(path, [])) or None
    if RULES.search(path):
        return "; ".join(rule_asks(git_dir, base, head).get(path, [])) or None
    came, kept = in_compiler(git_dir, base, head)
    if JUDGE.search(path):
        return JUDGE_ASK
    if path.endswith("Cargo.toml"):
        if by := came.get(path.removesuffix("/Cargo.toml")):
            return f"the server is built with this crate from now on, by {by}, and its code runs inside the compiler: all of its source is asked"
        try:
            a, b = (json.loads(manifest_says(text_at(git_dir, rev, path) or "")) for rev in (base, head))
        except json.JSONDecodeError:
            return "it cannot be read as TOML, so what it puts in a crate's place is not known"
        return ", ".join(f"`{key}`" for key in sorted({*a, *b}) if a.get(key, "") != b.get(key, "")) or None
    if any(path.startswith(f"{x}/src/") for x in kept):
        return "it runs inside the compiler when the server is built, and can write code"
    return next((why for files, why in INPUTS if files.search(path)), None)


def for_tests_alone(tree: claim_reach.Tree, folder: str) -> set[str]:
    """The files under `folder` that are a part of the crate's tests alone: each line that names one is a `#[cfg(test)] mod`, by its name or by `#[path]`. A name in any other
    text (`include!`, a `cfg_attr`) makes it a part of the build; what such a file itself names does not count."""
    here = {path: text for path, text in tree.text.values() if path.startswith(folder)}
    only, too, texts = {x for x in tree.tests if x.startswith(folder)}, set(), {}
    for path, text in here.items():
        s, at, texts[path] = claim_reach.blank(text), posixpath.dirname(path), re.findall(r'([\w-]+\.rs)"', text)
        for m in claim_reach.MOD.finditer(s):
            attrs = claim_reach.attrs_at(s, m.start())[1]
            named = next((x[8:-2] for x in attrs if x.startswith("#[path=")), None)
            alone = claim_reach.SIDE[0] in attrs and not m[0][:1].isspace()
            files = {posixpath.normpath(f"{at}/{named}")} if named else {f"{d}/{m[1]}{end}" for d in (at, path[:-3]) for end in (".rs", "/mod.rs")}
            (only if alone else too).update(files)
            if named and (said := posixpath.basename(named)) in texts[path]:
                texts[path].remove(said)
    said = {x for path, names in texts.items() if path not in only - too for x in names}
    return {x for x in only - too if posixpath.basename(x) not in said}


def lock_changes(git_dir: Path, base: str, head: str, files: list[str], trees: tuple[claim_reach.Tree, ...] = ()) -> tuple[dict[str, str], list[str]]:
    """({file of the lock among `files` that needs the Core lead's sign: a digest of both sides' whole text}, [those whose comments or
    layout alone changed]). Of a file of LOCK_LINES those lines alone are read, of a manifest what MANIFEST_SAYS names, of a list of
    EXCUSES the rows that excuse more, of LAYERS the rights that are added, of RULES what they let through, and of PROBES the commands of a vacuity probe, what no probe looks at, and the functions more that are asked early. Of a crate that runs inside the compiler
    the files that in each of `trees` that has them are there for its tests alone (for_tests_alone) are no part."""
    claim_reach.homes(git_dir, head, base)  # refuses a folder of rules, layers or faults that is moved by half, or gone, whatever else the change edits
    asks, listed = {}, []
    was, now = trusted_paths(git_dir, base), trusted_paths(git_dir, head)
    if gone := sorted(was[0] - now[0]) + sorted(now[1] - was[1]):  # a path that is trusted and asks no more
        asks[INVENTORY] = digest("\n".join(gone), "")
    came, kept = in_compiler(git_dir, base, head)
    alone = [{x for f in kept if any(p.startswith(f"{f}/src/") for p in files) for x in for_tests_alone(t, f"{f}/src/")} for t in trees]
    tests = {x for quiet in alone for x in quiet if all(x in q or x not in {p for p, _ in t.text.values()} | t.tests for q, t in zip(alone, trees))}
    source = lambda folder: trust_sign.git_bytes(git_dir, "rev-parse", f"{head}:{folder}").decode()  # noqa: E731
    asks |= {f"{folder}/Cargo.toml": digest("", source(folder)) for folder in came}
    if any(LAYERS.search(f) for f in files):
        asks |= {path: digest("\n".join(why), "") for path, why in layer_asks(git_dir, base, head).items()}
    if any(RULES.search(f) for f in files):
        asks |= {path: digest("\n".join(why), "") for path, why in rule_asks(git_dir, base, head).items()}
    was_at = {path: kept_at(git_dir, base, path) for path in files}
    # What went to release/replays is compared there; one that went nowhere is lost, and asks at its old place.
    moved = {at for path, at in was_at.items() if at != path and text_at(git_dir, base, at) is not None and text_at(git_dir, head, path) is not None and text_at(git_dir, head, at) is None}
    for path in files:
        if path in asks or path in moved:
            continue
        whole = in_lock(path) or path.endswith(".rs") and path not in tests and any(path.startswith(f"{x}/src/") for x in kept) or REPLAY_PATHS.search(path) or trusted(path, *was) or trusted(path, *now)
        if not (whole or path in LOCK_LINES or MANIFEST.search(path) or path in EXCUSES or path == PROBES):
            continue
        old, new = text_at(git_dir, base, was_at[path]), text_at(git_dir, head, path)
        if not whole:  # a part of the file alone
            if path in LOCK_LINES:
                a, b = ("\n".join(m[0].strip() for m in LOCK_LINES[path].finditer(READ_AS.get(path, str)(text or ""))) for text in (old, new))
            elif path in EXCUSES:
                had, has = excused(path, old or ""), excused(path, new or "")
                a, b = "", "\n".join(sorted(f"{k}\t{v}" for k, v in has.items() if k not in had or had[k] < v))
            elif path == PROBES:
                a, b = probes_run(old or ""), "\n".join([probes_run(new or ""), *early_more(git_dir, head, old or "", new or "")])
            else:
                a, b = manifest_says(old or ""), manifest_says(new or "", new=old is None)
            if a != b:
                asks[path] = digest(a, b)
            continue
        # Another mode asks, whatever else changed: a file that runs now, or a link to another file.
        same_mode = old is not None and new is not None and mode_at(git_dir, base, was_at[path]) == mode_at(git_dir, head, path)
        if same_mode and old == new:
            continue  # only its place is another one
        if same_mode and code_of(path, old) == code_of(path, new):
            listed.append(path)
        else:
            asks[path] = digest(old or "", new or "")
    return asks, listed


def measure(git_dir: Path, base: str, head: str, whole: bool = True) -> tuple[dict[str, str], list[str], str]:
    """({what needs the Core lead's sign: a digest of its change}, [changed definitions that ask for none], what was read) between
    `base` and `head`, over everything the release claim assumes and concludes: by full path, each definition the roots reach
    at `head` whose text is not `base`'s. The roots: claim_roots.toml's, every fn that uses a theorem of its `ends`
    (Tree.above), what each server's root shows (Tree.shown), each open statement that one of these takes through a type parameter (Tree.open_statements), and the predicate of every premise row (Tree.row_premises), which asks wherever it is defined. A
    definition that only moved (the same name and text, gone from its old path) is no change, unless it leaves the `sign`
    directories. A root dropped from the list, and a root whose fn is gone, are asks. The digest is of both sides' text, so a
    sign holds for another head exactly when that head makes the same change. With `whole`, the files of the ledger and
    of the lock too (ledger_changes, lock_changes), and RuntimeError when the answer
    would not be of the whole claim: a listed root, a row's predicate or a name the claim reads is defined nowhere, or a
    `sign` directory holds no source."""
    if whole:
        claim_reach.homes(git_dir, head, base)  # before the short way out: a planted fault or a plain rule left at an old place is in none of the paths below
    files = changed_files(git_dir, base, head)
    by_right = lambda f: LAYERS.search(f) or RULES.search(f)  # noqa: E731
    if all(by_right(f) for f in files if PREMISE_PATHS.search(f)):  # what the layers and the rules say does not need the claim read, which takes over ten seconds
        asks, listed = lock_changes(git_dir, base, head, files) if whole and any(map(by_right, files)) else ({}, [])
        return asks, listed, "no file the claim reads is changed" + "".join(f"\n    {f}: {input_why(git_dir, base, head, f)}" for f in sorted(asks))
    asks: dict[str, str] = {}
    was, now = roots_at(git_dir, base), roots_at(git_dir, head)
    # The base's roots too, so a change that drops one is still measured from it; main's (ROOTS), so an old head is not
    # measured by an old list.
    roots = {k: sorted({*was.get(k, []), *now.get(k, []), *ROOTS.get(k, [])}) for k in LISTS}
    t0, t1 = (claim_reach.Tree(git_dir, rev) for rev in (base, head))
    last = lambda key: key.rsplit("::", 1)[-1]  # noqa: E731
    faults = []
    ledger, unasked, rows_why = ledger_changes(t0.rows, t1.rows) if whole else ({}, [], [])
    lock, lock_unasked = lock_changes(git_dir, base, head, files, (t0, t1)) if whole else ({}, [])
    asks |= ledger | lock
    unasked += lock_unasked
    for t in (t0, t1):
        t.rows = {path: text for path, text in t.rows.items() if row_of(text)}  # one that is no row names no predicate: its file asks
        t.outside = set(roots["outside"])
    roots["contracts"] = sorted({*roots["contracts"], *t0.shown(), *t1.shown()})  # what each server's root shows is found, not listed
    for t in (t0, t1):
        for key in roots["contracts"]:
            t.add_contract(key)
    # A theorem that moved keeps its name and has its new path in the head's list.
    dropped = [f"{k} {x}" for k in LISTS[:-1] for x in set(was.get(k, [])) - set(now.get(k, []))
               if k == "sign" or (x not in now.get("sign", []) if k == "coming" else not any(last(x) == last(y) for y in now.get(k, [])))]
    dropped += [f"outside {x}" for x in now.get("outside", []) if x not in was.get("outside", []) and x not in ROOTS.get("outside", [])]
    if dropped:
        asks.setdefault(ROOTS_FILE, digest("dropped", "\n".join(sorted(dropped))))
    signed = lambda file: file.startswith((*roots["sign"], *roots["coming"]))  # noqa: E731
    want = now or ROOTS
    faults += [f"root {x} of {ROOTS_FILE} is defined nowhere; if it moved, edit its line" for k in ("premises", "conclusions", "contracts")
               for x in want.get(k, []) if x not in t1.defs]
    faults += [f"`ends` names {x}, which is no root of `contracts`" for x in want.get("ends", []) if x not in want["contracts"]]
    faults += [f"`sign` directory {x} of {ROOTS_FILE} holds no source file" for x in want["sign"]
               if not any(f.startswith(x) for f, _ in t1.text.values())]
    rows = t1.row_premises()
    faults += [f"premise row {row}: its predicate is defined nowhere" for row, keys in rows.items() if not keys]
    ends = [x for x in roots["ends"] if x in t0.defs or x in t1.defs]
    for t in (t0, t1):
        for key in {k for x in ends for k in t.above(x)}:
            t.add_contract(key)
            roots["contracts"].append(key)
    # What a contract is proved from and nobody has proved. One that goes asks nothing: the proof stands without it, or by its proof.
    was_open, is_open = (t.open_statements(roots["contracts"]) for t in (t0, t1))
    opened = {key for t, keys in ((t0, was_open), (t1, is_open)) for key in keys if t.add_contract(key)}
    # One that is not proved and is read no more: its trait got code of its own, or no contract takes it. Asked once, here.
    asks |= {key: digest("open, and read no more", "") for key in set(was_open) - set(is_open) if t1.unproved(key)}
    listed_roots = {*roots["premises"], *roots["conclusions"], *roots["contracts"], *t0.axioms, *t1.axioms}
    starts = {k for k in listed_roots | opened | {k for keys in (*rows.values(), *t0.row_premises().values()) for k in keys} if k in t1.defs}
    gone = defaultdict(set)
    for k, text in t0.defs.items():
        if k not in t1.defs:
            gone[last(k)].add((text, signed(t0.file[k]), k))
    asks |= {k: digest("gone", "") for k in listed_roots
             if k in t0.defs and k not in t1.defs and not any(t1.defs[x] == t0.defs[k] for x in listed_roots if last(x) == last(k) and x in t1.defs)}
    listed, why, reached = [*unasked], [], t1.reach(sorted(starts))
    for key in {x for asked in t1.asked.values() for x in asked}:  # the walk of the head took these contracts as definitions; without the base's one that nobody changed would be new
        t0.add_contract(key)
    if replay := sorted(f for f in lock if REPLAY_PATHS.search(f)):
        why.append(f"{len(replay)} file(s) that make or launch a replayed graph: {names(replay)}: {REPLAY_ASK}")
    lists = [trusted_paths(git_dir, rev) for rev in (base, head)] if lock else []
    ours = [f for f in {*lock} - {*replay} if in_lock(f) or f != INVENTORY and not any(trusted(f, *x) for x in lists)]
    if rest := sorted(ours):
        why.append(f"{len(rest)} file(s) of the server's lock: {names(rest)}")
        why += [f"{f}: {said}" for f in rest if (said := input_why(git_dir, base, head, f))]
    if code := sorted({*lock} - {*replay, *ours}):
        why.append(f"{len(code)} file(s) of the trusted code, by {INVENTORY}: {names(code)}")
    if rows_why:
        why.append(f"{len(rows_why)} file(s) of the premise ledger: " + "; ".join(rows_why[:MAX_LISTED])
                   + (f"; and {len(rows_why) - MAX_LISTED} more" if len(rows_why) > MAX_LISTED else ""))
    for key in sorted(reached):
        old, new, before = t0.defs.get(key), t1.defs[key], gone[last(key)] if key not in t0.defs else set()
        if t1.reads[key][0][2] and (own := {x for x in before if x[2].split("::")[-2:] == key.split("::")[-2:]}):
            before = own  # a method moves with its type
        # Its old place asked: it asks once more, on leaving, also when its crate moved whole and it has the same path.
        leaves = not signed(t1.file[key]) and (key in t0.file and signed(t0.file[key]) or any(s for _, s, _ in before))
        # Where the text is the same, the names in it may stand for other things: an import, a re-export or a glob changed.
        same = [key] if old == new else [k for text, _, k in before if text == new]
        if t1.reads[key][0][2] and old is None and len({text for text, *_ in before}) > 1:
            same = []  # of two that went, the text does not say which this is
        turned = min((claim_reach.turned(t0, k, t1, key) for k in same), key=len, default=[])
        if same and not turned and not leaves:
            continue
        if turned:
            why.append(f"{key} says the same and means another thing: {'; '.join(turned)}")
        if key in starts or leaves or signed(t1.file[key]):
            asks[key] = digest(old or "", "\0".join((new, *(turned if same else claim_reach.turned(t0, key, t1, key)))))
        else:
            listed.append(key)
    # The last net: a file that holds a definition the claim reads, or declares its module, changed in a way nothing above names. It asks beside
    # any other ask, whose sign says nothing of it.
    mods = {t1.reads[k][0][0] for k in reached}
    texts = [{f: x for f, x in t.text.values()} for t in (t0, t1)]
    holds = {t1.file[k] for k in reached}
    lost = sum((claim_reach.rest(x)[0] - claim_reach.rest(texts[1].get(f, ""))[0] for f, x in texts[0].items() if f in set(files)), Counter())
    for file in sorted({*holds, *(t1.text[m[:i]][0] for m in mods for i in range(1, len(m)) if m[:i] in t1.text)} & set(files)):
        turned = claim_reach.strange(texts[0][file], texts[1][file], file not in holds) if file in texts[0] else claim_reach.conditions(texts[1][file], lost, file not in holds)
        if turned:
            asks[file] = digest("not understood", "\0".join(turned))
            why.append(f"{file}: changed, not understood as a change of the claim: {'; '.join(turned)[:300]}")
    faults += dict.fromkeys(t1.unread)
    faults += [f"`{name}`, read by {min(by)}, is defined nowhere: import it by name, or list it under `outside` in {ROOTS_FILE}"
               for name, by in sorted(t1.unknown.items())]
    if faults and whole:
        more = f" and {len(faults) - 4} more" if len(faults) > 4 else ""
        raise RuntimeError("the release claim was not read whole: " + "; ".join(faults[:4]) + more)
    return asks, listed, (f"read {len(reached)} definitions from {len(starts)} roots, {sum(signed(t1.file[k]) or k in starts for k in reached)} "
                          f"of them the Core lead's: {len(asks)} ask for a sign, {len(listed)} more changed and ask for none" + "".join(f"\n    {w}" for w in why))


def claim_changes(git_dir: Path, base: str, head: str) -> tuple[dict[str, str], list[str]]:
    """measure's asks, and what it lists only."""
    return measure(git_dir, base, head)[:2]


def premise_changes(git_dir: Path, base: str, head: str) -> dict[str, str]:
    """measure's asks alone, for a caller that sets ROOTS and roots_at to a list of its own and judges itself what that list
    misses (the Velocity lander's core/spec review)."""
    return measure(git_dir, base, head, whole=False)[0]


def unread_by_main(git_dir: Path, main: str, base: str, head: str) -> str | None:
    """Why the guard as it is at `main` cannot read `head`; None when it can, or when no tool of the lock is changed: each that the guard is made of is one. The lander measures
    a head with main's guard, so that no change weakens its own judge: a list that needs a new reader lands after that reader."""
    if not any(f.startswith("coral/tools/") and f.endswith((".py", ".toml")) and in_lock(f) for f in changed_files(git_dir, base, head)):
        return None
    with tempfile.TemporaryDirectory(prefix="needs-sign-main.") as d:
        todo, seen = ["needs_sign.py", "claim_roots.toml"], set()
        while todo:
            name = todo.pop()
            if name in seen or (text := text_at(git_dir, main, f"coral/tools/{name}")) is None:
                continue
            seen.add(name)
            (Path(d) / name).write_text(text)
            todo += [f"{m}.py" for m in re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M)]
        if "needs_sign.py" not in seen:
            return None
        got = subprocess.run([sys.executable, f"{d}/needs_sign.py", "--premises", base, head, "--git-dir", str(git_dir)], capture_output=True, text=True)
        return None if got.returncode == 0 else (got.stderr.strip().splitlines() or [f"exit {got.returncode}"])[-1]


def digest(old: str, new: str) -> str:
    return hashlib.sha256(f"{old}\0{new}".encode()).hexdigest()[:16]


def trust_line(body: str, rows: list[str]) -> bool:
    """Whether the body's one trust line names exactly `rows`, by trust_sign's own reading of the body."""
    return sorted(trust_sign.signed_assumptions(body)[0] or ()) == rows


def asking(asks: list[str], unasked: list[str], all_: bool) -> list[str]:
    """The one list a reader classes: each name that asks, in full. What changed and asks for none is only counted, or stands behind a heading of its own with `--all`: two lists of
    ten names side by side, the wrong one the easier to read, are misread.
    No line of the first list starts with four spaces: the lander takes those for the tool's words to the signer (land.py tool_says)."""
    out = [f"  THESE {len(asks)} ASK FOR A SIGN. The reader's PASS classes each by its name, SAME, STRONGER, WEAKER or NEW:"] if asks else []
    out += [f"  {n}. {key}: class?" for n, key in enumerate(asks, 1)]
    if unasked and all_:
        out += [f"  NOT THESE {len(unasked)}: they changed, ask for no sign and want no class:", *(f"       (not asked) {key}" for key in unasked)]
    return out


def assumed(ws: Path, base: str, head: str) -> subprocess.Popen:
    """assumed_changes.py on its way: which of these changes wait for a sign, by the one rule that the lander asks as well. A process of its own, beside the measure above, or the two are too long for the bar."""
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "assumed_changes.py"), base, head, "--git-dir", str(ws)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def held_of(run: subprocess.Popen) -> dict[str, str]:
    out, err = run.communicate()
    if run.returncode:
        raise RuntimeError((err.strip().splitlines() or [f"assumed_changes.py: exit {run.returncode}"])[-1])
    return json.loads(out)


ANSWER_BY = ("assumed_changes.py", "claim_reach.py", "needs_sign.py")


def answer_line(held: dict[str, str]) -> str:
    """The same answer for the lander, which takes it from the check's log when its own copies of these programs, main's, are the ones that made it, and counts for itself when they are not: {program: the first digits of its text's sha256}."""
    here = Path(__file__).resolve().parent
    return "  ASSUMED-CHANGES: " + json.dumps({"by": {f: hashlib.sha256((here / f).read_bytes()).hexdigest()[:12] for f in ANSWER_BY}, "changes": held}, sort_keys=True)


def names(xs: list[str]) -> str:
    more = len(xs) - MAX_LISTED
    return ", ".join(xs[:MAX_LISTED]) + (f" and {more} more" if more > 0 else "")


def block(rows: list[str], read_body, premises: list[str] | None = None) -> list[str]:
    """The NEEDS-SIGN block. `read_body()` gives (body, source), body None when unreadable; called only when the body
    line is asked for."""
    body, source = read_body() if rows else ("", "")
    have = f"the body ({source}) has it; the gate checks its sha"
    lacks = "missing from the body" if body is not None else f"the body cannot be read ({source})"
    asks, todo = [], 0
    if rows:
        want = f"Core lead: {', '.join(f'{r} <{chr(124).join(trust_sign.CLASSES)}>' for r in rows)}, signed at <head sha>"
        ok = body is not None and trust_line(body, rows)
        todo += not ok
        asks.append(f"  trust assumptions {names(rows)}: the Core lead signs `{want}`: {have if ok else lacks}")
    if premises:
        todo += 1
        asks.append(f"  open premises, {len(premises)}: what the release claim assumes changes; the lander arms this once the "
                    f"Core lead has recorded `core_sign.sh <PR> <head sha> premise '{len(premises)} <what changes>'`")
    if not asks:
        return ["NEEDS-SIGN: none (no trust assumption or allowlist edit, no open premise added or redefined)"]
    head = (f"NEEDS-SIGN: {todo} lead action(s) before this pull request can arm" if todo else
            "NEEDS-SIGN: every body line is present; nothing left for a lead")
    return [head + " (advisory: the bar verdict does not depend on it)", *asks]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", type=Path)
    ap.add_argument("--base")
    ap.add_argument("--premises", nargs=2, metavar=("BASE", "HEAD"))
    ap.add_argument("--git-dir", type=Path)
    ap.add_argument("--all", action="store_true", help="also name what changed, is read by the release claim and asks for no sign")
    a = ap.parse_args(argv)
    if a.premises:  # the lander's read: one JSON object, or exit 2 and no object
        gc.disable()  # one short run that keeps nearly all it makes: collections took an eighth of it
        try:
            with claim_reach.view(a.git_dir or a.workspace, *a.premises) as (git_dir, (base, head)):
                asks, listed, read = measure(git_dir, base, head)
            print(f"needs_sign.py --premises: {read}", file=sys.stderr)
            print("".join(f"{line}\n" for line in asking(sorted(asks), listed, a.all)), end="", file=sys.stderr)
            print(json.dumps(asks, sort_keys=True))
        except Exception as e:  # noqa: BLE001
            print(f"needs_sign.py --premises: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        return 0
    if not (a.workspace and a.base):
        ap.error("--workspace and --base are required")
    from cap_delta import read_pr_body  # noqa: PLC0415

    cache: list[tuple[str | None, str]] = []

    def body_once() -> tuple[str | None, str]:
        if not cache:
            cache.append(read_pr_body())
        return cache[0]

    def late(*_) -> None:  # the bar's `timeout`: without a word its reader would not know why there is no answer
        print("NEEDS-SIGN: unknown (no answer within the bar's time limit, on a loaded host). Ask by hand, about 20 s: "
              f"python3 coral/tools/needs_sign.py --workspace {a.workspace} --base {a.base}", flush=True)
        os._exit(2)
    signal.signal(signal.SIGTERM, late)
    try:
        own = trust_sign.change_base(a.workspace, a.base, "HEAD")
        # A second whole measure, by main's guard, when this change edits the guard: beside the first one, or the two are too long for the bar.
        by_main = ThreadPoolExecutor(1).submit(unread_by_main, a.workspace, a.base, own, "HEAD")
        waits = assumed(a.workspace, own, "HEAD")
        rows = trust_sign.touched_assumptions(a.workspace, own, "HEAD")
        with claim_reach.view(a.workspace, own, "HEAD") as (git_dir, (base, head)):
            asks, listed, read = measure(git_dir, base, head)
        held = held_of(waits)
        told = sorted(set(asks) - set(held))
        lines = block(rows, body_once, sorted(held)) + asking(sorted(held), [*told, *listed] if a.all else [], a.all)
        if told:
            lines.append(f"  changed, and waits for no sign, {len(told)}: files of the lock, what the claim concludes, new names; the Core lead reads them behind the landing" + ("" if a.all else " (--all names them)"))
        lines.append(f"  the release claim, to copy into the pull request's body: {read}")
        lines.append(answer_line(held))
        if why := by_main.result():
            lines.append(f"  LAND THE TOOL FIRST: the lander measures this head with main's needs_sign.py and claim_reach.py, which cannot read it: {why}")
    except Exception as e:  # noqa: BLE001  (a report: any fault is `unknown`, never a traceback in the bar)
        print(f"NEEDS-SIGN: unknown (tools/needs_sign.py: {type(e).__name__}: {e})")
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
