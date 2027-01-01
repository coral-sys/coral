#!/usr/bin/env python3
"""verus-lint ast with diff-scoped count caps and the trusted code's growth check: tools/lint.sh gate ast.

A count cap limits a number that grows with the whole tree (a crate's lines). When main
is already over such a cap, an absolute check fails every pull request, including ones that never touch the
crate. So with a base revision, a finding of a diff-scoped count cap (every `size`, `size-<crate>` and
`size-hard[-<slug>]` instance) is kept only if the pull request makes that count worse: its key is not among the
base's findings (a new file or crate over the cap, or one that crossed the cap in this change), or its count on head
is higher than on base. A finding
dropped this way is printed as a NOTE. Keys are paths, so renaming an over-cap file makes a new key over the cap and
fails: that forces the split. The main watcher runs lint.sh without a base, where every cap is absolute, and names the
commit that crossed it. With a base, the hard file ceiling's per-file list (size-hard-<slug>) only shrinks
(hard_ratchet), the rule on plain calls and the crate classes it reads are not loosened (plain_ratchet), nor are the crate
tiers (tier_ratchet: no new exception, and the rule stays on; what else loosens them is noted for the signer), and the reach
rules' configs (planted-checks-run, proof-reachable) are closed by default: only removing
allow entries, rewording a reason, adding sites and moving an entry's path with its file's git rename are free
(allow_ratchet; a lead accepts any other change with a `planted-allow-ok:` body line).

Counts come from verus-lint itself, run twice: once on the head tree with the head's config and once, restricted to
the diff-scoped rule instances, on `git archive <base>` of the workspace in a temp dir with the base's own config (plus
the instances only the head defines, base_config), so a config change counts like a code change: deleting a
still-needed `exclude` or `allow` entry makes its findings new. There is no second line counter. Every other finding, of every rule, stays absolute.

The trusted code's size (rule instance tcb-inventory) has no committed cap: with a base, a pull request that grows
it needs a signed `tcb-growth:` line in its body naming the measured growth (the landing delta: HEAD merged into the
base, minus the base); without a base its size is printed. Beside it the body says in a `could-be-proved:` line how
much of the growth could be proved, and why the rest is not (could_be_proved.py, says_why).
See "The trusted code's size" below. Likewise a changed line of trust/README.md outside its generated blocks needs
a signed `tcb-text:` line naming the count; lines inside a generated block need none (see "The trusted text").

Usage: cap_delta.py --vla VERUS_LINT_AST --workspace WS [--base REV]
       cap_delta.py --vla VERUS_LINT_AST --workspace WS --base REV [--head REV] --rule ID --changed FILE..
                    (per-function presence ratchets, --rule repeatable, on those files only: tools/open_spec_check.sh)
       cap_delta.py --vla VERUS_LINT_AST --workspace WS --tcb-crates [--inventory tcb-test-inventory]
                    (the trusted code's counted lines per crate, as JSON, for `cargo coral tcb`; checks nothing)
       cap_delta.py --vla VERUS_LINT_AST --workspace WS --tcb-size
                    (prints the trusted code's size by part, see "The size by part"; checks nothing)
  The pull request body (read only when the trusted code grows): CORAL_PR=<number> with gh or GH_TOKEN, else
  CORAL_PR_BODY.
Exit status: 0 clean, 1 a finding kept at level deny or a refused growth, 2 a tool error.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import difflib
import functools
import hashlib
import importlib.util
import json
import os
import re
from collections import Counter
from collections.abc import Callable
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path


# The diff-scoped count caps: every line-cap instance, `size`, each signed per-crate exception `size-<crate>`
# (config/lint-rules/size-<crate>.toml), the hard file ceiling `size-hard` and its per-file ceilings `size-hard-<slug>`
# (see HARD_RULE), matched by rule name so a new instance needs no edit here. Its caps and the
# message verus-lint prints for a finding of each; each pattern captures the key (`key`), the count (`n`) and the cap
# (`cap`). A finding of these instances whose message matches no pattern stays absolute. test_cap_delta.py fails if
# config/lint-rules gains a max_* key that is none of these, ABSOLUTE_COUNT_CAPS or PRESENCE_RATCHET_CAPS.
SIZE_RULE = re.compile(r"^size(-[a-z0-9-]+)?$")
SIZE_CAPS: dict[str, re.Pattern[str]] = {
    "max_file_lines": re.compile(r"^file has (?P<n>\d+) lines \(cap (?P<cap>\d+)\)$"),
    "max_file_lines_verus": re.compile(r"^file has (?P<n>\d+) lines \(cap (?P<cap>\d+)\)$"),  # the same finding: the limit of a file with a `verus!` block
    "max_crate_lines": re.compile(
        r"^(?P<key>(?:\S+/)?Cargo\.toml): crate `[^`]+` has (?P<n>\d+) lines \(cap (?P<cap>\d+)\)$"),
}


def diff_scoped(rule: str, cap_name: str) -> re.Pattern[str] | None:
    """The message pattern of a diff-scoped count cap, or None when (rule, cap) is not one."""
    return SIZE_CAPS.get(cap_name) if SIZE_RULE.match(rule or "") else None


# Count caps that stay absolute in pull requests, because their count is per item (one function's rlimit, one spec
# function's length): only a change to that item can move it, so main over the cap never blocks an unrelated PR.
ABSOLUTE_COUNT_CAPS: frozenset[tuple[str, str]] = frozenset({
    ("engines-size", "max_crate_lines"),  # the size of an application or the binary: none is over it, so it never blocks another PR
    ("rlimit-cap", "max_rlimit"),
})

# Presence ratchets: rule instances (level warn) whose findings are keyed per item, with no count: a pull request fails
# when it adds a finding whose key is not among the base's (the finding is raised to deny), and an existing one prints
# in one summary NOTE; without a base (main) they print only as that NOTE. So the count only drops while a cleanup runs.
# One whose level is deny has no finding left on main: there each is an error without a base too.
# The key is the message up to `: `. Each instance's max_* keys are listed here for test_cap_delta.py's closed list.
PRESENCE_RATCHET: dict[str, tuple[str, ...]] = {
    "closed-by-default": ("max_lines", "max_conjuncts", "max_inv_conjuncts"),
    "closed-by-default-owed": ("max_lines", "max_conjuncts", "max_inv_conjuncts"),
    "no-new-open-spec": ("max_lines", "max_conjuncts", "max_inv_conjuncts"),
    "no-new-open-spec-runtime": ("max_lines", "max_conjuncts", "max_inv_conjuncts"),
    "no-new-open-spec-theorems": ("max_lines", "max_conjuncts", "max_inv_conjuncts"),
    "spinoff-prover-cap": (),
    "spinoff-prover-core": (),  # core/spec: no allow comment excuses a new one
    # The Day-0 anti-copy ratchets (keyed by file below): a form that must not be copied into new code.
    "no-nested-ghost-seq": (),
    "no-nested-ghost-seq-theorems": (),
    "raw-id-param-ratchet": (),
    # Names that tell nobody anything, and tuples of one type.
    "fn-ending-unexplained": (),
    "type-ending-unexplained": (),
    "tuple-as-data": (),
    "tuple-in-signature": (),
    # An assert that bounds a time read from the wall clock.
    "wall-clock-asserts": (),
}
# In the ones by item, an item that the change only renames in its file, by the same names in the whole file and with nothing else changed, is the
# one that was there (renamed_in: `cargo coral renamed` says which, the cost check asks the same function).
# Presence ratchets judged per file: each file's finding count, head against base, only drops; a site renamed or
# restructured within its file is count-neutral, and a site in a new file is new. No move excuse: a site that moves to
# another file is a new site there (fix it on the way: pass the real value, or move it to test code). A file the change
# renames (`git diff -M`, renames()) keeps its count under its new path: the same file, not a site moved into another.
PRESENCE_BY_FILE: frozenset[str] = frozenset(
    {"spinoff-prover-cap", "spinoff-prover-core", "no-nested-ghost-seq", "no-nested-ghost-seq-theorems", "raw-id-param-ratchet",
     "wall-clock-asserts", "tuple-as-data", "tuple-in-signature"})
# Presence ratchets of a function's name: the item is the name alone, so a function keeps it when its type is renamed or it moves,
# and one that is renamed has another: that is a new finding, and nobody is asked what the change only renames.
PRESENCE_BY_NAME: frozenset[str] = frozenset({"fn-ending-unexplained"})
# A site that main had unseen, since its name was one that the rule does not know, may stand in the rule's own file:
# `# known: <file>: <finding>`, a line a site. A finding with its line is not new. Against a base that has such lines
# they may only go (a renamed file's lines follow it), and a line whose finding is gone has to go too. New sites still fail.
KNOWN_IN: dict[str, str] = {"raw-id-param-ratchet": "config/lint-rules/raw-id-param-ratchet.toml"}
KNOWN_LINE = re.compile(r"(?m)^# known: (?P<file>\S+): (?P<site>\S.*)$")
PRESENCE_RATCHET_CAPS: frozenset[tuple[str, str]] = frozenset(
    (rule, key) for rule, keys in PRESENCE_RATCHET.items() for key in keys)
# Reports: compared with the base as a presence ratchet is (by function, a move excused), but a new finding keeps its
# level (note) and prints, so the pull request that adds one shows it and nothing is refused. Without a base every
# finding prints. A finding with no file is a line of the report, never compared. Only notes are compared: what such an
# instance refuses (level deny) is kept, also when the base has the same call as a note. Move an instance to
# PRESENCE_RATCHET to refuse new ones.
REPORTED: frozenset[str] = frozenset({"no-plain-calls-requires", "plain-exec-fns", "same-default"})



# The hard file ceiling (config/lint-rules/size-hard.toml, level deny) and the files it holds at their size when it came in,
# one instance each (size-hard-<slug>.toml, excluded from size-hard). With a base, the list only shrinks: a pull request
# may lower or delete a ceiling (and drop its exclude), never raise one, add an instance or add an exclude. Without that
# check a pull request could lift a file past the ceiling by editing its toml in the same change.
HARD_RULE = "size-hard"
HARD_DIR = "config/lint-rules"
EARLIER_HARD_DIR = "verus-lint.d"  # where a tree from before its move has it


def hard_dir(ws: Path, rev: str | None) -> str:
    """The folder of the lint rules in the workspace (rev None) or in revision `rev`: HARD_DIR, or its earlier place (claim_reach.home, which refuses files at both)."""
    import claim_reach  # noqa: PLC0415 -- this file is read alone too (stop_list.py)
    now = f"coral/{HARD_DIR}"
    at = claim_reach.homes(ws, rev, whole=False)[now] if rev else claim_reach.home(now, [f"coral/{d}/{p.name}" for d in (HARD_DIR, EARLIER_HARD_DIR) for p in (ws / d).glob("*.toml")])
    return EARLIER_HARD_DIR if at == f"coral/{EARLIER_HARD_DIR}" else HARD_DIR


def base_today(value: object) -> object:
    """What a rule of the base says, with each path of a folder that moved since at its place of today, so that a key which only follows the folder is no change. Of the base alone: the head has to
    say today's place, and its old name there is a change like any other."""
    import claim_reach  # noqa: PLC0415 -- this file is read alone too (stop_list.py)
    if isinstance(value, dict):
        return {k: base_today(v) for k, v in value.items()}
    if isinstance(value, list):
        return [base_today(v) for v in value]
    return claim_reach.as_today(f"coral/{value}/")[len("coral/"):-1] if isinstance(value, str) else value


def rule_today(rel: str) -> str:
    """The place of today of a rule's file that a commit has at `rel`: a rule that only moved is loaded from the same file."""
    return HARD_DIR + rel[len(EARLIER_HARD_DIR):] if rel.startswith(EARLIER_HARD_DIR + "/") else rel


def hard_ceilings(texts: dict[str, str]) -> tuple[dict[str, int], set[str]]:
    """From config/lint-rules's size-hard*.toml texts (file name -> text): each per-file ceiling instance's cap, and
    size-hard's own excludes."""
    ceilings: dict[str, int] = {}
    excludes: set[str] = set()
    for text in texts.values():
        for name, rule in tomllib.loads(text).get("ast", {}).get("rules", {}).items():
            if name == HARD_RULE:
                excludes |= set(rule.get("exclude", []))
            elif name.startswith(HARD_RULE + "-"):
                ceilings[name] = int(rule.get("max_file_lines", 0))
    return ceilings, excludes


def hard_ratchet(head: dict[str, str], base: dict[str, str]) -> list[str]:
    """The errors of a head whose size-hard ceilings grow against the base's (hard_ceilings of each); none when the
    base has no size-hard yet (the change that brings it in)."""
    if not base:
        return []
    (hc, hx), (bc, bx) = hard_ceilings(head), hard_ceilings(base)
    defines = lambda texts: any(HARD_RULE in tomllib.loads(t).get("ast", {}).get("rules", {}) for t in texts.values())  # noqa: E731
    if defines(base) and not defines(head):
        return [f"error[size-hard-ratchet]: {HARD_DIR}/{HARD_RULE}.toml: the rule `{HARD_RULE}` is gone, so no file has a ceiling"]
    errs = [f"error[size-hard-ratchet]: {HARD_DIR}/{n}.toml: a new file ceiling ({c}); a file over 2,000 lines is "
            f"split, never listed" for n, c in sorted(hc.items()) if n not in bc]
    errs += [f"error[size-hard-ratchet]: {HARD_DIR}/{n}.toml: ceiling raised from {bc[n]} to {c}; a ceiling only drops"
             for n, c in sorted(hc.items()) if n in bc and c > bc[n]]
    errs += [f"error[size-hard-ratchet]: {HARD_DIR}/{HARD_RULE}.toml: excludes {p}, which the base does not"
             for p in sorted(hx - bx)]
    return errs


def hard_texts_at(ws: Path, rev: str | None) -> dict[str, str]:
    """config/lint-rules/size-hard*.toml of the workspace (rev None) or of revision `rev` (git show), by file name."""
    if rev is None:
        return {p.name: p.read_text(encoding="utf-8") for p in sorted((ws / hard_dir(ws, None)).glob(HARD_RULE + "*.toml"))}
    top = subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-prefix"], capture_output=True, text=True)
    prefix = (top.stdout.strip() if top.returncode == 0 else "") + hard_dir(ws, rev)
    # --full-tree: from inside a folder git would list the entries of its own name alone, which are none
    ls = subprocess.run(["git", "-C", str(ws), "ls-tree", "--full-tree", "--name-only", f"{rev}:{prefix}"], capture_output=True, text=True)
    out = {}
    for name in ls.stdout.split() if ls.returncode == 0 else []:
        if name.startswith(HARD_RULE) and name.endswith(".toml"):
            shown = subprocess.run(["git", "-C", str(ws), "show", f"{rev}:{prefix}/{name}"], capture_output=True,
                                   text=True)
            if shown.returncode == 0:
                out[name] = shown.stdout
    return out


# The rule on calls from code Verus does not check, and the classes it reads. Once the base refuses (level deny), a pull
# request may shrink the instance's `pending` and `exclude`, add to `callers` and reword `help`, and change nothing else
# of it. An entry of `pending` may follow its crate to a new directory. A crate that becomes `trusted`, whose calls are
# then notes, needs its trust assumption added or edited in the same change, which brings the Core lead's signature
# (trust_sign.py). Without this a pull request could add a call and silence it by editing the config beside it.
PLAIN_RULE = "no-plain-calls-requires"
CLASS_RULE = "crate-classes"
PLAIN_FREE = frozenset({"pending", "callers", "exclude", "help"})


def plain_ratchet(head: Callable[[str], str | None], base: Callable[[str], str | None]) -> list[str]:
    """The errors of a head that loosens PLAIN_RULE or the classes against the base. `head` and `base` give the text of
    a workspace file, None when it is not there."""
    def rule(at: Callable[[str], str | None], name: str) -> dict:
        return tomllib.loads(at(f"{HARD_DIR}/{name}.toml") or "").get("ast", {}).get("rules", {}).get(name, {})

    def is_crate(at: Callable[[str], str | None], d: str) -> bool:
        return at(f"{d}/Cargo.toml") is not None

    errs = []
    h, b = rule(head, PLAIN_RULE), base_today(rule(base, PLAIN_RULE))
    if b.get("level") == "deny":
        errs += [f"`{k}` changed from {b.get(k)!r} to {h.get(k)!r}" for k in sorted((h.keys() | b.keys()) - PLAIN_FREE)
                 if h.get(k) != b.get(k)]
        if "callers" in h:  # without it every class is refused
            every = {"verified", "proposer", "trusted", "shell"}
            errs += [f"calls from {c} crates are no longer refused"
                     for c in sorted(set(b.get("callers", every)) - set(h["callers"]))]
        errs += [f"excludes {p}, which the base does not"
                 for p in sorted(set(h.get("exclude", [])) - set(b.get("exclude", [])))]
        hp, bp = set(h.get("pending", [])), set(b.get("pending", []))
        moved = {p for p in hp - bp if not is_crate(base, p)}
        left = {p for p in bp - hp if not is_crate(head, p)}
        errs += [f"`pending` gains {p}: the list only shrinks (is the branch behind main? merge main)"
                 for p in sorted(hp - bp if len(moved) > len(left) else hp - bp - moved)]
    errs = [f"error[plain-calls-ratchet]: {HARD_DIR}/{PLAIN_RULE}.toml: {e}" for e in errs]
    hc, bc = rule(head, CLASS_RULE), rule(base, CLASS_RULE)
    for crate in sorted(set(hc.get("trusted", [])) - set(bc.get("trusted", []))) if bc else []:
        file = f"trust/assumptions/{crate}.md"
        import trust_sign  # noqa: PLC0415 -- it imports this module, and this file is read alone too (stop_list.py)
        old = next((t for at in trust_sign.EARLIER_ASSUMPTIONS_DIRS if (t := base(f"{at}/{crate}.md")) is not None), None) if base(file) is None else None  # the change that moves the assumptions: a path that moved is no edit
        if head(file) is None or head(file) == base(file) or old is not None and trust_sign.as_today(head(file)) == trust_sign.as_today(old):
            errs.append(f"error[plain-calls-ratchet]: {HARD_DIR}/{CLASS_RULE}.toml: {crate} becomes trusted, so its trust "
                        f"assumption {file} must be added or edited in the same change (the Core lead signs it)")
    return errs


# The tiers of CLASS_RULE: which crate may use which. Once the base refuses (level deny), `exceptions` only shrinks and the
# rule stays on as it is, and no line in the pull request's text helps. An exception follows a crate or a file that git
# shows as renamed. One with `lines`, how many code lines an `external_body` function is trusted with, also follows it to
# another name in its file, and the number goes with it. That number only falls: a rise needs LINES_FORM, the Core lead's
# line, in the pull request's text. What else loosens the rule is a new entry of `ground`, `assembly`, `outside` or a list
# of classes. It is printed for whoever signs: the file is in the server's lock (needs_sign.py LOCK_PATHS), so the lander
# arms no change of it without the Core lead's recorded sign at that head.
TIER_GROWS = ("ground", "assembly", "outside")
CLASS_LISTS = ("proposer", "shell", "trusted", "trusted_verified")
LINES_FORM = "lines-rise: {} from {} to {}, signed: Core lead"


def tier_ratchet(head: Callable[[str], str | None], base: Callable[[str], str | None],
                 moved: dict[str, str], read_body: Callable[[], tuple[str | None, str]] | None = None) -> tuple[list[str], list[str]]:
    """The errors of a head that loosens the tiers against the base, and notes for the signer. `head` and `base` as in
    plain_ratchet; `moved` is the change's git renames ({old path: new path}, renames()) and its
    moved crates (moved_manifests()). `read_body` (read_pr_body) is
    asked only when a number of `lines` rises."""
    def rule(at: Callable[[str], str | None]) -> dict:
        return tomllib.loads(at(f"{HARD_DIR}/{CLASS_RULE}.toml") or "").get("ast", {}).get("rules", {}).get(CLASS_RULE, {})

    def entry(e: dict) -> tuple[str, ...]:
        """What an exception names: a crate's manifest and the other's (or a package), or a file, an item and a word."""
        if "item" in e:
            return (*e["item"].partition("::")[::2], e.get("has", ""))
        return (f"{e.get('crate', '')}/Cargo.toml", f"{e.get('uses', '')}/Cargo.toml")

    def names(v: object) -> set[str]:
        return {f"{c}: {p}" for c, ps in v.items() for p in ps} if isinstance(v, dict) else set(v or [])

    h, b = rule(head), base_today(rule(base))
    if b.get("level") != "deny" or "tiers" not in b:
        return [], []
    at = f"{HARD_DIR}/{CLASS_RULE}.toml"
    ht, bt = h.get("tiers", {}), b["tiers"]
    new = Counter(entry(e) for e in ht.get("exceptions", []))
    old = Counter(tuple(moved.get(p, p) for p in entry(e)) for e in bt.get("exceptions", []))
    # verus-lint holds `lines` to the count, so only here does a rise show. A new entry takes the place of the one that is gone from its file; with two
    # of either, which is which is not known, and one could grow on the other's number: they come one by one.
    now, was = ({tuple(m.get(p, p) for p in entry(e)): e["lines"] for e in t.get("exceptions", []) if "lines" in e} for t, m in ((ht, {}), (bt, moved)))
    came, went = now.keys() - was.keys(), was.keys() - now.keys()
    for file in {e[0] for e in came}:
        here, gone = ([e for e in es if e[0] == file] for es in (came, went))
        if len(here) == len(gone) == 1 and here[0][2] == gone[0][2]:
            was[here[0]] = was.pop(gone[0])
            old = old + Counter(here) - Counter(gone)
    errs, notes = [], []
    if rise := [(f"{e[0]}::{e[1]}", was[e], n) for e, n in sorted(now.items()) if n > was.get(e, n)]:
        body, source = (read_body or read_pr_body)()
        for r in rise:
            line = LINES_FORM.format(*r)
            if line in growth_lines(body or "", "lines-rise:"):
                notes.append(f"NOTE[tier-ratchet]: {at}: `{line}` in {source}")
            else:
                errs.append(f"error[tier-ratchet]: {at}: `{r[0]}`: `lines` rises from {r[1]} to {r[2]}, and it only falls: take as much code out, or, once the "
                            f"Core lead has signed the rise, put this line into the pull request's text (read here: {source}; by hand set CORAL_PR_BODY): {line}")
    for e in sorted((new - old).elements()):
        name = f"{e[0]}::{e[1]} has {e[2]}" if len(e) == 3 else " uses ".join(p.removesuffix("/Cargo.toml") for p in e)
        errs.append(f"error[tier-ratchet]: {at}: `exceptions` gains `{name}`: the list only shrinks, and an entry may only follow "
                    "a rename that git shows or a crate that moved under its own name, or, with `lines`, one new name in its file at a time (is the branch behind main? merge main)")
    rest = [({k: v for k, v in r.items() if k not in (*CLASS_LISTS, "tiers", "help")}
             | {f"tiers.{k}": v for k, v in t.items() if k not in (*TIER_GROWS, "exceptions")}) for r, t in ((h, ht), (b, bt))]
    errs += [f"error[tier-ratchet]: {at}: `{k}` changed from {rest[1].get(k)!r} to {rest[0].get(k)!r}: the rule stays on as it is"
             for k in sorted(rest[0].keys() | rest[1].keys()) if rest[0].get(k) != rest[1].get(k)]
    notes += [f"NOTE[tier-ratchet]: {at}: `{k}` gains `{n}`: the Core lead's recorded sign decides"
             for t, u, keys in ((ht, bt, TIER_GROWS), (h, b, CLASS_LISTS)) for k in keys
             for n in sorted(names(t.get(k)) - names(u.get(k)))]
    return errs, notes


def file_at(ws: Path, rev: str | None) -> Callable[[str], str | None]:
    """The text of a file of the workspace (rev None) or of revision `rev`, by its path in the workspace."""
    home = hard_dir(ws, rev)

    def at(rel: str) -> str:
        return home + rel[len(HARD_DIR):] if rel.startswith(HARD_DIR + "/") else rel

    def now(rel: str) -> str | None:
        return (ws / at(rel)).read_text(encoding="utf-8") if (ws / at(rel)).is_file() else None

    def then(rel: str) -> str | None:
        shown = subprocess.run(["git", "-C", str(ws), "show", f"{rev}:./{at(rel)}"], capture_output=True, text=True)
        return shown.stdout if shown.returncode == 0 else None
    return now if rev is None else then


# The reach rules (planted-checks-run, kind planted_controls_reached; proof-reachable, kind proof_reachable) are closed
# by default against the base: each instance may change in three ways only, removing `allow` entries, rewording an entry's `reason` and adding `sites`.
# An entry whose `file` follows that file's git rename in the same change (renames()) is unchanged. Any other change
# needs one pull request body line `planted-allow-ok: <Name> lead, <reason>` (allow_ok_verdict): a key of the instance
# added, removed or changed (`features`, `roots`, `overridable`, `level` ..), its id or kind changed, the instance no
# longer in a file verus-lint loads (verus-lint.toml's `include`, resolved as the tool does: a file, or a directory's
# *.toml), a change to which loaded files hold it, and any change to verus-lint.toml's [ast] keys outside
# AST_SAFE_KEYS. AST_SAFE_KEYS is empty: each [ast] key can silence a finding of this rule. `test_files` and
# `test_features` move code between test and shipped, and either way silences one (an added entry leaves a check
# unjudged, a dropped one makes test code a caller); `skip_dirs` and `root` change which files are read at all. A base
# with no instance (the change that brings it in) refuses nothing.
RATCHET_KINDS = ("planted_controls_reached", "proof_reachable")
AST_SAFE_KEYS: frozenset[str] = frozenset()
ALLOW_OK_LINE = re.compile(r"^planted-allow-ok:\s*(?P<lead>[^,]*\blead)\s*,\s*(?P<reason>\S.*)$", re.IGNORECASE)
ALLOW_OK_FORM = "planted-allow-ok: <Name> lead, <reason>"


# An instance with `overridable = true` also keeps findings out with `// verus-lint: allow(<id or kind>): <reason>`
# comments (proof-reachable's baseline lives beside each lemma that way, verus-lint `report_unused_allow`). Each such
# comment is an allow entry of its instance for the ratchet, keyed like a listed one: the file and item of the finding
# it keeps out. verus-lint reports those findings itself (`--allowed`, level allow, message `<file>::<item>: ..`), so
# no Python reads the Rust source. Moving a listed entry into its lemma's comment is then free, and a new comment
# needs the lead's line like a new listed entry.


def allowed_entries(diags: list[dict], rid: str) -> list[dict]:
    """The allow entries of instance `rid` in a `verus-lint --allowed` run's findings: each finding at level allow
    (one an allow comment keeps out), as {file, item}, the item the message names before its first `: ` (the file's
    `<file>::` prefix dropped)."""
    out = []
    for d in diags:
        if d.get("level") != "allow" or d.get("rule") != rid or not d.get("file"):
            continue
        head = str(d.get("message", "")).split(": ", 1)[0]
        out.append({"file": d["file"], "item": head.removeprefix(f"{d['file']}::")})
    return out


def overridable_ids(config: dict) -> list[str]:
    """The ratchet instances of `config` (config_of) that honor allow comments."""
    return sorted(rid for rid, (_, rule) in config["instances"].items() if rule.get("overridable") is True)


def with_allowed(config: dict, diags: list[dict] | None) -> dict:
    """`config` (config_of) with each overridable instance's allow comments (allowed_entries of `diags`, the
    `--allowed` run over the same tree) added to its `allow` entries."""
    for rid in overridable_ids(config):
        path, rule = config["instances"][rid]
        extra = allowed_entries(diags or [], rid)
        config["instances"][rid] = (path, {**rule, "allow": list(rule.get("allow", [])) + extra})
    return config


def config_of(main_text: str, included: list[tuple[str, str]]) -> dict:
    """From verus-lint.toml's text and the (path, text) of each config file its `include` loads (only those naming
    a RATCHET_KINDS kind matter): the [ast] keys (rules aside), the `include` list, and each instance of those kinds
    by id with the file it is in."""
    doc = tomllib.loads(main_text) if main_text else {}
    ast = dict(doc.get("ast", {}))
    rules = ast.pop("rules", {})
    instances: dict[str, tuple[str, dict]] = {}
    for rid, rule in rules.items():
        if rule.get("kind", rid) in RATCHET_KINDS:
            instances[rid] = ("verus-lint.toml", rule)
    for path, text in included:
        for rid, rule in tomllib.loads(text).get("ast", {}).get("rules", {}).items():
            if rule.get("kind", rid) in RATCHET_KINDS:
                instances[rid] = (path, rule)
    return {"ast": ast, "include": list(doc.get("include", [])), "instances": instances}


def instance_changes(rid: str, base: dict, head: dict, moved: dict[str, str] | None = None) -> list[str]:
    """What a head instance table changes against the base's beyond the three free changes. `moved` is the change's
    git renames ({old path: new path}, renames()): a base entry of a renamed file also counts under the new path, so
    an entry whose only change is following its file's rename is not new. A path change git does not show as a
    rename, or a new item in the renamed file, is still a new entry."""
    def entries(rule: dict) -> set[tuple[str, str]]:
        return {(str(e.get("file", "")), str(e.get("item", ""))) for e in rule.get("allow", []) if isinstance(e, dict)}
    had = entries(base)
    had |= {(moved[f], item) for f, item in had if f in (moved or {})}
    errs = [f"error[allow-ratchet]: {rid}: allow entry `{item}` in {file} is new; an entry may only be removed (make "
            f"the code run, or delete it with its control)" for file, item in sorted(entries(head) - had)]
    errs += [f"error[allow-ratchet]: {rid}: `sites` entry `{e}` is gone; sites may only be added"
             for e in sorted(set(base.get("sites", [])) - set(head.get("sites", [])))]
    def rest(rule: dict) -> dict:
        return {k: v for k, v in rule.items() if k not in ("allow", "sites")}

    b, h = rest(base), rest(head)
    errs += [f"error[allow-ratchet]: {rid}: key `{k}` changes ({b.get(k, '<none>')!r} on base, {h.get(k, '<none>')!r} "
             f"here); only removing allow entries, rewording a reason and adding sites are free"
             for k in sorted(set(b) | set(h)) if b.get(k) != h.get(k)]
    return errs


def allow_ratchet(head: dict | None, base: dict | None, moved: dict[str, str] | None = None) -> list[str]:
    """The errors of a head config (config_of) that changes the base's reach-rule setup (planted-checks-run,
    proof-reachable) beyond the free changes; an allow entry that follows a git rename in `moved` is unchanged
    (instance_changes)."""
    if base is None or not base["instances"]:
        return []
    head = head or {"ast": {}, "include": [], "instances": {}}
    errs = []
    for rid, (_, rule) in sorted(base["instances"].items()):
        if rid not in head["instances"]:
            errs.append(f"error[allow-ratchet]: {rid}: the base loads this {rule.get('kind', rid)} instance and this change "
                        f"does not (renamed, deleted, its kind changed, or its file no longer included)")
            continue
        errs += instance_changes(rid, rule, head["instances"][rid][1], moved)
    def files(c: dict) -> list[str]:
        return sorted({f for f, _ in c["instances"].values()})

    if head["include"] != base["include"] and files(head) != files(base):
        errs.append(f"error[allow-ratchet]: verus-lint.toml: `include` changes which loaded files hold the "
                    f"{'/'.join(RATCHET_KINDS)} instances ({files(base)} on base, {files(head)} here)")
    errs += [f"error[allow-ratchet]: verus-lint.toml: [ast] `{k}` changes ({base['ast'].get(k, '<none>')!r} on base, "
             f"{head['ast'].get(k, '<none>')!r} here), which can silence {'/'.join(RATCHET_KINDS)}"
             for k in sorted(set(base["ast"]) | set(head["ast"]))
             if k not in AST_SAFE_KEYS and base["ast"].get(k) != head["ast"].get(k)]
    return errs


def ratchet_config_at(ws: Path, rev: str | None) -> dict:
    """config_of for the workspace (rev None) or revision `rev`: verus-lint.toml, and the files its `include` loads
    that name a RATCHET_KINDS kind."""
    if rev is None:
        main = ws / "verus-lint.toml"
        main_text = main.read_text(encoding="utf-8") if main.exists() else ""
        included = []
        for entry in tomllib.loads(main_text).get("include", []) if main_text else []:
            p = ws / entry
            for f in sorted(p.glob("*.toml")) if p.is_dir() else [p] if p.is_file() else []:
                text = f.read_text(encoding="utf-8")
                if any(k in text for k in RATCHET_KINDS):
                    included.append((rule_today(f.relative_to(ws).as_posix()), text))
        return config_of(main_text, included)
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)

    top = git("rev-parse", "--show-prefix")
    prefix = top.stdout.strip() if top.returncode == 0 else ""
    shown = git("show", f"{rev}:{prefix}verus-lint.toml")
    main_text = shown.stdout if shown.returncode == 0 else ""
    specs = []
    for entry in tomllib.loads(main_text).get("include", []) if main_text else []:
        kind = git("cat-file", "-t", f"{rev}:{prefix}{entry}").stdout.strip()
        if kind == "tree":
            specs.append(f":(glob){entry.rstrip('/')}/*.toml")
        elif kind == "blob":
            specs.append(entry)
    included = []
    if specs:
        # Pathspecs are relative to the workspace (git's working directory here); --full-name prints repository paths.
        hits = git("grep", "-l", "--full-name", *(a for k in RATCHET_KINDS for a in ("-e", k)), rev, "--", *specs)
        for line in sorted(hits.stdout.splitlines()) if hits.returncode == 0 else []:
            path = line.split(":", 1)[1] if line.startswith(f"{rev}:") else line
            text = git("show", f"{rev}:{path}")
            if text.returncode == 0:
                included.append((rule_today(path.removeprefix(prefix)), text.stdout))
    found = config_of(main_text, included)
    return found | {"instances": {rid: (path, base_today(rule)) for rid, (path, rule) in found["instances"].items()}}


def allow_ok_verdict(errs: list[str], read_body=None) -> tuple[list[str], list[str]]:
    """The ratchet errors kept, and notes: a pull request body with exactly one `planted-allow-ok: <Name> lead,
    <reason>` line accepts them all (read only when there is an error)."""
    if not errs:
        return [], []
    body, source = (read_body or read_pr_body)()
    fix = f"make the code run instead, or have a lead accept the change with one body line `{ALLOW_OK_FORM}`"
    if body is None:
        return errs + [f"error[allow-ratchet]: the pull request body cannot be read ({source}; a run by "
                       f"hand needs CORAL_PR_BODY set to the body); {fix}"], []
    got = [t for t in (line.strip().strip("`").strip() for line in body.splitlines())
           if t.lower().startswith("planted-allow-ok:")]
    if len(got) == 1 and ALLOW_OK_LINE.match(got[0]):
        return [], [f"NOTE[allow-ratchet]: {e.split(': ', 1)[1]}; accepted by `{got[0]}` in {source}" for e in errs]
    why = f"the body has {len(got)} planted-allow-ok lines; keep exactly one" if got else fix
    if len(got) == 1:
        why = f"the body's line `{got[0]}` is not in the form `{ALLOW_OK_FORM}`"
    return errs + [f"error[allow-ratchet]: {why}"], []


def scoped_rules(have: set[str]) -> list[str]:
    """The scoped rule instances a config defines: every `size`/`size-<crate>` one, the presence ratchets and the
    reports."""
    return sorted(r for r in have if SIZE_RULE.match(r) or r in PRESENCE_RATCHET or r in REPORTED)


def cap_key(d: dict) -> tuple[tuple[str, str, str], int, int] | None:
    """(key, count, cap) of a diff-scoped cap finding; None for any other finding."""
    rule = d.get("rule") or ""
    for cap_name in SIZE_CAPS:
        pat = diff_scoped(rule, cap_name)
        m = pat.match(d.get("message", "")) if pat else None
        if m:
            where = m.groupdict().get("key") or d.get("file") or "the workspace"
            return (rule, cap_name, where), int(m["n"]), int(m["cap"])
    return None


def render(d: dict) -> str:
    """verus-lint's text form of one finding (crates/ast/src/diag.rs, Diagnostic::render)."""
    f, line, col = d.get("file"), d.get("line", 0), d.get("col", 0)
    at = f"{f}:{line}:{max(col, 1)}: " if f and line > 0 else (f"{f}: " if f else "")
    word = {"allow": "allow", "warn": "warning", "deny": "error"}.get(d.get("level", ""), d.get("level", ""))
    s = f"{word}[{d['rule']}]: {at}{d['message']}"
    if d.get("help"):
        s += f"\n  help: {d['help']}"
    return s


def presence_key(d: dict) -> str | None:
    """A presence-ratchet or report finding's key (its message up to the first `: `), or None for any other finding
    (a report's line with no file, and a finding a report's instance refuses, included)."""
    if d.get("rule") in REPORTED and (not d.get("file") or d.get("level") == "deny"):
        return None
    if d.get("rule") not in PRESENCE_RATCHET and d.get("rule") not in REPORTED:
        return None
    head = d.get("message", "").split(": ", 1)[0]
    if d["rule"] in PRESENCE_BY_FILE:
        return f"{d['rule']}:{d.get('file')}: {head}"
    return f"{d['rule']}:{head}"


def presence_item(key: str) -> str:
    """The item a presence key names (`[Type::]fn`, after its file path): moving the item to another file keeps it."""
    if key.split(":", 1)[0] in PRESENCE_BY_NAME:
        return key.rsplit("::", 1)[-1]
    return key.split("::", 1)[1] if "::" in key else key


def known_sites(new: list[dict], head: list[dict], now: str, then: str, rule: str,
                moved: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """The findings `new` without those of `rule` (raised to deny by ratchet_presence) that its file's KNOWN_LINE lines do not name, and an
    error for each line that the base's file does not have (once it has any) or that names no finding of `head`, the whole tree's. `now`, `then`: the rule's file on
    head and on the base; `moved`: the change's renamed files."""
    here = Counter((m["file"], m["site"]) for m in KNOWN_LINE.finditer(now))
    was = Counter((moved.get(m["file"], m["file"]), m["site"]) for m in KNOWN_LINE.finditer(then))
    site = lambda d: (d.get("file"), d.get("message"))  # noqa: E731
    lines = [(k, "is new: such lines may only go") for k in ((here - was) if was else Counter()).elements()]
    lines += [(k, "names no finding of this tree: take it out") for k in (here - Counter(site(d) for d in head if d.get("rule") == rule)).elements()]
    left, kept = +here, []
    for d in new:
        if d.get("rule") == rule and d.get("level") == "deny" and left[site(d)] > 0:
            left[site(d)] -= 1
        else:
            kept.append(d)
    return kept, [{"rule": rule, "file": KNOWN_IN[rule], "line": 1, "col": 1, "level": "deny",
                  "message": f"the line `# known: {f}: {s}` {why}"} for (f, s), why in lines]


# The tool that says which functions a change only renames; it reads the Rust text, and this file reads none.
RENAMED_TOOL = ["cargo", "run", "--quiet", "--manifest-path", str(Path(__file__).resolve().parent.parent / "Cargo.toml"), "-p", "cargo-coral",
                "--bin", "cargo-coral", "--", "coral"]


def tool_env() -> dict[str, str]:
    """The environment of RENAMED_TOOL: a build folder of its own below the caller's, the one where the check's cost gate has the same program. In the caller's own folder cargo waits for whoever builds there, and beside
    this gate the test lane builds for minutes: for a rename over 865 files the gate took 478 s, 41 of them the lint."""
    own = os.environ.get("CARGO_TARGET_DIR")
    return {**os.environ, "CARGO_TARGET_DIR": f"{own}/cargo-coral"} if own else dict(os.environ)


def renamed_in(ws: Path, base: str, old: str, new: str) -> tuple[dict[str, str], str]:
    """The functions that only have another name in the file `new` of the tree than in `old` at the merge base of HEAD and `base`: {name now: name then}, each
    `[Type::]fn`; and why it could not be asked, else "". Then nothing counts as renamed. Asked only for a file where one finding is new and another gone."""
    try:
        p = subprocess.run([*RENAMED_TOOL, "--workspace", str(ws), "renamed", "--base", base, old, new], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=tool_env())
    except OSError as e:
        return {}, str(e)
    if p.returncode != 0:
        return {}, f"`cargo coral renamed` ended with {p.returncode}: {' '.join(p.stderr.split())[-300:]}"
    return {now: then for then, _, now in (ln.partition("\t") for ln in p.stdout.splitlines())}, ""


def ratchet_presence(head: list[dict], base: list[dict] | None, ren: "Renames | None" = None,
                     renamed: "Callable[[str, str], tuple[dict[str, str], str]] | None" = None) -> tuple[list[dict], list[str]]:
    """The other findings, the new presence-ratchet findings raised to deny, the new report findings at their own level
    (without a base, all of them), and one summary NOTE per instance.

    A finding whose key is not on the base is new, unless it is a move: a base finding of the same item (`[Type::]fn`)
    left its file in the same change (its key is gone from head). Each gone base finding excuses one such head finding,
    so a move keeps the count and cannot add one (a pure-move split). Nor is one new whose
    item the change only renames in its file: `renamed` (renamed_in, of a file's earlier and present path) says of which gone finding of that
    file it is the one, and each gone one is used once. With `ren`
    (renames()), a BY_FILE rule's base sites in a renamed file count under the file's new path."""
    if base is not None and ren and ren[0]:
        base = [dict(d, file=ren[0].get(d.get("file") or "", d.get("file"))) if d.get("rule") in PRESENCE_BY_FILE
                else d for d in base]
    rest = [d for d in head if presence_key(d) is None]
    notes, kept = [], []
    for rule in sorted(PRESENCE_RATCHET.keys() | REPORTED):
        mine = [d for d in head if d.get("rule") == rule and presence_key(d) is not None]
        if base is None and rule in REPORTED:
            kept += mine
            continue
        if base is None:
            # A rule at level deny is an error on the whole tree, with a base or without.
            kept += [d for d in mine if d.get("level") == "deny"]
            if mine := [d for d in mine if d.get("level") != "deny"]:
                notes.append(f"NOTE[{rule}]: {len(mine)} finding(s) on this tree (a presence ratchet: pull requests "
                             "may not add one; the count only drops)")
            continue
        # Counted, not sets: one key can name two findings (cfg twins: an item defined twice, a normal form and a
        # planted-control #[cfg(..coral_mut = "mut-*"..)] form: where both move, both have to pair).
        old = Counter(presence_key(d) for d in base if d.get("rule") == rule and presence_key(d) is not None)
        here = Counter(presence_key(d) for d in mine)
        gone: dict[str, int] = {}
        file_of = {presence_key(d): d.get("file") or "" for d in base if d.get("rule") == rule}
        for k, n in old.items():
            if n > here[k]:
                gone[presence_item(k)] = gone.get(presence_item(k), 0) + n - here[k]
        left = Counter(old)
        # A BY_FILE rule compares each file's COUNT, head against base: a site renamed or
        # restructured within its file (a field turned into a method) is count-neutral; a rise in a file is new, and a
        # new file counts from 0. slack[f] = base sites of file f whose exact key head no longer has.
        slack: Counter = Counter()
        if rule in PRESENCE_BY_FILE:
            for k, n in old.items():
                if n > here[k]:
                    slack[k.split(": ", 1)[0]] += n - here[k]
        new, moved, again, names = [], [], [], {}
        earlier = {now: then for then, now in (ren[0] if ren else {}).items()}

        def same_under_another_name(d: dict) -> bool:
            """Whether d's item is one of its file that is gone from it under its old name; that one is used up."""
            f, item = d.get("file") or "", presence_item(presence_key(d))
            was = earlier.get(f, f)
            lost = {presence_item(k): k for k, n in old.items() if n > here[k] and file_of[k] == was and gone.get(presence_item(k), 0) > 0}
            if renamed is None or rule in REPORTED or rule in PRESENCE_BY_FILE or rule in PRESENCE_BY_NAME or not lost:
                return False
            if f not in names:
                names[f], why = renamed(was, f)
                if why:
                    notes.append(f"NOTE[{rule}]: {f}: not known what this change only renames: {why}")
            then = names[f].get(item)
            if then not in lost:
                return False
            gone[then] -= 1
            again.append(f"{f}::{then} -> {item}")
            return True
        for d in mine:
            k = presence_key(d)
            if left[k] > 0:
                left[k] -= 1
                continue
            if rule in PRESENCE_BY_FILE and slack[k.split(": ", 1)[0]] > 0:
                slack[k.split(": ", 1)[0]] -= 1
                continue
            if rule not in PRESENCE_BY_FILE and gone.get(presence_item(k), 0) > 0:
                gone[presence_item(k)] -= 1
                moved.append(k.split(":", 1)[1])
                continue
            if same_under_another_name(d):
                continue
            new.append(d if rule in REPORTED else dict(d, level="deny"))
        kept += new
        if mine or old:
            listed = f": {', '.join(sorted(moved))}" if moved else ""
            what = ("a report: named above, not refused" if rule in REPORTED
                    else "refused: a presence ratchet lets the count only drop")
            notes.append(f"NOTE[{rule}]: {len(mine)} finding(s) on head, {sum(old.values())} on base; {len(new)} new "
                         f"({what}); {len(moved)} moved to another file{listed}"
                         + (f"; {len(again)} only renamed: {', '.join(sorted(again))}" if again else ""))
    return rest + kept, notes


def excused(head: list[dict], base: list[dict]) -> list[tuple[dict, str]]:
    """The diff-scoped count-cap findings of `head` that a pull request is not blamed for: the same key is over the
    cap on `base` and its count on head is not higher. Each with its NOTE line. The one copy of the rule: compare()
    drops these, and the lint controls' clean-tree check (lint_tests/lint_harness.py, excuse_caps) excuses them."""
    base_counts = {}
    for d in base:
        k = cap_key(d)
        if k:
            base_counts[k[0]] = k[1]
    out = []
    for d in head:
        k = cap_key(d)
        if k is None:
            continue
        key, n, cap = k
        b = base_counts.get(key)
        if b is None or n > b:
            continue
        rule, cap_name, where = key
        out.append((d, f"NOTE[{rule}]: {where}: {cap_name} {n} on head, {b} on base (cap {cap}): over cap on base; "
                       "not made worse; the main watcher enforces it (a renamed file is a new key and fails)"))
    return out


def compare(head: list[dict], base: list[dict] | None, ren: "Renames | None" = None,
            renamed: "Callable[[str, str], tuple[dict[str, str], str]] | None" = None) -> tuple[list[dict], list[str]]:
    """The head findings to keep, and a NOTE line per dropped one. `base` None means no base: keep everything except
    the presence ratchets' findings, which print as one summary NOTE (ratchet_presence, through the change's renames
    `ren`, and `renamed` for the functions that only have a new name)."""
    head, pnotes = ratchet_presence(head, base, ren, renamed)
    if base is None:
        return list(head), pnotes
    dropped = excused(head, base)
    gone = {id(d) for d, _ in dropped}
    return [d for d in head if id(d) not in gone], [n for _, n in dropped] + pnotes


# Pre-merge only (tools/bar.sh sets it): every finding already on the base is main's, not the pull request's. With a
# base, a deny finding whose (rule, file, message) is among the base's findings, counted, is dropped and summed in one
# NOTE per rule; line numbers are not part of the key (the finding's own, and any file:line:col its message quotes), so
# an edit that only shifts lines adds nothing. The main watcher (no base) and coral-main-quick keep every finding
# absolute and own main's count. Without this, a main with findings fails every bar, including ones that touch none of
# them.
NEW_ONLY_ENV = "CORAL_LINT_NEW_FINDINGS_ONLY"


# A source location quoted inside a message (`(iface/src/runner.rs:415, ...)`): keyed without its line and column, so
# a change that only shifts lines of a file the message names adds nothing. Only file:line:col is rewritten; any other
# number in the message (a count, a cap) stays in the key, so a count that grows is a new finding.
QUOTED_LOCATION = re.compile(r"(?P<path>[\w./-]+\.[A-Za-z0-9]+):\d+(?::\d+)?(?!\d)")


def finding_key(d: dict) -> tuple[str, str, str]:
    """(rule, file, message) with every quoted file:line[:col] of the message read as file:N; the reported finding
    keeps its text."""
    return d.get("rule", ""), d.get("file") or "", QUOTED_LOCATION.sub(r"\g<path>:N", d.get("message", ""))


def only_new(kept: list[dict], base: list[dict], ren: "Renames | None" = None) -> tuple[list[dict], list[str]]:
    """The deny findings of `kept` not on `base` (counted by finding_key), every other finding as is, and one NOTE per
    rule with dropped findings. With `ren` (renames()), a finding no base key matches exactly is matched, in a second
    pass, by a base finding left over whose key after the change's moves (moved_variants) is its key; then, in a third,
    by one it shrank from (shrunk_from: a one-name-one-type crate list that lost a crate)."""
    left = Counter(finding_key(d) for d in base)
    out: list[dict] = []
    dropped: Counter = Counter()
    for d in kept:
        k = finding_key(d)
        if d.get("level") == "deny" and left[k] > 0:
            left[k] -= 1
            dropped[k[0]] += 1
            continue
        out.append(d)
    moved: Counter = Counter()
    if ren and ren[0] and any(d.get("level") == "deny" for d in out):
        left = +left
        variants = {k: {(k[0], f, m) for f, m in moved_variants(k[1], k[2], ren)} for k in left}
        rest: list[dict] = []
        for d in out:
            k = finding_key(d)
            hit = next((b for b in sorted(left) if left[b] > 0 and k in variants[b]),
                       None) if d.get("level") == "deny" else None
            if hit is None:
                rest.append(d)
                continue
            left[hit] -= 1
            moved[k[0]] += 1
        out = rest
    shrunk: Counter = Counter()
    if any(d.get("level") == "deny" and d.get("rule") in SHRINK_RULES for d in out):
        hits, _ = shrunk_match([finding_key(d) if d.get("level") == "deny" else None for d in out], +left)
        shrunk = Counter(d.get("rule", "") for d, h in zip(out, hits) if h is not None)
        out = [d for d, h in zip(out, hits) if h is None]
    notes = [f"NOTE[{rule}]: {n} finding(s) already on base, not added by this change ({NEW_ONLY_ENV}; the main "
             "watcher and coral-main-quick enforce them)" for rule, n in sorted(dropped.items())]
    notes += [f"NOTE[{rule}]: {n} finding(s) on base moved with a file this change renames (same rule and message "
              f"after the path and crate mapping), not added by this change" for rule, n in sorted(moved.items())]
    notes += [f"NOTE[{rule}]: {n} finding(s) on base whose crate list shrank (a definition it named is gone), not "
              f"added by this change" for rule, n in sorted(shrunk.items())]
    return out, notes


def new_only_base(base: list[dict], btable) -> list[dict]:
    """The base findings only_new may excuse a head finding with: not those tools/lint_baseline.tsv lists (a row and a
    base finding are two names for one finding of main), and none of a presence ratchet's. compare() already kept only
    a presence rule's new sites, raised to deny; a base site with the same key (same file and message) must not excuse
    one again, or a second site in a file that has one would pass every pull request. Nor a note: main never refused it,
    so it is no finding of main's (a pull request that turns a report's note into a refusal answers for it)."""
    rest, _ = bl_drop(base, lambda d: bl_key_of(d) if d.get("level") == "deny" else None, btable)
    return [d for d in rest if d.get("rule") not in PRESENCE_RATCHET and d.get("level") != "note"]


def config_instances(config: Path) -> dict[str, dict]:
    """Every rule instance a verus-lint config defines, by id: its own [ast.rules] tables and those of every file its
    `include` names (a file, or each *.toml of a directory: one instance per file, config/lint-rules/)."""
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    rules = dict(data.get("ast", {}).get("rules", {}))
    for inc in data.get("include", []):
        p = config.parent / inc
        for f in sorted(p.glob("*.toml")) if p.is_dir() else [p] if p.is_file() else []:
            rules.update(tomllib.loads(f.read_text(encoding="utf-8")).get("ast", {}).get("rules", {}))
    return rules


def config_rules(config: Path) -> set[str]:
    """The rule instance ids a verus-lint config defines (config_instances)."""
    return set(config_instances(config))


def base_config(config: Path, ws: Path, bws: Path) -> Path:
    """The config the base tree `bws` is linted with: the base's own (the head config's path inside the base tree),
    plus each instance only the head defines, appended as the head defines it. Then the delta measures the code
    change and the config change together: a still-needed `exclude` or `allow` entry a pull request deletes leaves
    its findings on head and not on base, so they are new (with the head's config on
    both sides they would not show). An instance the head adds is judged as before: its findings already on the base
    tree are main's. The head config itself when it lies outside the workspace or the base has no such file.
    Raises ValueError for a head instance that cannot be written back as TOML, OSError or TOMLDecodeError for an
    unreadable config."""
    try:
        rel = config.relative_to(ws.resolve())
    except ValueError:
        return config
    bcfg = bws / rel
    if not bcfg.is_file():
        return config
    have = config_rules(bcfg)
    extra = [(rid, rule) for rid, rule in sorted(config_instances(config).items()) if rid not in have]
    if extra:
        text = bcfg.read_text(encoding="utf-8")
        lines = [text.rstrip("\n"), "", "# Instances only the head defines, added by tools/cap_delta.py (base_config)."]
        for rid, rule in extra:
            lines += ["", f"[ast.rules.{json.dumps(rid)}]"] + [f"{json.dumps(k)} = {toml_value(v)}" for k, v in rule.items()]
        bcfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bcfg


def vla_cache_args() -> list[str]:
    """verus-lint-ast's persistent result cache, when tools/lint.sh set one (CORAL_VLA_CACHE; see lint.sh's header):
    entries are keyed by content, config and tool hash, so the head, base and trusted-size runs share it soundly."""
    d = os.environ.get("CORAL_VLA_CACHE", "")
    return [] if d in ("", "off") else ["--parse-cache", d]


# The base side's results, kept by content (CORAL_CAP_DELTA_CACHE, a directory; tools/bar.sh sets it to one under the
# build slot's target directory): the trusted code's size of a base commit and the base's findings under a given
# config, both functions of the base commit, the verus-lint binary and (for the findings) the generated base config
# text and the rules. Many bars share one base (every PR merged into the same main), so each re-lints only its head.
# Unset: no cache. Any read error is a miss; a write error is ignored.
CACHE_KEEP = 200


def cache_dir() -> Path | None:
    d = os.environ.get("CORAL_CAP_DELTA_CACHE", "")
    return Path(d) if d else None


def cache_key(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:32]


def vla_identity(vla: str) -> str:
    """The verus-lint binary as a cache key part: its path (which names its pinned revision), size and mtime."""
    try:
        st = os.stat(vla)
        return f"{vla}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return f"{vla}:?"


def cache_get(kind: str, key: str):
    d = cache_dir()
    if d is None:
        return None
    try:
        return json.loads((d / f"{kind}-{key}.json").read_text())
    except (OSError, ValueError):
        return None


def cache_put(kind: str, key: str, value) -> None:
    d = cache_dir()
    if d is None:
        return
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{kind}-{key}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(value))
        os.replace(tmp, d / f"{kind}-{key}.json")
        old = sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime)[:-CACHE_KEEP]
        for f in old:
            f.unlink(missing_ok=True)
    except OSError:
        pass


def commit_of(ws: Path, rev: str) -> str | None:
    p = subprocess.run(["git", "-C", str(ws), "rev-parse", "-q", "--verify", f"{rev}^{{commit}}"], capture_output=True,
                       text=True)
    return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None


def tcb_counts_at(vla: str, ws: Path, rev: str, bws: Path) -> tuple[dict[str, int] | None, str]:
    """tcb_counts of the tree `bws` (the archive of commit `rev`), through the cache when `rev` is a commit."""
    sha = commit_of(ws, rev)
    key = cache_key("tcb", sha, vla_identity(vla)) if sha else None
    if key and (hit := cache_get("tcb", key)) is not None:
        return hit, "cached"
    size, why = tcb_counts(vla, bws)
    if key and size is not None:
        cache_put("tcb", key, size)
    return size, why


def run_vla(vla: str, config: Path, ws: Path, rules: list[str], extra: tuple[str, ...] = ()) -> tuple[int, list[dict], str]:
    args = [vla, *vla_cache_args(), "--config", str(config), "--workspace", str(ws), "--format", "json", *extra]
    for r in rules:
        args += ["--rule", r]
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode not in (0, 1):
        return p.returncode, [], p.stderr
    return p.returncode, json.loads(p.stdout or "[]"), p.stderr


def archived(ws: Path, base: str, tmp: str, env: dict[str, str] | None = None) -> tuple[Path | None, str]:
    """Extract `git archive <base>` of the workspace into `tmp`: its workspace path, or None and why. `env`: git's
    environment (landing_tree's object directory, where the merged tree lives)."""
    top = Path(subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel"], capture_output=True,
                              text=True, check=True).stdout.strip())
    sub = ws.resolve().relative_to(top.resolve()).as_posix()
    arch = subprocess.run(["git", "-C", str(top), "archive", "--format=tar", base, "--", sub or "."],
                          capture_output=True, env=env)
    if arch.returncode != 0:
        return None, f"git archive {base} failed: {arch.stderr.decode(errors='replace').strip()}"
    subprocess.run(["tar", "-x", "-C", tmp], input=arch.stdout, check=True)
    return Path(tmp) / sub, ""


class LandingError(Exception):
    """git could not merge HEAD into the base for a reason other than a content conflict."""


def landing_tree(ws: Path, base: str, objdir: str) -> tuple[str | None, str, str, dict[str, str] | None]:
    """What the trusted-code growth check measures against `base`: the landing delta, the tree of HEAD merged into
    `base` minus `base`. Returns (tree, base_rev, basis, env): `tree` None means the working tree itself (HEAD
    already contains `base`, as in CI's refs/pull/N/merge checkout and fresh_main_check.py); else the id of
    the merged tree (`git merge-tree --write-tree base HEAD`, as bar.sh runs on an unmerged head), whose objects go
    to `objdir` (the repository may be read-only, as on the build pool) and are read back with `env`. `base_rev` is
    the revision to measure the base on: `base`, or the merge base of HEAD and `base` when the merge conflicts (then
    `basis` says so). `basis` is printed in the gate's message. Any other merge failure raises LandingError: a
    silent fallback would measure a different number than CI and pass."""
    def git(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, env=env)
    sha = git("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}").stdout.strip()
    if not sha:
        return None, base, f"working tree minus {base} (not a commit)", None
    if git("merge-base", "--is-ancestor", sha, "HEAD").returncode == 0:
        return (None, base, f"landing delta: working tree (HEAD contains {base} {sha[:12]}) minus {base} {sha[:12]}",
                None)
    objects = Path(git("rev-parse", "--path-format=absolute", "--git-path", "objects").stdout.strip())
    env = dict(os.environ, GIT_OBJECT_DIRECTORY=objdir, GIT_ALTERNATE_OBJECT_DIRECTORIES=str(objects))
    m = git("merge-tree", "--write-tree", "--no-messages", sha, "HEAD", env=env)
    if m.returncode == 0 and m.stdout.strip():
        return m.stdout.split()[0], base, (f"landing delta: HEAD merged into {base} {sha[:12]} "
                                           f"(git merge-tree) minus {base} {sha[:12]}"), env
    if m.returncode != 1:
        raise LandingError(f"git merge-tree --write-tree {sha[:12]} HEAD failed (exit {m.returncode}): "
                           f"{m.stderr.strip()}")
    mb = git("merge-base", sha, "HEAD").stdout.strip()
    return None, mb, (f"NOT the landing delta: HEAD into {base} {sha[:12]} conflicts, so working tree minus the merge "
                      f"base {mb[:12]}; CI measures the merged tree and may disagree"), None


def scratch_dir() -> str | None:
    parent = os.environ.get("CARGO_TARGET_DIR")
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    return parent or None


# --- The trusted code's size: a growth check instead of a committed cap.
#
# Rule instance tcb-inventory (config/lint-rules/tcb-inventory.toml) names the trusted code. Its size has no committed cap,
# because a cap is one number every trusted-code change edits, so every two such pull requests conflicted. Instead
# the size is measured on the base and on what lands, each with its own revision's instance (`include`, `exclude`,
# `tests`, `loc.count`), by verus-lint itself: a copy of the instance with both caps at 0 reports the two counts.
# What lands is the head merged into the base (landing_tree), so the growth is the landing delta whether the head
# already contains the base (CI's merge checkout, fresh-main) or not (bar.sh on a PR head behind main): a
# head-vs-merge-base count misses what main added since, and a head-vs-main count subtracts it. On a conflict the
# merge base is used, and the message says so.
# A pull request that grows the non-test count needs one line in its body naming the measured growth, signed by the
# Core lead (GROWTH_LINE); a decrease or no change of it needs nothing, even when the test lines grow (tests of the
# trusted crates are not trusted code of the binary). Without a base (main, the main watcher, the hourly run)
# the counts are printed, and added to the job summary in CI, so each commit's size is in its run log.
TCB_RULE = "tcb-inventory"
TEST_RULE = "tcb-test-inventory"  # what is believed in tests alone, which no server links: counted on request (`--tcb-crates --inventory`), no part of the size
TCB_COUNT = {
    "non_test": re.compile(r"^the trusted code has (\d+) non-test lines \(cap 0\)$"),
    "total": re.compile(r"^the trusted code has (\d+) lines, tests included \(cap 0\)$"),
}
GROWTH_LINE = re.compile(r"^tcb-growth:\s*(?P<n>[+-]?\d+) non-test / (?P<t>[+-]?\d+) total, signed: Core lead$")


# --- The trusted text: trust/README.md explains the trust assumptions and holds the kernel obligations. With a base, a
# pull request that changes any of its lines outside a generated block (lines added plus lines removed, landing delta
# as for the size above) needs one body line naming that count, signed by the Core lead (TEXT_LINE). The lines inside a
# generated block (ci/generated_refresh.py GENERATED_BLOCKS and BLOCK: the kernel-evidence index, written by
# `kv_schema.py summary --write` and checked by the kernel-verifier schema tests and ci/freshness.py) need no
# signature: they follow from the certificates.
TRUSTED_TEXT = "trust/README.md"
EARLIER_TEXT = "core/tcb/TRUSTED.md"  # where a commit from before its move keeps it
TEXT_LINE = re.compile(r"^tcb-text:\s*(?P<n>\d+) changed lines outside generated blocks, signed: Core lead$")


def load_generated_refresh():
    """ci/generated_refresh.py of the repository this script is in (its generated paths and blocks, one copy), or
    None when there is no ci/ beside coral/."""
    ci = Path(__file__).resolve().parents[2] / "ci"
    if not (ci / "generated_refresh.py").is_file():
        return None
    sys.path.insert(0, str(ci))
    import generated_refresh  # noqa: PLC0415
    return generated_refresh


def trusted_text(ws: Path, rev: str | None, env: dict[str, str] | None = None) -> tuple[str, str] | None:
    """TRUSTED_TEXT at `rev` (a commit or tree id; None: the working tree), with its place, or None where it does not exist. A commit without it is read at EARLIER_TEXT."""
    if rev is None:
        f = ws / TRUSTED_TEXT
        return (f.read_text(encoding="utf-8"), TRUSTED_TEXT) if f.is_file() else None
    top = subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         check=True).stdout.strip()
    sub = ws.resolve().relative_to(Path(top).resolve()).as_posix()
    for rel in (TRUSTED_TEXT, EARLIER_TEXT):
        path = f"{sub}/{rel}" if sub not in ("", ".") else rel
        r = subprocess.run(["git", "-C", top, "show", f"{rev}:{path}"], capture_output=True, text=True, env=env)
        if r.returncode == 0:
            return r.stdout, rel
    return None


def compared(base: tuple[str, str] | None, head: tuple[str, str] | None) -> tuple[str | None, str | None]:
    """The two texts of trusted_text as they are held against each other. Only from the page's earlier place to today's a path that moved counts as the same
    (trust_sign.as_today), so a page that only moved has no changed line; with both at one place each byte counts."""
    a, b = (x and x[0] for x in (base, head))
    if not base or not head or base[1] == head[1]:
        return a, b
    import trust_sign  # noqa: PLC0415 -- as in plain_ratchet
    return trust_sign.as_today(a), trust_sign.as_today(b)


def hand_changes(base: str | None, head: str | None, outside) -> int:
    """Lines added plus lines removed between two versions of a file, after `outside` (generated_refresh's
    outside_blocks: each generated block's body dropped) on each; an absent version is empty."""
    a, b = (outside(t).splitlines() if t is not None else [] for t in (base, head))
    n = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            n += (i2 - i1) + (j2 - j1)
    return n


def hand_added(base: str | None, head: str | None, outside) -> int:
    """The lines hand_changes counts that the head adds (the rest it removes)."""
    a, b = (outside(t).splitlines() if t is not None else [] for t in (base, head))
    return sum(j2 - j1 for op, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
               if op != "equal")


def text_verdict(n: int, body: str | None, source: str) -> tuple[bool, list[str]]:
    """Whether a change of `n` hand-written lines of TRUSTED_TEXT passes, and the lines to print."""
    want = f"tcb-text: {n} changed lines outside generated blocks, signed: Core lead"
    if n == 0:
        return True, [f"tcb-text: no line of {TRUSTED_TEXT} outside its generated blocks changes; no tcb-text line "
                      "needed"]
    fix = (f"Ask the Core lead to review the change; once they sign it, put this line in the pull request body, then "
           f"rerun the job:\n  {want}\n(a change inside a generated block needs none: regenerate it, never edit it)")
    if body is None:
        return False, [f"error[tcb-text]: {TRUSTED_TEXT} changes {n} lines outside its generated blocks and the pull "
                       f"request body cannot be read ({source}). {fix}"]
    got = growth_lines(body, "tcb-text:")
    if len(got) != 1:
        return False, [f"error[tcb-text]: {TRUSTED_TEXT} changes {n} lines outside its generated blocks and the body "
                       f"({source}) has {len(got)} tcb-text lines, not one. {fix}"]
    m = TEXT_LINE.match(got[0])
    if not m or int(m["n"]) != n:
        return False, [f"error[tcb-text]: the body's line `{got[0]}` does not sign this change ({n} lines; the line is "
                       f"malformed, or stale after a later push). {fix}"]
    return True, [f"tcb-text: {n} changed lines of {TRUSTED_TEXT} outside its generated blocks match the signed line "
                  f"in {source}"]


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {toml_value(x)}" for k, x in v.items()) + " }"
    raise ValueError(f"cannot write {v!r} as TOML")


def tcb_instance(ws: Path, name: str = TCB_RULE) -> tuple[dict, dict]:
    """`ws`'s [ast] keys (without rules) and its instance `name`, from verus-lint.toml and the files or
    directories its `include` names."""
    top = tomllib.loads((ws / "verus-lint.toml").read_text())
    rules = dict(top.get("ast", {}).get("rules", {}))
    for inc in top.get("include", []):
        p = ws / inc
        for f in sorted(p.glob("*.toml")) if p.is_dir() else [p]:
            rules.update(tomllib.loads(f.read_text()).get("ast", {}).get("rules", {}))
    if name not in rules:
        raise KeyError(f"no rule instance {name}")
    return {k: v for k, v in top.get("ast", {}).items() if k != "rules"}, rules[name]


# A path the trusted-code count leaves out is named exactly (the instance's `exclude`): a glob could silently drop
# trusted files added later. So the generated receipt table too is excluded by exact path only.
GLOB_CHARS = set("*?[]{}")


def tcb_config(ws: Path, name: str = TCB_RULE) -> str:
    """A verus-lint config holding only `ws`'s instance `name`, as TCB_RULE, with both caps at 0, and `ws`'s [ast] keys.
    Raises ValueError for an `exclude` entry that is not an exact path (a glob)."""
    ast, inst = tcb_instance(ws, name)
    globs = [e for e in inst.get("exclude", []) if not isinstance(e, str) or GLOB_CHARS & set(e)]
    if globs:
        raise ValueError(f"{name} exclude takes exact paths, not globs: {globs}")
    rule = {k: inst[k] for k in ("kind", "include", "exclude", "tests") if k in inst}
    loc = inst.get("loc", {})
    rule["loc"] = {"count": loc.get("count", "all"), "max_non_test": 0, "max_total": 0} | {k: loc[k] for k in ("test_cfgs",) if k in loc}
    lines = ["[ast]"] + [f"{k} = {toml_value(v)}" for k, v in ast.items()]
    lines += ["", f"[ast.rules.{TCB_RULE}]"] + [f"{k} = {toml_value(v)}" for k, v in rule.items()]
    return "\n".join(lines) + "\n"


def tcb_findings(vla: str, ws: Path, name: str = TCB_RULE) -> tuple[list[dict] | None, str]:
    """verus-lint's findings for `ws`'s own instance `name` with both caps at 0 (tcb_config): the two size
    findings, each carrying the totals in its message and the per-crate counts in its help."""
    try:
        cfg = tcb_config(ws, name)
    except (OSError, KeyError, ValueError, tomllib.TOMLDecodeError) as e:
        return None, f"cannot read the {name} instance from verus-lint.toml: {e!r}"
    with tempfile.TemporaryDirectory(prefix="tcb-size-", dir=scratch_dir()) as tmp:
        path = Path(tmp) / "verus-lint.toml"
        path.write_text(cfg)
        rc, found, err = run_vla(vla, path, ws, [])
    if rc not in (0, 1):
        return None, f"verus-lint exited {rc}: {err.strip()}"
    return found, ""


def tcb_counts(vla: str, ws: Path) -> tuple[dict[str, int] | None, str]:
    """The trusted code's (non-test, total) code lines in `ws`, counted by verus-lint with `ws`'s own instance."""
    found, why = tcb_findings(vla, ws)
    if found is None:
        return None, why
    return tcb_totals(found)


def tcb_totals(found: list[dict]) -> tuple[dict[str, int] | None, str]:
    """The (non-test, total) counts in tcb_findings' output."""
    counts: dict[str, int] = {}
    for d in found:
        for key, pat in TCB_COUNT.items():
            if d.get("rule") == TCB_RULE and (m := pat.match(d.get("message", ""))):
                counts[key] = int(m[1])
    if set(counts) != set(TCB_COUNT) or not all(counts.values()):
        # Every count is at least 1 when the instance matches any code; a missing one means nothing matched, which
        # would read as a large decrease and pass, so it is an error.
        return None, f"verus-lint reported no trusted-code size (findings: {found!r})"
    return counts, ""


# verus-lint names each counted crate in the help of both size findings, `(per crate: <crate path>: <total> lines,
# <non-test> non-test; ...)`, the crate path relative to the workspace.
TCB_PER_CRATE = re.compile(r"\(per crate: (?P<list>[^()]*)\)$")
TCB_CRATE = re.compile(r"^(?P<crate>[^\s:;]+): (?P<total>\d+) lines, (?P<non_test>\d+) non-test$")


def tcb_crates(found: list[dict]) -> tuple[dict[str, dict[str, int]] | None, str]:
    """Each counted crate's {"non_test", "total"} code lines from tcb_findings' output, by crate path. None when a
    size finding lacks the per-crate list, an entry does not parse, or the crates do not sum to the totals (a format
    verus-lint changed reads as an error, never as fewer trusted lines)."""
    totals, why = tcb_totals(found)
    if totals is None:
        return None, why
    lists = {m["list"] for d in found if d.get("rule") == TCB_RULE
             and (m := TCB_PER_CRATE.search(d.get("help") or ""))}
    if len(lists) != 1:
        return None, f"verus-lint's size findings carry {len(lists)} distinct per-crate lists, not one: {found!r}"
    crates: dict[str, dict[str, int]] = {}
    for entry in lists.pop().split("; "):
        if not (m := TCB_CRATE.match(entry)) or m["crate"] in crates:
            return None, f"cannot read the per-crate entry {entry!r}"
        crates[m["crate"]] = {"non_test": int(m["non_test"]), "total": int(m["total"])}
    for key in TCB_COUNT:
        if sum(c[key] for c in crates.values()) != totals[key]:
            return None, f"the per-crate {key} counts do not sum to the total {totals[key]}: {crates!r}"
    return crates, ""


def tcb_crates_main(vla: str, ws: Path, name: str = TCB_RULE) -> int:
    """--tcb-crates: print the counts per crate of the trusted code, or of the inventory `name`, as JSON (`cargo coral tcb` reads it), with the totals
    and the trust ledger's directory (the instance's `ledger.file`), relative to the workspace."""
    found, why = tcb_findings(vla, ws, name)
    crates, why = tcb_crates(found) if found is not None else (None, why)
    if crates is None:
        print(f"cap_delta --tcb-crates: {why}", file=sys.stderr)
        return 2
    _, inst = tcb_instance(ws, name)
    totals = {k: sum(c[k] for c in crates.values()) for k in TCB_COUNT}
    print(json.dumps({"ledger": inst.get("ledger", {}).get("file", ""), **totals, "crates": crates}, sort_keys=True))
    return 0


# --- The size by part. No file holds these numbers: every change of trusted code would edit them, and two such changes clash.
# Each part's title and its crates: a path, or with a slash at its end all crates below it. The first that fits counts; the
# last part takes every counted crate that none fits.
TCB_PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Code that reads the declarations and makes contracts of them",
     ("std/kernels/contract-forms", "plan/contract-builders", "std/kernels/h100-declarations", "std/kernels/mi210-declarations",
      "plan/schema")),
    ("Kernel declarations", ("std/kernels/",)),
    ("The emitter, which writes the texts of a TPU's kernels", ("std/lowerings/",)),
    ("Drivers and the plain code around them", ("std/drivers/", "std/backends/", "std/devices/", "plan/program-head")),
    ("The rest: submission records, SHA-256, real functions", ()),
)


def tcb_parts(crates: dict[str, dict[str, int]]) -> dict[str, int]:
    """The non-test lines of each part of TCB_PARTS."""
    parts = dict.fromkeys((title for title, _ in TCB_PARTS), 0)
    for crate, n in crates.items():
        parts[next((t for t, paths in TCB_PARTS
                    if any(crate.startswith(p) if p.endswith("/") else crate == p for p in paths)),
                   TCB_PARTS[-1][0])] += n["non_test"]
    return parts


def tcb_size_main(vla: str, ws: Path) -> int:
    """--tcb-size: print the trusted code's size by part, counted now, and its sum."""
    found, why = tcb_findings(vla, ws)
    crates, why = tcb_crates(found) if found is not None else (None, why)
    if crates is None:
        print(f"cap_delta --tcb-size: {why}", file=sys.stderr)
        return 2
    parts = tcb_parts(crates)
    print("\n".join(("| Part | Lines |", "| --- | --- |",
                     *(f"| {t} | {n:,} |" for t, n in (*parts.items(), ("All of it", sum(parts.values())))))))
    return 0


def signs_advisory() -> bool:
    """CORAL_LINT_SIGNS=advisory (tools/bar.sh pre-merge): a missing or stale lead sign line in the pull request body
    (tcb-growth and tcb-text here, release-claim-growth in release_claim.py) does not fail the gate. The finding is
    still measured and printed, as a DISCLOSE: line: a sign never blocks a merge; trust, claim and trusted-code changes
    are disclosed after merge. Unset (coral-next, a local run), the sign line is required as before."""
    return os.environ.get("CORAL_LINT_SIGNS", "") == "advisory"


def disclose(ok: bool, lines: list[str], items: list[tuple[str, str, str]]) -> tuple[bool, list[str]]:
    """A sign verdict under signs_advisory(): a failed one passes; its `error[...]` lines (and the indented lines of the
    fix after them) give way to one line per item, `DISCLOSE: <kind> <row-or-path> <detail>`, which the lander copies
    into the disclosure log on merge. `items` are (kind, row or path, detail), kind one of trust-sign, tcb-growth,
    tcb-text, publish-new, release-claim-growth. Otherwise the verdict unchanged."""
    if ok or not signs_advisory():
        return ok, lines
    kept = [ln for ln in lines if not ln.startswith(("error[", "  "))]
    return True, kept + [f"DISCLOSE: {k} {w} {' '.join(d.split())}" for k, w, d in items]


# A build-pool host has no GitHub credentials, by design: the bar there reads no live body. Not a failed read.
NO_CREDENTIALS = ("PR body not read on the pool: sign lines are not checked here; the lander holds tcb-growth for its "
                  "lead")


def read_pr_body() -> tuple[str | None, str]:
    """The pull request's body, and where it came from; None and why when it cannot be read.

    CORAL_PR (a pull request number) with GH_TOKEN or GITHUB_TOKEN: the body now, from the GitHub REST API (through
    `gh api` when gh is installed), so after editing the body a rerun of the job sees it. Else CORAL_PR_BODY: the
    body as the CI event (or the build pool's run.sh) carried it (set but empty is an empty body). With neither gh nor
    a token (a build-pool host) and no CORAL_PR_BODY: None and NO_CREDENTIALS, which says so in one line."""
    pr = os.environ.get("CORAL_PR", "").strip()
    why = "CORAL_PR is not set"
    no_credentials = False
    if pr:
        repo = os.environ.get("GITHUB_REPOSITORY", "uw-syfi/llm-eq")
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if shutil.which("gh"):
            p = subprocess.run(["gh", "api", f"repos/{repo}/pulls/{pr}", "--jq", ".body // \"\""],
                               capture_output=True, text=True)
            if p.returncode == 0:
                return p.stdout.rstrip("\n"), f"pull request #{pr} (gh api)"
            why = f"gh api repos/{repo}/pulls/{pr} failed: {p.stderr.strip()}"
        elif token:
            import urllib.request
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/pulls/{pr}", headers={
                "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.load(r).get("body") or "", f"pull request #{pr} (GitHub REST API)"
            except OSError as e:
                why = f"GitHub REST API for #{pr} failed: {e}"
        else:
            why, no_credentials = NO_CREDENTIALS, True
    if "CORAL_PR_BODY" in os.environ:
        # The event's copy is the body when the run started: a line signed after that is missing from it. Say why the
        # live read was skipped, so a refusal on a stale body names its cause instead of looking like a missing sign.
        src = "the CI event's pull request body"
        if pr and no_credentials:
            src += " (as it was when the run started; no live read without credentials)"
        elif pr:
            src += f" (as it was when the run started; the live read failed: {why}; rerun once it can be read)"
        return os.environ["CORAL_PR_BODY"], src
    return None, why


def growth_lines(body: str, prefix: str = "tcb-growth:") -> list[str]:
    """The lines of the body's own part (trust_sign.parts: what follows a `late-sign:` line signs another merge) that start with `prefix`
    (backticks and surrounding whitespace ignored)."""
    from trust_sign import parts  # noqa: PLC0415 -- trust_sign imports this module
    out = []
    for line in parts(body)[0].splitlines():
        t = line.strip().strip("`").strip()
        if t.lower().startswith(prefix):
            out.append(t)
    return out


def growth_verdict(base: dict[str, int], head: dict[str, int], body: str | None,
                   source: str, basis: str = "") -> tuple[bool, list[str]]:
    """Whether the size change passes, and the lines to print. `body` None: the body could not be read (`source`
    says why). `basis` names what was measured (landing_tree)."""
    dn, dt = head["non_test"] - base["non_test"], head["total"] - base["total"]
    want = f"tcb-growth: {dn:+d} non-test / {dt:+d} total, signed: Core lead"
    out = [f"tcb-size: measured {basis}"] if basis else []
    out += [f"tcb-size: base {base['non_test']} non-test / {base['total']} total lines; head {head['non_test']} "
           f"non-test / {head['total']} total; change {dn:+d} non-test / {dt:+d} total"]
    if dn <= 0 and dt <= 0:
        out.append("tcb-size: the trusted code does not grow; no tcb-growth line needed")
        return True, out
    if dn <= 0:
        # Only the trusted crates' tests grow: no trusted line of the binary is added, so no lead sign is asked.
        out.append(f"tcb-size: only test lines grow ({dt:+d} total, {dn:+d} non-test); no tcb-growth line needed")
        return True, out
    fix = (f"Ask the Core lead to review the growth; once they sign it, put this line in the pull request body, then "
           f"rerun the job:\n  {want}")
    if body is None and source == NO_CREDENTIALS:
        out.append(f"error[tcb-growth]: the trusted code grows; {source}. {fix}")
        return False, out
    if body is None:
        out.append(f"error[tcb-growth]: the trusted code grows and the pull request body cannot be read ({source}), "
                   "so the growth is refused. CI sets CORAL_PR and GH_TOKEN; before merge run with CORAL_PR=<number> "
                   f"GH_TOKEN=$(gh auth token), or CORAL_PR_BODY set to the body. {fix}")
        return False, out
    got = growth_lines(body)
    if not got:
        out.append(f"error[tcb-growth]: the trusted code grows and the body ({source}) has no tcb-growth line. {fix}")
        return False, out
    if len(got) > 1:
        out.append(f"error[tcb-growth]: the body ({source}) has {len(got)} tcb-growth lines; keep exactly one:\n  "
                   f"{want}")
        return False, out
    m = GROWTH_LINE.match(got[0])
    if not m:
        out.append(f"error[tcb-growth]: the body's line `{got[0]}` is not in the form `{want}`")
        return False, out
    if (int(m["n"]), int(m["t"])) != (dn, dt):
        out.append(f"error[tcb-growth]: the body says {int(m['n']):+d} non-test / {int(m['t']):+d} total, but this "
                   f"head grows the trusted code by {dn:+d} non-test / {dt:+d} total (the line is wrong, or stale "
                   f"after a later push). {fix}")
        return False, out
    out.append(f"tcb-size: growth {dn:+d} non-test / {dt:+d} total matches the signed line in {source}")
    return True, out


def says_why(ws: Path, base: str, grows: int, body: str | None, source: str) -> tuple[bool, list[str]]:
    """For a growth of `grows` non-test lines: how many of the added lines stand inside a `verus!`, by file, which nothing
    judges, and whether the body says how much could be proved and why the rest is not (could_be_proved.py). Under
    signs_advisory() a missing line is a note, as a missing sign is: the Core lead reads it at the sign of the growth."""
    import could_be_proved  # noqa: PLC0415 -- could_be_proved imports this module
    try:
        if grows <= 0 or not could_be_proved.is_asked(ws, base):
            return True, []
        out = could_be_proved.inside_lines(could_be_proved.grown(ws, base)[1])
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        out = [f"could-be-proved: the added lines are not counted: {type(e).__name__}: {str(e)[:200]}"]
    if body is None:
        return True, [*out, f"could-be-proved: the text is not read ({source}), so its line is not judged here"]
    ok, lines = could_be_proved.verdict(grows, body, source)
    if not ok and signs_advisory():
        ok, lines = True, [ln.replace("error[", "note[", 1) for ln in lines]
    return ok, out + lines


def record(ws: Path, counts: dict[str, int]) -> list[str]:
    """No base: the head's size, printed, and appended to the GitHub job summary when there is one."""
    rev = subprocess.run(["git", "-C", str(ws), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    line = (f"tcb-size: {rev or 'HEAD'}: {counts['non_test']} non-test / {counts['total']} total lines "
            "(no base: recorded, not compared)")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with contextlib.suppress(OSError), open(summary, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return [line]


# --- tools/lint_baseline.tsv: main's own deny findings, generated by tools/lint_baseline.py (its docstring has the
# rules), never grown. main() leaves a listed finding out, fails on a row no finding matches (regenerate) and on a row
# the PR base's table lacks. The bl_ prefix keeps these names apart from the rest of this file's.

BL_TABLE_REL = "tools/lint_baseline.tsv"  # in the workspace
BL_LEAD = re.compile(r"^(?P<head>(?:error|warning)\[[^\]]+\]: [^\s:]+):\d+:\d+: ")


def bl_key(line: str) -> str:
    """A finding's key from its first text line (verus-lint's render): line and column numbers read as N."""
    line = line.rstrip("\n")
    m = BL_LEAD.match(line)
    if m:
        line = f"{m['head']}:N:N: " + QUOTED_LOCATION.sub(r"\g<path>:N", line[m.end():])
    else:
        line = QUOTED_LOCATION.sub(r"\g<path>:N", line)
    return line.replace("\t", " ")


def bl_key_of(d: dict) -> str:
    """The key of a finding in verus-lint's JSON form (cap_delta.render's first line)."""
    f, ln, col = d.get("file"), d.get("line", 0), d.get("col", 0)
    at = f"{f}:{ln}:{max(col, 1)}: " if f and ln > 0 else (f"{f}: " if f else "")
    word = {"allow": "allow", "warn": "warning", "deny": "error"}.get(d.get("level", ""), d.get("level", ""))
    return bl_key(f"{word}[{d['rule']}]: {at}{d['message']}")


def bl_parse(text: str) -> tuple[list[str], list[str]]:
    """The keys of a table's text, in order, and one line per malformed row."""
    rows, bad = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        if not line.startswith("error[") or "\t" in line or bl_key(line) != line:
            bad.append(f"lint_baseline: row {n} is not one error[...] finding key (line and column as N): {line[:160]}")
            continue
        rows.append(line)
    return rows, bad


def bl_load(path: Path) -> Counter:
    """The table's keys, counted (a missing or unreadable table excuses nothing)."""
    try:
        rows, _ = bl_parse(path.read_text(encoding="utf-8"))
    except OSError:
        return Counter()
    return Counter(rows)


# A size finding names its count (`file has 3842 lines (cap 1500)`). Its row is keyed by the rule and the path, and
# the row's count is a ceiling (`file has at most 3842 lines (cap 1500)`): the finding is listed while its count is at
# most the ceiling. So two changes that both edit an over-cap file land in either order with no table edit, a file
# that shrinks needs none either, and one that grows past its ceiling is a new finding. `generate` writes the current
# count, so regenerating lowers the ceiling. A row whose file is back under its cap (or gone) matches nothing: stale.
# A pull request may lower a ceiling or drop a row, never raise one or add one (bl_added_rows); growth under the
# ceiling is still refused pre-merge by the diff-scoped size check (excused: head count above base count is kept).
# A row without `at most` reads as the same ceiling.
BL_SIZE = re.compile(r"^error\[(?P<rule>size(?:-[a-z0-9-]+)?)\]: (?P<pre>\S+: .*? has )(?:at most )?(?P<n>\d+)"
                     r"(?P<post> lines \(cap \d+\))$")


def bl_ceiling(key: str) -> tuple[tuple[str, str], int] | None:
    """A size key's (rule, `path: ... has `) and its count; None for any other key. The cap is not part of it."""
    m = BL_SIZE.match(key)
    return ((m["rule"], m["pre"]), int(m["n"])) if m else None


def bl_row(key: str) -> str:
    """The table row `generate` writes for a finding key: a size finding as a ceiling at its count, any other as is."""
    m = BL_SIZE.match(key)
    return f"error[{m['rule']}]: {m['pre']}at most {m['n']}{m['post']}" if m else key


def bl_match(keys: list, table: Counter) -> tuple[list[str | None], Counter]:
    """For each key, the row that lists it (None: listed by none), and the rows no key used. Each row lists one
    finding. A size key is listed by a size row for its rule and path whose ceiling is at least its count (the
    smallest such ceiling); any other key by the identical row. A None key is listed by none."""
    left = Counter(table)
    ceilings: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for row in sorted(left):
        c = bl_ceiling(row)
        if c:
            ceilings.setdefault(c[0], []).extend([(c[1], row)] * left[row])
    for v in ceilings.values():
        v.sort()
    out: list[str | None] = []
    for k in keys:
        c = bl_ceiling(k) if k is not None else None
        if c:
            fits = [i for i, (n, _) in enumerate(ceilings.get(c[0], [])) if n >= c[1]]
            row = ceilings[c[0]].pop(fits[0])[1] if fits else None
        else:
            row = k if k is not None and left[k] > 0 else None
        if row is not None:
            left[row] -= 1
        out.append(row)
    return out, +left


def bl_drop(items: list, keyfn, table: Counter) -> tuple[list, int]:
    """`items` less those the table lists (bl_match; each row lists one), and how many were left out."""
    rows, _ = bl_match([keyfn(it) for it in items], table)
    out = [it for it, r in zip(items, rows) if r is None]
    return out, len(items) - len(out)


def bl_added_rows(head_text: str, bl_base_text: str | None, ren: "Renames | None" = None) -> list[str]:
    """The rows the head's table adds to the base's (none when the base has no table): a key listed more often than
    on the base, or a size row whose ceiling is above the base's for its rule and path (or that the base lacks).
    Lowering a ceiling or dropping a row adds nothing. With `ren` (renames()), a row the base lacks is not added when a
    base row the head dropped lists it after the change's moves (bl_match_moved: one base row for one head row), nor
    when it is a base row the head dropped with a shrunk crate list (shrunk_match)."""
    if bl_base_text is None:
        return []
    head = Counter(bl_parse(head_text)[0])
    base = Counter(bl_parse(bl_base_text)[0])
    added = [k for k in sorted((head - base).elements()) if bl_ceiling(k) is None]
    def by_path(rows: Counter) -> dict[tuple[str, str], list[tuple[int, str]]]:
        out: dict[tuple[str, str], list[tuple[int, str]]] = {}
        for k in rows.elements():
            c = bl_ceiling(k)
            if c:
                out.setdefault(c[0], []).append((c[1], k))
        return {p: sorted(v, reverse=True) for p, v in out.items()}
    hb, bb = by_path(head), by_path(base)
    for p, rows in sorted(hb.items()):
        was = bb.get(p, [])
        added += [k for i, (n, k) in enumerate(rows) if i >= len(was) or n > was[i][0]]
    dropped = base - head
    if ren and ren[0] and added:
        hit, dropped = bl_match_moved(added, dropped, ren)
        added = [k for k, r in zip(added, hit) if r is None]
    if added:  # a row whose crate list shrank replaces the base row it shrank from (shrunk_match)
        hit, _ = shrunk_match(added, dropped)
        added = [k for k, r in zip(added, hit) if r is None]
    return added


def bl_base_text(ws: Path, base: str) -> str | None:
    top = subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-prefix"], capture_output=True, text=True)
    rel = (top.stdout.strip() if top.returncode == 0 else "") + BL_TABLE_REL
    p = subprocess.run(["git", "-C", str(ws), "show", f"{base}:{rel}"], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None


def bl_check(ws: Path, base: str = "") -> list[str]:
    """One error line per malformed row and, with `base`, per row the base's table lacks (or ceiling it raises)."""
    path = ws / BL_TABLE_REL
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    _, bad = bl_parse(text)
    errs = [f"error[lint-baseline]: {BL_TABLE_REL}: {b}" for b in bad]
    errs += [f"error[lint-baseline]: {BL_TABLE_REL}: adds a row or raises a ceiling over its base {base} (rows may "
             f"only be removed or lowered; fix the finding instead): {k}"
             for k in (bl_added_rows(text, bl_base_text(ws, base), renames(ws, base)) if base else [])]
    return errs


def bl_stale(table: Counter, used: Counter) -> list[str]:
    """The rows none of the tree's finding keys `used` matches (bl_match): fixed findings whose rows must go."""
    return sorted(bl_match(sorted(used.elements()), table)[1].elements())


# --- Moved files. A change that moves a file (`git diff -M` from the merge base: a crate split, a rename) moves its
# findings: the finding's path, any path its message quotes and, when the file changed crate, the crate name a message
# names (one-name-one-type's `also defined in coral-x`) all change. A base-side key (a base finding in only_new, a base
# table row in bl_added_rows, a table row in `generate --base`) is also read through the change's renames, but only for
# a finding no exact key matched (a second pass), and only as the same rule with a message that differs by nothing
# but the path and crate mapping: so one base key still excuses one finding, a renamed key never matches a finding
# with another message, and a change with no rename is judged exactly as before.

def renames(ws: Path, base: str) -> tuple[dict[str, str], dict[str, list[str]]]:
    """The renames of this change against the merge base of HEAD and `base`, workspace-relative: {old path: new path}
    and {old crate: [new crate, ...]} for the renamed files whose package (nearest Cargo.toml's [package] name) differs
    between the merge base and the working tree. Empty when `base` is empty or not a revision."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)
    mb = git("merge-base", base, "HEAD").stdout.strip() if base else ""
    if not mb:
        return {}, {}
    p = git("diff", "-M", "--name-status", "-z", "--relative", mb)
    if p.returncode != 0:
        return {}, {}
    parts = p.stdout.split("\0")
    paths: dict[str, str] = {}
    i = 0
    while i < len(parts) and parts[i]:
        status = parts[i]
        if status.startswith(("R", "C")):
            if status.startswith("R"):
                paths[parts[i + 1]] = parts[i + 2]
            i += 3
        else:
            i += 2
    prefix = git("rev-parse", "--show-prefix").stdout.strip()
    old_tomls = set(git("ls-tree", "-r", "--name-only", "--full-tree", mb, "--", ":/" + prefix).stdout.split())

    def name_of(text: str | None) -> str | None:
        try:
            return tomllib.loads(text or "").get("package", {}).get("name") if text else None
        except tomllib.TOMLDecodeError:
            return None

    @functools.cache  # each crate's manifest once: 1,257 moved files took 134 s, a start of git for each
    def named(rel: str, old: bool) -> str | None:
        return name_of(git("show", f"{mb}:{prefix}{rel}").stdout if old else (ws / rel).read_text(encoding="utf-8", errors="replace"))

    def crate(path: str, old: bool) -> str | None:
        d = Path(path).parent
        while True:
            rel = (d / "Cargo.toml").as_posix().removeprefix("./")
            if old and prefix + rel in old_tomls:
                return named(rel, True)
            if not old and (ws / rel).is_file():
                return named(rel, False)
            if d == d.parent or d.as_posix() in ("", "."):
                return None
            d = d.parent
    crates: dict[str, list[str]] = {}
    for old, new in paths.items():
        a, b = crate(old, True), crate(new, False)
        if a and b and a != b and b not in crates.setdefault(a, []):
            crates[a].append(b)
    return paths, {k: sorted(v) for k, v in crates.items() if v}


def moved_manifests(ws: Path, base: str) -> dict[str, str]:
    """{old manifest: new manifest} of the crates that stand in another folder than at the merge base with `base`, by package name. Git's
    renames miss some: a manifest is mostly relative paths, so a move can leave under half of its text the same. Only a manifest that is gone and
    one that is new are paired, and only when each is the one of its name."""
    def git(*args: str) -> str:
        p = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)
        return p.stdout if p.returncode == 0 else ""

    mb = git("merge-base", base, "HEAD").strip() if base else ""
    if not mb:
        return {}
    named: dict[str, dict[str, list[str]]] = {"D": {}, "A": {}}
    for kind, at in (("D", file_at(ws, mb)), ("A", file_at(ws, None))):
        for f in git("diff", "--no-renames", f"--diff-filter={kind}", "--name-only", "-z", "--relative", mb).split("\0"):
            if Path(f).name == "Cargo.toml":
                try:
                    name = tomllib.loads(at(f) or "").get("package", {}).get("name")
                except tomllib.TOMLDecodeError:
                    continue
                if name:
                    named[kind].setdefault(name, []).append(f)
    return {old[0]: named["A"][n][0] for n, old in named["D"].items() if len(old) == len(named["A"].get(n, ())) == 1}


def by_name_first(renamed: dict[str, str], moved: dict[str, str]) -> dict[str, str]:
    """Git's renames and the moved crates in one. A new manifest belongs to the crate that it names, so git's pair of it with another crate's, a dead one's that looked alike, goes."""
    return {old: new for old, new in renamed.items() if new not in moved.values()} | moved


Renames = tuple[dict[str, str], dict[str, list[str]]]


def moved_variants(file: str, message: str, ren: Renames) -> list[tuple[str, str]]:
    """The (file, message) forms a base-side finding takes after this change's moves, other than its own: the paths
    mapped (its file and every path token of its message), then also each choice of new crate for each old crate a
    message names (whole names only: `coral-x` is not inside `coral-x-y`)."""
    paths, crates = ren
    if not paths:
        return []
    def tok(names) -> re.Pattern[str]:
        return re.compile(r"(?<![\w./-])(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                          + r")(?![\w./-])")
    pat = tok(paths)
    f2, m2 = paths.get(file, file), pat.sub(lambda m: paths[m[1]], message)
    out = [(f2, m2)]
    named = [c for c in crates if re.search(r"(?<![\w-])" + re.escape(c) + r"(?![\w-])", m2)]
    choices: list[dict[str, str]] = [{}]
    for c in named:
        choices = [dict(ch, **{c: n}) for ch in choices for n in crates[c]]
    for ch in choices:
        if ch:
            cp = re.compile(r"(?<![\w-])(" + "|".join(re.escape(c) for c in ch) + r")(?![\w-])")
            out.append((f2, cp.sub(lambda m: ch[m[1]], m2)))
    seen, uniq = {(file, message)}, []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


BL_PARTS = re.compile(r"^(?P<lead>(?:error|warning)\[[^\]]+\]: )(?P<file>[^\s:]+)(?P<at>(?::N:N)?: )(?P<msg>.*)$")


def bl_moved_variants(key: str, ren: Renames) -> list[str]:
    """moved_variants of a table key (`error[rule]: file:N:N: message`, or a size row's `file: message`)."""
    m = BL_PARTS.match(key)
    if not m:
        return []
    return [f"{m['lead']}{f}{m['at']}{msg}" for f, msg in moved_variants(m["file"], m["msg"], ren)]


def bl_match_moved(keys: list, rows: Counter, ren: Renames) -> tuple[list[str | None], Counter]:
    """The second pass: for each key (None: skip), a row of `rows` (the rows the exact pass left) one of whose moved
    variants lists it (the same rule and message after the mapping; a size row's ceiling at least the key's count,
    the smallest such), and the rows still left. Each row lists one key."""
    left = Counter(rows)
    variants = {r: bl_moved_variants(r, ren) for r in left}
    out: list[str | None] = []
    for k in keys:
        pick = None
        if k is not None:
            kc = bl_ceiling(k)
            fits = []
            for r, vs in variants.items():
                if left[r] <= 0:
                    continue
                for v in vs:
                    vc = bl_ceiling(v)
                    if kc and vc and vc[0] == kc[0] and vc[1] >= kc[1]:
                        fits.append((vc[1], r))
                    elif not kc and v == k:
                        fits.append((0, r))
            if fits:
                pick = min(fits)[1]
                left[pick] -= 1
        out.append(pick)
    return out, +left



# --- A shrunk crate list. one-name-one-type names every other crate that defines the type (`pub struct X` is also
# defined in coral-a, coral-b). Deleting one of those definitions shrinks the message of each remaining finding: the
# same finding with one crate fewer, not a new one. A third pass (after exact keys and moves) lets a base-side key left
# over (a base finding in only_new, a table row in bl_added_rows, `generate` and the stale-row check) list a deny
# finding of the same rule, file and item whose crate list is a non-empty subset of the key's. A superset (a new
# duplicate crate) is still new, and one base key lists one finding.
SHRINK_RULES = frozenset({"one-name-one-type"})
ALSO_DEFINED = re.compile(r"^(?P<item>.+) is also defined in (?P<crates>[\w-]+(?:, [\w-]+)*)$")


def key_parts(key) -> tuple[str, str, str] | None:
    """(rule, file, message) of a finding_key tuple or a table key (`error[rule]: file:N:N: message`)."""
    if isinstance(key, tuple):
        return key
    m = BL_PARTS.match(key) if isinstance(key, str) else None
    return (m["lead"].split("[", 1)[1].split("]", 1)[0], m["file"], m["msg"]) if m else None


def shrunk_from(key, base_key) -> bool:
    """Whether finding `key` is base-side `base_key` with a shrunk crate list: the same SHRINK_RULES rule, file and
    item, and a non-empty crate list that is a subset of the base key's."""
    a, b = key_parts(key), key_parts(base_key)
    if a is None or b is None or a[0] not in SHRINK_RULES or a[:2] != b[:2]:
        return False
    ma, mb = ALSO_DEFINED.match(a[2]), ALSO_DEFINED.match(b[2])
    if not ma or not mb or ma["item"] != mb["item"]:
        return False
    crates = set(ma["crates"].split(", "))
    return bool(crates) and crates <= set(mb["crates"].split(", "))


def shrunk_match(keys: list, left: Counter) -> tuple[list, Counter]:
    """The third pass: for each key (None: skip), a key of `left` it shrank from (shrunk_from; the first in sorted
    order), and the keys of `left` still unused. Each key of `left` lists one key."""
    left = Counter(left)
    out = []
    for k in keys:
        pick = None
        if k is not None and (key_parts(k) or ("",))[0] in SHRINK_RULES:
            pick = next((b for b in sorted(left) if left[b] > 0 and shrunk_from(k, b)), None)
            if pick is not None:
                left[pick] -= 1
        out.append(pick)
    return out, +left

# --- Changed-files mode: one presence ratchet judged on a few files, fast enough for a pre-commit hook
# (tools/open_spec_check.sh). verus-lint parses the whole workspace even with --changed (about 1 to 2 s), so each side
# runs in a temporary workspace holding only the given files, at their own paths, in crates of their own names, with
# the config's [ast] keys and this one instance (a file-scope rule reads nothing else): the head side from the working
# tree, the base side from `git show <base>:<file>`. A head finding is new when its key is not on the base side and its
# item (`[Type::]fn`) is not either (a function moved between two given files passes, from a file the change deletes
# too: its base text is read). One that is new in a file from which another is gone may only be renamed: a NOTE, and no refusal. Advisory: the pull request's ast gate is the check of record (it also counts a move
# from a file not given).
def files_at(ws: Path, rev: str) -> dict[str, str]:
    """{workspace-relative path: blob} of commit `rev`."""
    p = subprocess.run(["git", "-C", str(ws), "ls-tree", "-r", "-z", rev], capture_output=True)  # below the workspace, and named from there
    if p.returncode:
        raise RuntimeError(f"the files of {rev} cannot be read: {p.stderr.decode(errors='replace').strip()[:200]}")
    rows = (x.split("\t", 1) for x in p.stdout.decode(errors="surrogateescape").split("\0") if x)
    return {path: what.split()[2] for what, path in rows if what.split()[1] == "blob"}


def texts_at(ws: Path, files: dict[str, str], paths) -> dict[str, bytes]:
    """{path: its bytes} of those `paths` that `files` (files_at) has. One git process for all: three for each file took over 150 s on a pull request of some thousand files."""
    import trust_sign  # noqa: PLC0415 -- as above
    has = [p for p in dict.fromkeys(paths) if p in files]
    return dict(zip(has, trust_sign.cat_blobs(ws, [files[p] for p in has])))


def mini_findings(vla: str, ws: Path, config: Path, rules: list[str], texts: dict[str, bytes], files: dict[str, str]
                  ) -> tuple[list[dict] | None, str]:
    """The findings of `rules` on `texts` ({workspace-relative path: file bytes}) in a temporary workspace (verus-lint reads
    them; this code copies bytes and reads none). `files`: the crates are those of these commits (files_at) too, one that is not checked out."""
    @functools.lru_cache(maxsize=None)
    def crate_of(d: Path) -> Path | None:
        if d == Path("."):
            return None
        return d if (ws / d / "Cargo.toml").is_file() or f"{d.as_posix()}/Cargo.toml" in files else crate_of(d.parent)
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    ast = {k: v for k, v in data.get("ast", {}).items() if k != "rules"}
    lines = ["[ast]"] + [f"{json.dumps(k)} = {toml_value(v)}" for k, v in ast.items()]
    instances = config_instances(config)
    for rule in rules:
        lines += ["", f"[ast.rules.{json.dumps(rule)}]"]
        lines += [f"{json.dumps(k)} = {toml_value(v)}" for k, v in instances[rule].items()]
    homes = sorted({d for rel in texts if (d := crate_of(Path(rel).parent))})
    kept = texts_at(ws, files, [f"{d.as_posix()}/Cargo.toml" for d in homes if not (ws / d / "Cargo.toml").is_file()])
    crates: dict[str, str] = {}
    for d in homes:
        text = kept.get(f"{d.as_posix()}/Cargo.toml")
        name = tomllib.loads(text.decode("utf-8") if text is not None else (ws / d / "Cargo.toml").read_text(encoding="utf-8")).get("package", {}).get("name")
        crates[d.as_posix()] = name or d.name
    with tempfile.TemporaryDirectory(prefix="cap-delta-changed-") as tmp:
        t = Path(tmp)
        (t / "verus-lint.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (t / "Cargo.toml").write_text(f"[workspace]\nmembers = {json.dumps(sorted(crates))}\n", encoding="utf-8")
        for d, name in crates.items():
            (t / d).mkdir(parents=True, exist_ok=True)
            (t / d / "Cargo.toml").write_text(f"[package]\nname = {json.dumps(name)}\n", encoding="utf-8")
        for rel, text in texts.items():
            (t / rel).parent.mkdir(parents=True, exist_ok=True)
            (t / rel).write_bytes(text)
        p = subprocess.run([vla, "--config", str(t / "verus-lint.toml"), "--workspace", str(t), "--format", "json"],
                           capture_output=True, text=True)
    if p.returncode not in (0, 1):
        return None, p.stderr.strip()
    return [d for d in json.loads(p.stdout or "[]") if d.get("rule") in rules], ""


def changed_new(head: list[dict], base: list[dict], rule: str) -> list[dict]:
    """The head findings of `rule` whose key is not on the base and whose item is not on the base either."""
    old = {presence_key(d) for d in base if d.get("rule") == rule}
    items = {presence_item(k) for k in old}
    return [dict(d, level="deny") for d in head if d.get("rule") == rule and presence_key(d) not in old
            and presence_item(presence_key(d)) not in items]


def changed_main(a: argparse.Namespace) -> int:
    """--changed mode: exit 1 when a given file holds a finding of a presence ratchet of `a.rule` (one or more) new
    against `a.base`."""
    if not a.rule or any(r not in PRESENCE_RATCHET or r in PRESENCE_BY_FILE for r in a.rule) or not a.base:
        print(f"cap_delta: --changed needs --base and each --rule naming a per-function presence ratchet "
              f"({', '.join(sorted(set(PRESENCE_RATCHET) - PRESENCE_BY_FILE))})")
        return 2
    ws = a.workspace.resolve()
    head_texts: dict[str, bytes] = {}
    rels: list[str] = []
    for p in a.changed:
        q = Path(p).resolve()
        try:
            rel = q.relative_to(ws).as_posix()
        except ValueError:
            continue  # outside the workspace (another subproject): nothing to judge
        rels.append(rel)
        if not a.head and q.is_file():  # verus-lint judges the Rust files among them and ignores the rest
            head_texts[rel] = q.read_bytes()
    try:
        head_files = files_at(ws, a.head) if a.head else {}
        head_texts |= texts_at(ws, head_files, rels)  # the commit that is pushed, whatever the working tree holds
        if not head_texts:
            return 0
        # The base side reads every given path, a file the change deletes (or renames away) too: a function it held that
        # a given head file holds now is a move, not a new finding (changed_new matches by item).
        base_files = files_at(ws, a.base)
        base_texts = texts_at(ws, base_files, rels)
    except RuntimeError as e:
        print(f"cap_delta: {e}")
        return 2
    config = (a.config or ws / "verus-lint.toml").resolve()
    head, why = mini_findings(a.vla, ws, config, a.rule, head_texts, head_files)
    base, bwhy = mini_findings(a.vla, ws, config, a.rule, base_texts, {**base_files, **head_files}) if base_texts else ([], "")
    if head is None or base is None:
        print(f"cap_delta: verus-lint failed: {why or bwhy}")
        return 2
    total = 0
    for rule in a.rule:
        new = changed_new(head, base, rule)
        # Whether a function only has another name says `cargo coral renamed`, and here nobody builds it: where one of the rule is new in a file and another gone
        # from it, the pull request's ast gate decides, one new for each that is gone.
        gone = Counter(d.get("file") for d in base if d.get("rule") == rule and presence_key(d) not in {presence_key(x) for x in head if x.get("rule") == rule})
        left = []
        for d in new:
            if gone[d.get("file")] > 0:
                gone[d.get("file")] -= 1
                print(f"NOTE[{rule}]: {presence_key(d).split(':', 1)[1]} is new and another is gone from its file: the pull request's check says whether it is only renamed")
            else:
                left.append(d)
        new = left
        for d in new:
            print(render(d))
        print(f"NOTE[{rule}]: {len(head_texts)} file(s) checked against {a.base}; {len(new)} new finding(s)")
        total += len(new)
    return 1 if total else 0


def refuse(denied: list[str]) -> None:
    """Print every refusal, then their count: the last thing the gate says."""
    for text in denied:
        print(text)
    if denied:
        print(f"cap_delta: refused for the {len(denied)} error(s) just above (verus-lint's own `N at deny` counts the "
              "head alone, without the base and the pull request body)")


def trusted_code(ws: Path, tcb_base: str, base_size: dict[str, int], head_size: dict[str, int], head_text: tuple[str, str] | None,
                 basis: str, denied: list[str]) -> bool:
    """The trusted code's growth and its text's hand-written lines against the base: prints what passes, adds each
    refusal (its `error[...]` line with the lines of the fix) to `denied`. False: a tool error, printed."""
    def say(passed: bool, lines: list[str]) -> None:
        at = len(lines) if passed else next(i for i, line in enumerate(lines) if line.startswith("error["))
        for line in lines[:at]:
            print(line)
        if not passed:
            denied.append("\n".join(lines[at:]))

    body, source = read_pr_body() if (base_size["non_test"] < head_size["non_test"]
                                      or base_size["total"] < head_size["total"]) else ("", "")
    ok, lines = growth_verdict(base_size, head_size, body, source, basis)
    dn, dt = head_size["non_test"] - base_size["non_test"], head_size["total"] - base_size["total"]
    say(*disclose(ok, lines, [("tcb-growth", "coral/support/sha256", f"{dn:+d} non-test / {dt:+d} total lines; no "
                               f"matching `tcb-growth: ..., signed: Core lead` line ({source})")]))
    say(*says_why(ws, tcb_base, dn, body, source))
    gr = load_generated_refresh()
    if gr is None:
        print("cap_delta: cannot read the generated blocks: no ci/generated_refresh.py beside coral/")
        return False
    texts = compared(trusted_text(ws, tcb_base), head_text)
    n = hand_changes(*texts, gr.outside_blocks)
    body, source = (body, source) if body or n == 0 else read_pr_body()
    ok, lines = text_verdict(n, body if n else "", source)
    # a pure shrink (lines removed, none added) is disclosed as tcb-shrink, never as growth
    added = hand_added(*texts, gr.outside_blocks) if n else 0
    kind = "tcb-text" if added else "tcb-shrink"
    say(*disclose(ok, lines, [(kind, f"coral/{TRUSTED_TEXT}", f"+{added} / -{n - added} lines outside "
                               "generated blocks; no matching `tcb-text: ..., signed: Core lead` line")]))
    return True


SEEN_ENV = "CORAL_LINT_SEEN"  # the folder where bar.sh looks for what a gate has found before its verdict (lint.sh, step)


def on_changed_lines(ws: Path, base: str, head: list[dict], table: Counter) -> list[dict]:
    """The refused findings of the head that stand on a line that this change writes, or beside one, and those of size in a file that it makes longer; the rows of `table` are main's.
    Without the base's findings, so the change may still be excused: a function that it moves has its old finding on a new line. What stands elsewhere is not here."""
    mb = subprocess.run(["git", "-C", str(ws), "merge-base", base, "HEAD"], capture_output=True, text=True).stdout.strip() or base
    diff = subprocess.run(["git", "-C", str(ws), "diff", "-U0", "-M", "--no-color", "--no-ext-diff", "--relative", "--src-prefix=a/", "--dst-prefix=b/", mb, "--", "."], capture_output=True, text=True, errors="replace", check=True).stdout
    new: dict[str, set[int]] = {}
    grown: Counter = Counter()
    at = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            at = line[6:].rstrip("\t") if line.startswith("+++ b/") else None
        elif at and (m := re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)):
            gone, first, n = int(m[1] or 1), int(m[2]), int(m[3] or 1)
            new.setdefault(at, set()).update(range(first - 1, first + n + 1) if n else ())
            grown[at] += n - gone
    own = [d for d in head if d.get("level") == "deny" and (grown[d.get("file")] > 0 if cap_key(d) else d.get("line", 0) in new.get(d.get("file") or "", ()))]
    return bl_drop(own, bl_key_of, table)[0]


def say_early(ws: Path, base: str, head: list[dict], seconds: float) -> None:
    """Writes on_changed_lines into the folder SEEN_ENV as a red step's log, for the author reads it one to two minutes before this gate has the base and the trusted code. It judges nothing, and a fault of its own is only said."""
    into = os.environ.get(SEEN_ENV, "")
    if not into or not base:
        return
    try:
        if found := on_changed_lines(ws, base, head, bl_load(ws / BL_TABLE_REL)):
            part = Path(into) / "ast.early"
            part.write_text("".join(render(d) + "\n" for d in found) + f"   step ast: rc=1 in {seconds:.0f} s\n", encoding="utf-8")
            part.rename(Path(into) / "ast.seen")
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print(f"cap_delta: nothing said early: {str(e)[:200]}", file=sys.stderr)


NOT_HERE = Path("/var/tmp/coral-no-heavy-tools")


def not_here(mark: Path = NOT_HERE) -> str:
    """Why this host does not run the check, or "": the text of `mark`, a file that the host's own user or root put there. The check parses the whole tree on every
    processor for half a minute, and a host where many agents work runs it elsewhere; the text says where. CORAL_HEAVY_HERE=1 runs it all the same."""
    if os.environ.get("CORAL_HEAVY_HERE") == "1":
        return ""
    try:
        if mark.stat().st_uid not in (0, os.getuid()):
            return ""  # everybody can write there
        return mark.read_text(encoding="utf-8").strip() or f"{mark} is there"
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vla", required=True, help="the verus-lint-ast binary")
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--config", type=Path, help="default: WORKSPACE/verus-lint.toml")
    ap.add_argument("--base", default="", help="base revision; empty: every cap is absolute")
    ap.add_argument("--changed", nargs="+", default=None, metavar="FILE",
                    help="judge only these files, on presence ratchet --rule only (changed-files mode)")
    ap.add_argument("--head", default="", help="with --changed: the revision whose files are judged; empty: the working tree")
    ap.add_argument("--rule", action="append", default=[],
                    help="with --changed: a presence-ratchet instance (repeatable)")
    ap.add_argument("--inventory", choices=(TCB_RULE, TEST_RULE), default=TCB_RULE,
                    help="with --tcb-crates: the list to count; the second is what is believed in tests alone")
    ap.add_argument("--tcb-crates", action="store_true",
                    help="print the trusted code's counted lines per crate as JSON (cargo coral tcb); check nothing")
    ap.add_argument("--tcb-size", action="store_true",
                    help="print the trusted code's size by part; check nothing")
    a = ap.parse_args(argv)
    if a.changed is None and (why := not_here()):  # --changed judges a few files, in a push hook too
        print(f"cap_delta: not run on this host: {why}", file=sys.stderr)
        return 2
    if a.tcb_crates:
        return tcb_crates_main(a.vla, a.workspace, a.inventory)
    if a.tcb_size:
        return tcb_size_main(a.vla, a.workspace)
    if a.changed is not None:
        return changed_main(a)
    new_only = bool(a.base) and os.environ.get(NEW_ONLY_ENV, "") == "1"
    config = (a.config or a.workspace / "verus-lint.toml").resolve()
    # The head's findings, the head's trusted size (on the landing tree) and the base side (its trusted size and
    # findings) are independent verus-lint runs: they run side by side, so the gate takes about one run.
    began, sides = time.monotonic(), []

    def timed(name, side):
        got = side()
        sides.append(f"{name} {time.monotonic() - began:.0f}")
        return got

    def head_side():
        rc, found, err = run_vla(a.vla, config, a.workspace, [], ("--allowed",))
        head, kept_out = parted(found)
        if rc in (0, 1):
            say_early(a.workspace, a.base, head, time.monotonic() - began)
        return rc, head, kept_out, err

    def parted(found: list[dict]) -> tuple[list[dict], list[dict]]:
        """(the findings, those that allow comments keep out (with_allowed)) of a run with `--allowed`: one run says both, at the cost of one (32 s of a processor on the whole tree)."""
        return [d for d in found if d.get("level") != "allow"], [d for d in found if d.get("level") == "allow"]

    def tcb_side():
        # The trusted code's growth is the landing delta (landing_tree): the same quantity bar.sh (an unmerged head),
        # coral-next's gates-lint and fresh-main (GitHub's merge checkout) see.
        with tempfile.TemporaryDirectory(prefix="cap-delta-objects-", dir=scratch_dir()) as objdir:
            try:
                tree, tcb_base, basis, genv = (landing_tree(a.workspace, a.base, objdir) if a.base
                                               else (None, "", "", None))
            except LandingError as e:
                return {"error": f"cap_delta: cannot measure the landing delta against {a.base}: {e}"}
            head_text = trusted_text(a.workspace, tree, genv)
            if tree is None:
                head_size, why = tcb_counts(a.vla, a.workspace)
            else:
                with tempfile.TemporaryDirectory(prefix="cap-delta-merged-", dir=scratch_dir()) as tmp:
                    mws, why = archived(a.workspace, tree, tmp, genv)
                    head_size, why = tcb_counts(a.vla, mws) if mws is not None else (None, why)
        return {"tcb_base": tcb_base, "basis": basis, "head_text": head_text, "head_size": head_size, "why": why}

    def base_side():
        base = base_size = allowed = None
        why = swhy = awhy = ""
        with tempfile.TemporaryDirectory(prefix="cap-delta-", dir=scratch_dir()) as tmp:
            bws, why = archived(a.workspace, a.base, tmp)
            if bws is not None:
                # The trusted code's size first: tcb_counts reads the base's own instance, before base_config adds
                # the head's instances to the base tree's config.
                base_size, swhy = tcb_counts_at(a.vla, a.workspace, a.base, bws)
                try:
                    bconfig = base_config(config, a.workspace, bws)
                    # Only the scoped instances the base's config defines: a config without a signed exception's own
                    # instance (size-<crate>) has nothing of it to compare, and verus-lint refuses an unknown --rule.
                    have = config_rules(bconfig)
                except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
                    bconfig, why = None, f"cannot build the base's verus-lint config: {e!r}"
                if bconfig is not None:
                    rules = [] if new_only else scoped_rules(have)  # []: every rule
                    asked = sorted({*rules, *(overridable_ids(ratchet_config_at(a.workspace, a.base)))}) if rules else []
                    sha = commit_of(a.workspace, a.base)
                    # Cached only for a config inside the base tree (its includes are the base commit's own files,
                    # plus the head-only instances written into its text); the head's config falls back to no cache.
                    in_base = bconfig.resolve().is_relative_to(bws.resolve())
                    fkey = (cache_key("findings", sha, vla_identity(a.vla), bconfig.read_text(), "--allowed", *asked)
                            if sha and in_base else None)
                    both = cache_get("findings", fkey) if fkey else None
                    if both is None:
                        brc, found, berr = run_vla(a.vla, bconfig, bws, asked, ("--allowed",))
                        if brc in (0, 1):
                            both = found
                            if fkey:
                                cache_put("findings", fkey, found)
                        else:
                            why = awhy = f"verus-lint on base {a.base} exited {brc}: {berr.strip()}"
                    if both is not None:
                        base, allowed = parted(both)
                        base = [d for d in base if not rules or d.get("rule") in rules]
        return {"base": base, "base_size": base_size, "why": why, "swhy": swhy, "archived": bws is not None,
                "allowed": allowed, "awhy": awhy}

    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        f_head, f_tcb = ex.submit(timed, "head", head_side), ex.submit(timed, "trusted code", tcb_side)
        f_base = ex.submit(timed, "base", base_side) if a.base else None
        rc, head, head_allowed, err = f_head.result()
        t, b = f_tcb.result(), (f_base.result() if f_base else None)
    sys.stderr.write(err)
    print(f"cap_delta: its sides, by the second when each had its answer: {', '.join(sides)}", file=sys.stderr)
    if rc not in (0, 1):
        return 2
    if "error" in t:
        print(t["error"])
        return 2
    tcb_base, basis, head_text, head_size = t["tcb_base"], t["basis"], t["head_text"], t["head_size"]
    if head_size is None:
        print(f"cap_delta: cannot measure the trusted code on the head ({basis or 'no base'}): {t['why']}")
        return 2
    base = base_size = None
    if a.base:
        base, base_size, why, swhy = b["base"], b["base_size"], b["why"], b["swhy"]
        if base is None:
            print(f"NOTE: cannot lint base {a.base} ({why}); every count cap is absolute")
        if base_size is not None and tcb_base != a.base:
            with tempfile.TemporaryDirectory(prefix="cap-delta-mb-", dir=scratch_dir()) as tmp:
                mbws, swhy = archived(a.workspace, tcb_base, tmp)
                base_size, swhy = tcb_counts_at(a.vla, a.workspace, tcb_base, mbws) if mbws is not None else (None, swhy)
        if base_size is None:
            print(f"cap_delta: cannot measure the trusted code on base {a.base}: {swhy if b['archived'] else why}")
            return 2
    ren = renames(a.workspace, a.base) if a.base else ({}, {})
    kept, notes = compare(head, base, ren, (lambda old, new: renamed_in(a.workspace, a.base, old, new)) if a.base else None)
    for rule, rel in KNOWN_IN.items() if a.base else ():
        now, then = (file_at(a.workspace, rev)(rel) or "" for rev in (None, a.base))
        fewer, stale = known_sites(kept, head, now, then, rule, ren[0] if ren else {})
        if len(fewer) < len(kept):
            notes.append(f"NOTE[{rule}]: {len(kept) - len(fewer)} of the new finding(s) stand in {rel} as known: those lines may only go")
        kept = fewer + stale
    # Main's own findings, listed in tools/lint_baseline.tsv (generated, never grows), fail no run, on main or on a
    # pull request. A row no finding of this tree matches (a fixed finding) fails: regenerate, the table shrinks.
    # With a base, a diff-scoped cap finding still kept here grew in this change (compare() dropped the rest): a
    # ceiling above its count does not excuse it, so the ceiling's slack is for parallel changes, never growth.
    btable = bl_load(a.workspace / BL_TABLE_REL)
    grew = (lambda d: cap_key(d) is not None) if base is not None else (lambda d: False)
    kept, nb = bl_drop(kept, lambda d: bl_key_of(d) if d.get("level") == "deny" and not grew(d) else None, btable)
    if nb:
        notes.append(f"NOTE[lint-baseline]: {nb} finding(s) listed in {BL_TABLE_REL} (main's), not counted")
    # Then only_new, against the base's findings the table does not list: a row and a base finding are two names for
    # one finding of main, so each excuses one head finding, not one each. In the other order a file with two listed
    # findings on the base passed a head with three (the base excused two, the two rows the third).
    if new_only and base is not None:
        kept, nnotes = only_new(kept, new_only_base(base, btable), ren)
        notes += nnotes
    head_keys = Counter(bl_key_of(d) for d in head if d.get("level") == "deny")
    gone = bl_stale(btable, head_keys)
    # A stale row whose finding moved with a file this change renames: say so (the table must follow the move, or
    # main fails after the merge), and leave out the moved finding it lists, so the error names the one fix.
    moved_rows: list[tuple[str, str]] = []
    if gone and ren[0]:
        keys = sorted(head_keys.elements())
        unlisted = [k for k, r in zip(keys, bl_match(keys, btable)[0]) if r is None]
        hit, _ = bl_match_moved(unlisted, Counter(gone), ren)
        moved_rows = [(r, k) for k, r in zip(unlisted, hit) if r is not None]
        left = Counter(gone)
        for r, _ in moved_rows:
            left[r] -= 1
        gone = sorted((+left).elements())
        followed = Counter(k for _, k in moved_rows)
        rest = []
        for d in kept:
            k = bl_key_of(d) if d.get("level") == "deny" else None
            if k is not None and followed[k] > 0:
                followed[k] -= 1
                continue
            rest.append(d)
        kept = rest
    # A stale row whose finding's crate list shrank (shrunk_match): the same, so the one fix is to regenerate.
    shrunk_rows: list[tuple[str, str]] = []
    if gone:
        keys = sorted(head_keys.elements())
        listed = Counter(r for r in bl_match(keys, btable)[0] if r is not None)
        listed.update(k for _, k in moved_rows)
        unlisted = list((Counter(keys) - listed).elements())
        hit, _ = shrunk_match(unlisted, Counter(gone))
        shrunk_rows = [(r, k) for k, r in zip(unlisted, hit) if r is not None]
        left = Counter(gone)
        for r, _ in shrunk_rows:
            left[r] -= 1
        gone = sorted((+left).elements())
        followed = Counter(k for _, k in shrunk_rows)
        rest = []
        for d in kept:
            k = bl_key_of(d) if d.get("level") == "deny" else None
            if k is not None and followed[k] > 0:
                followed[k] -= 1
                continue
            rest.append(d)
        kept = rest
    berrs = bl_check(a.workspace, a.base) + [
        f"error[lint-baseline]: {BL_TABLE_REL} lists a finding this tree no longer has; regenerate it "
        f"(python3 tools/lint_baseline.py generate): {k}" for k in gone] + [
        f"error[lint-baseline]: {BL_TABLE_REL} row moved with a file this change renames; regenerate it "
        f"(python3 tools/lint_baseline.py generate --base {a.base}): {r} -> {k}" for r, k in moved_rows] + [
        f"error[lint-baseline]: {BL_TABLE_REL} row's crate list shrank with a deleted definition; regenerate it "
        f"(python3 tools/lint_baseline.py generate): {r} -> {k}" for r, k in shrunk_rows]
    rnotes: list[str] = []
    if a.base:
        berrs += hard_ratchet(hard_texts_at(a.workspace, None), hard_texts_at(a.workspace, a.base))
        berrs += plain_ratchet(file_at(a.workspace, None), file_at(a.workspace, a.base))
        tier_errs, tier_notes = tier_ratchet(file_at(a.workspace, None), file_at(a.workspace, a.base),
                                             by_name_first(ren[0], moved_manifests(a.workspace, a.base)))
        berrs += tier_errs
        lost = [f"error[allow-ratchet]: cannot list the allow comments ({w}); the ratchet cannot judge them" for w in (b["awhy"],) if w]
        berrs += lost
        rkept, rnotes = allow_ok_verdict(allow_ratchet(with_allowed(ratchet_config_at(a.workspace, None), head_allowed),
                                                       with_allowed(ratchet_config_at(a.workspace, a.base),
                                                                    b["allowed"]), ren[0]))
        berrs += rkept
        rnotes += tier_notes
    # What refuses is printed last (refuse()): among 140 warnings and notes nobody finds it.
    denied = [render(d) for d in kept if d.get("level") == "deny"] + berrs
    for d in kept:
        if d.get("level") != "deny":
            print(render(d))
    for n in notes + rnotes:
        print(n)
    if a.base and base is not None:
        print(f"cap_delta: base {a.base}: {len(notes)} count-cap finding(s) over cap on base and not made worse; "
              f"{len(kept)} finding(s) kept")
    try:
        if base_size is None:
            for line in record(a.workspace, head_size):
                print(line)
        elif not trusted_code(a.workspace, tcb_base, base_size, head_size, head_text, basis, denied):
            return 2
    finally:  # also when the check of the trusted code stops half way: what was refused before it is still said
        refuse(denied)
    return 1 if denied else 0


if __name__ == "__main__":
    sys.exit(main())
