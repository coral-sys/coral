#!/usr/bin/env python3
"""The Core lead's signs, enforced on main: every merge that changes trusted code, trusted text or a trust assumption carries its signed line.

Before a merge nothing in the repository enforces them (tools/bar.sh runs them advisory: a sign comes late, on the final head) and a merge by
hand passes no other gate. So coral-main-quick runs this on every push, over each commit main took since the last run whose step passed: runs
coalesce, and an unsigned merge stays red until it is answered. The three verdicts are lint.sh's own, on the merge's own diff (its first parent)
and the message of its commit on main: trust_sign.verdict (trust-sign), cap_delta.growth_verdict (tcb-growth), cap_delta.text_verdict (tcb-text).
A merge takes the text of its pull request as its message, and nobody can write over that. The pull request's own text can be edited after the
merge, both ways: an older copy written over it can lose a signed line, and one could be put in afterwards. So it is never read here.

A refused merge is answered by one of:
  - a later pull request, itself with no trusted change, whose merge message (its text when it lands) has the line `late-sign: <the refused merge's 40-hex sha>` and, below it, the
    signed lines this check printed (`signed at` that same sha). One `late-sign:` part per refused merge;
  - a later merge that puts the trusted files it changed back as they were (a revert), which then needs no sign either.

Usage: merged_signs.py --vla VERUS_LINT_AST --workspace WS [--since REV]   (on HEAD; no --since: the last passed run, from GitHub)
Needs GH_TOKEN and GITHUB_REPOSITORY to ask which commits are merges of a pull request; fetches the history it needs into a shallow checkout. No cargo.
Exit status: 0 every merge is signed or needs no sign, 1 one is refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_delta  # noqa: E402
import trust_sign  # noqa: E402

WORKFLOW, STEP = "coral-main-quick.yml", "The Core lead's signs on what main took (merged_signs.py)"
LOOK_BACK = 60  # passed runs, and as many failed ones, searched for the last passed step
SIDE_BY_SIDE = 6  # merges judged at a time: each is some 40 short git processes (12-29: 64 merges one after the other took over 7 minutes)
COME_TO = ("merged-come-to", "main")  # cap_delta's cache keeps under it how far the merges were judged
DEPTHS = (0, 60, 300, 1500)
SIGNED_DEPTH = 300  # a signed commit's fetch: enough to reach where its branch left main


class ToolError(Exception):
    """The check could not judge: never a pass."""


def git(ws: Path, *args: str) -> str:
    p = trust_sign.git(ws, *args)
    if p.returncode != 0:
        raise ToolError(f"git {' '.join(args[:3])} failed: {p.stderr.strip()[:300]}")
    return p.stdout.strip()


def api(path: str):
    """GitHub's answer to GET repos/<repository>/<path>."""
    repo = os.environ.get("GITHUB_REPOSITORY", "uw-syfi/llm-eq")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/{path}", headers={
        "Accept": "application/vnd.github+json", **({"Authorization": f"Bearer {token}"} if token else {})})
    for left in (2, 1, 0):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except OSError as e:
            if not left or getattr(e, "code", 500) < 500:
                raise ToolError(f"GitHub {path}: {e}") from None
            time.sleep(1)


def last_passed(api=api) -> str:
    """The commit of main's newest finished run in which this step passed. A green run is one; so is a run from before the step existed.
    Passed and failed runs are asked for apart: when main lands quickly most runs are cancelled by the next push, and 60 of those hide every run that
    ended. A cancelled run counts for nothing, which can only widen the range."""
    ended = {r["id"]: r for how in ("success", "failure") for r in api(f"actions/workflows/{WORKFLOW}/runs?branch=main&status={how}&per_page={LOOK_BACK}")["workflow_runs"]}
    for _, r in sorted(ended.items(), reverse=True):  # ids grow with time
        if r["conclusion"] == "success":
            return r["head_sha"]
        jobs = api(f"actions/runs/{r['id']}/jobs?per_page=100")["jobs"]
        steps = [s for j in jobs for s in j.get("steps") or []]
        mine = [s for s in steps if s["name"] == STEP]
        if any(s["conclusion"] == "success" for s in mine) or (steps and not mine and all(j["conclusion"] != "cancelled" for j in jobs)):
            return r["head_sha"]
    raise ToolError(f"none of the last {len(ended)} runs of {WORKFLOW} on main that ended passed this check: give --since")


def have_range(ws: Path, since: str) -> int:
    """Fetch history until `since` is an ancestor of HEAD here (CI checks out one commit); the depth fetched, 0 for none."""
    head = git(ws, "rev-parse", "HEAD")
    for n in DEPTHS:
        if n:
            trust_sign.git(ws, "fetch", "-q", "--no-tags", f"--depth={n}", "origin", head)
        if trust_sign.git(ws, "merge-base", "--is-ancestor", since, "HEAD").returncode == 0 and \
                trust_sign.git(ws, "rev-parse", "-q", "--verify", f"{since}^{{commit}}").returncode == 0:
            return n
    raise ToolError(f"{since[:12]} is not among the last {DEPTHS[-1]} commits of HEAD")


def signed_at(bodies: list[str]) -> list[str]:
    """The commits that `bodies` are signed at."""
    return sorted({m.lower() for b in bodies for ln in trust_sign.sign_lines(b) for m in re.findall(r"\b[0-9a-f]{40}\b", ln, re.I)})


def have_signed(ws: Path, bodies: list[str], depth: int) -> None:
    """Fetch the commits `bodies` are signed at that are missing here, with their history, in one go. trust_sign fetches such a commit alone and then
    deepens: each time the server sends most of the tree again (18 s of a 28 s run). HEAD is asked for too, at least as deep as it was
    (`depth`), so its history is never cut. Only a head start: a failed fetch, or a history still too short, leaves trust_sign its own way."""
    if git(ws, "rev-parse", "--is-shallow-repository") != "true":
        return
    want = [x for x in signed_at(bodies) if trust_sign.git(ws, "cat-file", "-e", f"{x}^{{commit}}").returncode != 0]
    if want:
        trust_sign.git(ws, "fetch", "-q", "--no-tags", f"--depth={max(depth, SIGNED_DEPTH)}", "origin", git(ws, "rev-parse", "HEAD"), *want)


def pull_request(sha: str, api=api) -> int | None:
    """The pull request whose merge commit is `sha`; None: a direct push."""
    return next((p["number"] for p in api(f"commits/{sha}/pulls") if p.get("merge_commit_sha") == sha), None)


def message_of(ws: Path, sha: str, api=api) -> tuple[str | None, str]:
    """(the message of merge `sha` without its headline, its name); no text for a direct push, whatever its message says."""
    n = pull_request(sha, api)
    if n is None:
        return None, f"no pull request has {sha[:12]} as its merge commit: a direct push"
    return git(ws, "log", "-1", "--format=%b", sha), f"the message of {sha[:12]}, the merge of #{n}"


class Trusted:
    """Which paths (from the workspace) each verdict reads. The trusted code's are the tcb-inventory `include` entries at both ends of the range."""

    def __init__(self, ws: Path, revs: list[str]):
        self.code: set[str] = set()
        self.instance: set[str] = set()  # the files that define it
        self.measuring: dict[str, threading.Lock] = collections.defaultdict(threading.Lock)  # by the size's key
        for rev in revs:
            trust_sign.lint_dir(ws, rev)  # refuses a folder that is moved by half
            found = trust_sign.git(ws, "grep", "-lF", f"[ast.rules.{cap_delta.TCB_RULE}]", rev, "--", trust_sign.LINT_ROOT, trust_sign.LINT_DIR, trust_sign.EARLIER_LINT_DIR)
            for f in found.stdout.split():
                self.instance.add(f.split(":", 1)[1])
                inst = tomllib.loads(trust_sign.show(ws, rev, f.split(":", 1)[1]) or "")["ast"]["rules"][cap_delta.TCB_RULE]
                self.code |= {re.split(r"[*?\[{]", x)[0] for x in inst.get("include", [])}
        if not self.code:
            raise ToolError(f"no {cap_delta.TCB_RULE} instance: the trusted code is not known")
        self.rows = (trust_sign.ASSUMPTIONS_DIR + "/", *(at + "/" for at in trust_sign.EARLIER_ASSUMPTIONS_DIRS), trust_sign.ALLOWED_LEDGER["path"], trust_sign.LINT_ROOT, trust_sign.LINT_DIR + "/", trust_sign.EARLIER_LINT_DIR + "/")
        self.texts = (cap_delta.TRUSTED_TEXT, cap_delta.EARLIER_TEXT)  # main has merges from before the move

    def counts(self, path: str) -> bool:
        """Whether a change of `path` can change the trusted code's size: a counted file (no Markdown one: the trust assumptions), or the instance."""
        return path in self.instance or not path.endswith(".md") and path.startswith(tuple(self.code))

    def measured(self, path: str) -> bool:
        """Whether the size is counted from `path`: what `state` reads, the lint's config and the crates' manifests."""
        return path.endswith(".toml") or path in self.instance or path.startswith(tuple(self.code))

    def counted_files(self, ws: Path, rev: str, tmp: str) -> tuple[Path | None, str]:
        """cap_delta.archived with the `measured` files alone: a sixth of the tree's (12-29: 0.6 s for a size, with the whole tree 5 s)."""
        files = [f"./{p}" for p in git(ws, "ls-tree", "-r", "--name-only", rev).split("\n") if self.measured(p)]
        arch = trust_sign.git_bytes(ws, "--literal-pathspecs", "archive", "--format=tar", rev, "--", *files)
        subprocess.run(["tar", "-x", "-C", tmp], input=arch, check=True)
        return Path(tmp), ""

    def state(self, ws: Path, rev: str) -> str:
        """The content of every file that `counts` at `rev`: the size is a function of it, the config's instance and the binary."""
        return git(ws, "ls-tree", "-r", rev, "--", *sorted(self.code | self.instance))

    def any(self, path: str) -> bool:
        return self.counts(path) or path.startswith(self.rows) or path in self.texts


class Merge:
    """One first-parent commit of main and what its signs need."""

    def __init__(self, ws: Path, sha: str, trusted: Trusted, vla: str, base: str, changed: list[str]):
        self.ws, self.sha, self.vla, self.base, self.t = ws, sha, vla, base, trusted
        self.paths = [p for p in changed if trusted.any(p)]

    @staticmethod
    def of_range(ws: Path, since: str, trusted: Trusted, vla: str) -> list["Merge"]:
        """Every first-parent commit of since..HEAD, oldest first, by one git process."""
        text = git(ws, "log", "--first-parent", "--reverse", "--diff-merges=first-parent", "--no-renames", "--relative", "--name-only", "--format=%x00%H %P", f"{since}..HEAD")
        out = []
        for one in text.split("\0")[1:]:
            head, *changed = one.split("\n")
            sha, base = head.split()[:2]
            out.append(Merge(ws, sha, trusted, vla, base, [p for p in changed if p]))
        return out

    def size(self, rev: str) -> dict[str, int]:
        """The trusted code's size at `rev`, kept by its content (cap_delta's cache): a merge's parent has the size of the last merge that changed it."""
        key = cap_delta.cache_key("merged", self.t.state(self.ws, rev), cap_delta.vla_identity(self.vla))
        with self.t.measuring[key]:  # a merge and the next one ask for the same size: measured once
            return self.measure(rev, key)

    def measure(self, rev: str, key: str) -> dict[str, int]:
        if (hit := cap_delta.cache_get("merged", key)) is not None:
            return hit
        with tempfile.TemporaryDirectory(prefix="merged-signs-", dir=cap_delta.scratch_dir()) as tmp:
            tree, why = self.t.counted_files(self.ws, rev, tmp)
            got, why = cap_delta.tcb_counts_at(self.vla, self.ws, rev, tree) if tree is not None else (None, why)
        if got is None:
            raise ToolError(f"cannot measure the trusted code at {rev[:12]}: {why}")
        cap_delta.cache_put("merged", key, got)
        return got

    def verdict(self, read) -> list[str]:
        """The lines of every refused sign; empty when each one needed is there. `read()`: (body, source), asked only when needed."""
        bad: list[str] = []
        if any(p.startswith(self.t.rows) for p in self.paths):
            ok, lines = trust_sign.verdict(self.ws, self.base, self.sha, read, landed=True)
            bad += [] if ok else lines
        if any(self.t.counts(p) for p in self.paths):
            a, b = self.size(self.base), self.size(self.sha)
            body, source = read() if b["non_test"] > a["non_test"] else ("", "")
            ok, lines = cap_delta.growth_verdict(a, b, body, source)
            bad += [] if ok else [x for x in lines if not x.startswith("tcb-size: ")]
        if any(p in self.t.texts for p in self.paths):
            gr = cap_delta.load_generated_refresh()
            if gr is None:
                raise ToolError("no ci/generated_refresh.py beside coral/")
            n = cap_delta.hand_changes(*cap_delta.compared(*(cap_delta.trusted_text(self.ws, r) for r in (self.base, self.sha))), gr.outside_blocks)
            ok, lines = cap_delta.text_verdict(n, *(read() if n else ("", "")))
            bad += [] if ok else lines
        return bad


def come_to(ws: Path, since: str) -> str:
    """The commit up to which an earlier run on this host found every sign there (`check` writes it down as it goes), when it lies in since..HEAD; else
    `since`. So the work of a run that was cut is kept, and the range cannot grow from one cut run to the next."""
    kept = cap_delta.cache_get(*COME_TO)
    return kept if kept in git(ws, "rev-list", "--first-parent", f"{since}..HEAD").split() else since


def restored(ws: Path, merges: list[Merge], bad: set[str]) -> set[str]:
    """The merges a later one takes back: at that one, every trusted file it changes is as it was before some earlier merge (a revert). It needs no
    sign, nor do those in between that changed only such files. The state put back must be a signed one: no merge of `bad` before it touched them.
    Git is asked only where the answer can free a merge of `bad`, and only at a merge that touched those files (between two of them they are the same)."""
    out: set[str] = set()
    for i, m in enumerate(merges):
        frees = [n for n, x in enumerate(merges[:i + 1]) if x.sha in bad and x.paths and set(x.paths) <= set(m.paths)]
        for k in range(min(i - 1, frees[-1]), -1, -1) if frees else ():
            if not set(merges[k].paths) & set(m.paths) or any(x.sha in bad and set(x.paths) & set(m.paths) for x in merges[:k]):
                continue
            if trust_sign.git(ws, "diff", "--quiet", "--relative", merges[k].base, m.sha, "--", *m.paths).returncode == 0:
                out |= {x.sha for x in merges[k:i + 1] if x.paths and set(x.paths) <= set(m.paths)}
    return out


def check(ws: Path, vla: str, since: str, message_of=message_of, depth: int = 0) -> tuple[int, list[str]]:
    """(refused merges, the lines to print) of since..HEAD."""
    trusted = Trusted(ws, [since, "HEAD"])
    merges = Merge.of_range(ws, since, trusted, vla)
    shas = [m.sha for m in merges]
    asked = [m for m in merges if m.paths]
    out = [f"merged-signs: {len(shas)} commit(s) of main since {since[:12]}, {len(asked)} with a trusted file"]
    bodies: dict[str, tuple[str | None, str]] = {}

    def body(sha: str) -> tuple[str | None, str]:
        if sha not in bodies:
            bodies[sha] = message_of(ws, sha)
        return bodies[sha]
    rows = [m.sha for m in asked if any(p.startswith(trusted.rows) for p in m.paths)]
    with concurrent.futures.ThreadPoolExecutor(SIDE_BY_SIDE) as several:
        texts = [text or "" for text, _ in several.map(body, rows)]
    have_signed(ws, texts, depth)
    for sha, text in zip(rows, texts):  # what is still missing is fetched here, one after the other: git lets one process at a time change a shallow history
        for at in signed_at([text]):
            trust_sign.have_commit(ws, at) and trust_sign.have_history(ws, f"{sha}^1", at)
    bad: dict[str, list[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(SIDE_BY_SIDE) as several:
        for m, got in zip(asked, several.map(lambda m: m.verdict(lambda: body(m.sha)), asked)):  # in their order
            if got:
                bad[m.sha] = got
            if not bad:  # never past a refused one: the next run asks for it again
                cap_delta.cache_put(*COME_TO, m.sha)
    late_signs = {sha for one in git(ws, "log", "--first-parent", "--format=%x00%H%n%b", f"{since}..HEAD").split("\0") if trust_sign.LATE.search(one)
                  for sha in [one.split("\n", 1)[0]]} if bad else set()  # of the others GitHub need not be asked whether they are a merge
    for m in asked:
        if m.sha not in bad:
            continue
        for later in (x for x in shas[shas.index(m.sha) + 1:] if x in late_signs):
            text, source = body(later)
            late = trust_sign.parts(text or "")[1].get(m.sha)
            if late is not None:
                got = m.verdict(lambda t=late, s=source: (t, f"the late-sign part of {s}"))
                if not got:
                    out.append(f"merged-signs: {m.sha[:12]}: signed late in {source}")
                    del bad[m.sha]
                    break
                bad[m.sha] = got
    for sha in sorted(restored(ws, merges, set(bad)) & set(bad)):
        out.append(f"merged-signs: {sha[:12]}: its trusted files are back as they were; no sign needed")
        del bad[sha]
    for sha, lines in bad.items():
        subject = git(ws, "log", "-1", "--format=%s", sha)
        out += [f"error[merged-signs]: {sha} is on main without the Core lead's sign: {subject}", *(f"  {x}" for ln in lines for x in ln.split("\n")),
                "  It is merged, so editing its body is no record. Either revert it, or open a pull request that changes no trusted file, with this in its",
                "  body once the Core lead has signed (each `<head sha>` above is this merge's sha):",
                f"    late-sign: {sha}", "    <the signed line or lines asked for above>"]
    if shas and not bad:
        cap_delta.cache_put(*COME_TO, shas[-1])
    return len(bad), out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vla", required=True, help="the verus-lint-ast binary (lint.sh tools verus-lint-ast)")
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--since", default="", help="the last commit already checked; empty: the last passed run's")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    try:
        since = a.since or last_passed()
        depth = have_range(a.workspace, since)
        since = a.since or come_to(a.workspace, since)
        n, lines = check(a.workspace, a.vla, git(a.workspace, "rev-parse", f"{since}^{{commit}}"), depth=depth)
    except (ToolError, RuntimeError, tomllib.TOMLDecodeError) as e:
        print(f"merged-signs: {e}")
        return 2
    print("\n".join(lines))
    print(f"merged-signs: {n} refused, {time.monotonic() - t0:.1f} s")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
