#!/usr/bin/env python3
"""ci_workflows.py: the rules that every file of .github/workflows and .github/actions keeps. Exit 1 names each breach.

  - ci.yml runs for every pull request and nothing else, main.yml for every push to main and by hand: no filter, no job with an `if`, no failure that is let through. No other file but the title's runs for a pull request.
  - Each ends in one job, `CI` and `Main`: that name is one job's in all files, it needs every other job of its file, it always runs, and it holds the plan against the answers. `CI` is what a pull request needs.
  - A run of main is never cancelled and never waits for another, and at most MAIN_PLACES of its jobs run at once, so that pull requests find a machine. What else a push to main starts runs one at a time, all pushes together.
  - Rights: `contents: read`; a job may add rights to read. No pull_request_target or workflow_run. Machines of GitHub's alone.
  - Actions of github.com/actions alone, each by its full commit with the version behind it; a checkout leaves no credentials.
  - A secret is CARGO_REGISTRY_TOKEN, in the `env` of one step, in a job of release.yml with the environment crates-io; that file is started by hand alone.
  - No `${{ }}` in the text of a script: what comes from outside goes there through `env`.
  - Only a push to main saves a cache.

It reads the part of YAML that these files are written in (`read` below) and refuses all other, so that it never misreads a file."""
from __future__ import annotations

import re
import sys
from pathlib import Path

REQUIRED = {"ci.yml": "CI", "main.yml": "Main"}
FOR_REQUESTS = ("ci.yml", "pr-title.yml")
MAIN_PLACES = 5  # of the 20 that GitHub runs at once for us: two pushes, the nightly's 3, folder.yml's 1 and two requests' 6 fit
SECRET, SECRET_FILE, SECRET_ENVIRONMENT = "CARGO_REGISTRY_TOKEN", "release.yml", "crates-io"
MACHINE = "ubuntu-24.04"
ON_MAIN = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
# By file: what starts it, the end of its group's name, and whether a new run ends an older one.
STARTS = {"ci.yml": ({"pull_request": ""}, "${{ github.ref }}", "true"), "main.yml": ({"push": {"branches": ["main"]}, "workflow_dispatch": ""}, "${{ github.run_id }}", "false")}
VERDICT = "python3 tools/public_ci/ci_stages.py verdict --plan \"$RUNNER_TEMP/plan.json\" --answers \"$RUNNER_TEMP/answers\""
NOT_PUBLIC = ("self-hosted",)


class Unread(Exception):
    pass


def bare(text: str) -> str:
    """TEXT without the comment behind it."""
    quote = ""
    for i, c in enumerate(text):
        if quote:
            quote = "" if c == quote else quote
        elif c in "\"'" and (i == 0 or text[i - 1] in " [{,("):
            quote = c
        elif c == "#" and (i == 0 or text[i - 1] == " "):
            return text[:i].rstrip()
    if quote:
        raise Unread("a quoted text over several lines")
    return text.rstrip()


def scalar(text: str) -> object:
    text = text.strip()
    if text[:1] in ("[", "{"):
        if text[-1] != {"[": "]", "{": "}"}[text[0]] or re.search(r"[\[\]{}\"']", text[1:-1]):
            raise Unread(f"a list or table in a line that is not plain: {text}")
        parts = [p.strip() for p in text[1:-1].split(",") if p.strip()]
        if text[0] == "[":
            return parts
        return dict(pair(p, {}) for p in parts)
    if text[:1] in ("'", '"'):
        if len(text) < 2 or text[-1] != text[0] or "\\" in text:
            raise Unread(f"a quoted text that is not plain: {text}")
        return text[1:-1].replace("''", "'") if text[0] == "'" else text[1:-1]
    if text[:1] in tuple("&*!%@`>|?"):
        raise Unread(f"an anchor, alias, tag or another form: {text}")
    return text


def pair(text: str, had: dict) -> tuple[str, str]:
    m = re.fullmatch(r"([A-Za-z_][\w.-]*):(?: +(.*))?", text)
    if not m:
        raise Unread(f"no `name: value`: {text}")
    if m[1] in had:
        raise Unread(f"{m[1]} stands twice")
    return m[1], m[2] or ""


def read(text: str) -> dict:
    """The file as tables, lists and strings."""
    if "\t" in text:
        raise Unread("a tab")
    lines = text.split("\n")
    at = 0

    def peek() -> tuple[int, str] | None:
        nonlocal at
        while at < len(lines):
            if body := bare(lines[at].lstrip(" ")):
                return len(lines[at]) - len(lines[at].lstrip(" ")), body
            at += 1
        return None

    def value(body: str, indent: int) -> object:
        nonlocal at
        at += 1
        if body in ("|", "|-", ">", ">-"):
            out = []
            while at < len(lines) and (not lines[at].strip() or len(lines[at]) - len(lines[at].lstrip(" ")) > indent):
                out.append(lines[at].strip())
                at += 1
            return "\n".join(out)
        if body:
            return scalar(body)
        nxt = peek()
        if nxt and (nxt[0] > indent or nxt[0] == indent and nxt[1].startswith("- ")):
            return block(nxt[0])
        return ""

    def block(indent: int) -> object:
        nonlocal at
        first = peek()
        assert first
        if first[1].startswith("- "):
            out: list = []
            while (n := peek()) and n[0] == indent and n[1].startswith("- "):
                inner = n[1][2:].lstrip()
                if re.match(r"[A-Za-z_][\w.-]*:( |$)", inner):
                    lines[at] = " " * (indent + 2) + lines[at].lstrip(" ")[2:].lstrip()
                    out.append(block(indent + 2))
                else:
                    out.append(scalar(inner))
                    at += 1
            return out
        table: dict = {}
        while (n := peek()) and n[0] == indent and not n[1].startswith("- "):
            k, v = pair(n[1], table)
            table[k] = value(v, indent)
        if (n := peek()) and n[0] > indent:
            raise Unread(f"line {at + 1} stands too far in: {n[1]}")
        return table

    top = block(0)
    if (n := peek()) or not isinstance(top, dict):
        raise Unread(f"line {at + 1}: {n and n[1]}")
    return top


def table(x: object) -> dict:
    return x if isinstance(x, dict) else {}


def steps_of(job: dict) -> list[dict]:
    return [s for s in job.get("steps") or [] if isinstance(s, dict)]


def leaves(x: object, at: tuple = ()) -> list[tuple[tuple, str]]:
    if isinstance(x, dict):
        return [y for k, v in x.items() for y in leaves(v, (*at, k))]
    if isinstance(x, list):
        return [y for i, v in enumerate(x) for y in leaves(v, (*at, i))]
    return [(at, str(x))]


def of_steps(steps: list[dict]) -> list[str]:
    """What is wrong with these steps, of a job or of an action."""
    bad = []
    for s in steps:
        what = s.get("name") or s.get("uses") or "a step"
        uses = str(s.get("uses", ""))
        if "${{" in str(s.get("run", "")):
            bad.append(f"{what}: ${{{{ }}}} in the text of a script, give it by env")
        if uses and not uses.startswith("./") and not re.fullmatch(r"actions/[\w./-]+@[0-9a-f]{40}", uses):
            bad.append(f"{what}: {uses} is no action of github.com/actions by its full commit")
        if uses.startswith("actions/checkout@") and table(s.get("with")).get("persist-credentials") != "false":
            bad.append(f"{what}: a checkout without persist-credentials: false")
        if re.match(r"actions/cache(/save)?@", uses) and ON_MAIN not in str(s.get("if", "")).split("||")[0]:
            bad.append(f"{what}: it saves a cache, and not for a push to main alone")
        if re.match(r"actions/cache(/save)?@", uses) and "||" in str(s.get("if", "")):
            bad.append(f"{what}: it saves a cache under more than one condition")
        if "continue-on-error" in s:
            bad.append(f"{what}: continue-on-error lets a failure through")
    return bad


def of_text(text: str) -> list[str]:
    bad = [f"{w} is not for the public" for w in NOT_PUBLIC if w in text]
    for line in text.split("\n"):
        if re.match(r"\s*(- )?uses: +[^.\s]", line) and not re.search(r"@[0-9a-f]{40} # v\d+(\.\d+)*$", line):
            bad.append(f"no version behind the commit: {line.strip()}")
    return bad


def of_required(file: str, flow: dict, on: dict) -> list[str]:
    bad, name = [], REQUIRED[file]
    starts, group, cancel = STARTS[file]
    if on != starts:
        bad.append(f"it is started by {' and '.join(starts)}, without any filter, and by nothing else")
    c = table(flow.get("concurrency"))
    if c.get("cancel-in-progress") != cancel or not str(c.get("group", "")).endswith(group) or "${{" in str(c.get("group")).replace(group, ""):
        bad.append(f"concurrency: group `<word>-{group}` and cancel-in-progress `{cancel}`, so that a request's older run ends and no run of main is cancelled or dropped")
    jobs = table(flow.get("jobs"))
    if file == "main.yml" and (places := sum(int(table(table(x).get("strategy")).get("max-parallel", 1 if "strategy" not in table(x) else 99)) for k, x in jobs.items() if table(x).get("needs") == ["plan"])) > MAIN_PLACES:
        bad.append(f"{places} of its jobs run at once, more than the {MAIN_PLACES} that leave places for pull requests")
    last = [k for k, j in jobs.items() if table(j).get("name", k) == name]
    if len(last) != 1:
        return [*bad, f"it has {len(last)} jobs with the name {name}"]
    j = jobs[last[0]]
    needs = j.get("needs") or []
    if sorted([needs] if isinstance(needs, str) else needs) != sorted(set(jobs) - set(last)):
        bad.append(f"{name} does not need every other job")
    if j.get("if") != "always()":
        bad.append(f"{name} is not `if: always()`")
    steps = steps_of(j)
    if not any(str(s.get("run", "")).endswith(VERDICT) for s in steps):
        bad.append(f"{name} does not hold the plan against the answers")
    if any("if" in s for s in steps) or not steps or steps[-1].get("run") != "python3 tools/public_ci/ci_verdict.py" or table(steps[-1].get("env")) != {"NEEDS": "${{ toJSON(needs) }}"}:
        bad.append(f"{name} does not end by ci_verdict.py on every job's result")
    if "strategy" in j:
        bad.append(f"{name} has a strategy, so its check has other names")
    bad += [f"job {k} has an `if`: a skipped job is red; decide inside it" for k, x in jobs.items() if k not in last and "if" in table(x)]
    return bad


def faults(workflows: dict[str, str], actions: dict[str, str]) -> list[str]:
    """The breaches of these files, NAME -> TEXT."""
    out: list[str] = []
    named: dict[str, list[str]] = {}
    secret_at: list[str] = []
    for file, text in {**workflows, **actions}.items():
        def say(*what: str) -> None:
            out.extend(f"{file}: {w}" for w in what)

        say(*of_text(text))
        try:
            flow = read(text)
        except Unread as e:
            say(f"not read: {e}")
            continue
        for at, leaf in leaves(flow):
            if re.search(r"\bsecrets\b", leaf) or "secrets" in at:
                if leaf != f"${{{{ secrets.{SECRET} }}}}" or at[-2:] != ("env", SECRET) or len(at) != 6 or at[2] != "steps":
                    say(f"a secret that is not {SECRET} in the env of one step: {'.'.join(map(str, at))}")
                    continue
                secret_at.append(f"{file} {at[1]}")
                job = flow["jobs"][at[1]]
                env = job.get("environment")
                if file != SECRET_FILE or (table(env).get("name") if isinstance(env, dict) else env) != SECRET_ENVIRONMENT:
                    say(f"the secret stands outside {SECRET_FILE}'s job with the environment {SECRET_ENVIRONMENT}")
        if file in actions:
            say(*of_steps(steps_of(table(flow.get("runs")))))
            continue
        on = flow.get("on")
        on = {on: ""} if isinstance(on, str) else dict.fromkeys(on, "") if isinstance(on, list) else table(on)
        if gone := {"pull_request_target", "workflow_run"} & set(on):
            say(f"{sorted(gone)[0]} runs with main's rights on what a stranger sends")
        if "pull_request" in on and file not in FOR_REQUESTS:
            say("it runs for a pull request, and only ci.yml and the title's check do")
        if file == SECRET_FILE and set(on) != {"workflow_dispatch"}:
            say("it is started by hand alone")
        c = table(flow.get("concurrency"))
        if "push" in on and file != "main.yml" and (on != {"push": {"branches": ["main"]}} or c.get("cancel-in-progress") != "false" or not c.get("group") or "${{" in str(c["group"])):
            say("beside main.yml a push starts it: for main alone, with one concurrency group for all its runs, and none cut")
        if flow.get("permissions") != {"contents": "read"}:
            say("permissions at the top are not `contents: read` alone")
        jobs = table(flow.get("jobs"))
        if not jobs:
            say("it has no job")
        for k, j in jobs.items():
            j = table(j)
            name = str(j.get("name", k))
            named.setdefault(name.strip().lower(), []).append(f"{file} {k}")
            if name.startswith("${{"):
                say(f"job {k}: a name that is not known before it runs")
            if j.get("runs-on") != MACHINE:
                say(f"job {k}: runs-on is not {MACHINE}")
            if "timeout-minutes" not in j:
                say(f"job {k}: no timeout-minutes")
            if "continue-on-error" in j:
                say(f"job {k}: continue-on-error lets a failure through")
            if "permissions" in j and (not isinstance(j["permissions"], dict) or set(j["permissions"].values()) - {"read", "none"}):
                say(f"job {k}: a right to write")
            say(*(f"job {k}: {b}" for b in of_steps(steps_of(j))))
        if file in REQUIRED:
            say(*of_required(file, flow, on))
    for file, name in REQUIRED.items():
        where = named.get(name.lower(), [])
        if file in workflows and (len(where) != 1 or not where[0].startswith(f"{file} ")):
            out.append(f"the name {name} is one job's, in {file}: it is in {where}")
        elif file not in workflows and where:
            out.append(f"the name {name} belongs to {file}: it is in {where}")
    if len(secret_at) > 1:
        out.append(f"the secret stands in {len(secret_at)} steps: {secret_at}")
    return out


def files(root: Path) -> tuple[dict[str, str], dict[str, str]]:
    at = root / ".github"
    return ({p.name: p.read_text() for p in sorted((at / "workflows").iterdir())},
            {p.relative_to(at).as_posix(): p.read_text() for p in sorted((at / "actions").rglob("action.y*ml"))})


if __name__ == "__main__":
    w, a = files(Path(__file__).resolve().parents[2])
    bad = faults(w, a)
    print("\n".join(bad) or f"ci_workflows: {len(w)} workflows and {len(a)} actions keep the rules: {', '.join([*w, *a])}")
    sys.exit(bool(bad))
