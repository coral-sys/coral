#!/usr/bin/env python3
"""ci_workflows.py: the rules that every file of .github/workflows and .github/actions keeps. Exit 1 names each breach.

  - ci.yml runs for every pull request and nothing else, main.yml for every push to main or dev and by hand: no filter, no job with an `if`, no failure that is let through. No other file but the title's runs for a pull request.
  - Each ends in one job, `CI` and `Main`: that name is one job's in all files, it needs every other job of its file, it always runs, and it holds the plan against the answers. `CI` is what a pull request needs.
  - A run of main is branch-scoped, never cancelled and never waits for another, and at most MAIN_PLACES of its jobs run at once, so that pull requests find a machine. What else a push to main starts runs one at a time, all pushes together.
  - verify.yml proves everything behind a push to main or dev and calls verify-crates.yml for it, which nothing else calls or starts. One job holds a branch-scoped group, pages alone get a group of their own, a run is never cut,
    at most VERIFY_PLACES shards run at once, each job reads alone, and the last one holds the results against what was found.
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

POST_MERGE_BRANCHES = ["main", "dev"]
REQUIRED = {"ci.yml": "CI", "main.yml": "Main"}
FOR_REQUESTS = ("ci.yml", "pr-title.yml")
MAIN_PLACES, VERIFY_PLACES = 3, 4  # of the 20 that GitHub runs at once for us: two pushes' 6, verify's 4, the nightly's 6, folder.yml's 1 and a request's 3 fit
VERIFY, VERIFY_CRATES = "verify.yml", "verify-crates.yml"
VERIFY_IF = "${{ !cancelled() && needs.classify.outputs.code != 'false' }}"
VERIFY_GROUP = {"group": "${{ needs.classify.outputs.code == 'false' && format('verify-pages-{0}-{1}', github.ref, github.run_id) || format('verify-{0}', github.ref) }}", "cancel-in-progress": "false"}
SECRET, SECRET_FILE, SECRET_ENVIRONMENT = "CARGO_REGISTRY_TOKEN", "release.yml", "crates-io"
MACHINE = "ubuntu-24.04"
ON_MAIN = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
# By file: what starts it, the end of its group's name, and whether a new run ends an older one.
STARTS = {"ci.yml": ({"pull_request": ""}, "${{ github.ref }}", "true"), "main.yml": ({"push": {"branches": POST_MERGE_BRANCHES}, "workflow_dispatch": ""}, "${{ github.ref }}-${{ github.run_id }}", "false")}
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


# The steps of verify.yml and verify-crates.yml that decide what is proved and what counts, each whole: by its command, its environment and its `if`. A word more behind one of them, another shell or a value
# written by hand could end green with a crate that nobody proved. By job: the commands in their order, then what each checkout is given.
TREE = {"persist-credentials": "false"}
VERIFY_STEPS = {
    "classify": ([{"id": "push", "run": 'python3 tools/public_ci/verify_main.py classify --github-output "$GITHUB_OUTPUT"'}], {**TREE, "fetch-depth": "0"}),
    "plan": ([{"id": "plan", "run": 'python3 tools/public_ci/verify_main.py plan --out "$RUNNER_TEMP/plan.json" --github-output "$GITHUB_OUTPUT"'}], {**TREE, "ref": "${{ github.ref }}"}),
    "prove": ([{"env": {"SHARD": "${{ matrix.shard }}", "BUILT": "${{ steps.folder.outputs.built }}"},
                "run": 'mkdir -p "$RUNNER_TEMP/answers"\napart=()\n[ "$BUILT" != true ] || apart=(--apart)\n'
                       'python3 tools/public_ci/verify_prove.py --plan "$RUNNER_TEMP/plan.json" --shard "$SHARD" --answer "$RUNNER_TEMP/answers/$SHARD.json" "${apart[@]}"'}],
              {**TREE, "ref": "${{ needs.plan.outputs.commit }}"}),
    "verified": ([{"if": "always()", "env": {"COMMIT": "${{ needs.plan.outputs.commit || github.sha }}", "GITHUB_TOKEN": "${{ github.token }}"},
                   "run": 'python3 tools/public_ci/verify_main.py since --commit "$COMMIT" --summary "$GITHUB_STEP_SUMMARY"'},
                  {"env": {"COMMIT": "${{ needs.plan.outputs.commit }}"},
                   "run": 'python3 tools/public_ci/verify_verdict.py --plan "$RUNNER_TEMP/plan.json" --answers "$RUNNER_TEMP/answers" --commit "$COMMIT" --summary "$GITHUB_STEP_SUMMARY"'},
                  {"env": {"NEEDS": "${{ toJSON(needs) }}"}, "run": "python3 tools/public_ci/ci_verdict.py"}],
                 {**TREE, "fetch-depth": "0", "ref": "${{ needs.plan.outputs.commit }}"}),
}
VERIFY_KEYS = {"classify": {"outputs"}, "plan": {"outputs"}, "prove": {"needs", "strategy"}, "verified": {"name", "needs", "if", "permissions"}}


def of_verify_steps(flow: dict) -> list[str]:
    """Each job of these files has the steps that decide, whole, and nothing around them that changes what they do."""
    bad = [] if set(flow) == {"name", "on", "permissions", "defaults", "jobs"} and flow["defaults"] == {"run": {"shell": "bash"}} else ["at the top stand its name, what starts it, the rights, bash and the jobs, and nothing else"]
    for k, j in table(flow.get("jobs")).items():
        if k not in VERIFY_STEPS:
            continue
        runs, tree = VERIFY_STEPS[k]
        steps = steps_of(table(j))
        if set(table(j)) != {"runs-on", "timeout-minutes", "steps"} | VERIFY_KEYS[k]:
            bad.append(f"job {k}: it has a key more or less than its form: {sorted(set(table(j)) ^ ({'runs-on', 'timeout-minutes', 'steps'} | VERIFY_KEYS[k]))}")
        if [{a: b for a, b in s.items() if a != "name"} for s in steps if "run" in s] != runs:
            bad.append(f"job {k}: its commands are not those of VERIFY_STEPS, word for word, with their environment and `if`")
        if [table(s.get("with")) for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")] != [tree]:
            bad.append(f"job {k}: it checks out once, this repository, as VERIFY_STEPS says")
    return bad


def of_verify(flow: dict, on: dict) -> list[str]:
    """verify.yml: `classify` outside every group, and one job that holds the group and calls the proofs."""
    bad, jobs = of_verify_steps(flow), table(flow.get("jobs"))
    if on != {"push": {"branches": POST_MERGE_BRANCHES}}:
        bad.append("a push to main or dev starts it, without a filter of paths, and nothing else does")
    if "concurrency" in flow or set(jobs) != {"classify", "verify"}:
        return [*bad, "it has the jobs classify and verify, and no group of its own: a push of pages alone would take the place of code that waits"]
    classify, verify = table(jobs["classify"]), table(jobs["verify"])
    if {"concurrency", "if", "needs"} & set(classify) or classify.get("outputs") != {"code": "${{ steps.push.outputs.code }}"}:
        bad.append("classify runs for each push, in no group, and gives the word of verify_main.py")
    if verify.get("uses") != f"./.github/workflows/{VERIFY_CRATES}" or verify.get("needs") != ["classify"] or verify.get("if") != VERIFY_IF or "strategy" in verify:
        bad.append(f"verify calls {VERIFY_CRATES} once, and for every push that is not known to change pages alone")
    if verify.get("concurrency") != VERIFY_GROUP:
        bad.append("verify holds a branch-scoped group with cancel-in-progress `false`, and for pages alone a group of its own run")
    if verify.get("permissions") != {"contents": "read", "actions": "read"}:
        bad.append("verify hands on the rights to read contents and actions, and no other")
    return bad


def of_verify_crates(flow: dict, on: dict) -> list[str]:
    """verify-crates.yml: main's head, the shards, and the last job that lets nothing be missing."""
    bad, jobs = of_verify_steps(flow), table(flow.get("jobs"))
    if on != {"workflow_call": ""}:
        bad.append(f"{VERIFY} alone starts it, by a call")
    if "concurrency" in flow or any("concurrency" in table(j) for j in jobs.values()):
        bad.append(f"a group stands in it: the shards would cut each other, or the run its caller. {VERIFY} has the one group")
    if set(jobs) != {"plan", "prove", "verified"}:
        return [*bad, "its jobs are plan, prove and verified"]
    plan, prove, last = (table(jobs[k]) for k in ("plan", "prove", "verified"))
    if plan.get("outputs") != {"commit": "${{ steps.plan.outputs.commit }}"}:
        bad.append("plan hands on the commit that it read")
    how = table(prove.get("strategy"))
    shards = table(how.get("matrix")).get("shard")
    if how.get("max-parallel") != str(VERIFY_PLACES) or how.get("fail-fast") != "false" or shards != [f"verify-{k}" for k in range(1, VERIFY_PLACES + 1)]:
        bad.append(f"prove has {VERIFY_PLACES} shards, at most {VERIFY_PLACES} at once, and one that is red ends no other")
    if "if" in plan or "if" in prove or last.get("needs") != ["plan", "prove"] or last.get("if") != "always()" or "strategy" in last:
        bad.append("verified runs always and needs every other job, and none of these has an `if`: a job that is left out is red")
    named = [k for k, s in enumerate(steps_of(last)) if str(table(s.get("with")).get("name", "")).startswith("verified-")]
    if named != [len(steps_of(last)) - 1] or "if" in steps_of(last)[-1]:
        bad.append("the name `verified-<commit>` is the last step, so that a red run gives none")
    return bad


NIGHT_IF = "(needs.night.result != 'success' || needs.night.outputs.works != 'false')"


def kept(name: str, path: str, **more: str) -> dict:
    return {"uses": "actions/upload-artifact", "with": {"name": name, "path": path, "if-no-files-found": "error", "overwrite": "true"}, **more}


# nightly.yml, each job whole but for the names of its steps and the commits of the actions: a word more behind a command, another shell, or a value written by hand could give a green run with something not asked.
NIGHTLY_TREE = {"uses": "actions/checkout", "with": TREE}
NIGHTLY = {
    "night": ("it reads the runs, says whether this one works, and does nothing else", {
        "permissions": {"contents": "read", "actions": "read"}, "runs-on": MACHINE, "timeout-minutes": "5",
        "outputs": {"works": "${{ steps.when.outputs.works }}", "day": "${{ steps.when.outputs.day }}"},
        "steps": [NIGHTLY_TREE, {"id": "when", "env": {"GITHUB_TOKEN": "${{ github.token }}"},
                                 "run": 'python3 tools/public_ci/nightly_when.py --github-output "$GITHUB_OUTPUT" --summary "$GITHUB_STEP_SUMMARY"'}]}),
    "plan": ("it runs unless night ended well and said works=false, and the seed and the part of the faults go by the night that it named", {
        "needs": ["night"], "if": f"${{{{ !cancelled() && {NIGHT_IF} }}}}", "runs-on": MACHINE, "timeout-minutes": "15", "outputs": {"shards": "${{ steps.plan.outputs.shards }}"},
        "steps": [NIGHTLY_TREE, {"uses": "./.github/actions/setup"}, {"run": "python3 tools/public_ci/test_nightly.py"},
                  {"id": "plan", "env": {"DAY": "${{ needs.night.outputs.day }}"}, "run": 'python3 tools/public_ci/nightly_run.py plan ${DAY:+--day "$DAY"} --out plan.json --github-output "$GITHUB_OUTPUT"'},
                  kept("plan", "plan.json")]}),
    "shard": ("it runs when there is a plan, and only then, and asks all of its shard", {
        "needs": ["plan"], "if": "${{ !cancelled() && needs.plan.result == 'success' }}", "strategy": {"fail-fast": "false", "max-parallel": "6", "matrix": {"shard": "${{ fromJSON(needs.plan.outputs.shards) }}"}},
        "runs-on": MACHINE, "timeout-minutes": "350",
        "steps": [NIGHTLY_TREE, {"uses": "./.github/actions/setup", "with": {"verus": "true", "lint-tools": "cargo-strata verus-lint-ast verus-lint-impls cargo-verus-mutants", "free-disk": "true",
                                                                            "swap": "${{ startsWith(matrix.shard, 'tests-') || startsWith(matrix.shard, 'gpu-') }}"}},
                  {"uses": "actions/download-artifact", "with": {"name": "plan"}},
                  {"env": {"SHARD": "${{ matrix.shard }}"}, "run": 'mkdir -p answers\npython3 tools/public_ci/nightly_run.py run --plan plan.json --shard "$SHARD" --answer "answers/$SHARD.json"'},
                  kept("answer-${{ matrix.shard }}", "answers", **{"if": "always()"})]}),
    "summary": ("it holds night, plan and shard to success, is skipped only when night ended well and said works=false, and gives the name `nightly-<commit>` as its last step, to a full green run alone", {
        "name": "Nightly summary", "needs": ["night", "plan", "shard"], "if": f"${{{{ always() && {NIGHT_IF} }}}}", "runs-on": MACHINE, "timeout-minutes": "10",
        "steps": [NIGHTLY_TREE, {"uses": "actions/download-artifact", "with": {"name": "plan"}}, {"uses": "actions/download-artifact", "with": {"pattern": "answer-*", "path": "answers", "merge-multiple": "true"}},
                  {"run": 'python3 tools/public_ci/nightly_run.py verdict --plan plan.json --answers answers --commit "$GITHUB_SHA" --summary "$GITHUB_STEP_SUMMARY"'},
                  {"env": {"NEEDS": "${{ toJSON(needs) }}"}, "run": "python3 tools/public_ci/ci_verdict.py"}, kept("nightly-${{ github.sha }}", "plan.json")]}),
}


def of_nightly(flow: dict, on: dict) -> list[str]:
    """One full run a night, by whichever of two timers comes; a start that does nothing starts no other job and cannot pass for a full green run."""
    bad, jobs = [], table(flow.get("jobs"))
    timers = [str(table(x).get("cron")) for x in on.get("schedule") or [] if set(table(x)) == {"cron"}] if isinstance(on.get("schedule"), list) else []
    at = [int(m[2]) * 60 + int(m[1]) for t in timers if (m := re.fullmatch(r"(\d{1,2}) (\d{1,2}) \* \* \*", t)) and 5 <= int(m[1]) <= 55]
    if set(on) != {"schedule", "workflow_dispatch"} or on["workflow_dispatch"] != "" or len(at) != 2 or len(on["schedule"]) != 2 or not 300 <= abs(at[0] - at[1]) <= 1140:
        bad.append("it is started by hand, without inputs, and by two timers a day, five hours apart or more, and neither near the full hour")
    if flow.get("concurrency") != {"group": "${{ github.event_name == 'schedule' && 'nightly' || 'nightly-hand' }}", "cancel-in-progress": "false"}:
        bad.append("concurrency: the timed starts are one group and those by hand another, and none is cut")
    if set(flow) != {"name", "on", "permissions", "concurrency", "defaults", "jobs"} or flow["defaults"] != {"run": {"shell": "bash"}} or set(jobs) != set(NIGHTLY):
        bad.append("at the top stand its name, what starts it, the rights, the groups, bash and its four jobs, and nothing else")
    for k, (why, form) in NIGHTLY.items():
        j = table(jobs.get(k))
        steps = [{a: str(b).split("@")[0] if a == "uses" else b for a, b in s.items() if a != "name"} for s in steps_of(j)]
        if {**j, "steps": steps} != form:
            bad.append(f"job {k}: it is not in its form, NIGHTLY, word for word: {why}")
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
        if "push" in on and file not in ("main.yml", VERIFY) and (on != {"push": {"branches": ["main"]}} or c.get("cancel-in-progress") != "false" or not c.get("group") or "${{" in str(c["group"])):
            say("beside main.yml and verify.yml a push starts it: for main alone, with one concurrency group for all its runs, and none cut")
        if flow.get("permissions") != {"contents": "read"}:
            say("permissions at the top are not `contents: read` alone")
        if "workflow_call" in on and file != VERIFY_CRATES:
            say(f"{VERIFY_CRATES} alone is called by another workflow")
        if "schedule" in on and file != "nightly.yml":
            say("the nightly alone has a timer")
        jobs = table(flow.get("jobs"))
        if not jobs:
            say("it has no job")
        for k, j in jobs.items():
            j = table(j)
            name = str(j.get("name", k))
            named.setdefault(name.strip().lower(), []).append(f"{file} {k}")
            if name.startswith("${{"):
                say(f"job {k}: a name that is not known before it runs")
            if "uses" in j and (file, k) != (VERIFY, "verify"):
                say(f"job {k}: it calls another workflow, and only the job verify of {VERIFY} does")
            if "uses" not in j and j.get("runs-on") != MACHINE:
                say(f"job {k}: runs-on is not {MACHINE}")
            if "uses" not in j and "timeout-minutes" not in j:
                say(f"job {k}: no timeout-minutes")
            if "continue-on-error" in j:
                say(f"job {k}: continue-on-error lets a failure through")
            if "permissions" in j and (not isinstance(j["permissions"], dict) or set(j["permissions"].values()) - {"read", "none"}):
                say(f"job {k}: a right to write")
            say(*(f"job {k}: {b}" for b in of_steps(steps_of(j))))
        if file in REQUIRED:
            say(*of_required(file, flow, on))
        if file == "nightly.yml":
            say(*of_nightly(flow, on))
        if file == VERIFY:
            say(*of_verify(flow, on))
        if file == VERIFY_CRATES:
            say(*of_verify_crates(flow, on))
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
