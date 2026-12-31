#!/usr/bin/env bash
# A third party's crates (tests/external/: each folder there with a manifest, at any depth, is one; they use only Coral's public API), built outside this checkout. No list names them:
# who adds a folder edits nothing here. The directory is copied out, its `CORAL_ROOT/` paths are pointed at a copy of this workspace beside it, and cargo works there on its own
# workspace, offline, with this workspace's Cargo.lock as its starting lock.
#
#   external_build.sh             `cargo check` (lint.sh step `external`): the crates build exactly when the API they need is public
#   external_build.sh --check     the same of the plugin and the engine alone, without the servers and the models, whose kernels' crates take most of the build
#                                 --check CRATE..: of these crates alone (a request's check, of those that name a type which it edits), and then every planted fault of planted-faults/, planted: it has to
#                                 compile, or be refused by the compiler where its file says so. A fault that says a field's old name asks Verus nothing, and no crate's own text shows it
#   external_build.sh --verus     Verus proves each crate there whose manifest asks for it (`verify = true`), and two tools look for an impl that Verus skipped. Before that every
#                                 rule of lint is asked of them. --verus PART..: the crates below these folders of tests/external alone
#   external_build.sh --parts     prints the jobs of the workflow's first round that no later one waits for, as a JSON list, each with the parts that it proves, by the times in external_times.tsv. With all the others at most eight. It builds nothing.
#                                 An empty list, a job of several parts over 480 s, and checked code that does not ask for Verus are red
#                                 A line there with a third column, a part's name, puts its part into that one's job, behind it: its seconds are those on what that one has built. The two are one part to
#                                 the split, by the sum, which is red over 540 s. So is a part behind itself, behind one that is not here, or behind one that stands behind another
#   external_build.sh --parts early, --parts late
#                                 the same list in two: the two longest, which the workflow asks for at once, and the others, for which it asks behind the first job of the longest chain.
#   external_build.sh --parts base
#                                 those of the first round that a later round goes on from: each such part has a job of its own, so that nothing makes the chain longer
#   external_build.sh --parts after
#                                 the jobs of the second round, each a part with `after PART` in the third column there: a cold build of Coral's crates for it comes near a job's limit, and PART's job builds the
#                                 most of them. It goes on in that job's build folder, behind the job of `--parts base` for it. `--parts last`: those of the third round, whose PART is of the second one. Red: PART is itself, not
#                                 here or of the third round, and over 480 s for what is left to do
#   external_build.sh --parts folders
#                                 the build folder of each job of all rounds, as a JSON object: the first part's name of the job that builds there first
#   external_build.sh --test      the tests of all the crates
#   external_build.sh --test first
#                                 builds for them the one crate of Coral's that takes longest, and runs no test: a job of its own before theirs, in their build folder
#   external_build.sh --parts faults
#                                 the same jobs, those alone that hold a planted fault. What is red of the proofs alone, a job over 480 s or code that does not ask for Verus, is no reason here
#   external_build.sh --mutants   the planted faults of tests/external/mutants.toml and planted-faults/: each must be refused. --mutants PART..: those of the crates below these folders alone.
#                                 A part without a fault is green and says so; a word that names no part to prove, and a fault that stands in no such part, are red
#   external_build.sh --sites     every planted fault there still finds its place and its text, has the one form that a run plants, and quotes lines that are still in the sources (lint.sh step `sites`). It builds nothing
#   external_build.sh --packaged
#                                 a proof (claim/) and a model (mamba2/model) from outside against Coral's archives, as crates.io would hand them out, and no
#                                 checkout: both build, Coral's plan format passes its own tests, Verus proves the claim, and refuses the fault planted in it.
#                                 It reads crates.io's index, for the version of vstd: without the network only where cargo has that index already
#   external_build.sh --judge     --verus of the plugin alone, in the current directory, a copy already (the fault that Verus does not see runs it)
#
# --verus, --test, --packaged and --mutants run in .github/workflows/coral-main-external.yml. Exit status: 0 only when every part passed; else what failed is
# printed. The two copies stand in CARGO_TARGET_DIR, where the next run goes on from this one's build; without it the plain check builds in a temporary folder and
# writes nothing here, and the others build in this workspace's target/.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(dirname "$here")
src="$ws/tests/external"
[[ "$*" =~ ^(|--check( [a-z0-9_-]+)*|--verus( [a-z0-9_-]+)*|--parts( faults| base| early| late| after| last| folders)?|--test( first)?|--mutants( [a-z0-9_-]+)*|--sites|--packaged|--judge)$ ]] || { echo "usage: $0 [--check [CRATE..] | --verus [PART..] | --parts [faults | base | early | late | after | last | folders] | --test [first] | --mutants [PART..] | --sites | --packaged | --judge]; a PART is a folder of tests/external that holds a crate to prove" >&2; exit 2; }
[ -f "$src/Cargo.toml" ] || { echo "external: no tests/external/Cargo.toml" >&2; exit 2; }
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT

# folders ROOT WHAT [CRATE..]: what the folders of ROOT say. A crate is a folder with a manifest, at any depth. Nothing goes by unseen: a link, a hidden folder,
# a manifest below a build folder (target) and a name that --verus cannot take are red (exit 2).
#   members   the folders of the crates, one a line
#   asked     nothing, unless checked code below these top folders, or below any, does not ask for Verus: Verus skips such a crate without a word
#   parts     the same of all, and the jobs for the top folders with a crate that asks for Verus (the first argument is the file of times): the longest first, each into the job that is shortest so far, with who stands behind it.
#             `base` behind it: the jobs of the first round that a later one goes on from, `after`: of the second round, `last`: of the third. `faults`: those of all rounds that hold a planted fault. `folders`: the build folder of each job, so the faults find what the proofs built
#   proved    the folders of the crates below this top folder that ask for Verus
#   faults    the planted faults of the crates below these top folders, or of all: one a line, `planted` or `manual`, its name, its top folder. A file of planted-faults holds one fault and has its name.
#             A crate that is not here, that does not ask for Verus or that has no feature `mutant`, a word that names no part, and a fault that no part holds are red: no job would plant it
#   built     whether cargo, whose metadata is the input, has every one of the crates as a member of its workspace, and no other
# No crate at all is red (exit 2): a list that is empty by mistake would prove nothing and look green.
folders() {
  python3 -c '
import json, os, re, sys, tomllib
from collections import Counter
from pathlib import Path
root, what = Path(sys.argv[1]).resolve(), sys.argv[2]
def fail(code, said):
    print(f"external: {said}", file=sys.stderr)
    sys.exit(code)
asks = lambda m: m["package"].get("metadata", {}).get("verus", {}).get("verify") is True
crates = {}
for at, below, files in os.walk(root):
    here = Path(at).relative_to(root)
    if links := sorted(n for n in below + files if os.path.islink(os.path.join(at, n))):
        fail(2, f"links, which neither cargo nor this list follows: {[(here / n).as_posix() for n in links]}")
    if hidden := sorted(d for d in below if d.startswith(".")):
        fail(2, f"hidden folders, where a crate would go unseen: {[(here / d).as_posix() for d in hidden]}")
    if "target" in below and (built := sorted(f.relative_to(root).as_posix() for f in (Path(at) / "target").rglob("Cargo.toml"))):
        fail(2, f"manifests below a build folder, where a crate would go unseen: {built}")
    below[:] = [d for d in below if d != "target"]
    if "Cargo.toml" in files and Path(at) != root:
        crates[here.as_posix()] = tomllib.loads((Path(at) / "Cargo.toml").read_text())
if not crates:
    fail(2, f"no folder of {root} holds a manifest")
if names := sorted(f for f in crates if not re.fullmatch(r"[a-z0-9_-]+(/[a-z0-9_-]+)*", f)):
    fail(2, f"names of folders are of a-z, 0-9, - and _ alone: {names}")
if other := sorted(f for f, m in crates.items() if "package" not in m or "workspace" in m):
    fail(2, f"no crate of this workspace, by its manifest: {other}")
def checked():
    "The crates with checked code, in src or beside it. A file is of the innermost crate that it lies in."
    has = set()
    for s in root.rglob("*.rs"):
        at = s.relative_to(root)
        of = next((p.as_posix() for p in at.parents if p.as_posix() in crates), None)
        if of and "target" not in at.parts and re.search(r"\bverus(_proof_expr|_spec)?!|#\[verus", s.read_text()):
            has.add(of)
    return has
def asked(code, ask):
    if code - ask:
        fail(1, f"checked code, and no `verify = true`, so Verus skips it: {sorted(code - ask)}")
def planted():
    "Each planted fault: its kind, its name and the top folder of the crate that it stands in. verus-mutants reads the same two places."
    files = sorted(root.glob("planted-faults/*"))
    if odd := [f.name for f in files if f.suffix != ".toml" or not f.is_file()]:
        fail(2, f"beside the planted faults: {odd}")
    config = root / ("mutants.toml" if (root / "mutants.toml").exists() else ".verus-mutants.toml")
    read = {f: tomllib.loads(f.read_text()) for f in [config, *files]}
    named = {f: list(m.get("planted_features", {}).get("expect", {})) for f, m in read.items()}
    if wrong := {f.name: ids for f, ids in named.items() if ids != ([] if f == config else [f.stem])}:
        fail(2, f"each file of planted-faults holds the one fault that it is called by, and no other place has one: {wrong}")
    at = {m["package"]["name"]: f for f, m in crates.items() if asks(m)}
    of = {f.stem: re.fullmatch(r"PF-([A-Za-z0-9_-]+)\..+", f.stem) for f in files}
    if lost := sorted({c[1] if c else i for i, c in of.items() if not c or c[1] not in at}):
        fail(2, f"a fault is planted in a crate that is not here, or that does not ask for Verus: {lost}")
    if unfit := sorted({c[1] for c in of.values() if "mutant" not in crates[at[c[1]]].get("features", {})}):
        fail(2, f"a fault is planted in a crate without the feature `mutant`, which its build turns on, so it could never run: {unfit}")
    out = [("planted", i, at[c[1]].split("/")[0]) for i, c in of.items()]
    out += [("manual", x["id"], x["file"].split("/")[0]) for m in read.values() for x in m.get("manual_mutant", [])]
    if stray := sorted(i for _, i, p in out if p not in {f.split("/")[0] for f in at.values()}):
        fail(2, f"faults that no part holds, so no job would plant them: {stray}")
    if twice := sorted(i for i, n in Counter(i for _, i, _ in out).items() if n > 1):
        fail(2, f"two planted faults have one name: {twice}")
    if not out:
        fail(2, "no fault is planted")
    return out
if what == "members":
    print("\n".join(sorted(crates)))
elif what == "asked":
    asked({f for f in checked() if f.split("/")[0] in sys.argv[3:] or not sys.argv[3:]}, {f for f, m in crates.items() if asks(m)})
elif what == "parts":
    code, ask, clock = checked(), {f for f, m in crates.items() if asks(m)}, sys.argv[4:] in (["faults"], ["folders"])
    if not clock:
        asked(code, ask)
    if not ask:
        fail(2, "no crate here is to be proved")
    parts = sorted({f.split("/")[0] for f in ask})
    rows = [line.split("\t") for line in Path(sys.argv[3]).read_text().splitlines() if not line.startswith("#")]
    after = {r[0]: r.pop().removeprefix("after ") for r in rows if len(r) == 3 and r[2].startswith("after ")}
    after = {p: q for p, q in after.items() if p in parts}
    behind = {r[0]: r[2] for r in rows if len(r) == 3 and r[0] in parts}
    def base(p):
        "The part of the first round that P goes on from at last, and the round of P. A ring gives a fourth round."
        n = 1
        while p in after and n < 4:
            p, n = after[p], n + 1
        return p, n
    if lost := [f"{p} after {q}" for p, q in after.items() if q not in parts or q in behind or base(p)[1] > 3]:
        after = {p: q for p, q in after.items() if f"{p} after {q}" not in lost}
    if lost and not clock:
        fail(2, f"a part goes on after one that is here, stands behind no other, and is of the first round or the second: {lost}")
    if bad := [r for r in rows if len(r) not in (2, 3) or not re.fullmatch(r"[1-9][0-9]*", r[1]) or [x[0] for x in rows].count(r[0]) > 1]:
        rows = [r for r in rows if r not in bad]
        after, behind = ({p: q for p, q in said.items() if p not in [r[0] for r in bad]} for said in (after, behind))
    if bad and not clock:
        fail(2, f"no line of one part and its seconds in the file of times: {bad}")
    if wrong := {p: q for p, q in behind.items() if q not in parts or q in behind}:
        rows = [r for r in rows if r[0] not in wrong]
        behind = {p: q for p, q in behind.items() if p not in wrong}
    if wrong and not clock:
        why = [f"{p} behind " + ("itself" if p == q else f"{q}, which is no part here" if q not in parts else f"{q}, which stands behind another") for p, q in wrong.items()]
        fail(2, f"no part to stand behind, in the file of times: {why}")
    takes = {p: int({r[0]: r[1] for r in rows}.get(p, 300)) for p in parts}
    row = {p: [p, *(q for q in parts if behind.get(q) == p)] for p in parts if p not in behind}
    chain = sorted({base(p)[0] for p in after})
    jobs = [[] for _ in range(max(1, min(8, len(row)) - len(after) - len(chain)))]
    seconds = lambda job: sum(takes[p] for p in job)
    for p in sorted(set(row) - set(after) - set(chain), key=lambda p: (-seconds(row[p]), p)):
        min(jobs, key=seconds).extend(row[p])
    chained, rest = [row[p] for p in chain], [job for job in jobs if job]
    first, second, third = chained + rest, *([row[p] for p in sorted(after) if base(p)[1] == n] for n in (2, 3))
    jobs = first + second + third
    if sorted(p for job in jobs for p in job) != parts:
        fail(2, f"a part is in no job, or in two: {jobs}")
    if sys.argv[4:] == ["folders"]:
        print(json.dumps({" ".join(job): next(j[0] for j in first if base(job[0])[0] in j) for job in jobs}))
        sys.exit()
    if clock:
        faults = planted()
        jobs = [job for job in jobs if any(p in job for _, _, p in faults)]
        print(f"external: {len(faults)} planted faults, in {len(jobs)} jobs", file=sys.stderr)
        print(json.dumps([" ".join(job) for job in jobs]))
        sys.exit()
    for p in row:
        if len(row[p]) > 1 and seconds(row[p]) > 540:
            fail(1, f"{p} with {row[p][1:]} behind it takes {seconds(row[p])} s, over 540, and a job ends at 600: take the third column out in tools/external_times.tsv, or make the longest shorter")
    for job in jobs:
        if seconds(job) > 480 and (job != row[job[0]] or job in second + third):
            fail(1, f"a job of {seconds(job)} s, over 480: {job}, the longest is {job[0]}. A part without a line in tools/external_times.tsv counts as 300: measure it and write its line, or make the longest shorter")
        if seconds(job) > 480:
            print("external: " + " with ".join(job) + f" alone takes {seconds(job)} s, and a job ends at 600", file=sys.stderr)
    print(f"external: {len(code & ask)} of {len(code)} crates with checked code ask for Verus, in {len(parts)} parts and {len(jobs)} jobs", file=sys.stderr)
    print(json.dumps([" ".join(job) for job in {"base": chained, "after": second, "last": third, "early": rest[:2], "late": rest[2:]}.get("".join(sys.argv[4:]), rest)]))
elif what == "proved":
    print("\n".join(sorted(f for f, m in crates.items() if asks(m) and f.split("/")[0] == sys.argv[3])))
elif what == "faults":
    only = sys.argv[3:]
    if none := sorted(set(only) - {f.split("/")[0] for f, m in crates.items() if asks(m)}):
        fail(2, f"no crate here is to be proved: {none}")
    print("".join(f"{kind}\t{name}\t{part}\n" for kind, name, part in planted() if part in only or not only), end="")
else:
    said = json.load(sys.stdin)
    has = {os.path.relpath(p["manifest_path"], root).removesuffix("/Cargo.toml") for p in said["packages"] if p["id"] in said["workspace_members"]}
    if has != set(crates):
        fail(1, f"cargo has {len(has & set(crates))} of {len(crates)} folders with a manifest; it lacks {sorted(set(crates) - has)}, and has beside them {sorted(has - set(crates))}")
    print(f"external: {len(has)} of {len(crates)} folders with a manifest are crates of the workspace")
' "$@"
}

copy_out() {  # ROOT: the workspace the copy is built against
  local members
  cp -R "$src" "$out/external"
  # The list of members is written here, from the folders: a pattern meets folders without a manifest too, as rwkv7/ and a crate's src/, and cargo fails on such a one.
  members=$(folders "$out/external" members | sed 's/.*/"&"/' | paste -sd, -)
  sed -i "s|^members = \[\]|members = [$members]|" "$out/external/Cargo.toml"
  # The name verus-mutants reads. In the tree it is another one: lint's tests are picked by the names of files, and coral/.verus-mutants.toml has this one.
  mv "$out/external/mutants.toml" "$out/external/.verus-mutants.toml"
  grep -rl --include='*.toml' 'CORAL_ROOT/' "$out/external" | while read -r m; do
    sed -i "s|CORAL_ROOT/|$1/|g" "$m"
  done
  # coral/Cargo.lock is untracked: use the checkout's lock when there is one, else cargo resolves offline from its cache.
  [ ! -f "$ws/Cargo.lock" ] || cp "$ws/Cargo.lock" "$out/external/Cargo.lock"
  chmod -R u+w "$out/external"  # a read-only checkout copies read-only files; cargo rewrites the lock
}

# The copy at one fixed place in the build folder, so nothing piles up there and Cargo's names stay the same. Coral's own crates stand there too:
# each runner has its checkout at another path, and cargo builds a crate again that moved. An unchanged file keeps its time, so cargo builds
# what a landing changed, and what depends on it.
stage_copy() {
  local base=${CARGO_TARGET_DIR:-$ws/target}/external-verus
  mkdir -p "$base"
  exec 9> "$base/lock"  # opened anew by each run: its time says when the folder was last used (ci/self_hosted_target_dir.sh deletes the oldest first)
  flock 9  # two runs in one build folder wait for each other
  python3 "$here/sync_tree.py" "$ws" "$base/coral" target
  copy_out "$base/coral"
  rm -rf -- "${base:?}/src"
  cp -R "$out/external" "$base/src"  # new times: these crates are always built again
  export CARGO_TARGET_DIR="$base/target" CARGO_NET_OFFLINE=true
  export CORAL_COPY="$base/coral"  # Coral's workspace, as the crates here name it
  cd "$base/src"
  cargo metadata --no-deps --format-version 1 > "$out/metadata.json"
  folders . built < "$out/metadata.json"
}

# from_the_store: `--check` takes each crate of Coral's that did not change from the machine's store of built crates (ci/types_store.py), and builds the others. What stands in tests/external takes seconds; Coral's crates below it,
# the kernels' above all, take minutes. A crate's name in cargo holds its path, so the copies stand at one path in every container, and not in the build folder, which has another name in each place of the pool and is
# emptied when it is too large. The crates of others come from the build folder of clippy, which has them built the same way.
# TYPES_STORE set to nothing: no store, and the build stays in the caller's folder.
from_the_store() {
  local ci="$ws/../ci" lane="$CARGO_TARGET_DIR/clippy/debug" to
  [ -f /.dockerenv ] && [ -n "${CI_CACHE_DIR:-}" ] && [ -n "${TYPES_STORE-its place}" ] && [ -x "$ci/types_wrapper.sh" ] && [ -z "${RUSTC_WRAPPER:-}" ] || return 0
  VT_HERE=$(cd "$ci" && pwd)
  export VT_HERE VT_DIR="$out/types" VT_STORE="${TYPES_STORE:-$CI_CACHE_DIR/types-store}" VT_ASKED="" VT_DRIVER=/usr/bin/env RUSTC_WRAPPER="$VT_HERE/types_wrapper.sh"
  mkdir -p "$VT_DIR" "$VT_STORE"
  export CARGO_TARGET_DIR=/tmp/outside-crates
  to=$CARGO_TARGET_DIR/external-verus/target/debug
  python3 "$VT_HERE/take_built.py" "$lane" "$to" || echo "external: no crate of others is taken from clippy's folder, cargo builds them"  # clippy may be at work there
}

# The folder of a crate, by the list that `prove` has read.
declare -A folder=()
dir_of() { echo "${folder[$1]:?no folder of $1}"; }

# verify_one CRATE: its exit code is 0, and this run itself printed a result with proofs and no error. The exit code alone says nothing:
# cargo gives 0 for a crate it takes for unchanged, and for one that Verus never saw. The names of the built files come from this same call (built-CRATE, a line of JSON
# each): a second call would compile nothing, and who watches for a verdict takes that for a crate that was not proved.
verify_one() {
  local log=$out/verus-$1.log t0=$SECONDS
  touch "$(dir_of "$1")/src/lib.rs"  # else cargo may take the crate for unchanged, and Verus prints nothing
  local rc=0
  cargo verus focus -p "$1" --message-format=json-render-diagnostics -- --smt-option smt.random_seed=0 > "$out/built-$1" || rc=$?
  { grep -v '^{' "$out/built-$1" || true; } | tee "$log"
  [ "$rc" -eq 0 ] || { echo "external: Verus does not prove $1 against Coral's public API" >&2; exit 1; }
  grep -qE 'verification results:: [1-9][0-9]* verified, 0 errors' "$log" ||
    { echo "external: $1 has no verified result in this run" >&2; exit 1; }
  ! grep -qE 'verified, [1-9][0-9]* errors' "$log" || { echo "external: $1 has a result with errors" >&2; exit 1; }
  echo "external: $1 is proved, in $((SECONDS - t0)) s"
}

# tool NAME VARIABLE: the path of a pinned tool, which lint.sh prints as VARIABLE=path. Its first install on a host needs the network, so it is asked for
# from this folder: beside the archives (--packaged) stands a cargo config that says offline, and cargo reads the one of the folder that it starts in.
tool() {
  local path
  path=$(cd "$here" && env -u CARGO_NET_OFFLINE bash "$here/lint.sh" tools "$1" | sed -n "s/^$2=//p") && [ -x "$path" ] || { echo "external: lint.sh gave no program $1" >&2; return 1; }
  echo "$path"
}

# through_facades CRATE..: a proved crate names nothing of a crate that nobody proved by a facade: the SDK (coral-sdk) or the standard library (coral-std), which hold names of other
# crates and no code. The entry in strata.toml lets a crate use a facade as a whole; here each path below `coral` or `coral_std` is followed to the crate that has the item, and that one is
# proved, or of `data` or `ground`, as for a crate that is used straight. A path that ends at a module counts as all that is below it, and a name behind a feature as one that is there.
through_facades() {
  local c at=()
  for c in "$@"; do at+=("$c=$(dir_of "$c")"); done
  PYTHONPATH=$here python3 - "$ws" "${at[@]}" <<'PY'
import re, sys, tomllib
from pathlib import Path
import rust_items  # the one reader of Rust's tokens in tools/: it knows a quote as a character, a raw name and a comment in a comment
ws, crates = Path(sys.argv[1]), dict(a.split("=") for a in sys.argv[2:])
toml = lambda at: tomllib.loads(Path(at).read_text())
FACADES = (("sdk", "coral", "coral-sdk", "the SDK"), ("std", "coral_std", "coral-std", "the standard library"))  # folder, library, package, what it is called
tokens = lambda at: rust_items.tokens(Path(at).read_text())
def tree(t, i, path=()):
    "The paths of a use tree or of a path in code, from token I on, and the token behind it."
    out = []
    while True:
        if t[i] == "{":
            i += 1
            while t[i] != "}":
                more, i = tree(t, i, path)
                out += more
                i += t[i] == ","
            return out, i + 1
        if t[i] in ("*", "self"):
            return [path], i + 1
        if not re.fullmatch(r"\w+", t[i]):  # `a::<T>`: the path ends before it
            return [path], i
        path, i = (*path, t[i]), i + 1
        if t[i:i + 1] != ["::"]:
            return [path], i + 2 * (t[i:i + 1] == ["as"])
        i += 1
def exports(at, called):
    "The modules of a facade as dicts, and for each name the crate that has it. Anything but modules and re-exports there is refused."
    t, i, top = tokens(ws / at / "src/lib.rs"), 0, {}
    stack = [top]
    while i < len(t):
        if t[i] == "#":
            i = t.index("]", i) + 1
        elif t[i:i + 2] == ["pub", "mod"] and t[i + 3] == "{":
            stack.append(stack[-1].setdefault(t[i + 2], {}))
            i += 4
        elif t[i:i + 2] == ["pub", "use"]:
            end = t.index(";", i)
            if t[end - 2] == "as" and "{" not in t[i:end]:
                stack[-1][t[end - 1]] = t[i + 2]
            else:
                paths, stop = tree(t, i + 2)
                if stop != end or any(len(p) < 2 for p in paths) or "*" in t[i:end] or "as" in t[i:end]:
                    sys.exit(f"external: a re-export of {called} that this check does not read: {' '.join(t[i:end])}")
                stack[-1].update({p[-1]: p[0] for p in paths})
            i = end + 1
        elif t[i] == "}" and len(stack) > 1:
            stack.pop()
            i += 1
        else:
            sys.exit(f"external: {called} holds modules and re-exports alone, and here is {' '.join(t[i:i + 6])}")
    return top
below = lambda x: {x} if isinstance(x, str) else set().union(*map(below, x.values()))
rule = toml(ws / "config/lint-rules/crate-classes.toml")["ast"]["rules"]["crate-classes"]
free = {*toml("strata.toml")["outside"]["data"], *rule["tiers"]["ground"]}
plain = {f: k for k in ("proposer", "shell", "trusted") for f in rule[k]} | {f: "an assembly" for f in rule["tiers"]["assembly"]}
bad, said_of = [], []
for at_facade, library, package, called in FACADES:
    if not (ws / at_facade).is_dir():
        continue
    tag, looked = f"error[through-{at_facade}]", 0
    home = {name.replace("-", "_"): (ws / at_facade / dep["path"]).resolve().relative_to(ws.resolve()).as_posix() for name, dep in toml(ws / at_facade / "Cargo.toml")["dependencies"].items()}
    top = exports(at_facade, called)
    for crate, at in crates.items():
        deps = toml(Path(at, "Cargo.toml")).get("dependencies", {})
        named = [n for n, d in deps.items() if n in (library, package) or isinstance(d, dict) and d.get("package") == package]
        if set(named) - {library, package}:
            bad.append(f"{tag}: {crate} gives {called} the name {named}, and this check follows `{library}` alone")
        if not named:
            continue
        files = [f for f in Path(at).rglob("*.rs") if next(p for p in f.parents if (p / "Cargo.toml").is_file()) == Path(at)]
        for f in files:
            t = tokens(f)
            for i, word in enumerate(t):
                if word != library:
                    continue
                paths = tree(t, i + 2)[0] if t[i + 1:i + 2] == ["::"] else [()]
                for path in paths:
                    x = top
                    for name in path:
                        x = x.get(name, {}) if isinstance(x, dict) else x
                    looked += 1
                    said = sorted(f"{home[c]}, which is {plain[home[c]]}" for c in below(x) if home[c] in plain and home[c] not in free) if x else [f"nothing that {called} has"]
                    if said:
                        bad.append(f"{tag}: {crate} is proved, and {f} names {'::'.join((library, *path))}, of {'; '.join(said)}")
    if looked:
        said_of.append(f"external: {looked} paths through {called}, each to a proved crate, to data or to ground facts")
print("\n".join(bad or said_of or ["external: no proved crate here names the SDK or the standard library"]))
sys.exit(bool(bad))
PY
}

# The rules over the text read the members of a workspace, so they read these crates as members of one that has Coral's folders, in a folder of links. Of Coral's crates it has those
# that these stand on, and no other: some rules go by names, and who writes outside cannot know the names in a crate that he does not use.
# They are asked Coral's own rules, by the same files.
text_of() {  # CRATE..
  local t name at home of=() dirs=() members=()
  home=$(realpath "$CORAL_COPY")
  mkdir -p "$out/text/config/lint-rules"
  for t in "$ws"/*; do case ${t##*/} in Cargo.toml | config) ;; *) ln -s "$t" "$out/text/" ;; esac; done
  for t in "$ws"/config/*; do case ${t##*/} in lint-rules) ;; *) ln -s "$t" "$out/text/config/" ;; esac; done
  ln -s "$ws"/config/lint-rules/* "$out/text/config/lint-rules/"
  ln -s "$PWD" "$out/text/external"
  for t in "$@"; do dirs+=("$(dir_of "$t")") of+=(--built-from "$t"); done
  "$strata" strata crates "${of[@]}" > "$out/members" || exit 2
  while read -r name at; do
    case $at in "$home"/*) members+=("\"${at#"$home/"}\"") ;; /*) echo "external: $name, in $at, is in neither workspace" >&2; exit 2 ;; *) members+=("\"external/$at\"") ;; esac
  done < "$out/members"
  members=$(IFS=,; echo "${members[*]}")
  sed "/^members = \[/,/^\]/c\\members = [$members]" "$ws/Cargo.toml" > "$out/text/Cargo.toml"
  for t in "${dirs[@]}"; do
    grep -qF "\"external/$t\"" "$out/text/Cargo.toml" || { echo "external: $t is not among the crates that the rules read" >&2; exit 2; }
  done
}

# text_rules ARG..: whether verus-lint finds nothing it denies in a file of an outside crate; what it finds there is printed. It reads the whole workspace, and a finding elsewhere is
# lint.sh's to print. Rules that did not check end the script.
text_rules() {
  local rc=0 ast
  ast=$(tool verus-lint-ast VERUS_LINT_AST) || exit 2
  "$ast" --config "$out/text/verus-lint.toml" --workspace "$out/text" --within external "$@" || rc=$?
  [ "$rc" -le 1 ] || { echo "external: verus-lint did not check (exit $rc)" >&2; exit 2; }
  [ "$rc" -eq 0 ] || return 1
  echo "external: no rule finds anything in an outside crate"
}

# EVERY rule of the workspace is asked of these crates too, but for those that not-asked.toml names with a reason: so a new rule is asked without an edit
# here. Verus says 0 errors of a crate that is told to believe something; this takes seconds, so it is asked before the proofs.
judge_text() {
  text_rules --not-asked "$PWD/not-asked.toml" || { echo "external: an outside crate breaks a rule of the workspace" >&2; exit 1; }
}

# An impl that Verus skipped promises what its trait's `ensures` says, and nothing checked it. Verus says 0 errors then.
judge_impls() {  # CRATE..
  local impls t rc=0 t0=$SECONDS refused=""
  impls=$(tool verus-lint-impls VERUS_LINT_IMPLS)
  text_rules --rule ghost-trait-impls || refused+=" verus-lint"
  for t in "$@"; do grep '^{' "$out/built-$t" || { echo "external: cargo named no built file of $t" >&2; exit 2; }; done > "$out/built.jsonl"
  mkdir "$out/impls"
  rc=0
  "$impls" --out "$out/impls" --artifacts "$out/built.jsonl" "$@" || rc=$?
  [ "$rc" -le 1 ] || { echo "external: verus-lint-impls did not check (exit $rc)" >&2; exit 2; }
  [ "$rc" -eq 0 ] || refused+=" verus-lint-impls"
  [ -z "$refused" ] || { echo "external: Verus says 0 errors, and an impl it skipped is refused by:$refused" >&2; exit 1; }
  echo "external: Verus judged every impl, by verus-lint and verus-lint-impls in $((SECONDS - t0)) s"
}

# The crates of a part, or of all: cargo's own list of those that ask for Verus, so none can be left out.
prove() {  # [PART..]
  local c at crates=() rc=0
  strata=$(tool cargo-strata STRATA) || exit 2
  "$strata" strata crates --verified > "$out/crates" || exit 2
  while read -r c at; do [ $# -gt 0 ] && [[ " $* " != *" ${at%%/*} "* ]] || { folder[$c]=$at; crates+=("$c"); }; done < "$out/crates"
  [ ${#crates[@]} -gt 0 ] || { echo "external: no crate here is to be proved" >&2; exit 2; }
  # First what these crates stand on (strata.toml): the text below can hold no crate from elsewhere.
  "$strata" strata check || rc=$?
  [ "$rc" -ne 1 ] || { echo "external: an outside crate stands on code that nobody reads" >&2; exit 1; }
  [ "$rc" -eq 0 ] || { echo "external: cargo-strata did not check (exit $rc)" >&2; exit 2; }
  through_facades "${crates[@]}" || { echo "external: an outside crate reaches code that nobody proved, through a facade" >&2; exit 1; }
  text_of "${crates[@]}"
  judge_text
  for c in "${crates[@]}"; do verify_one "$c"; done
  judge_impls "${crates[@]}"
}

# stage_archives: the current directory becomes a workspace of claim/ and mamba2/model that names Coral's crates by version alone. Crates.io is a folder of
# archives there (publish.py --stage), so a file that cargo did not package is missing, whatever the checkout has.
stage_archives() {
  local c v at vstd
  python3 "$here/publish.py" --workspace "$ws" --stage "$out/stage" --stage-package coral-plan-schema --stage-package coral-spec --stage-package coral-sdk
  copy_out CORAL_ROOT
  cd "$out/external"
  rm -f Cargo.lock
  find planted-faults -name 'PF-*' ! -name 'PF-external-claim.*' -delete  # of the proved crates the claim's alone is a member here
  mkdir .cargo
  cp "$out/stage/config.toml" .cargo/
  at=("$out"/stage/crates/vstd-*)
  [ ${#at[@]} -eq 1 ] && [ -d "${at[0]}" ] || { echo "external: not one vstd is staged: ${at[*]}" >&2; exit 1; }
  vstd=${at[0]##*/vstd-}
  sed -i 's/^members = .*/members = ["claim", "mamba2\/model"]/; s/^vstd = .*/vstd = "='"$vstd"'"/' Cargo.toml
  while read -r c v; do sed -i "s|^$c = { path = .*|$c = \"=$v\"|; s|^\([a-z-]* = { package = \"$c\", \)path = [^ ]* }|\1version = \"=$v\" }|" claim/Cargo.toml mamba2/model/Cargo.toml; done < "$out/stage/packages"
  export CARGO_TARGET_DIR="$out/target"
  # Each crate is one of the two here or comes from the archives.
  cargo tree --workspace --prefix none --format '{p}' > "$out/tree"
  grep -q "^coral-spec v" "$out/tree" && grep -q "^coral-plan-schema v" "$out/tree" || { echo "external: the archives are not what is built" >&2; exit 1; }
  ! grep -F -e '(/' -e '(http' "$out/tree" | grep -vF "($PWD/" || { echo "external: these crates come from elsewhere than the archives" >&2; exit 1; }
}

# judged ARG..: verus-mutants plants the faults that ARG names, and each is refused by its own check: the function and the kind of check that its entry names, or its
# rule's words. A run that did not end, a build that failed for another reason and a tool that stopped refused nothing, so those are no verdict (exit 2).
judged() {
  "$vm" verus-mutants run "$@" --manifest-path "$PWD" 2>&1 | tee "$out/planted.log" && return
  ! grep -qE '^(Survivors|Refused away from the expected site) \(' "$out/planted.log" || { echo "external: a planted fault is not refused by its own check" >&2; exit 1; }
  echo "external: no verdict on a planted fault: $(grep '^Error: ' "$out/planted.log" | tail -1 | grep . || echo "verus-mutants gave no reason")" >&2
  exit 2
}

# listed DIR: verus-mutants takes every planted fault of this copy: each finds its place and its text. It builds nothing.
listed() {
  local kind
  for kind in --planted-only --manual-only; do
    "$vm" verus-mutants list "$kind" --manifest-path "$1" > "$out/listed" || { echo "external: verus-mutants does not take the list of the planted faults of tests/external, by its words above" >&2; exit 2; }
  done
}

# quoted DIR: each line of code that a fault's file quotes behind `# refused with:` is still in Coral's sources, or in what the fault plants. own_words looks for it in the
# error, after a proof. An error's own line, and the compiler's note `required by ..`, are no code.
quoted() {
  python3 - "$1" "$ws" <<'PY'
import re, sys, tomllib
from pathlib import Path
root, ws, looked, left, bad = Path(sys.argv[1]), Path(sys.argv[2]), 0, 0, 0
bare = lambda text: "".join(text.split())
def sources(entry):  # the file of the fault's place first: nearly every quote is there
    site = entry if isinstance(entry, str) else entry["site"]
    yield bare((root / site.split("::")[0]).read_text())
    yield from (bare(e["with"]) for e in ([] if isinstance(entry, str) else entry.get("edit", [])))
    for top in (root, *(p for p in ws.iterdir() if p.is_dir() and p.name not in ("target", "tests"))):
        yield from (bare(p.read_text()) for p in top.rglob("*.rs"))
files = sorted((root / "planted-faults").glob("*.toml"))
for f in files:
    entry = tomllib.loads(f.read_text())["planted_features"]["expect"][f.stem]
    for quote in re.findall(r"(?m)^# refused with: (.+)$", f.read_text()):
        if quote.startswith(("error", "required by ")):
            left += 1
            continue
        looked += 1
        if not any(bare(quote) in text for text in sources(entry)):
            print(f"external: {f.stem} quotes a line that is in no source any more: {quote}", file=sys.stderr)
            bad += 1
if not looked:
    sys.exit("external: no fault quotes a line of code, so nothing was looked up")
print(f"external: {looked - bad} of {looked} quoted lines of code are in the sources; {left} are messages of the tools and are not looked up")
sys.exit(2 if bad else 0)
PY
}

# compiled: every planted fault with a file of its own compiles when it is planted, by plain cargo and with no proof (4 s for eight). By which name a change could break one is not asked: all are.
compiled() {
  local vm ids broken
  vm=$(tool cargo-verus-mutants VERUS_MUTANTS)
  folders "$src" faults > "$out/faults"
  mapfile -t ids < <(sed -n 's/^planted\t\([^\t]*\)\t.*/\1/p' "$out/faults")
  if ! "$vm" verus-mutants compile --manifest-path "$PWD" "${ids[@]/#/--mutant=}" > "$out/compiled.log" 2>&1; then
    broken=$(sed -n 's/^\(PF-[^ :]*\): .*/\1/p' "$out/compiled.log" | sort -u | paste -sd' ')
    [ -z "$broken" ] || echo "error: planted faults of tests/external do not compile any more, so they ask Verus nothing: $broken"
    cat "$out/compiled.log"
    [ -z "$broken" ] || exit 1
    echo "external: verus-mutants gave no answer on the planted faults" >&2
    exit 2
  fi
  echo "external: ${#ids[@]} planted faults compile"
}

# own_words: verus-mutants asks where a fault is refused, and whether by a proof or by the compiler. Here one error of the fault's own log has to hold every `# refused with:`
# text of its file, so the right function refused for another reason counts for nothing.
own_words() {  # [FAULT..]: these, or all
  python3 - "$@" <<'PY'
import re, sys
from pathlib import Path
files, bad = [Path("planted-faults", f"{name}.toml") for name in sys.argv[1:]] or sorted(Path("planted-faults").glob("*.toml")), 0
for f in files:
    want, log = re.findall(r"(?m)^# refused with: (.+)$", f.read_text()), Path("target/verus-mutants/logs", f.stem + ".log")
    errors = re.split(r"(?m)^(?=error)", log.read_text())[1:] if log.is_file() else []
    if not want or not any(all(w in e for w in want) for e in errors):
        bad += 1
        print(f"external: {f.stem} is not refused with its own words: {want or 'its file names none'}; it says: {[e.splitlines()[0] for e in errors] or 'no error'}", file=sys.stderr)
print(f"external: {len(files) - bad} of {len(files)} planted faults are refused with their own words")
sys.exit(1 if bad or not files else 0)
PY
}

case "${1:-}" in
  --parts) folders "$src" parts "$here/external_times.tsv" "${@:2}" ;;
  "" | --check)
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$out/target}  # lint.sh runs this on checkouts that it may only read
    from_the_store
    stage_copy
    which=(--workspace)
    [ $# -ne 1 ] || which=(-p external-plugin -p external-engine)
    if [ $# -gt 1 ]; then which=(); for c in "${@:2}"; do which+=(-p "$c"); done; fi
    # --keep-going: each crate that does not build is named in the one run, not the first alone.
    if ! cargo check --quiet --keep-going "${which[@]}" --all-targets; then
      echo "external: an outside crate (${which[*]}) does not build against Coral's public API (tests/external/README.md)" >&2
      exit 1
    fi
    [ -z "${VT_DIR:-}" ] || echo "external: $(sort -u "$VT_DIR/taken" 2> /dev/null | wc -l) of Coral's crates from the store, $(sort -u "$VT_DIR/made" 2> /dev/null | wc -l) built"
    echo "external: the outside crates (${which[*]}) build against the public API"
    [ $# -le 1 ] || compiled ;;
  --verus)
    stage_copy
    folders . asked "${@:2}"
    for part in "${@:2}"; do grep -q . <(folders . proved "$part") || { echo "external: no crate here is to be proved: $part" >&2; exit 2; }; done
    prove "${@:2}" ;;
  --test)
    stage_copy
    # coral-kernel-h100 compiles for four minutes from cold, and what stands on it can only wait. `--profile test`: cargo then builds it as `cargo test` does, and takes it for built there. A crate that is
    # gone or has another name is red here; one that got quick only makes this job needless.
    if [ "${2:-}" = first ]; then
      cargo build --profile test -p coral-kernel-h100 || { echo "external: the crate that the tests wait for longest does not build" >&2; exit 1; }
      echo "external: coral-kernel-h100 is built, and no test ran"
      exit 0
    fi
    cargo test --workspace --no-fail-fast 2>&1 | tee "$out/test.log" || { echo "external: a test of the outside crates fails" >&2; exit 1; }
    # cargo gives 0 for a file whose tests are gone or ignored: each file of tests has to have run some.
    files=$(find . -path ./target -prune -o -path '*/tests/*.rs' -print | wc -l)
    ran=$(grep -c '^test result: ok\. [1-9]' "$out/test.log") || true
    [ "$ran" -gt 0 ] && [ "$ran" -ge "$files" ] || { echo "external: tests ran in $ran places, and there are $files files of tests" >&2; exit 1; }
    echo "external: the tests of the outside crates pass" ;;
  --mutants)
    folders "$src" faults "${@:2}" > "$out/faults"
    [ -s "$out/faults" ] || { echo "external: no fault is planted below ${*:2}, so there is none to refuse"; exit 0; }
    stage_copy
    # Each by its name, so that a job plants its own and no other, and one that verus-mutants does not know ends the run. A run without a name would plant all.
    mapfile -t planted < <(sed -n 's/^planted\t\([^\t]*\)\t.*/\1/p' "$out/faults")
    mapfile -t manual < <(sed -n 's/^manual\t\([^\t]*\)\t.*/\1/p' "$out/faults")
    mapfile -t holding < <(cut -f3 "$out/faults" | sort -u)
    # A run that names its faults says nothing of the others, so all are listed first: one in the source without a file of its own would be planted by no job. It builds nothing.
    vm=$(tool cargo-verus-mutants VERUS_MUTANTS)
    listed "$PWD"
    # First, clean, each part that a fault is planted in, outside the time that verus-mutants gives each of its runs (240 s): a cold build of Coral's crates and the
    # install of the tools would use it up, and the run would end with no verdict.
    prove "${holding[@]}"
    if [ ${#planted[@]} -gt 0 ]; then
      judged --planted-only "${planted[@]/#/--mutant=}"
      own_words "${planted[@]}"
    fi
    # verus-mutants gives an edit of this kind a build folder of its own; EXTERNAL_TARGET names the one where Coral's crates are built.
    [ ${#manual[@]} -eq 0 ] || EXTERNAL_TARGET=$CARGO_TARGET_DIR judged --manual-only "${manual[@]/#/--mutant=}"
    echo "external: every planted fault is refused: $((${#planted[@]} + ${#manual[@]})) in ${holding[*]}" ;;
  --sites)
    folders "$src" faults > "$out/faults"
    vm=$(tool cargo-verus-mutants VERUS_MUTANTS)
    copy_out "$ws"
    export CARGO_NET_OFFLINE=true
    listed "$out/external"
    quoted "$out/external"
    echo "external: each of the $(wc -l < "$out/faults") planted faults finds its place" ;;
  --packaged)
    vm=$(tool cargo-verus-mutants VERUS_MUTANTS)  # first: without it the archives, 70 s, are staged for nothing
    stage_archives
    cargo check --quiet -p mamba2-model || { echo "external: the outside model does not build against the archives" >&2; exit 1; }
    cp -R "$out"/stage/crates/coral-plan-schema-* plan-wire
    printf '\n[workspace]\n' >> plan-wire/Cargo.toml
    cargo test --quiet --manifest-path plan-wire/Cargo.toml 2>&1 | tee "$out/test.log" || { echo "external: a test of the packaged coral-plan-schema fails" >&2; exit 1; }
    grep -q '^test result: ok\. [1-9]' "$out/test.log" || { echo "external: no test of the packaged coral-plan-schema ran" >&2; exit 1; }
    folder[external-claim]=claim
    verify_one external-claim
    judged --planted-only
    own_words
    echo "external: the archives of coral-spec, coral-plan-schema and coral-sdk serve a proof and a model from outside" ;;
  --judge)
    [[ $(realpath .) != "$(realpath "$src")" && -f .verus-mutants.toml ]] || { echo "external: --judge runs in a copy of tests/external" >&2; exit 2; }
    prove plugin ;;
  *) exit 2 ;;  # one word that holds a space
esac
