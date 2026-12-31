#!/usr/bin/env bash
# Run planted controls and say of each whether Verus refused it in the function it names.
#
#   coral/tools/run_control.sh [--workspace WS] CONTROL FUNCTION [CONTROL FUNCTION]..
#
# CONTROL is the control's name (`mut-*`), FUNCTION the function (`name` or `Type::method`) its entry in
# config/planted-faults/ names; an entry that names another one is an error. Prints one line per control and exits 0 only
# when each was refused there. The verdict is the pinned verus-mutants' (tools/lint-tools.env), as in CI: a refused
# cargo argument, a compile error, a timeout, the solver's limit, "0 verified, 0 errors" and an error in another
# function are each no refusal. A script that runs `cargo verus` itself and asks for a nonzero exit accepts all six.
#
# A refusal says something only of a crate whose clean code verifies. In the build pool that proof is made once: one that is kept, of the very texts of this commit, is taken, and one that is made here is kept for the next
# run (ci/clean_proof.py). No warm-up is needed before this script, and a `cargo verus` in the checkout is none: the tool builds in a copy of its own. When the machine is too full for it to end in its time, no fault was judged: each is `NOT JUDGED: machine`, exit 4, and never a fault that was not refused (exit 1).
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(dirname "$here")
[ "${1:-}" != --workspace ] || { ws=${2:?--workspace needs a directory}; shift 2; }
if [ $# -eq 0 ] || [ $(($# % 2)) -ne 0 ]; then
  echo "usage: $0 [--workspace WS] CONTROL FUNCTION [CONTROL FUNCTION].." >&2
  exit 2
fi
vm=${VERUS_MUTANTS:-}
if [ -z "$vm" ]; then
  paths=$("$here/lint.sh" tools cargo-verus-mutants) || exit 2
  vm=${paths#VERUS_MUTANTS=}
fi
list=$("$vm" verus-mutants list --planted-only --json --manifest-path "$ws") || exit 2
ids=$(python3 -c '
import json, sys
found, bad = json.load(sys.stdin), 0
for control, function in zip(sys.argv[1::2], sys.argv[2::2]):
    sites = {m["id"]: m["oracle"]["expected_pattern"] for m in found if m["replacement"] == control}
    hits = [i for i, site in sites.items() if (site or "").endswith("::" + function)]
    if len(hits) == 1:
        print(hits[0])
    else:
        bad = 1
        print(f"run_control: {control} at {function}: its entry names {sorted(map(str, sites.values())) or None}",
              file=sys.stderr)
sys.exit(bad)' "$@" <<< "$list") || exit 2
crate_of() { local id=${1#PF-}; echo "${id%.*}"; }
unjudged=0
not_judged() { echo "run_control: $1: NOT JUDGED: machine ($2)"; unjudged=4; }
profile=premerge clean=$(dirname "$ws")/ci/clean_proof.py
if [ -d "${CORAL_PROOFS:-}" ] && [ -f "$clean" ]; then
  # shellcheck disable=SC2046
  said=$(python3 "$clean" --store "$CORAL_PROOFS" --workspace "$ws" --tool "$vm" $(for id in $ids; do crate_of "$id"; done | sort -u)); rc=$?
  printf '%s\n' "$said"  # not by tee /dev/stderr: where that is a file, it is opened anew and its lines are lost
  case $rc in
    0) profile=premerge-verified ;;
    4) profile=premerge-verified left=  # those of the other crates are judged
      for id in $ids; do if grep -q "^NOT JUDGED $(crate_of "$id"): " <<< "$said"; then not_judged "$id" "the clean proof of its crate did not end in its time"; else left+=" $id"; fi; done
      ids=$left; [ -n "$ids" ] || exit 4 ;;
    1) echo "run_control: the clean code does not verify, so a refusal would say nothing"; exit 1 ;;
  esac  # any other: it could not ask, and the tool proves the crates itself
fi
args=()
for id in $ids; do args+=(--mutant "$id"); done
summary=$ws/target/verus-mutants/summary.json
rm -f "$summary"
out=$(mktemp); trap 'rm -f "$out"' EXIT
"$vm" verus-mutants run --planted-only --planted-profile "$profile" --manifest-path "$ws" "${args[@]}" 2>&1 | tee "$out"
rc=${PIPESTATUS[0]}
if grep -q '^Error: baseline timed out: ' "$out"; then for id in $ids; do not_judged "$id" "the clean proof did not end in the tool's time for it"; done; exit 4; fi
python3 - "$summary" "$ws" $ids <<'P' || [ "$rc" -ne 0 ] || rc=1
import json, pathlib, sys
try:
    got = {r["mutant"]["id"]: r for r in json.load(open(sys.argv[1]))["results"]}
except OSError:
    got = {}
SAID = {"killed-by-proof": "REFUSED", "killed-by-compiler": "REFUSED", "survived": "NOT REFUSED: it verifies",
        "killed-elsewhere": "NOT REFUSED THERE"}
bad = 0
for i in sys.argv[3:]:
    r = got.get(i) or {"outcome": "no result"}
    said = SAID.get(r["outcome"], "DID NOT RUN")
    bad |= said != "REFUSED"
    print(f"run_control: {i}: {said} ({r['outcome']}) {r.get('diagnostic') or ''}".rstrip())
    if said == "DID NOT RUN" and r.get("log"):  # why stands only there (say, a refusal of the pool's cargo guard)
        log = pathlib.Path(sys.argv[2], r["log"])
        for line in log.read_text(errors="replace").splitlines()[-15:] if log.is_file() else [f"none at {log}"]:
            print(f"  log: {line}")
sys.exit(bad)
P
echo "run_control: left to main: the proofs of the crates below each control's package (built here, not verified) and its other modules when the site's own refused it"
[ "$rc" -ne 0 ] || rc=$unjudged  # a fault that was not refused goes before one that was not judged
exit "$rc"
