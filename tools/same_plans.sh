#!/usr/bin/env bash
# same_plans.sh BASE: does each target have the same plans here as at the commit BASE? One line a target: SAME, or OTHER with the parts that differ. No GPU runs; a side takes some 6 minutes.
#   same_plans.sh --held A B holds two outputs of the program side by side, without a run.
# It runs tests/plans/tests/plans_told.rs in this tree and in a second one of BASE, with this tree's copy of that program, so BASE need not have it. Asked by hand: no gate runs it.
# Exit code: 0 every target the same, 1 some target has other plans, 2 a side did not tell its plans.
set -Eeuo pipefail
trap 'echo "same_plans: line $LINENO failed: no verdict" >&2; exit 2' ERR
here=$(cd "$(dirname "$0")/../.." && pwd)
program=coral/tests/plans/tests/plans_told.rs

tell() { # tree, file: the lines of the program in that tree
    (cd "$1/coral" && cargo test -q --offline -p coral-test-plans --test plans_told -- --nocapture) >"$2.all" 2>&1 ||
        { tail -n 40 "$2.all" >&2; echo "same_plans: $1 did not tell its plans" >&2; exit 2; }
    grep '^TOLD ' "$2.all" >"$2"
}

held() { # two files of lines "TOLD <target>: <part>: <digest>"
    local code=0
    awk -F': ' '
        FNR == 1 { side++ }
        /^TOLD / { sub(/^TOLD /, "", $1); sum[side, $1, $2] = $3; n[side]++; if (!($1 in seen)) { seen[$1]; order[++m] = $1 }; if (!(($1, $2) in part)) { part[$1, $2]; parts[$1, ++k[$1]] = $2 } }
        END {
            if (!n[1] || !n[2]) { print "same_plans: a side told nothing" > "/dev/stderr"; exit 2 }
            for (i = 1; i <= m; i++) {
                t = order[i]; other = ""; o = 0
                for (j = 1; j <= k[t]; j++) { p = parts[t, j]; if (sum[1, t, p] != sum[2, t, p]) { o++; if (o <= 12) other = other "\n    " p (sum[1, t, p] == "" ? " (not at the base)" : sum[2, t, p] == "" ? " (at the base alone)" : "") } }
                if (o) { bad++; print "OTHER " t ": " o " of " k[t] " parts" other (o > 12 ? "\n    and " o - 12 " more" : "") } else print "SAME " t ": " k[t] " parts"
            }
            print m - bad " of " m " targets have the same plans"; exit bad > 0
        }' "$1" "$2" || code=$?
    return $code
}

if [ "${1:-}" = --held ] && [ $# = 3 ]; then held "$2" "$3" && exit 0 || exit $?; fi
[ $# = 1 ] && base=$(git -C "$here" rev-parse --verify "$1^{commit}") || { sed -n '2,5s/^# \{0,1\}//p' "$0" >&2; exit 2; }
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
mkdir "$out/base"
git -C "$here" archive "$base" | tar -x -C "$out/base"
cp "$here/$program" "$out/base/$program"
# A build folder of its own: in a shared one its crates would be taken for this tree's.
(export CARGO_TARGET_DIR="$out/target"; tell "$out/base" "$out/of_base") || exit 2
tell "$here" "$out/of_here"
echo "the base is $base"
held "$out/of_base" "$out/of_here" && exit 0 || exit $?
