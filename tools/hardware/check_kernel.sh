#!/usr/bin/env bash
# Checks ONE suspect kernel on the cards of this shell: memory, neighbours, values and graph, on the served target's own buffers, in real steps. For whoever hunts a fault. It decides nothing: no server,
# build or gate reads what it says.
#
#   check_kernel.sh PROGRAM KERNEL OUT [--broken MANIFEST:OBJECT] [--plans 2x2,..] [--checks memory,values,..] [--short] [--limit SECONDS] -- serve TARGET CHECKPOINT 127.0.0.1:0 --unverified-test-build ..
#
# PROGRAM: the test `graph_order*` of the target, built with --cfg coral_graph_probe (tests/fake-
# driver/tests/graph_order/README.md). KERNEL: its name, as the kernels' folder has it, or 12 digits or more of one
# contract's digest; a name that no plan runs is refused with the list of all. OUT: a new folder: the program's whole
# output is OUT/live.log, each check's answers are in OUT/said/. Behind `--` stand the words of `coral serve`.
# --broken: once the right kernel was asked, this one, broken on purpose (tests/planted), stands in its place and has to be told. So a run shows that its checks
#   can see a fault at all. It takes the full step of one size alone, so --plans has to name that one.
# --plans: the step sizes to take, else each that runs the contract.
# A kernel that reads or writes kept rows gets a request as long as the server lets one be, which takes minutes: its error may grow with the length of the text.
# --short: not so. Such a kernel ends as NOT ASKED then (3), whatever else was right.
# LOCAL_FILL in the environment names the object that fills a work group's local memory (the README has it).
# Cut from outside, it ends its own program first, so that nothing stays on the cards.
#
# Exit 0: no fault found (with --broken: and the broken one was told); what was not asked is named. 1: a fault, with its place. 2: a planted fault went unseen. 3: the kernel was not asked. 4: the run broke
# off, or the program's code and its last word are not a pair of these. 64: wrong use.
#
# Without a card no kernel runs. The same program on a pretend card shows that the steps are taken and the contract is found, by its digits: a pretend card knows few kernels by name. It ends with 3;
# the page above says how it is built, and `-- --gpus 0` are its words here. A contract alone, on host memory, is
# `ONE_UNIT=<part of its name> cargo test -p coral-fake-driver --test one_unit -- --nocapture`.
set -uo pipefail
usage() { sed -n '5p' "$0" >&2; echo "check_kernel: $1" >&2; exit 64; }
[ $# -ge 3 ] || usage "PROGRAM, KERNEL and OUT are wanted"
program=$1 kernel=$2 out=$3; shift 3
broken='' plans='' short='' checks=memory,neighbours,values,graph limit=3600
while [ $# -gt 0 ] && [ "$1" != -- ]; do
  if [ "$1" = --short ]; then short=1; shift; continue; fi
  [ $# -ge 2 ] || usage "$1 wants a value"
  case $1 in
    --broken) broken=$2 ;;
    --plans) plans=$2 ;;
    --checks) checks=$2 ;;
    --limit) limit=$2 ;;
    *) usage "no option $1" ;;
  esac
  shift 2
done
[ "${1:-}" = -- ] || usage "the words of coral serve stand behind --"
shift
[ -x "$program" ] || usage "$program is no program"
[[ $kernel =~ ^[A-Za-z0-9_.+/-]+$ ]] || usage "$kernel is no kernel's name and no digest"
[ ! -e "$out" ] || usage "$out is there already"
[ -z "$broken" ] || [[ $broken == *:* ]] || usage "--broken wants MANIFEST:OBJECT"
for f in ${broken:+"${broken%%:*}" "$(cut -d: -f2 <<< "$broken")"}; do [ -f "$f" ] || usage "$f is no file"; done
[ -z "$broken" ] || [[ $plans =~ ^[^,]+$ ]] || usage "--broken wants --plans with one size"
mkdir -p "$out" || exit 64
out=$(cd "$out" && pwd) live=$out/live.log
export GRAPH_ORDER="$*" QUALIFY="--out $out/said --only $kernel --checks $checks${short:+ --windows full}${plans:+ --plans $plans}${broken:+ --steps full}"
[ -z "$broken" ] || export BROKEN=$broken

timeout -k 20 "$limit" "$program" captured_graphs_leave_what_their_launches_leave --exact --ignored --nocapture > "$live" 2>&1 &
run=$! cut=''
trap 'cut=1; kill -TERM $run 2> /dev/null' TERM INT HUP
# Asked at least once, so that a program which has ended by now gives its code too; again only when the trap broke the wait.
while :; do wait $run; r=$?; [ $r -gt 128 ] && kill -0 $run 2> /dev/null || break; done
trap - TERM INT HUP

# What a reader wants first: each fault with its place, what the broken kernel met, and the program's own verdict last.
grep -hE '(FAULT|MISSED|FAILED|panicked|BROKEN [^:]+: )' "$live" | cut -c1-600 | awk '!had[$0]++' | head -60
echo "the whole output: $live"
[ -z "$cut" ] || { echo "check_kernel $kernel: CUT from outside, its program has ended"; exit 4; }
# The code counts only beside the word that belongs to it: a program that ran nothing ends with 0 as well.
verdict=$(sed -n 's/.*QUALIFY: VERDICT //p' "$live" | tail -1)
case "$r $verdict" in
  '0 NO FAULT FOUND'* | '1 FAULT'* | '2 BLIND'* | '3 NOT ASKED'* | '4 BROKEN OFF'*) ;;
  *) verdict="BROKEN OFF: the program ended with $r and ${verdict:+its verdict was: }${verdict:-no verdict}" r=4 ;;
esac
echo "check_kernel $kernel: $verdict"
exit "$r"
