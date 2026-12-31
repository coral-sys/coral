#!/usr/bin/env bash
# The sum of two cards on pretend ones: the tuner's file with sum_two.c in it, right and with each planted fault, all at once. gcc alone, no card and no kernel: two empty objects stand for the kernels. Exit 0 only when the right one
# passes and every planted one fails.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$(mktemp -d); trap 'rm -rf "$out"' EXIT; cd "$out"
printf '\177ELF' > car_1stage_bf16_w2.hsaco; cp car_1stage_bf16_w2.hsaco copy16.hsaco
make() { gcc -O2 -Wall -Wextra -Werror -shared -fPIC -Wa,-I. "${@:2}" -o "$1" "$here/../coral_tuner.c" "$here/sum_two.c" "$here/object.S" -ldl -lpthread; }
plants="TABLE ORDER LOOSE SIZES STREAMS STALE ONE_RANK_ON NO_END NO_MEET QUIET_END"
ids=; make right.so & ids="$ids $!"; for p in $plants; do make $p.so -DPLANT_$p & ids="$ids $!"; done
mkdir ONE_WAIT EARLY; for d in . ONE_WAIT EARLY; do
  gcc -O2 -Wall -Wextra -Werror -shared -fPIC $([ $d = . ] || echo -DPLANT_$d) -Wl,-soname,libamdhip64.so.7 -o $d/libamdhip64.so.7 "$here/fake_hip.c" & ids="$ids $!"; done
for i in $ids; do wait "$i"; done
gcc -O2 -Wall -Wextra -Werror -rdynamic -o sum_two_test "$here/sum_two_test.c" -L. -l:libamdhip64.so.7 -ldl -lpthread
run() { # NAME EXIT ENVIRONMENT.. FILE
  local n=$1 want=$2 rc=0; shift 2; env LD_LIBRARY_PATH="$out" "${@:1:$#-1}" timeout 60 ./sum_two_test "./${*: -1}" > "$n.log" 2>&1 || rc=$?
  if [ $rc = "$want" ]; then echo "$n: as it has to be, exit $rc; $(grep -m1 WRONG "$n.log" || tail -n 1 "$n.log")"; else cat "$n.log"; echo "$n: exit $rc for $want"; return 1; fi; }
ids=; run right 0 A=1 right.so & ids="$ids $!"; run old 0 FAKE_OLD=0xF0000000 right.so & ids="$ids $!"; run apart 0 FAKE_APART=1 right.so & ids="$ids $!"
# One card without memory: the group is refused on both.
run no-memory 3 FAKE_NO_MEMORY=1 right.so & ids="$ids $!"
run end-fails 0 SHORT=1 FAKE_COPY_FAILS=1 right.so & ids="$ids $!"; run QUIET_END 1 SHORT=1 FAKE_COPY_FAILS=1 QUIET_END.so & ids="$ids $!"
for k in ONE_WAIT EARLY; do run $k 1 LD_LIBRARY_PATH="$out/$k" right.so & ids="$ids $!"; done
# The known end of a count: where it comes round a sum does not wait. No server comes there (sum_two.c).
run comes-round 1 FAKE_OLD=0xFFFFFFFC right.so & ids="$ids $!"
for p in ${plants% QUIET_END}; do run $p 1 SHORT=1 $p.so & ids="$ids $!"; done
bad=0; for i in $ids; do wait "$i" || bad=1; done
[ $bad = 0 ] && echo "sum of two: right, and $(($(wc -w <<< "$plants") + 3)) planted faults found, 0 failure(s)"; exit $bad
