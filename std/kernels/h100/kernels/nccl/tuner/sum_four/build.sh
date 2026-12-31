#!/usr/bin/env bash
# build.sh OUT: coral_tuner.so with the sum of four cards in it, and its test on pretend cards. All in the pinned image of nvcc, without a network and without a card.
set -euo pipefail
[ $# = 1 ] || { sed -n 2p "$0" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); coral=$(cd "$here/../../../../../../.." && pwd); mkdir -p "$1"; out=$(cd "$1" && pwd)
image=nvidia/cuda@sha256:eaded8d05ec577d25b882256d99da4270caf4787ec5c79408b0c1286c1efc0f1
docker run --rm --network none --user "$(id -u):$(id -g)" --entrypoint bash -e HOME=/tmp -e FILE_ALONE="${FILE_ALONE:-}" -v "$coral":/w:ro -v "$out":/o -w /tmp "$image" -c '
set -euo pipefail; h=/w/std/kernels/h100; me=$h/kernels/nccl/tuner/sum_four; cu=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
nvcc -cubin -O3 -std=c++17 -arch=sm_90a -use_fast_math -o sum_own.cubin $me/sum_own.cu & o=$!; nvcc -cubin -O3 -std=c++17 -arch=sm_90a -o sum_large.cubin $me/sum_large.cu; wait $o
for k in sum_own:1 sum_large:5; do n=$(cuobjdump -sass ${k%:*}.cubin | grep -c "BPT.TRAP" || true); [ "$n" -ge ${k#*:} ] || { echo "${k%:*}: $n waits with a bound for ${k#*:}"; exit 1; }; echo "${k%:*}: $n traps behind its waits"; done
make() { gcc -O2 -Wall -Wextra -Werror -shared -fPIC -Wl,--build-id=none -Wl,-z,nodelete "${@:2}" -I$cu/include -Wa,-I. -o "$1" $h/kernels/nccl/tuner/coral_tuner.c $me/sum_four.c $me/object.S -ldl -lpthread; }
make coral_tuner.so
if [ -n "$FILE_ALONE" ]; then cp coral_tuner.so /o/; exit 0; fi  # a second build, for its bytes
for p in PLANT_TABLE PLANT_NO_END PLANT_FIXED_WORD PLANT_STALE PLAIN_LAUNCH PLANT_NO_MEET PLANT_LOOK_AGAIN PLANT_FAILED_STAYS PLANT_COUNT_FIRST PLANT_QUIET_END PLANT_STREAMS PLANT_SIZES PLANT_LARGE_END PLANT_STREAM_ID PLANT_LONE PLANT_TWO_SCATTERS PLANT_KINDS PLANT_ANY_GATHER; do make $p.so -D$p & made="${made:-} $!"; done; for i in $made; do wait $i; done
gcc -O2 -Wall -Wextra -Werror -shared -fPIC -Wl,-soname,libcuda.so.1 -I$cu/include -o libcuda.so.1 $me/fake_cuda.c
mkdir exact; gcc -O2 -Wall -Wextra -Werror -shared -fPIC -DPLANT_EXACT -Wl,-soname,libcuda.so.1 -I$cu/include -o exact/libcuda.so.1 $me/fake_cuda.c
for l in short:20 long:200; do mkdir ${l%:*}; gcc -O2 -Wall -Wextra -Werror -shared -fPIC -DWAIT_SECONDS=${l#*:} -Wl,-soname,libcuda.so.1 -I$cu/include -o ${l%:*}/libcuda.so.1 $me/fake_cuda.c; done
gcc -O2 -Wall -Wextra -Werror -rdynamic -o sum_four_test $me/sum_four_test.c -L. -l:libcuda.so.1 -ldl -lpthread
export LD_LIBRARY_PATH=/tmp
# Each case by itself, some at once and then the next ones; a pretend group takes 1.5 GB.
together() { for i in $ids; do wait $i; done; ids=; }
run() { n=$1; want=$2; shift 2; rc=0; timeout 60 env "$@" > $n.log 2>&1 || rc=$?; cat $n.log; [ $rc = $want ] && echo "$n: as it has to be, exit $rc" || { echo "$n: exit $rc for $want"; return 1; }; }
ids=; run right 0 FAKE_PACE=1 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run old 0 FAKE_PACE=1 FAKE_OLD=1 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run fixed-word 1 SHORT=1 FAKE_OLD=1 ./sum_four_test ./PLANT_FIXED_WORD.so & ids="$ids $!"
together  # the right ones by themselves: they are the longest, and a full host has cut one off beside twelve others
for p in NO_MEET LOOK_AGAIN FAILED_STAYS COUNT_FIRST STREAMS SIZES LARGE_END STREAM_ID LONE TWO_SCATTERS KINDS ANY_GATHER; do run $p 1 SHORT=1 ./sum_four_test ./PLANT_$p.so & ids="$ids $!"; done
together
run end-fails 0 SHORT=1 FAKE_COPY_FAILS=1 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run quiet-end 1 SHORT=1 FAKE_COPY_FAILS=1 ./sum_four_test ./PLANT_QUIET_END.so & ids="$ids $!"
run stale 1 SHORT=1 ./sum_four_test ./PLANT_STALE.so & ids="$ids $!"; run plain 1 ./sum_four_test ./PLAIN_LAUNCH.so & ids="$ids $!"; run planted 1 ./sum_four_test ./PLANT_TABLE.so & ids="$ids $!"; run no-end 1 SHORT=1 ./sum_four_test ./PLANT_NO_END.so & ids="$ids $!"
together
# Every collective call of a server, by the lists in calls/: each goes the way that its contract names. The library that takes any gather of whole rows is caught by the scores of the head.
for f in $me/calls/*.txt; do n=$(basename $f .txt); run calls-$n 0 CALLS=$f ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run calls-$n-any-gather 1 CALLS=$f ./sum_four_test ./PLANT_ANY_GATHER.so & ids="$ids $!"; together; done
# A partner that is 40 s late, one that never comes, and one that comes behind the bound, for a sum of 8 rows and of 48, a scatter and a gather alone, one for each kernel; planted: a bound that cuts the late one off, and one that comes far too late.
for n in 8 48 1024s 1024g; do run late-$n 0 PARTNER=$n,40 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run never-$n 0 PARTNER=$n,0 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run too-late-$n 0 PARTNER=$n,120 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run bound-short-$n 1 PARTNER=$n,40 LD_LIBRARY_PATH=/tmp/short ./sum_four_test ./coral_tuner.so & ids="$ids $!"
  run bound-long-$n 1 PARTNER=$n,0 LD_LIBRARY_PATH=/tmp/long ./sum_four_test ./coral_tuner.so & ids="$ids $!"; together; done
run exact 1 SHORT=1 LD_LIBRARY_PATH=/tmp/exact ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run few-blocks 3 FAKE_FEW=1 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; run no-multicast 3 FAKE_NO_MULTICAST=1 ./sum_four_test ./coral_tuner.so & ids="$ids $!"; together
readelf -d coral_tuner.so | grep NEEDED; readelf -W --version-info coral_tuner.so | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1
cp coral_tuner.so sum_own.cubin sum_large.cubin PLAIN_LAUNCH.so /o/'
[ -n "${FILE_ALONE:-}" ] || (cd "$out" && sha256sum coral_tuner.so sum_own.cubin sum_large.cubin PLAIN_LAUNCH.so)
# The library has both objects in it, so its bytes are those of all sources here: another file is another digest, and a server that pins this one refuses it.
echo "a8987c45417cd62118f066b834de5bf16a4463496be4dde9bf16d67de114911c  $out/coral_tuner.so" | sha256sum -c -
