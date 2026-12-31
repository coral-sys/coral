#!/usr/bin/env bash
# coral_tuner's CPU checks: build the plugin and its driver plain and with ThreadSanitizer, run every case and the
# concurrent-communicator case. Usage: test.sh [--no-race] (gcc). Exit 0 only when every run passes. `--no-race` skips
# the ThreadSanitizer run, which needs a kernel whose address randomization ThreadSanitizer can map around (it refuses
# with "unexpected memory mapping" under high-entropy randomization, and a container cannot turn randomization off).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cc=gcc
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
"$cc" -O2 -Wall -Wextra -Werror -shared -fPIC -o "$out/plain.so" "$here/coral_tuner.c"
"$cc" -O2 -Wall -Wextra -Werror -o "$out/test" "$here/coral_tuner_test.c" -ldl -lpthread
"$out/test" "$out/plain.so"
bash "$here/sum_two/test.sh"
[ "${1:-}" = "--no-race" ] && exit 0
"$cc" -O1 -g -fsanitize=thread -shared -fPIC -o "$out/tsan.so" "$here/coral_tuner.c"
"$cc" -O1 -g -fsanitize=thread -o "$out/test-tsan" "$here/coral_tuner_test.c" -ldl -lpthread
TSAN_OPTIONS="halt_on_error=1 exitcode=66" "$out/test-tsan" "$out/tsan.so" race
