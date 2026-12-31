# live-server

## Role

The one start of a live `coral serve` for a hardware run. `with-server.sh` asks `tools/served_build_guard.sh` whether the binary
may be served, starts it, waits until `GET /health` answers, runs one command against it, and stops it by its PID. The command
finds the server in `LIVE_AT` (host and port) and `LIVE_PID`, and may stop it itself. A server that hangs at its start or its
stop is named with its threads and killed, and each way to end has an exit code of its own.

With `--recording` it starts a test build with a recorder around its devices, which is never the served binary: one that has the
record of a served binary, or that holds no recorder, is refused, and the first line of the output and of the log names it. `--test-build` does the same for a test build without a recorder that takes serve's flag
`--unverified-test-build` (`server/command/README.md` has the build command); a binary that does not know the flag is refused.

The served binary comes from `tools/hardware/lease-kit/node-build.sh`, with its record beside it. The caller picks the GPUs that the
process sees and holds their lease.

## Trust

A test tool: no output of it says anything of a proof, and it is evidence for no trust assumption.

## Entry points

- `with-server.sh`: its header has the options and the exit codes.
- `test_with_server.py`: every ending, on a stand-in server, without a GPU.
- `says-its-words.sh`: a program in the binary's place that prints its words, for the test that the server takes the command line
  which the script writes (`tests/plans/tests/llama/mi210_target.rs`).
