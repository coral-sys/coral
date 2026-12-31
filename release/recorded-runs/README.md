# Recorded runs of the server

One folder per run of `coral serve` that a recorder wrote down and `tests/premise-checker` judged. `RECORD.md` says what was
run, what was judged and what was not; `judge.txt` is the checker's output. The recording itself is not here: `RECORD.md` has
its SHA-256.

The checker evaluates conditions on the server's own calls, which the engine's proof gives of every session. The pages call them
"premises". None of them is one of the nine assumptions of the claim. A recording can show that such a condition is false. It
proves nothing. The recorder wraps the server's device and sits above the vendor layer: it shows what the server asked for, not
that each call was passed on to the driver. The recorded build has the recorder in it, so it is a build for tests and not the binary that is served. No tool
reads this folder, and no trust assumption rests on it. What the guarantee says of these runs is in
`docs/guarantee/05f-example-runs.md`.
