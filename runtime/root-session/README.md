# coral-runtime-root-session

## Role
The session of every served root, written and proved once: a language model, one token a row, as plain Rust may call it. It has no logic: each call
passes to `coral-runtime-serving`, which says what it does, and ensures the same of the session that it wraps (`session()`), by that promise's one name
(`<call>_says`).

Its types are generic over `P`, a root's picks (`coral_runtime_serving::RootPicks`): the device with its kernels, the operators, laws, number formats, decode rule and kinds of state, the checkpoint's format, the
host's kernels, the prefix cache, the kind of a request's rows, and what a session on more than one GPU may do. This crate names no plugin. A new root writes one `impl RootPicks` and its
own `open`, and has the whole session. A value of `P` holds the target with its pins, and only the root can make one: so nobody else opens.

Only the roots (`engines/shared` or `engines/<model>/<card>-session`) depend on it. Plain Rust has its types through the root that it calls, so the crate asks for `check-api-safety` as a root does.
`RootPicks` is the one name of another crate that a public item shows (`tools/api_safety.py`, `PICKS`): a bound, which a caller that depends on a root alone
can neither name nor meet, so it cannot read what a root picked either.

## Trust
No trusted code.

## Entry points
`LmSession` (`open`, `opened_with`, `broken`, `running`, `close`), `LmNotOpened` (why it did not open, and whether every GPU came to rest),
`LmNotStarted` (why no session started, and how the close of the GPUs ended), `LmClosed` (every device was waited for and freed), `LmRunningSession` (the calls of a
running session, which the serving loop makes: `Executor` and `BatchExecutor` of `coral-runtime-executor`), `LmActiveRequests` (the active requests, by request slot), `LmIntake`,
`LmPendingAdmission`, `LmStream`, `LmSeen`.

`tests/gate_stays.rs` counts that every call that may change a session says that its gate and its target stay, and that every token which went out is claimed.
