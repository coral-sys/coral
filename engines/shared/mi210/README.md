# coral-shared-mi210

## Role
The MI210 serving a dense language model, as plain Rust may call it, with draft tokens or without: the words of the plans' token rule say how many steps a record adds to a request. It picks the target (`coral-device-mi210`), the plugins
(its `impl RootPicks`), the checkpoint format, the host kernel and the pins, and names the closed types of `coral-runtime-root-session`, which
wrap `coral-runtime-serving`'s generic session, with its picks filled in. It has no logic: each call passes to `coral-runtime-serving`, which says what it does, and ensures the same of the session that it wraps
(`session()`), by that promise's one name (`<call>_says`). So it writes one line for a call, not the list of what the call promises.

A root is the only crate of checked code that plain Rust uses. It asks for `check-api-safety`, so `tools/api_safety.py` checks that:
- no call has a precondition, and it calls no function that has one (Verus, `-V check-api-safety`);
- nothing here is believed and not proved (`--no-cheating`);
- no public item names a type of another crate but the plain data of `runtime/requests` (rustc, `exported_private_dependencies`);
- it has no public trait, type parameter or open field (lint `serving-surface`).

So a root has one concrete type of picks and one `impl RootPicks`, and a server that picks one plugin otherwise has a root of its own, a second crate with the same short list:
`engines/gemma3/mi210-session` differs from this one by the age that its prefix cache gives a prompt's end, which it shares with DeepSeek-V4's root (`engines/deepseek4/h100-session`).

An ordinary build runs none of these, and the `deny` line in `src/lib.rs` does nothing there (it needs `-Zpublic-dependency`).

`src/lib.rs` is this card's own: the target, the pins, `open` and the one `impl RootPicks`, which says what the root picks. The session of every root, whatever
the card, stands once in `../../../runtime/root-session`, checked as a root is. A call that the server makes stands there once too, with its contract,
on the impl of the seam's trait (`Executor`, `BatchExecutor`, `RequestQueue`, `PendingAdmission`, `ItemStream` of `coral-runtime-executor`).

## Trust
No trusted code.

## Entry points
`open`, `LmSession` (`opened_with`, `broken`, `running`, `close`), `LmNotOpened` (why it did not open, and whether every GPU came to rest),
`LmNotStarted` (why no session started, and how the close of the GPUs ended), `LmClosed` (every device was waited for and freed), `LmRunningSession` (the
calls of a running session, which the serving loop makes), `LmIntake`, `LmPendingAdmission`, `LmStream`, `constants`, `rocm_closure`, `sha256`, and `SEVERAL_DEPTH` and
`SEVERAL_FEED` (what a session may do on more than one GPU).
