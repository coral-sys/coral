# coral-cli

## Role

The `coral` binary: `coral serve <target> <dir> <address>` and `coral pin <target> <dir>`, through `coral-server-command`
(`server/command`), over the targets in `SERVED`, by name and in this order. Each is a value in a crate of its own in
`engines/<model>/<card>`, which implements `coral-server-command`'s `ServeTarget`: `mi210` (`engines/llama31/mi210`, an application for one GPU and one for two: `ByGpus` takes the one that `--gpus` asks for) and `mi210-drafter` in the same crate, `mi210-gemma3` and `mi210-gemma3-pictures`
(`engines/gemma3/mi210`), `h100` (`engines/llama31/h100`), `h100-deepseek-v2` and `h100-deepseek-v2-drafter` (`engines/deepseek2/h100`),
`h100-qwen36-fp8` and `h100-qwen36-fp8-mtp` (`engines/qwen36/h100-fp8`)
and `h100-deepseek4-drafts` (`engines/deepseek4/h100`).
`WITHDRAWN` beside it holds the targets that were served and are not now: `h100-qwen36` (`engines/qwen36/h100`). No command knows it, the tests ask of it what they ask
of a listed one, and its page of the claim says what brings it back.
A new one is a line in `SERVED` and one in this crate's manifest; an application without them is linked by no server of this crate. A target of somebody
else needs no line here: a crate of its own hands its targets to `coral_server_command::run` (`tests/external/server` is one).

Nothing depends on this crate but tests.

It does not check plans from the command line: that is `coral-plan` (`tools/plan-cli`), a program of its own that the
server does not link.

A plain build of it takes no flag that starts a server for tests; `server/command/README.md` says which build does.

## Trust

Plain Rust, no Verus crate, no proof, under 500 lines.

## Entry points

- `SERVED`, and `openers`, which takes the applications that it lists, one by one or several `ByGpus`, and nothing else
- the `coral` binary
