# coral-runtime-serving

## Role

The verified startup and the session of a served engine, written once: generic over the target (`coral_runtime_plugin::plugin::target::ServedTarget`),
the plugin library, the step rule, the checkpoint format and the host kernel. It names no plugin and no device. A checked root crate
(`engines/shared` or `engines/<model>/<card>-session`) picks them (`RootPicks`) and shows plain Rust closed types, written once for every root in `../root-session`. Plain Rust never uses this crate: only a root and that session do. The rules:

- **No function here has a precondition that a root would have to meet.** A root is checked with Verus's
  `-V check-api-safety`, which refuses it for calling a function of another crate that has a `requires`. So every call that a
  root makes checks its own state and refuses by name.
- **What a call of a session promises has one name**, `<call>_says` (`says`), and the call ensures nothing beside it. A root's call ensures the
  same name of the session that it wraps, so a root that hands on less lacks a line. No tool looks for it: a change that takes one out needs a claim-text
  sign (`tools/needs_sign.py`). One has none: `ServingSession::open`, as a root's verified startup names its own pins, which says more. `Intake`, `PendingAnswer` and `RequestStream` have none either: a root copies their contracts by hand, and nothing compares the two.
- **What a wire value means is written once**, in `convert`, and each call's contract uses it: the engine is asked for the
  wire request field by field, and the item given out is the engine's. `lemma_requests_told_apart` and `lemma_items_told_apart` prove that nothing is
  lost on the way. No proof can check `kind_of`, `codec_of`, `end_of` and `refusal_of` there, which say what a value means.
- **A name of one session given to another is refused** (`OtherSession`): each name holds its session's number, and the engine compares it first.
- **A panic leaves nothing half changed.** Verus does not model one, and plain code may catch it and call again. So a call
  moves the state out of its `Guarded` and puts it back at its end; after a panic it is gone, and `broken` says so.
  `PendingAnswer::take`, `RequestStream::try_next` and both `wake_on` have no step that can panic: they take a lock by an atomic
  swap, take a value out of an `Option` or a `VecDeque` or put a number in, and move it. They allocate nothing, index
  nothing and add nothing. `Intake::ask` allocates; when memory runs out there the process ends.

The verified startup (`opened`), in this order: the devices' ordinals and each group of the target's files, by the target; each checkpoint file
against its pin; the model and the plan converted; the plan checked from scratch, and each of its contracts against the declarations of the target's own kernels; the host memory that the load plan takes against what the config says the host has; the engine's own verified startup (`VerifiedStartup::open`), which finds every weight of
the model and refuses an infinity or a NaN; the devices opened; every launch of the plan matched with the code that its device holds.
The model and the plan are kept for the rest of the process (`forever`), as the session borrows them and moves to another thread.

What these checks do not see:

- Code hidden from Verus: an `external` function or an `external_body` type. The lints `no-verifier-external`,
  `tcb-external-body`, `tcb-markers` and `ghost-cfg` refuse it, `type-invariant-construction`, `ghost-trait-impls` and
  `no-plain-calls-requires` (`plan-devices` is still pending there) what plain code could do with a checked type.

What does not hold yet:

- What a target's `pin`, `checked`, `opens`, `suits` and `holds` say, and its opener's `files_in` (`BackendOpener`), is the target's
  own definition: one that says `true` promises nothing. A reader of a new target reads those six. Proved, given them: the files were
  checked, each device came from an opener that `opens` them and has that opener's files by `files_in`, the digests told are the
  target's pins with none left out, the certified plan suits the files that the devices were opened with (`OpenedTarget::lemma_suits`),
  and the target says for every launch that its device holds the code. The target's word alone: which
  device an ordinal opens.

## Trust

Verified code over `coral-runtime-execution`; no trusted code, and no plain function but one of the fake GPU's tests, under a cfg that no
served build sets. `wire_specs.rs` tells Verus which types of
`coral-runtime-requests` and `coral-plan-schema` it may read: the transparent form, in which Verus sees the type's own public fields and believes nothing.

## Entry points

`claim::theorem_served` is what all of this is for: what a client of a running session read is its answer. No code that runs calls it.

`ServingSession::open` opens a target from files, a plan and a model, all plain data, or says why not; `opened_with` gives the digests in
use, `running` checks the numbers of the session's config and starts the engine's session for the serving loop's thread, or closes the
devices and gives `NotStarted`: what was refused, and how that close ended. `running_on_one` is the same call for a model whose input is token IDs
(`u32`) on one device: its caller names no format and no rule for several GPUs. `close` gives `Closed`, which only a finished close makes.
`Intake::ask` puts a request into a session's queue, `PendingAnswer::take` gives its `RequestStream` or why there is none, and
`PendingAnswer::give_up` stops waiting. `RequestStream::try_next` gives the next item, and `RequestStream::stop` ends the
request as one whose client left. None waits: a client leaves a number by `wake_on`, which the session gives back when that
client should look again. `sha256` pins files.

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
