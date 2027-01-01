# coral-backend-compiled-skeleton

## Role
The session over a device that runs compiled programs. `std/backends/compiled-model` says what such a device is and what its calls are to the claim; here it meets the session, which is unchanged.
Proofs alone: no server calls anything here. The proof crate `tests/witness/tpu-root` uses it, which no server links.

## Trust
Nothing here is trusted, and there is no `assume`. What the theorem of `claim` asks, and who has to give it:

| Asked | Who gives it |
| --- | --- |
| `TellsItsStory::lemma_told`: the device's story is right by its driver's calls, also of a device that has ended | the device. `CompiledDevice` of `coral-backend-compiled` does (`coral-backend-compiled-records` has the trait, since that crate may not reach this one). |
| `on_one_device` | the start of the target; shown for both targets in `tests/witness/tpu-root/src/story.rs`. |
| `programs_believed` | trusted: `xla-program-contract`, `xla-program-kinds`, and of `kernel-contracts` that whole numbers are copied exactly |
| `copies_checked`: no program copies floats, and each copy's bytes are named by its event | the start of the target, by two checks of the data in `coral-backend-compiled-fit`: `check_plans` for the whole numbers and `check_copies_named` for the bytes. `named::lemma_copies_checked` puts them together. |
| `ends_were_told` | trusted: `observe-done` |
| `reads_were_of_slots`: a host read gives what was last put into its slot | trusted: `record-op`, as a formula about the logs and what the driver told. The session does not carry it: the note of a read has the range and the bytes, and not which read-back filled the slot. |
| `none_sent_back`: no plan sends a page back from the host | the start of the target, by `check_none_sent_back` of `coral-backend-compiled-fit`. |

The conclusion has no condition left about the run: the device's story can be written down, and all ten assumptions hold of the run that it writes, it was safe, and the graph explains it. What the
programs computed on the way to their outputs is observed by nobody, so this is said for every choice of these inner values that is the host's own where the host computes.
None of the ten assumptions reads an inner value. For values that no program made, what the graph explains says little.

## Entry points
- `top::eager_session_serves`: the session over such a device serves the release claim, "if the assumptions about devices hold".
- `claim::story_is_a_run`, `claim::theorem_story_is_a_run`: the device's own story can be written down as a run, and all ten assumptions hold of it, whatever inner values the programs are given (`written_as`).
- `own_values`: the run of the session's records over a device trace, with inner values that the caller chooses.
- `rows`: the three assumptions about the host, of that run. `kernels`: the one about kernels. `replayed`: an invocation's own memories have the bytes that its ops saw.
- `copies`: the device's own calls that are no program are copies of the plan's.
- `lone`: an occurrence in a log is one launch.
- `made`, `sorted`: the history made of a story and the hosts' logs, in the order of the entries' numbers.
- `uploads`, `reads`, `host_work`, `one_device`: the four facts that the theorem of `compiled-model` asks of the engine and of the plans.
