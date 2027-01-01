# coral-witness-one-layer

## Role

Can a kernel's contract be met at all? This crate answers it with a proof for the contracts of the plans that the builder makes for a dense model: from every memory in which the kernel's facts
hold there is a result that is right and stores numbers. If there were none, `device_ok` would be false of every run that has the kernel, and the claim would say nothing there.

The result is written down, not computed: 0 where an operator rounds, the exact value where it copies, and a word that the settings allow from the sampler.

## Entry points

- `check::check_contract`, the checked function over a contract's data. A yes is `check::can_be_met`. A no says only that the crate does not know the form.
- `met::lemma_written_down` and `met::lemma_met`: for right values of the operators there is a result, and it meets its contract from every memory with the same bytes on the contract's
  devices, stays inside the contract's bytes and stores numbers.
- `operators::HasResult`: each of fourteen operators accepts some result on all inputs of its lengths. A further one needs that proof, whether its words fit the lengths (`lengths::Fits`), and one line in `steps::HoldsFamilies`.
- `steps::check_feed`: the fifteenth, the token that a step takes from the host or from the step before. It has a value on every input: a word of the vocabulary. Its second input may have no member.
- `steps::check_concat`: the sixteenth, joined rows (`joined_rows`). A joined row has the numbers of all its inputs, and so is known where these are zeros that an operator before it left, or those and the
  numbers of one port. Rows of two ports are not known.
- `starts::lemma_starts_right`: a unit that the plan's own check passed starts as such a result needs.
- `session::check_deployment`: whether each session of an accepted deployment has a run that covers its values, in which each kernel met its contract at every call. A yes is a proof about every
  session that nothing stopped, until a page comes back to it from the host's memory, and says of which (`Shown`): of those that have told any tokens, or of those that have read nothing back yet.
  `session::check_session` asks it of a session that runs.
- `reads::check_reads`, `told::lemma_words_can`: each host read of a plan is of a sampler's words, by the three units before it, and results are written down for whatever tokens the host read.
- `named_items`: one deployment of one unit whose operand takes values of other items of its call. `lemma_items_named_well`: it has the core's `operands_within`. `lemma_takes_the_item_before`: a call of it can
  happen in which item 1 takes the value of item 0. Without the bound that its contract asks, it is refused (`lemma_control_nothing_asked`). It says nothing of the other checks of a deployment.
- `copied_out::check_copied_out`: a page's copy to the host has a result, byte for byte, whatever the page holds. `block_copy::lemma_block_good` is the one lemma behind it and behind the copy of a step's words.

Two tests of `coral-test-plans` ask `check_contract`: `tests/plans/tests/tiny/one_layer_met.rs` of every contract that a device runs in the plans with one layer, and
`tests/plans/tests/contracts_met.rs` of those of each served target, where it counts the answers. A third, `tests/plans/tests/tiny/one_layer_session.rs`, asks `check_session` of a session that
has handed a prompt over. `tests/plans/tests/served_session.rs` asks `check_deployment` of the served plans of Llama on one card. The yes of one that keeps pages in the host's memory is of its sessions until a page comes back.

Nineteen planted faults have to turn it red: `mut-half-a-window-asked`, `mut-session-hands-ports-on`, `mut-joined-of-two-ports`, `mut-rows-by-a-fraction`, `mut-feed-of-many-steps`, `mut-going-on-exact`, `mut-going-on-empty`, `mut-going-on-other-length`, `mut-going-on-from-itself`, `mut-attention-over-no-row`, `mut-unit-reads-a-host`, `mut-word-past-its-bound`, `mut-last-event-promises`, `mut-words-of-the-next-row`,
`mut-settings-not-asked`, `mut-other-logits`, `mut-logits-facts-unasked`, `mut-two-host-reads` and `mut-copy-lands-elsewhere`.

## Trust

No `assume`, no `admit`, no `external_body`. Nothing that ships depends on this crate, and no kernel, served path or trust assumption may cite it.

## Limits

- It shows that a contract can be met, not that a GPU's kernel meets it. A result of zeros passes: the claim promises no nearness for an operator that rounds.
- **An operand that goes on** (`Extended`: the members of a port, then values that the same launch made for this item and items before it) is known where the operator rounds, as an attention does. What is written down is zeros, which it accepts whatever numbers it takes, so no item's value hangs on another's. That the operand's count is a number is a condition of a start here (`others_defined`), which the plan verifier shows; the walk over a deployment's units takes no unit with such an operand.
- It knows sixteen operators, five formats, several operators in one contract, several events of which the last writes all outputs, and one kind of promised fact: a bound of a word that an operator chose.
  Of any other form it says nothing, so nothing of a kernel whose other facts contradict each other.
- A contract that computes may hand a port on, in the port's format. Then it stores numbers where the port has them, and not whatever the memory holds. The walk over a deployment's units takes no such unit.
- **A row that reads through a window** reads one position at least where the contract's facts say so in each of two cases: the window starts at the request's first position, or behind it (`never_empty::check_never_empty`).
- A promise about rows without a request, as a head gives of its words, is known where the contract has one output. A head that hands arrays on beside its words has more, so its promise is not known here.
- The walk over a deployment's units knows a unit of several events where the last has one launch and promises no integer fact.
- Results for told tokens are made from the tokens: logits of 1 at the token and 0 elsewhere. They say nothing of the logits that a GPU computed.
- It writes down no places of a session (where a buffer lies, what a record names), so it has no plain test that holds such places against a session. Its tests stand in `coral-test-plans`.
- That what a session has read are tokens, or that it has read nothing, is not asked of the session: a caller has to know it (`session::told_so`).
