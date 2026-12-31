# external-state

**This state runs in a verified runner of this crate, `Rings`. It does not run in a session of Coral's.** Its driver implements `StoreDriver`, the running side of a store. A session also asks for
`RequestStore` (rows made from a batch), `StorePlaced` (where the plans have the store) and `StoreServed` (the proof that joins the two), and this example has none of them. One reason: `RequestStore::actions`
is told a request's last step alone, and this store reads an older step too. `src/limit.rs` proves that much and no more: `src/older.rs` has another way for a store to learn of older steps,
which no store here uses.

## Role

A kind of state that Coral does not have, written as a third party would: each request keeps a ring of its last four values. The step at place `t` writes one cell, `t mod 4`, and reads two, the values
of the steps at `t - 1` and `t - 3`. So a cell is read while its neighbours are written over, and a stale read is a real danger. A recurrent state is replaced whole at each step, and a request never
writes over its own pages.

| File | What it holds |
|---|---|
| `src/store.rs` | `RingStore`, the driver. A row names by number the steps that it reads, and the store says by name why it does not take one (`RingRefusal`) |
| `src/rings.rs` | `Rings`, the verified runner: Coral's list of stores (`StoreDrivers`), Coral's history of cells, and a memory of plain numbers |
| `src/older.rs` | how a store in a session could show that an older step is the request's own, by links in its history. The runner does not use it |
| `session/` | the same reads, one and three steps back, **in a session of Coral's**, by another state: the last three values, written whole at each step. Two crates and a reference in Python, with a README |
| `plan/` | a crate of its own: the plan verifier has no key for a value read exactly two or three steps back |
| `src/limit.rs` | what `RequestStore::actions` is given of a request's older steps, as a lemma |

## Proved

By Verus, for every order of steps and any number of requests:

- `RingStore` keeps what `StoreDriver` promises, whose clauses are Coral's and not this crate's. `submit` has to show `forgets_and_links` of each row that `takes` lets in: what the row reads is there, and
  it writes over nothing but what the store has forgotten. `lists` names both steps that are read and the one that is written, and nothing is left to the caller, so a driver
  whose `takes` lets in a stale or an empty read cannot be proved. `StoreDriver` alone stops neither a row without its write, which is this store's own rule, nor `lists` that lie.
- `Rings::step`: the two values that a step reads are those that the last step and the one three back **of the same request** wrote (`is_value_of`): a `Request` gets its steps from `Rings::step` alone, and belongs to the runner that made it.
  Nothing stops a caller who gives it to another runner; the values are then those of the steps with its numbers there. It comes from Coral's `StoreDrivers::lemma_found`: every record found what it read, as its last writer left it. The memory is read at the unit and cells of the row itself, those that `lists` names.
- `RingStore::why`: the named refusal is there exactly when `takes` says no. `lemma_refusal`: a stale read is one whose cell holds another step than the row names.
- `lemma_older_is_own`, `lemma_three_back`: from what a session shows of a store's history and of the batches that ran, the older steps that a row names by links are those of its own chain. `lemma_link_in_no_store`: a link is no cell of a store that a plan speaks of. That a store can keep such links behind `StoreDriver` and `RequestStore` is not shown.
- `lemma_last_says_nothing_of_older`: whatever step stands three places back in a batched request's chain, both facts that `RequestStore::actions` is given of the row, that it is well formed and that `whose` is right for it, hold as before.

`enter`, `leave`, `step`, `why`, `submit` and `finished` have a `requires` (`ready`; `submit` also that the store takes the rows, `finished` that its number does not fall). The tests are plain Rust and call them in that way; nobody proves it of them. Planted faults (`../planted-faults/PF-external-state.*`): `takes` no longer compares the older step with its cell; the runner takes the older value from the cell that the step itself writes. Verus refuses each, by the words that its file names.

## Tested

| File | What it shows |
|---|---|
| `tests/steps.rs` | two requests at once, one record a step, over three rounds of the ring and more; a third request in the place of an ended one. Each value is compared with a plain list of all that the request ever wrote, and two runs with the numbers of a Python program. A copy of a request that fell behind is refused |
| `tests/refused.rs` | a stale read and a missing write, each one change away from a row that is taken. The missing write is shown twice: the row that writes nothing is refused, and where a record left the write out without a word, the step that reads it is, as `Empty` in the first round and `Stale` in the second. The place of an ended request is refused until `finished` has passed its last record |

## Simulated

The memory is a `Vec` and a step's work is one sum in Rust. There is no device, no kernel, no plan and no graph.

## What it does not show

- A record with several requests: a record here runs one step of one request. Two requests are at once in that both hold a place and take turns.
- The runner has one record at a time: it ends each one before it gives the next. That a unit waits for its last record (`StillRunning`), only the tests of the store alone show.

## Trust

None: test code outside the claim.

## Entry points

`RingStore` and `RingStore::why` in `src/store.rs`; `Rings::new`, `enter`, `step` and `leave` in `src/rings.rs`.
