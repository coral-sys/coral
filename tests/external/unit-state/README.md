# external-unit-state

## Role

A store of recurrent states from outside Coral, and the page for whoever writes one. Coral's own store lets the session's request slots hand out its units. This one hands them out itself: a request has one
unit of one cell from the time it enters until it has left and its last record has ended, and each step is written over the one before.

| File | What it holds |
|---|---|
| `src/store.rs` | `UnitStore`: `StoreDriver` and `RequestStore` |
| `src/kind.rs` | `KeptUnits`, the kind: where the plans have the store |
| `src/given.rs` | `StoreServed`: each state that a plan reads is the request's own |
| `tests/store.rs` | the store by hand, without a session |
| `run/` | the store in a session, against known tokens |

## How to write one

Begin with the comment at the top of `store_served.rs` in `coral-runtime-table-checks`: it says what the engine shows of a store and what the author has to prove. All traits below but `StoreSpec` (`coral-plan-dataflow`) are of that package. Then, in this order:

1. **The driver, `StoreDriver`.** `takes` says which records may go, and `submit` takes them. What `takes` accepted it still accepts after an end (`complete_records_below`), since a record may be made ready before a wait and go after it. A store that empties a unit at an end has to say in `takes` that nobody who left may use it. The hard proof is `forgets_and_links` in `submit`: what the record reads is there, and it writes over nothing that somebody still needs.
   Say what a record does with `entry_of`, and `lemma_entry_links` proves the most of it.
2. **The requests, `RequestStore`.** `enter`, `leave`, and `actions`, which makes the store's rows for a batch. It answers only with rows that the store takes. `names` ties the rows to the batch. Refuse what the store cannot serve: a row that runs nothing, a request twice in a
   record, a state on the way (`way`). A row without a step before it begins its unit anew. The items about request slots and about states that are brought back are not for such a store: answer `false`, `None` and `Never`.
3. **One fact about the store, `says_states`**: what it lists of a record is what its words say of each batched request (`says_batch`). All that follows rests on it.
4. **The kind, `StoreSpec`, `StoreSourced` and `StorePlaced`.** Where the plans have your store just where they have Coral's recurrent states, hand each question to `KeptStates`, as `src/kind.rs` does.
5. **`StoreServed`.** Two public lemmas do the work, `lemma_states_given` and `lemma_states_left_before`. They ask `says_states` and `places_of_states`, and the second holds at once for a kind that hands its questions on.
6. **The library.** List the kind behind the session's own three, in the place of `KeptStates` (`run/src/lib.rs`).

## What a session with such a store does not do

Each is refused by name, the first and the last as the session starts, the prefix cache when it is turned on:

- more than one batch in flight, which has not been run over such a store yet;
- the prefix cache, since a hit gives a request steps that the store never saw;
- where requests may be preempted, a store without one place more than there are live requests: the new run gets its place before the old one gives its own back.

**Coral does not refuse a store that gives a unit on too early**, before the last record of the request that left has ended. No proof rests on it, since records run in one order. Test it, as `tests/store.rs` does.

Two limits come from what the session is told of the units (`store_owned`): a unit has one cell, and a store whose plans keep more than one state for each request starts but serves no batch.

## Trust

None: test code outside the claim. `run/` is tested and not proved. It needs a checkout, since Coral's simulated device is not a published package.

## Entry points

`KeptUnits` in `src/kind.rs`, which a library lists; `UnitStore::new` in `src/store.rs`.
