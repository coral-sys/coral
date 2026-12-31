# coral-witness-offload

## Role
One run, written by hand, in which a page of a card goes to host memory and comes back while steps run beside the two copies. Verus proves that all ten assumptions that the claim makes of a run hold of it together, with the conditions that they ask first (`together::lemma_one_page_out_and_back`). So these assumptions do not exclude each other where a page is moved away and brought back.

One card, one host, two queues on the card, four buffers of one byte: page A, page B, the steps' output, and a slot on the host. Record `k` runs plan `k`, which is one call.

| Record | Queue | Call | It waits |
|---|---|---|---|
| 0 | steps | a kernel reads the output, writes page A: 7 | |
| 1 | copies | page A goes to the slot | on the card, for 0 |
| 2 | steps | a kernel reads page A, writes the output | |
| 3 | copies | the slot goes to page B | its call held the end of 1 |
| 4 | steps | a kernel reads page B, writes the output | on the card, for 3 |
| 5 | copies | page B goes to the same slot | its call held the end of 3 |

Page B holds 0 until record 3, so a copy back that did nothing would show.

## What holds, and not for nothing
- `kept_slots_truthful` speaks of record 3: it sends back the slot that record 1 filled (`kept_upload`, `kept_from`), and record 5 fills the slot again.
- `unordered_ops_apart_before` compares four pairs of calls that nothing orders: (1, 2), (2, 3), (2, 5) and (4, 5). In each a copy may run beside a step.
- `engine_duties` holds, with both queues in use (`at_most_two_streams`), waits on the card, and calls that held an end.
- Every contract is declared (`contracts_declared`), so the claim asks its assumptions of this deployment.
- Record 4 reads page B, and finds there the 7 that record 0 had left in page A.

## What it does not cover
- *A session.* No server opened these plans, and no invariant of a session is shown of this state. A real log also holds what the runner writes; this one was written by hand.
- *The graph and the rules.* The deployment has no reference graph and no decode rule, so what the claim asks of those (`graph_fits`, with `leaf_read_with_output` for a step that takes its token on the card) is not asked here.
- *Values of the graph.* The contracts have no items, so `device_ok` asks only that each call kept to its bytes. That a page came back is said of its byte, and of no value of a model.
- *More than one piece.* Each copy is one byte of one page. Nothing is shown of a copy of several pieces, or of several copies in one call of the driver.
- *Work of the host's own.* No row of the host has an entry, so `host_thread_logged` and `host_memory_truthful` hold for nothing here. The other witnesses have such work.
- Two cards, collectives, captured graphs, page tables, integer facts, pictures, and a page that is given to another request.

The four places are read at fixed addresses, and the trace lists the calls one after another. That two of them may overlap is said by the order alone (`order::lemma_hb_iff_ends_before`).

## Two planted faults
| Fault | What refuses it |
|---|---|
| Record 2 reads page B, which the copy back writes beside it | `unordered_ops_apart_before`, a condition of the assumptions: `rows::lemma_apart` |
| Record 3 is handed over without the end of record 1 | `kept_uploads_ok`, a duty of the engine: `kept::lemma_kept_from` |

## Trust
Proofs only, with nothing assumed: no `admit`, no `assume`, no `external_body`. A plain build is empty, and nothing that ships depends on this crate.

## Entry points
- `together::lemma_one_page_out_and_back`: the statement. The ten assumptions and their conditions are those of `coral-witness-assumed` (`tests/witness/assumed`), which proves that they are the claim's own
- `deploy`, `run`: the plans, and the run as data; `order`: what is ordered in it
- `sealed`, `kept`, `rules`: the duties; `rows`: the ten assumptions, one after another

`core/theorems/src/execution/run/past_run/kept_slot.rs` has an example beside the trusted row: copies on one queue with nothing beside them, used to show what the row refuses.
