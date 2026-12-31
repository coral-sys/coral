# coral-witness-picture

## Role

One small run whose prompt has a picture, written out as data. It answers one question about the claim: can all that it assumes be true at once in a run that computes and reads a picture's rows? If not, the claim would
say nothing of a request with a picture. Every other example has text alone.

The run has one GPU, one host row and one request. Its prompt is three rows: two words that stand for the picture's rows 0 and 1, and a word of text.

| Record | Steps | What is computed |
|---|---|---|
| 0 | 0 | the load |
| 1 | 1 | the picture's own step: it takes the picture's two numbers in and computes its two rows, which stay on the GPU |
| 2 | 2, 3, 4 | each place of the picture reads its row, and then both places, the one after it too; the last word reads the whole prompt and gives the token. A copy brings it to the host, which reads it |

The token is 1. Without the picture's rows it would be 0.

## Entry points

- `together::lemma_picture_together`, the result. Of the trace `session::session` and the run `run::run`, with nothing taken as given: the trace can be this run; all ten assumptions hold (`assumptions` of
  `coral-witness-assumed`, which are the claim's `execution_assumptions` and `kernel_assumption`), and so do the conditions that they ask first (`conditions`), so none but `kept_slots_truthful` holds only because it asks nothing; no value faulted or missed; the bytes that the
  GPU read of the picture and the prompt are what the client sent (`ingress_ok`); the rule fits the graph (`graph_fits`), with a stage, a leaf and an edge for the picture; one record
  computes both places of the picture (`groups_in_one_invocation`); the request was computed after its whole input, each place with this request's own picture (`inputs_whole`); it reads nothing of another's (`reads_own`); its client's
  token is valid; and a path of reads leads from that token through the picture's later place to the picture (`steps::path_to_picture`).
- `together::control_cut_picture`: the same steps with the picture's two places in two records are refused.
- `data`, `run`, `session`: the deployment, the run and the trace. `seal`, `reach`: its plans are sealed. `order`, `rows`, `units`: the logs, the ten assumptions, and what each unit computed. `steps`, `picture`: the graph of
  steps, and the clauses that name a picture.

Two planted faults have to turn it red: `mut-picture-of-another` and `mut-picture-cut`. The other picture of the first is no value beside the request's: the run has one picture, and the plant changes the numbers that its
step took in, so that it holds one which this request did not send.

## Trust

No `assume`, no `admit`, no `external_body`. Nothing that ships depends on this crate, and no kernel, served path or trust assumption may cite it.

## Limits

It shows that the assumptions can hold together, not that they are true of a GPU.

- The trace is written by hand. No session is shown to reach it, and no server would open its plans: a session's form would add that the real checks accept a plan with a picture and that the engine's own calls lead to such a
  state. `release_claim` itself is not concluded.
- One picture of two rows. Nothing is shown of how a picture is cut into patches, nor of a picture in a kept beginning that is not computed again. There is one request, so what the claim says of two at once is about nobody.
- Not there: a copy to the host's memory and back (`kept_slots_truthful` asks nothing), a second GPU, draft tokens, a page table, a captured graph, an upload (what the client sent and the weights lie on the GPU from the start).
- No step takes its token on the GPU: the rule has no feed edge. So the clause of `graph_fits` about who may read the input leaf there (`leaf_read_with_output`) holds of itself, and this example does not exercise it.
- The operations run one after another, and any two of them are ordered, so no two overlap.
- The kernels, the operators and the number format are made up. Each operator is exact.
