# external-optimizer

## Role

An optimization written outside Coral, in ordinary Rust, that Coral checks. You can write one of your own in the same way: nobody has to trust or verify your code.

```text
let proposal = propose(&graph, &policy, 4)?;      // plain Rust, may be wrong
let optimized = adopt(graph, policy, proposal)?;  // verified: refused, or right
```

`propose` reads a graph and splits its matrix products in parts. For each product it computes which axis leaves the longest part the least work (the rows of the weight, or the numbers summed over), where to cut, and the
operators that slice, compute and combine. Parts are uneven when the units do not divide. A product with too few units on both axes stays whole. A graph with nothing to split gives a proposal that changes nothing, and no
error.

A `Proposal` holds rows to add and a rewrite for each node. It holds no graph, so an optimizer cannot answer for another graph than the caller's.

**Proved by Verus**, in the `ensures` of `adopt`, for any proposal whoever made it, whenever the answer is `Ok`:

- `rewrites_keep_reference`: the rewritten graph keeps the values of the graph with the added rows, in exact arithmetic;
- `same_model`: that graph is the caller's model. Its nodes, stages, outputs, lengths and history are the same, and each operator of the caller's table has the same kind and meaning;
- `same_reference_runs`: it has the caller's reference runs, however the choices that the model leaves open are settled. So the first point speaks of the caller's graph;
- the caller's rows stand first in the tables of operators and kinds, and the proposal's behind them.

`adopt` has no `requires`. It refuses a caller's graph with a node whose operator is not in the caller's own table, since a proposal could give such a node a meaning.

**Tested**, not proved (`tests/shapes.rs`): that `propose` finds splits, and good ones. 300 generated shapes, each accepted by `adopt`, with the parts that came out held against a search for the best split; two products
that are best split along different axes; one that is split beside one that is too small. A gap and an overlap of one unit are refused, by the structure in `adopt` and by the law when it is asked alone. A well-formed split
with exchanged slices is refused by its law.

Nothing is simulated. Not shown: rounding, a plan, a kernel, a run, or that a split is faster. The caller has to know what an operator means, and that the graph is the model.

Planted faults (`../planted-faults/PF-external-optimizer.*`): `adopt` without the check, `adopt` that asks for the structure alone, and `adopt` that does not look into the caller's table. Verus has to refuse each.

## Trust

None: test code outside the claim. `src/optimizer.rs` is outside the proofs, and no proof assumes anything of it.

## Entry points

`propose` (`src/optimizer.rs`), `adopt` (`src/lib.rs`), `same_model` and `same_reference_runs` (`src/same_model.rs`).
