# A check of a rewritten graph

## Role

Ask whether a graph may be rewritten, with the operators and the split laws of `coral-std` and the checker of `coral-sdk`. After a yes, the rewritten graph computes what the given graph computes. [llama](llama/README.md) gives it a real graph.

## Trust

The proof uses Coral's lemma that an accepted rewrite keeps the values of the graph. It adds no assumptions.

## Entry points

[check](src/lib.rs) is proved by Verus.
