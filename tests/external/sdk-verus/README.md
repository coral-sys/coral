# Verus SDK consumer

## Role

Prove that looking up a graph input returns a port reading the same value, even with repeated inputs.

## Trust

The proof uses Coral's lemma about looking an input up. It adds no assumptions.

## Entry points

[lookup_preserves_input](src/lib.rs) uses the SDK's `spec` and `proof` modules.
