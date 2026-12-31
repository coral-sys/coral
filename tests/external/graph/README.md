# external-graph

## Role

A third party's check of a rewritten graph against its reference graph, with Coral's operators and laws and with no plan. It proves that an accepted rewrite computes what the reference graph computes.
No crate of `plan/`, no runtime, server or vendor crate is among what it builds on (`tools/lint_tests/test_external_verus.py` asks it).

The tests hold a product of two matrices whose weight is split in two halves. The true split is accepted. The false one gives each half the other half's part of the weight: it is as well
formed as the true one, and only the law refuses it.

## Trust

None: test code outside the claim.

## Entry points

`check`, over `Operators` and `Laws`.
