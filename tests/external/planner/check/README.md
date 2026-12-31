# external-planner-check

## Role

The client of `../README.md`: it takes the plan of any planner, asks Coral's plan verifier, and states what a yes gives. The planner beside it is used by its tests alone, so the proof stands on
proved crates only.

Planted fault (`../../planted-faults/PF-external-planner-check.mut-refusal-taken-for-a-yes.toml`): the client answers yes where the verifier refused. Verus does not prove its `ensures` then.

## Trust

None: test code outside the claim.

## Entry points

`check`, over any library of operators, formats and step rules; `Library`, the one of the tests.
