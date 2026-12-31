# coral-tester-facts

## Role

A plan's integer facts decided on real memory, for the kernel check of `graph_order`, the oracle and the plan tests. `int_facts::ints_ok` checks a unit's integer facts (`AllHold`, `Distinct`, `Apart`) against the bytes of a device's memory, walking only the points of each fact's box whose guards can hold (`guarded`, with `narrow` cutting each coordinate to the interval its guards allow); a fact whose points are listed is refused by name (`ints_refusal`) over `box_points::MAX_POINTS` (2^22) of them, and one that is only walked over `box_points::MAX_WALKED` (2^25).

## Trust

Verified plain code over coral-plan-verifier's data and coral-spec's semantics; no trusted code. What `ints_ok` accepts holds in the core's `holds`; `known_bytes` carries that to any memory that agrees on the bytes read. Serving never links this crate: the engine checks its staged facts itself (coral-runtime-execution `staged_facts`).

## Entry points

- `int_facts::{ints_ok, guards_at}`
- `box_points::{MAX_POINTS, MAX_WALKED}`, `ints_refusal::{IntsRefusal, IntsCause}`
