# external-state-three

## Role

The operator of a step that reads its own values of one step and of `d` steps before (`Advance`), and the library that lists it. The state is the last `d` values; a step reads it as the step before left
it. `lemma_last_values` proves that the state holds, after every step, the values that the plain recurrence `y(t) = x(t) + near y(t - 1) + far y(t - d)` gives.

## Trust

None: test code outside the claim.

## Entry points

`src/advance.rs` (`Advance`, `lemma_last_values`), `src/lib.rs` (`Library`, `is_served`).
