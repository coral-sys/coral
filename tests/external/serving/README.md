# External serving specification example

## Role

Independent Verus consumer and negative controls for `coral_spec::serving::response_semantics` (`Event`, `Response`, `Semantics`, `prefix`, `answered`, `ordered_tokens`, `allowed_by`, `answer_allowed`, `session_allowed`) and for `coral_spec::serving::by_model` (`admissible`, `rewritten`, `plain_splits`).

## Trust

None: test code outside the claim.

## Entry points

- `src/lib.rs`: crate root with the example and control modules.
- `src/tiny_model.rs`: deterministic two-output model with prompts `P` (`[0, 2]`) and `Q` (`[1, 0]`), distinct `Q`/`V`/`C` types, and proofs of what is allowed and what is rejected.
- `src/invisible_round.rs`: separate rule with an invisible first round `y[0]` and a visible output `y[1]` that depends on it.
- `src/seed_sensitive.rs`: seed-sensitive rule (`Some(0)` vs `None`), plus a proof that a greedy rule cannot expose a missing seed check while a seed-sensitive rule does.
- `src/negative_controls.rs`: machine-checked separation theorems for loss of `aux_inputs_fit`, seed pinning, whole-chunk identity, `ordered_tokens`, the outer stream guard, a fixed model, and the full-coverage premise (mirroring `core/theorems/src/serving/response/refused.rs`).
- `src/one_rewrite.rs`: one rewrite for a whole session. Two honest servers that round differently pass (`honest_servers_pass`); five lying ones are refused, L1 to L5: `control_way_changes_between_clients`, `control_way_of_another_model`, `control_way_changes_inside_an_answer`, `control_operator_that_accepts_everything`, `control_way_changes_with_time`. L1, L3, L4 and L5 have a green one beside them, where the weaker sentence accepts the same answers.
- `src/form_of_rewrite.rs`: L6, why the rewrites that count are of a known form. A wrong token passes over all exact ways by a chain of roundings, by two operators alone (`control_wrong_token_by_added_roundings`), and by further additions behind an honest sum (`control_wrong_token_by_further_additions`); over the known forms it is refused, and an honest split passes (`honest_split_passes`). L7: it passes by a part that another operator computes, one that the reader judges loosely, and is refused where a part has to be the model's own operator (`control_part_of_another_name`).

## Verification

Run through `tools/external_build.sh --verus serving`.

Planted fault (`../planted-faults/PF-external-serving.*`): the claim is said to allow an answer whose second token the model does not give. Verus refuses it, by the words that its file names.
