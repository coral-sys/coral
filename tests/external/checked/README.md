# external-checked

## Role

A third party that checks a plan and uses the result in a proof of its own, by the public names of `coral_plan_verifier` alone. `accept` asks for the check; `keeps_the_model` proves from the result that the
rewrites of the plan keep the reference model's values.

Planted faults (`../planted-faults/PF-external-checked.*`): a client that builds a checked result by hand, which the compiler refuses for its private field; and one that uses a closed definition without its lemma, which Verus
does not prove. Each names in its file the rejection that counts; a time limit or a failed build is none. `tests/refused.rs`: a certificate that is not valid is refused by the rule `Admissible`, by its cause.

## Trust

None: test code outside the claim.

## Entry points

`src/lib.rs`.
