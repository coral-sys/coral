# The store with its own units in a session

## Role

The model of `../../state/session` in a session of Coral's whose states lie in the store of `..`, which hands out its own units. The tests show what the session does with such a store: tokens, a
request that comes back, and what is refused at the start.

## Trust

None: test code outside the claim. Nothing here is proved.

## Entry points

`OwnUnits`, the model over that store, and `reference_cases`.
