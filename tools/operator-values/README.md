# coral-operator-values

## Role

What an operator's formula gives in 64-bit floats, written once. `value(id, words, inputs)` is the result of a node of a graph; `math` has the functions that it calls, and those that a judge needs
beside a result (`attended`: the rows that attention reads, and the share that each head gives to each). Today it has every operator of DeepSeek-V4's graph, those that it shares with a dense model
in the forms that this graph uses. `None` stands for an operator or a form that it does not have.

An input is a list of rows: one for a value of the same step or a weight; one a step, or one a closed block, oldest first, for a kept value.

**Who uses it**: the walk of the model's graph (`tests/plans/tests/deepseek4/walk.rs`), the simulated CPU's kernels (`tests/cpu-kernels`), and the oracle that judges a card's kernels
(`tools/coral-oracle`). It depends on nothing, and no crate of a server uses it.

## Trust

**One function stands on both sides of some tests**, so these alone would not see a mistake in it. What holds it is the walk against what the authors' own code gave
(`tests/plans/tests/deepseek4/{published,card,index}.rs`): every value inside the model at a prompt's last token, to 1e-9. That test program runs whenever this crate changes
(`config/consumers/42-plan-tests.toml`). A judge that takes a value from here takes how far a right kernel may lie from it, and the inputs that show a fault, from somewhere else.

## Entry points

- `value`: the result of an operator by its id and words.
- `attended`: attention's rows and shares.
- `by_the_authors`: what the experts give by the authors' rounding, which is not the operator's.
- `math`: one function an operator, or a step of one.
