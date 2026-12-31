# external-plugin

## Role

The external plugin of tests/external (see its README.md), proved against Coral's public names only: `EchoRule` and `OneAnswer`, two step rules (`OneAnswer` names the graph by the words of Coral's token rule, so it runs in a session: `../output-rule`); `LeakyRelu`, an operator; and `Half`,
the 16-bit IEEE 754 float as a number format.

## Planted faults

`../mutants.toml` and `../planted-faults/` hold them:

- `mut-op-other-length`, `mut-format-all-finite`, `mut-rule-claims-unsettled`: one false step in each of the three plugins;
- `mut-rule-sends-another-word`: `OneAnswer` sends another word than the request's output; `../output-rule` shows what a client sees where nothing refuses that;
- `mut-outside-op-false-ensures`: the operator's `check` accepts words that its `wf` refuses. A list calls `check` through a type parameter;
- `M-outside-op-verus-skips`: an operator that Verus skips. Verus says 0 errors and proves `believed`, which returns false when it is run. Both tools refuse
  the operator by name;
- the other `M-outside-*`: each proves something false or hides code, and Verus has no word against it. A rule refuses each by its name. A crate from elsewhere is planted in lint's own tests: there is none to fetch.

## Trust

None: test code outside the claim.

## Entry points

`src/rule.rs`, `src/one_answer.rs`, `src/leaky_relu.rs`, `src/half.rs`.
