# coral-skeleton

## Role

The skeleton's test plugins: `chain::OneByOne`, a step rule written as an outside author writes one, with every obligation of `StepRule` proved. The crate shows that the plugin premises hold together on a run that delivered something, and instantiates `theorem_e2e`.

## Trust

Test code only; nothing that ships may use these stand-ins, and no premise row is closed by them.

## Entry points

- `chain::OneByOne`
- `lemma_plugin_premises_hold_together`
