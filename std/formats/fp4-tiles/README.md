# coral-format-fp4-tiles

## Role
The form in which a GPU's kernel reads the FP4 weights of a model's experts, as data for a plan builder: codes in tiles and scales in blocks. The host lays them out while the weights are
loaded. The model says which weights are laid out and by which numbers (`std/models/deepseek4`, `cards::lines`); the application gives it this form.

Plain Rust, no proof: the operators that the two constants name are defined and proved in `std/ops/quant` (`humming`), and the plan verifier judges every plan that uses them.

## Trust
No trusted code.

## Entry points
`TILES`, `SCALES`

## Controls
`tests/plans/tests/host_made_units.rs`: a load plan's unit by this data is the host kernel's own contract. `tests/plans/tests/laid_experts.rs`: the law of the split takes the row that is written by it.
