# coral-tpu-program

## Role

This crate models a compiled array program, in the style of StableHLO, as a list of lines, and defines each line's value per element and chip. The same definitions are read over exact real numbers and for any way of rounding. Moves, whole numbers, comparisons, maximum, minimum, select, sort, and casts to a wider float are exact. Any other floating-point result depends only on the line, the place, and the operands, so chips with equal operands agree, except where the model leaves the result open, as for a take whose index is not a whole number. For each kind of line, a proved lemma opens its definition at one place.

## Trust

The crate holds definitions and proofs only, with no `assume`, `admit`, or `external_body`. Nothing in it runs or calls a compiler or a device, and no server uses it yet. That real chips agree and compute as defined is a condition of the model, not a claim about hardware or compilers.

## Entry points

- `lines`: `ProgramText`, `ProgramValue`, `Line`: a program as data
- `number`: `ElementValue`, `Meaning`, `RealLaw`: one element, and what each operation makes of it
- `value`: `value`, `of_line`, `RunInputs`: what each value of a program is, from what a run is given
- `steps`: one lemma for each kind of line, such as `lemma_binary`, `lemma_dot` and `lemma_sort`
- `sums`, `laws`: lemmas on sums, and what follows from the laws on real functions
