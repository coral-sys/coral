# coral-tpu-program

## Role

This crate models a compiled array program, in the style of StableHLO, as a list of lines, and defines each line's value per element and chip. The same definitions are read over exact real numbers and for any way of rounding. Moves, whole numbers, comparisons, maximum, minimum, select, sort, and casts to a wider float are exact. Any other floating-point result depends only on the line, the place, and the operands, so chips with equal operands agree, except where the model leaves the result open, as for a take whose index is not a whole number. For each kind of line, a proved lemma opens its definition at one place. The crate also defines which exact bytes a list of lines is written as, and its running printer is proved to write just those bytes.

## Trust

Verus checks the crate, with no `assume`, `admit`, or `external_body`. Only the printer runs. It calls no compiler and no device, and no server uses it yet. That real chips agree and compute as defined, and that compilers read those bytes as modeled, are conditions of the model, not claims about hardware or compilers.

## Entry points

- `lines`: `ProgramText`, `ProgramValue`, `Line`: a program as data
- `number`: `ElementValue`, `Meaning`, `RealLaw`: one element, and what each operation makes of it
- `value`: `value`, `of_line`, `RunInputs`: what each value of a program is, from what a run is given
- `steps`: one lemma for each kind of line, such as `lemma_binary`, `lemma_dot` and `lemma_sort`
- `text`: `bytes_of`, the bytes of a list, and `well_made`, which lists have such bytes
- `text::print`: `print`, the running printer, and `are_known`, whether each external kernel of a program is on a given list
- `tests/written_out.rs`: every kind of line with its bytes, and lists that are refused
- `sums`, `laws`: lemmas on sums, and what follows from the laws on real functions
