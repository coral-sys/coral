# coral-tpu-program

## Role

This crate models a compiled array program, in the style of StableHLO, as a list of lines, and defines each line's value per element and chip. The same definitions are read over exact real numbers and for any way of rounding. Moves, whole numbers, comparisons, maximum, minimum, select, sort, and casts to a wider float are exact. Any other floating-point result depends only on the line, the place, and the operands, so chips with equal operands agree, except where the model leaves the result open, as for a take whose index is not a whole number. For each kind of line, a proved lemma opens its definition at one place. The crate also defines which exact bytes a list of lines is written as, and its running printer is proved to write just those bytes. It also writes single elements out as a table of operations at places that are linear forms of digits, and its running code computes what each move does to such a place, finds an equal entry, and is proved to answer right for every place at once. It walks over a program from an element back to what it is made of, and is proved to write entries that have the value of the program's elements in every run in which each word that the walk read, a number that the program takes from an array, is a whole number, in the range that the caller gave for it if there is one. The walk does not check those ranges. And it lists all that an entry of the table depends on.

## Trust

Verus checks the crate, with no `assume`, `admit`, or `external_body`. The printer and the code on places, entries and walks run. They call no compiler and no device, and no server uses them yet. That real chips agree and compute as defined, and that compilers read those bytes as modeled, are conditions of the model, not claims about hardware or compilers.

## Entry points

- `lines`: `ProgramText`, `ProgramValue`, `Line`: a program as data
- `number`: `ElementValue`, `Meaning`, `RealLaw`: one element, and what each operation makes of it
- `value`: `value`, `of_line`, `RunInputs`: what each value of a program is, from what a run is given
- `steps`: one lemma for each kind of line, such as `lemma_binary`, `lemma_dot` and `lemma_sort`
- `text`: `bytes_of`, the bytes of a list, and `well_made`, which lists have such bytes
- `text::print`: `print`, the running printer, and `are_known`, whether each external kernel of a program is on a given list
- `tests/written_out.rs`: every kind of line with its bytes, and lists that are refused
- `places`: `IndexForm`, a place as a linear form, with `bounds`, `same` and `divided`; `places::operators`, what each operator that moves elements does to an index
- `written`: `TableEntry`, `EntryOp`, `worth`: elements written out as a table, and the value of an entry in a run
- `table`, `kept`: that an entry keeps its value in a longer table, and `kept`, which writes an entry down once
- `number_laws`: what each operation gives for each kind of operand
- `walk`: `stands_for`, that an entry has the value of an element of the program; `step_back`, one step through a line that moves elements; `keep`, `opened`, the other parts of a walk
- `order`: `is_ordered`, whether every line of a program reads earlier values alone
- `known_numbers`: `WalkEnds`, where a walk ends and what is known of the whole numbers there
- `written_out`, `place_words`: `write_out`, the walk over a program, and its steps through a take
- `met`: what a walk has written already, so that it goes back from each element once; `truths`: which entries are surely truth values
- `written_elements`: what a walk gives, for a proof that uses it, such as `lemma_element`
- `leaves`: `leaves_of`, all that an entry depends on, and that two runs which agree there agree in the element
- `tests/walked.rs`, `tests/walked_out.rs`: steps back, lists of leaves and a whole walk, on small programs
- `sums`, `laws`: lemmas on sums, and what follows from the laws on real functions
