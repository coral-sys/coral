# coral-plan-program-head

## Role
A compiled program is named by the SHA-256 of its text, and the text's first lines say what the program takes and gives: each array's format, lengths, place on the chips and pointer slot, which argument is taken for good, and which result comes back in place. This crate holds those lines as a function of the program's data (`ProgramWire`), and the checked code that writes them and compares them. Nothing else stands here.

## Trust
No `assume`, no trusted item. `coral-plan-ir` (`program_types`) tells Verus the fields of the data.

## Entry points
- `with_head`: puts the lines for a program's chips, arguments and results before the rest of its text. `text_says` holds of what it returns.
- `check_head`: writes the lines from the data and compares them with the text's first bytes. If it says yes, `text_says` holds.
- `text_says`: the first lines of a text say what the data say, all but the digest that the data name.
- `theorem_one_text_one_data`: two data that one text says are the same, but for that digest. `lemma_said_the_same` says field by field what that is.

`tests/head.rs` changes one field of the data at a time and asks that each change is seen.
