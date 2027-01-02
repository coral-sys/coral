# coral-tpu-validate

## Role

This crate is for checking a compiled TPU program against definitions of its operators. The program that the chips run and the definitions, each written for one request, are lists of lines in one language ([coral-tpu-program](../program/README.md)). A tag says of a value of the chips' program which element of which definition each of its elements is, for which request, and under which condition. The crate defines what it means that a tag holds in every run, and has a check whose yes is proved to mean that every tag holds.

The check walks over the values in order, and has a rule for some kinds of line:

- a line that only moves elements (a barrier, a transpose, a broadcast, a slice) has the element of its operand. Moves in the definition are looked through, a reshape and a concatenation among them;
- a line that works element by element has the definition's element, if each operand has;
- the chips' sum of shares has the element whose shares they are, and a move of a share is a share;
- a constant 0 on each chip is a share of a constant 0.

It takes the tags that its caller answers for, those of the program's arguments and of values marked as given. It refuses every other tag: of a product, a reduction, a reshape, a take, a put, a sort, and of a line that makes a whole number or a truth of a float. So it says nothing yet of a program that multiplies matrices. It names no operator and no model.

It is a foundation: no server uses it, and Coral does not serve on TPUs.

## Trust

Verus checks the crate, with no `assume`, `admit`, or `external_body`, and the crate adds no assumption of its own. What a theorem needs of a run, such as that whole numbers are in range, stands in it as a condition. Three things are outside of it: that a definition computes the operator that it is written for; that the chips and their compiler do what the language says; and, for statements on exact numbers, how far rounding carries a result.

## What is proved

- `check::check`: if it says yes, every tag holds in every run that rounds nothing and in which what is given is what its tag says (`all_stand`). One condition is on sorts (`sorts_fairly`): a sort of the run puts each place once, from the largest key on where the keys can be compared, and of equal whole numbers the one that stood first comes first. Equal floats may come in any order. And what each line with a tag reads for a request is that request's own or belongs to all (`all_keep`).
- `every_run::steady_values`: a value that only moves elements, or is made of whole numbers and comparisons of such values, is the same in a run that rounds and in the same run without rounding.

## Entry points

- `tags`: `Tag`, `TagGuard`, and what a tag says: `holds_in`, `tag_stands`
- `own_tags`: `Tags`, the tags of one launch in a program of many
- `linear`: `PointMap`, a place as a linear map of another
- `every_run`: `text_facts`, what is asked of a program once: that it is in order, and which of its values are the same in every run
- `check`: `check`, `all_stand`
- `tests/given_alone.rs`, `tests/rules.rs`: what is taken, and what is refused
