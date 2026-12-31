# Roots that several models share

The checked session roots that at least two models use, one crate a card: `h100/` (`coral-shared-h100`) and `mi210/` (`coral-shared-mi210`).
What a root is: `mi210/README.md`.

Nothing for one model stands here: that goes to `engines/<model>/`. Nothing plain stands here either: every crate in this folder is
checked by Verus and asks for `check-api-safety` (`tools/hygiene.py`, api-safety, refuses one that does not).
