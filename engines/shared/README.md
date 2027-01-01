# Roots that several models share

The checked session roots that at least two models use, one crate a card: `h100/` (`coral-shared-h100`), `mi210/` (`coral-shared-mi210`), and of the TPU one for each kind of chip, `tpu/` (`coral-shared-tpu`, v5e) and `tpu-v6e/` (`coral-shared-tpu-v6e`).
What a root is: `mi210/README.md`.

Nothing for one model stands here: that goes to `engines/<model>/`. Nothing plain stands here either: every crate in this folder is
checked by Verus and asks for `check-api-safety` (`tools/hygiene.py`, api-safety, refuses one that does not).
