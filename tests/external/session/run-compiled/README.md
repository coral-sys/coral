# external-session-run-compiled

## Role

The session of `../run` on a device that runs compiled programs, in place of the small one: Coral's `CompiledDevice` over a driver whose programs are Rust functions (`src/lib.rs`). The model, the plans and the scheduler are those of `../run`. Only the launches differ: a program knows its own sizes, so a launch has pointers alone.

It is a crate of its own, since the compiled backend is not for release. What somebody outside can build with the released packages is `../run`.

`tests/compiled.rs` holds the tokens of two requests against the model's rule. A program that reads its neighbour's row gives other tokens, the weight is on the chip before the first launch, and a device of another target is refused.

Plain Rust, tested and not proved.

## Trust

None: test code outside the claim.

## Entry points

`opens`, `OneCompiled`, `DeclaredPrograms` and the programs `lookup` and `neighbours_lookup` (`src/lib.rs`).
