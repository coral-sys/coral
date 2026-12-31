# external-claim

## Role

A third party's proof about the words of Coral's claim. It uses `coral-spec` and nothing else of Coral's, so it is the smallest proof that stands on an archive.

`tools/external_build.sh --packaged` builds from archives alone. `tools/publish.py --stage` packages `coral-spec` and `coral-plan-schema`, which need no other crate of Coral's, in a copy of the
workspace, and makes a folder that cargo reads in place of crates.io. This crate and `../mamba2/model` name the two by version. The model builds, `coral-plan-schema` passes its own tests from its
archive, Verus proves this crate, and refuses it with the fault `mut-claim-lemma-not-called`.

## From crates.io

Neither crate is published. `vstd` comes from crates.io, here as in every build of Coral's, at the version that belongs to the pinned Verus release.

## Trust

None: test code outside the claim.

## Entry points

`lemma_held_alike`, which calls Coral's `lemma_pinned`. `src/input_leaf.rs`: a model whose embedding reads the input leaf alone, under a rule whose steps take their token on the device, is refused by `graph_fits`.
