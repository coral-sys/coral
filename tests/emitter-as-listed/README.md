# coral-emitter-as-listed

## Role
The StableHLO lowering (`std/lowerings/stablehlo`) built once more with one answer changed: its list of believed kernels says yes to the two kernels that DeepSeek-V4's experts are computed by. No chip has run
their texts, so the lowering itself lists neither, and its check refuses both steps of V4 by that name. This crate is asked what the check has against those steps beside that: nothing. Outside the claim: no server uses it.

## How the copy is made
`build.rs` copies the lowering's sources and the texts of its kernels into the build's folder, and changes the one line of `listed` (`src/calls/believed.rs`) that says no to every kernel of the experts. The copy says yes to two digests,
which stand in `build.rs`, and to no other. Where that line is not there once, the build fails and says so. Nothing in the lowering knows of this crate: it has no feature and no setting for it.

## What it cannot say
- That V4's programs pass the check: they do not.
- That the two kernels compute what is written of them: that is what a chip has to show.
- Anything proved: a copy is not verified. What a yes of the check means is proved of the lowering where it stands.

## Trust
None: a test. No server links it, and nothing of the claim rests on it.

## When it goes
With the run of the two texts on a chip, when their digests are listed.

## Entry points
`cargo test -p coral-test-plans --test v4_by_its_kernel`.
