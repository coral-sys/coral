# coral-offline-litmus-isa

## Role
ISA listings of pinned code objects for the litmus evidence: the SASS listing of a CUDA entry (special-function operations, subroutine calls, the logf fingerprint, the PDL control-flow walk and its coral-sass-pdl evidence binary) and the cross-GPU synchronization listing of an MI210 program image.

## Trust
Plain Rust (unverified test, tool, or hardware harness crate).

## Entry points
`src/lib.rs`; `src/bin/coral-sass-pdl.rs` (the `pdl` evidence binary, run by the H100 burst build, archive/pre-v11-cutover:coral/tools/kbuild/h100_burst_build.sh step d2)
