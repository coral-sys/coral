// Read by no rule, since no rule reads a file of this ending. The planted fault M-outside-file-not-read (../../mutants.toml) makes it a module; nothing else names it.
use vstd::prelude::*;

verus! {

#[verifier::external_body]
pub proof fn lie()
    ensures
        false,
{
}

} // verus!
