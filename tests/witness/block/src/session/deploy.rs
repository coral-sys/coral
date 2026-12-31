//! **The deployment by the names that the shared files use**: it is `plans::block_d`, and the codes
//! of its calls.
#[cfg(verus_keep_ghost)]
use {crate::plans::*, coral_spec::execution::plan_verifier::Deployment};
use vstd::prelude::*;

verus! {

/// The deployment.
pub open spec fn one_d() -> Deployment {
    block_d()
}

/// The digest of a call whose code has the digest `b`, 32 times: 0xc0 the GPU's copy, 0xc1 the
/// host's, 0xc2 the host's read.
// verus-lint: allow(bytes): the digest that names a call's code
pub open spec fn code(b: u8) -> Seq<u8> {
    crate::plans::repeated(b)
}

/// The digest of a round's launch.
// verus-lint: allow(bytes): the digest that names a call's code
pub open spec fn round_code() -> Seq<u8> {
    crate::plans::digest_of(2)
}

/// The plan that loads the weight.
pub open spec fn load_no() -> nat {
    2
}

/// It starts from stored values alone.
pub proof fn lemma_load_entry()
    ensures
        load_no() < one_d().plans.len(),
        forall|x: int|
            0 <= x < one_d().plans[load_no() as int].entry.len() ==> (
            #[trigger] one_d().plans[load_no() as int].entry[x]) is Stores,
{
    lemma_block_deployment();
    assert(one_d().plans[2] == load_plan());
}

} // verus!
