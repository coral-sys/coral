//! A [`CheckedBlock`] as a ghost value, from its parts. It is for one use alone: the check that a
//! session's open premises do not contradict each other needs a value to speak of. No code can run
//! with it: a real one comes from `written::plan` or from `last_record`.
use super::*;

verus! {

/// The block that has these fields: the bytes, what they were checked for, and `made`'s lists as
/// running code has them.
pub proof fn lemma_checked_block_of(
    bytes: Vec<u8>,
    parts: Vec<InboxPart>,
    params: Vec<i64>,
    carried: Vec<usize>,
    made: InvocationCheckInputs,
) -> (x: CheckedBlock)
    requires
        parts@ == made.parts && params@ == made.params && carried@ == made.carried,
        block_checked(bytes@, made),
    ensures
        x.block() == bytes@,
        x.made() == made,
{
    CheckedBlock { bytes, lent: None, parts, params, carried, made: Ghost(made) }
}

} // verus!
