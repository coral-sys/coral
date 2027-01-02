//! **Which types are floats**, as running code.
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// Whether numbers of the type may be rounded.
pub(crate) fn is_a_float(e: Element) -> (r: bool)
    ensures
        r == is_float(e),
{
    let r = match e {
        Element::F8E4M3Fn | Element::Bf16 | Element::F16 | Element::F32 => true,
        _ => false,
    };
    proof {
        reveal(is_float);
    }
    r
}

} // verus!
