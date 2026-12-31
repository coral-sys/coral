//! A value kept until the process ends.
use vstd::prelude::*;
use vstd::simple_pptr::PPtr;
#[cfg(verus_keep_ghost)]
use vstd::{modes::tracked_static_ref, simple_pptr::PointsTo};

verus! {

/// **`x`, for the rest of the process.** Verified startup keeps the plan and the model this way:
/// the session borrows them and moves to another thread, and a process opens its devices once.
/// Never use it for anything made while serving.
pub(crate) fn forever<T>(x: T) -> (r: &'static T)
    ensures
        *r == x,
{
    let (p, Tracked(own)) = PPtr::<T>::new(x);
    let tracked kept: &'static PointsTo<T> = tracked_static_ref(own);
    p.borrow(Tracked(kept))
}

} // verus!
