//! **Every live byte of a handle's host memory lies in a range that the handle was given**
//! ([`live_given`]). So a new range that meets none of those ranges ([`apart_from`], which
//! `HostGiven::add` of coral-runtime-plugin checks) meets no live byte, on any row.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::arena::{apart_from, offsets_apart};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{apart_from_other_devices, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Addr;
use vstd::prelude::*;

verus! {

/// Every live byte is one of a range of `given`.
#[verifier::opaque]
pub(super) open spec fn live_given(live: ISet<Addr>, given: Seq<DevRange>) -> bool {
    forall|x: Addr| #[trigger]
        live.contains(x) ==> exists|i: int|
            0 <= i < given.len() && (#[trigger] given[i]).addrs().contains(x)
}

/// A handle opens with nothing given and nothing live.
pub(super) proof fn lemma_none_given()
    ensures
        live_given(ISet::<Addr>::empty(), Seq::empty()),
{
    reveal(live_given);
}

/// One more range is given, and all of it is live.
pub(super) proof fn lemma_live_more(live: ISet<Addr>, given: Seq<DevRange>, r: DevRange)
    requires
        live_given(live, given),
    ensures
        live_given(live.union(r.addrs()), given.push(r)),
{
    reveal(live_given);
    let all = given.push(r);
    assert forall|x: Addr| #[trigger] live.union(r.addrs()).contains(x) implies exists|i: int|
        0 <= i < all.len() && (#[trigger] all[i]).addrs().contains(x) by {
        if live.contains(x) {
            let i = choose|i: int|
                0 <= i < given.len() && (#[trigger] given[i]).addrs().contains(x);
            assert(all[i] == given[i]);
        } else {
            assert(all[given.len() as int] == r);
        }
    }
}

/// Taking bytes out of the live ones keeps the claim.
pub(super) proof fn lemma_live_less(live: ISet<Addr>, given: Seq<DevRange>, gone: ISet<Addr>)
    requires
        live_given(live, given),
    ensures
        live_given(live.difference(gone), given),
{
    reveal(live_given);
}

/// **A range that meets no given range meets nothing**: no live byte, on any row, and no range of
/// another row.
pub(super) proof fn lemma_meets_nothing(given: Seq<DevRange>, live: ISet<Addr>, r: DevRange)
    requires
        live_given(live, given) && apart_from(given, r),
    ensures
        apart_from_other_devices(given, r) && r.addrs().disjoint(live),
        forall|a: Addr| #[trigger]
            live.contains(a) ==> !(r.base() <= a.offset < r.base() + r.len()),
{
    reveal(live_given);
    reveal(apart_from);
    reveal(apart_from_other_devices);
    assert forall|a: Addr| #[trigger] live.contains(a) implies !(r.base() <= a.offset < r.base()
        + r.len()) by {
        let i = choose|i: int| 0 <= i < given.len() && (#[trigger] given[i]).addrs().contains(a);
        assert(offsets_apart(given[i], r));
    }
    assert forall|a: Addr| r.addrs().contains(a) implies !live.contains(a) by {}
}

} // verus!
