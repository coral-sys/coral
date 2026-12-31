//! **Where a session's memory lies**, checked at startup and kept valid from then on
//! ([`SessionAllocations`]).
//!
//! The checks are elsewhere: the homes against each other (`check_host_memory`) and against each
//! plan (`check_allocation_ranges`), those of kept values across the plans
//! (`check_kept_allocation_ranges`), the offsets of each plan (`offsets_at_open`), and the names of
//! inboxes (`HostAddresses`). All of them are about one list of homes, and this type owns that
//! list. So the list that was checked at startup is the one over which a record is placed.
//!
//! The list changes in only one way. Before a record, the homes of its inboxes and weights get
//! names that no earlier record had ([`SessionAllocations::name_allocation_range`]), and everything
//! that was checked still holds (`fits`). [`SessionAllocations::record_frame`] does this for every
//! source of the record's plan and then places the record. The log of names tells which names
//! belong to the record.
//!
//! `d` is the deployment that the session opened (`VerifiedStartup::deployment`), whose plans
//! `plans_opened` describes. A caller passes its `data()`, so `fits` and `plans_opened` are about
//! the same plans.
use super::again::{frame_again, put_back, spare_of};
use super::fixed::{frame_at, keep_bases, offsets_at_open, StartupBases};
use super::copied::check_copied_allocation_ranges;
use super::kept::check_kept_allocation_ranges;
use super::{
    check_allocation_ranges, check_host_memory, kind_is_source, FrameFault, AllocationRangeKind,
    AllocationRange,
};
use crate::session::inbox_names::{all_below, rename};
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_runtime_plugin::plugin::backend::InvocationFrame;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::SessionId;
#[cfg(verus_keep_ghost)]
use {
    super::again::{spare_right, StartupLayout},
    super::fixed::{
        bases_in_order, bases_kept, allocation_ranges_unchanged, lemma_moved_home, offsets_fixed,
    },
    super::copied::copied_allocation_ranges_ok,
    super::kept::kept_allocation_ranges_ok,
    super::{allocation_ranges_ok, is_source, one_memory_apart, placed, ranges_apart},
    crate::session::inbox_names::{
        allocation_ranges_below, lemma_below_more, lemma_log_empty, lemma_log_named,
        lemma_named_kept, lemma_named_one, lemma_renamed_fits, name_gap, names_log_ok,
        named_between, renamed,
    },
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::FrameData,
    coral_runtime_plugin::plugin::backend::{frame_args, DevRange},
};

pub(crate) mod look;
pub mod built_of;

pub use refusal::AllocationRangesRefusal;
pub use bytes::AllocationSourceBytes;

/// The bytes that a record has at a source's home. It is a module of its own because Verus
/// generates undocumented accessors for variants with data, and only this module allows them.
mod bytes {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_plugin::plugin::checkpoint::file::PinnedTensor;
    use vstd::prelude::*;

    verus! {

/// The bytes that a record has at a source's home, borrowed.
#[derive(Clone, Copy)]
pub enum AllocationSourceBytes<'a> {
    /// The record's own bytes, for an inbox.
    Inbox(&'a [u8]),
    /// A tensor of a pinned file, for a weight.
    Weight(PinnedTensor<'a>),
}

impl View for AllocationSourceBytes<'_> {
    type V = Seq<u8>;

    // verus-lint: allow(bytes): a source is host bytes
    open spec fn view(&self) -> Seq<u8> {
        match self {
            AllocationSourceBytes::Inbox(b) => b@,
            AllocationSourceBytes::Weight(t) => t@,
        }
    }
}

} // verus!
}

/// Why the homes were refused. It is a module of its own because Verus generates undocumented
/// accessors for variants with data, and only this module allows them.
mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::FrameFault;
    use vstd::prelude::*;

    verus! {

/// Why verified startup refused a session's homes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AllocationRangesRefusal {
    /// Two homes share a byte (`check_host_memory`), a kept value does not have one home and
    /// one size (`check_kept_allocation_ranges`), or an upload writes where a copy of a page writes
    /// (`check_copied_allocation_ranges`).
    Homes(FrameFault),
    /// The number of lists of homes differs from the number of plans.
    PlanCount,
    /// A home ends at the last address, so no address is left for the names of inboxes.
    NoNames,
    /// The homes do not fit this plan (`check_allocation_ranges`), or not for every record of it
    /// (`offsets_at_open`).
    Plan { plan: usize, why: FrameFault },
}

} // verus!
}

verus! {

/// The homes of a session, and what is computed from them once.
pub struct SessionAllocations {
    /// Every home of the session.
    list: Vec<AllocationRange>,
    /// For each plan, the home of each of its allocations.
    allocation_homes: Ragged<usize>,
    /// For each plan, where each of its buffers starts in its home.
    offsets: Ragged<u64>,
    /// For each plan, the bases of its buffers from verified startup, and which of them a name may
    /// change.
    bases: Vec<StartupBases>,
    /// For each plan, the allocations whose home gets a name in each record, in their order.
    sources: Ragged<usize>,
    /// For each plan, the frame into which its next record is written. `None`: a record has it
    /// (`lent`); if it is not given back, the next record gets a copy of the bases.
    spare: Vec<Option<InvocationFrame>>,
    /// How many records found no frame and copied the bases.
    copied: u64,
    /// The session to which the names belong.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the statements read it"))]
    sid: Ghost<SessionId>,
    /// Every home made at startup ends below this address, and every name starts here or above.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the statements read it"))]
    start: Ghost<int>,
    /// Every home, also one with a name, ends here or below.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the statements read it"))]
    next: Ghost<int>,
    /// The homes as they were at startup.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the statements read it"))]
    made: Ghost<Seq<AllocationRange>>,
    /// Every name given since then, as the home that got it, in the order given.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the statements read it"))]
    log: Ghost<Seq<AllocationRange>>,
}

/// Device `x` of `d` is a host.
// verus-lint: allow(no-new-open-spec): one field of the device table
pub open spec fn host_row(d: DeploymentData, x: u64) -> bool {
    x < d.devices@.len() && d.devices@[x as int].kind is Host
}

/// `h` is `g`, an inbox or a weight, with a name of its own: on the same host and of the
/// same size, at or above `start`.
// verus-lint: allow(no-new-open-spec): equations and one comparison
pub open spec fn is_renamed_allocation_range(
    d: DeploymentData,
    g: AllocationRange,
    h: AllocationRange,
    start: int,
) -> bool {
    host_row(d, g.device) && is_source(g) && h == (AllocationRange { first: h.first, ..g }) && start
        <= h.first
}

/// **What changed in the homes since startup**: nothing but the names, at or above `start`, that
/// inboxes and weights on hosts got. So a home on a GPU is still the memory that its backend
/// gave, and a slot or an outbox is where it was made.
#[verifier::opaque]
pub open spec fn allocation_ranges_since_open(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    now: Seq<AllocationRange>,
    start: int,
) -> bool {
    now.len() == made.len() && forall|i: int|
        0 <= i < now.len() ==> #[trigger] now[i] == made[i] || is_renamed_allocation_range(
            d,
            made[i],
            now[i],
            start,
        )
}

/// Each slice of `named` is at the home it is listed with, belongs to session `sid`, and is one of
/// the names `log`, with the same bytes.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
#[verifier::opaque]
pub open spec fn named_ranges_hold_bytes(
    hs: Seq<AllocationRange>,
    named: Seq<(usize, LiveHostSlice)>,
    sid: SessionId,
    log: Seq<(DevRange, Seq<u8>)>,
) -> bool {
    forall|n: int|
        0 <= n < named.len() ==> {
            let (i, s) = #[trigger] named[n];
            &&& i < hs.len() && s.sid() == sid && s.range().base() == hs[i as int].first
                && s.range().device() == DeviceId(hs[i as int].device as nat)
            &&& log.contains((s.range(), s@))
        }
}

/// Entry `n` is the first of `given` for home `i`.
#[verifier::opaque]
pub open spec fn first_for(given: Seq<(usize, AllocationSourceBytes)>, i: usize, n: int) -> bool {
    0 <= n < given.len() && given[n].0 == i && forall|j: int|
        0 <= j < n ==> (#[trigger] given[j]).0 != i
}

/// Each slice of `named` has the bytes that `given` lists first for its home, and no bytes if
/// `given` lists none for it.
#[verifier::opaque]
pub open spec fn bytes_given(
    given: Seq<(usize, AllocationSourceBytes)>,
    named: Seq<(usize, LiveHostSlice)>,
) -> bool {
    forall|n: int|
        0 <= n < named.len() ==> (exists|m: int| #[trigger]
            first_for(given, named[n].0, m) && given[m].1@ == (#[trigger] named[n]).1@) || (
        named[n].1@.len() == 0 && forall|m: int|
            0 <= m < given.len() ==> (#[trigger] given[m]).0 != named[n].0)
}

/// Home `i` is one of the first `a` entries of `at`.
spec fn in_first(at: Seq<usize>, a: int, i: usize) -> bool {
    exists|b: int| 0 <= b < a && b < at.len() && #[trigger] at[b] == i
}

/// Each home listed in `named` is one of the first `a` entries of `at`.
#[verifier::opaque]
spec fn named_of(named: Seq<(usize, LiveHostSlice)>, at: Seq<usize>, a: int) -> bool {
    forall|n: int| 0 <= n < named.len() ==> in_first(at, a, (#[trigger] named[n]).0)
}

/// The three statements about `named` hold if no home is named yet.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
proof fn lemma_none_named(
    hs: Seq<AllocationRange>,
    named: Seq<(usize, LiveHostSlice)>,
    at: Seq<usize>,
    of: (SessionId, Seq<(DevRange, Seq<u8>)>),
    given: Seq<(usize, AllocationSourceBytes)>,
)
    requires
        named.len() == 0,
    ensures
        named_ranges_hold_bytes(hs, named, of.0, of.1),
        named_of(named, at, 0),
        bytes_given(given, named),
{
    reveal(named_ranges_hold_bytes);
    reveal(named_of);
    reveal(bytes_given);
}

/// Home `at[a]` gets a name and the slice `x`. The slices given before stay at their homes, which
/// are different ones.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
proof fn lemma_one_named(
    hs: (Seq<AllocationRange>, Seq<AllocationRange>),
    named: Seq<(usize, LiveHostSlice)>,
    x: LiveHostSlice,
    at: Seq<usize>,
    a: int,
    of: (SessionId, Seq<(DevRange, Seq<u8>)>),
)
    requires
        0 <= a < at.len(),
        named_ranges_hold_bytes(hs.0, named, of.0, of.1),
        named_of(named, at, a),
        at[a] < hs.0.len(),
        renamed(hs.0, hs.1, at[a] as int),
        forall|b: int| 0 <= b < a ==> #[trigger] at[b] != at[a],
        x.sid() == of.0 && x.range().base() == hs.1[at[a] as int].first && x.range().device()
            == DeviceId(hs.1[at[a] as int].device as nat),
    ensures
        named_ranges_hold_bytes(hs.1, named.push((at[a], x)), of.0, of.1.push((x.range(), x@))),
        named_of(named.push((at[a], x)), at, a + 1),
{
    reveal(named_ranges_hold_bytes);
    reveal(named_of);
    let t = named.push((at[a], x));
    let log = of.1.push((x.range(), x@));
    assert forall|n: int| 0 <= n < t.len() implies {
        let (i, s) = #[trigger] t[n];
        &&& i < hs.1.len() && s.sid() == of.0 && s.range().base() == hs.1[i as int].first
            && s.range().device() == DeviceId(hs.1[i as int].device as nat)
        &&& log.contains((s.range(), s@))
    } by {
        if n < named.len() {
            assert(t[n] == named[n]);
            let (i, s) = named[n];
            let c = choose|c: int| 0 <= c < of.1.len() && of.1[c] == (s.range(), s@);
            assert(log[c] == (s.range(), s@));
        } else {
            assert(log[of.1.len() as int] == (x.range(), x@));
        }
    }
    assert forall|n: int| 0 <= n < t.len() implies in_first(at, a + 1, (#[trigger] t[n]).0) by {
        if n < named.len() {
            assert(t[n] == named[n]);
            assert(in_first(at, a, named[n].0));
        } else {
            assert(at[a] == t[n].0);
        }
    }
}

/// Adds a slice with the bytes that `given` lists first for home `i` (entry `m`), or with none.
proof fn lemma_bytes_more(
    given: Seq<(usize, AllocationSourceBytes)>,
    named: Seq<(usize, LiveHostSlice)>,
    i: usize,
    x: LiveHostSlice,
    m: Option<usize>,
)
    requires
        bytes_given(given, named),
        m matches Some(m) ==> first_for(given, i, m as int) && x@ == given[m as int].1@,
        m is None ==> x@.len() == 0 && forall|j: int|
            0 <= j < given.len() ==> (#[trigger] given[j]).0 != i,
    ensures
        bytes_given(given, named.push((i, x))),
{
    reveal(bytes_given);
    let t = named.push((i, x));
    assert forall|n: int| 0 <= n < t.len() implies (exists|m: int| #[trigger]
        first_for(given, t[n].0, m) && given[m].1@ == (#[trigger] t[n]).1@) || (t[n].1@.len() == 0
        && forall|m: int| 0 <= m < given.len() ==> (#[trigger] given[m]).0 != t[n].0) by {
        if n < named.len() {
            assert(t[n] == named[n]);
        } else if m is Some {
            assert(first_for(given, t[n].0, m->Some_0 as int));
        }
    }
}

/// `named_of` still holds if more entries of `at` are allowed.
proof fn lemma_named_more(named: Seq<(usize, LiveHostSlice)>, at: Seq<usize>, a: int)
    requires
        named_of(named, at, a),
    ensures
        named_of(named, at, a + 1),
{
    reveal(named_of);
    assert forall|n: int| 0 <= n < named.len() implies in_first(
        at,
        a + 1,
        (#[trigger] named[n]).0,
    ) by {
        assert(in_first(at, a, named[n].0));
    }
}

/// The index of the first entry of `given` for home `i`.
fn given_for(given: &[(usize, AllocationSourceBytes<'_>)], i: usize) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n < given@.len() && first_for(given@, i, n as int),
        r is None ==> forall|j: int| 0 <= j < given@.len() ==> (#[trigger] given@[j]).0 != i,
{
    let mut n: usize = 0;
    while n < given.len()
        invariant
            n <= given@.len(),
            forall|j: int| 0 <= j < n ==> (#[trigger] given@[j]).0 != i,
        decreases given@.len() - n,
    {
        if given[n].0 == i {
            proof {
                reveal(first_for);
            }
            return Some(n);
        }
        n += 1;
    }
    None
}

/// A slice of `named` at home `i`, with its index.
fn slice_at<'a>(named: &[(usize, LiveHostSlice<'a>)], i: usize) -> (r: Option<
    (LiveHostSlice<'a>, Ghost<int>),
>)
    ensures
        r matches Some(x) ==> 0 <= x.1@ < named@.len() && named@[x.1@] == (i, x.0),
{
    let mut n: usize = 0;
    while n < named.len()
        invariant
            n <= named@.len(),
        decreases named@.len() - n,
    {
        if named[n].0 == i {
            return Some((named[n].1, Ghost(n as int)));
        }
        n += 1;
    }
    None
}

/// What `record_frame` returns for each buffer of `given`, in that order: the same bytes as a slice
/// at the buffer's home, of session `of.0` and one of the names `of.1`. `at` has the homes of the
/// plan's allocations.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
#[verifier::opaque]
pub open spec fn given_named(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    of: (SessionId, Seq<(DevRange, Seq<u8>)>),
    given: Seq<(u64, AllocationSourceBytes)>,
    out: Seq<(u64, LiveHostSlice)>,
) -> bool {
    out.len() == given.len() && forall|n: int|
        0 <= n < out.len() ==> {
            let (b, s) = #[trigger] out[n];
            let i = at[f.buffers@[b as int].alloc as int] as int;
            &&& b == given[n].0 && s@ == given[n].1@ && s.sid() == of.0
            &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < at.len() && i < hs.len()
            &&& s.range().base() == hs[i].first && s.range().device() == DeviceId(
                hs[i].device as nat,
            )
            &&& of.1.contains((s.range(), s@))
        }
}

/// No buffer is listed twice.
#[verifier::opaque]
pub open spec fn named_once(named: Seq<(u64, LiveHostSlice)>) -> bool {
    forall|m: int, n: int|
        0 <= m < n < named.len() ==> (#[trigger] named[m]).0 != (#[trigger] named[n]).0
}

/// The result lists no buffer twice, since no home was given twice.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
proof fn lemma_named_once(
    f: FrameData,
    h: (Seq<AllocationRange>, Seq<usize>, (SessionId, Seq<(DevRange, Seq<u8>)>)),
    given: Seq<(u64, AllocationSourceBytes)>,
    hg: Seq<(usize, AllocationSourceBytes)>,
    out: Seq<(u64, LiveHostSlice)>,
)
    requires
        hg.len() == given.len(),
        homes_of(f, h.1, given, hg),
        forall|m: int, n: int|
            0 <= m < n < hg.len() ==> (#[trigger] hg[m]).0 != (#[trigger] hg[n]).0,
        given_named(f, h.0, h.1, h.2, given, out),
    ensures
        named_once(out),
{
    reveal(named_once);
    reveal(given_named);
    reveal(homes_of);
    assert forall|m: int, n: int| 0 <= m < n < out.len() implies (#[trigger] out[m]).0 != (
    #[trigger] out[n]).0 by {
        assert(home_of(f, h.1, given[m], hg[m]) && home_of(f, h.1, given[n], hg[n]));
        assert(out[m].0 == given[m].0 && out[n].0 == given[n].0);
    }
}

/// `allocation_ranges_since_open` still holds after one more home gets a name.
proof fn lemma_named_since(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    s: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    i: int,
    start: int,
)
    requires
        allocation_ranges_since_open(d, made, s, start),
        0 <= i < s.len(),
        renamed(s, t, i),
        host_row(d, s[i].device) && is_source(s[i]),
        start <= t[i].first,
    ensures
        allocation_ranges_since_open(d, made, t, start),
{
    reveal(allocation_ranges_since_open);
    assert forall|j: int| 0 <= j < t.len() implies #[trigger] t[j] == made[j]
        || is_renamed_allocation_range(d, made[j], t[j], start) by {
        assert(s[j] == made[j] || is_renamed_allocation_range(d, made[j], s[j], start));
    }
}

/// A home that is no source is where it was made, below every name.
proof fn lemma_no_name(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    now: Seq<AllocationRange>,
    i: int,
    start: int,
)
    requires
        allocation_ranges_since_open(d, made, now, start),
        allocation_ranges_below(made, start - 1),
        0 <= i < now.len(),
        !is_source(now[i]),
    ensures
        now[i].first < start,
{
    reveal(allocation_ranges_since_open);
    reveal(allocation_ranges_below);
    assert(now[i] == made[i] || is_renamed_allocation_range(d, made[i], now[i], start));
    assert(made[i].first + made[i].size <= start - 1);
}

/// Every home of `at` that is marked an inbox or a weight has a name at or above `start`.
#[verifier::opaque]
pub open spec fn sources_named(hs: Seq<AllocationRange>, at: Seq<usize>, start: int) -> bool {
    forall|a: int|
        0 <= a < at.len() && is_source(#[trigger] hs[at[a] as int]) ==> start
            <= hs[at[a] as int].first
}

/// Extends `sources_named` by one entry of `at`: its home is no source, or has a name at or above
/// `start`.
proof fn lemma_sources_more(
    s: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    at: Seq<usize>,
    a: int,
    start: int,
)
    requires
        0 <= a < at.len(),
        sources_named(s, at.take(a), start),
        forall|b: int| 0 <= b < a ==> t[(#[trigger] at[b]) as int] == s[at[b] as int],
        is_source(t[at[a] as int]) ==> start <= t[at[a] as int].first,
    ensures
        sources_named(t, at.take(a + 1), start),
{
    reveal(sources_named);
    let (x, y) = (at.take(a), at.take(a + 1));
    assert forall|b: int| 0 <= b < y.len() && is_source(#[trigger] t[y[b] as int]) implies start
        <= t[y[b] as int].first by {
        assert(y[b] == at[b]);
        if b < a {
            assert(x[b] == at[b]);
            assert(is_source(s[x[b] as int]));
        }
    }
}

/// `srcs` has, in order, the indices of `at` whose home may get a name; it lists every one of them.
#[verifier::opaque]
pub open spec fn sources_kept(
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    srcs: Seq<usize>,
) -> bool {
    &&& at.len() <= usize::MAX
    &&& forall|m: int| 0 <= m < srcs.len() ==> (#[trigger] srcs[m]) < at.len()
    &&& forall|m: int, k: int|
        0 <= m < k < srcs.len() ==> (#[trigger] srcs[m]) < (#[trigger] srcs[k])
    &&& forall|a: usize|
        a < at.len() && is_source(made[#[trigger] at[a as int] as int]) ==> srcs.contains(a)
}

/// Finds these indices, once at startup.
fn sources_of(hs: &[AllocationRange], at: &[usize]) -> (r: Vec<usize>)
    requires
        forall|a: int| 0 <= a < at@.len() ==> (#[trigger] at@[a]) < hs@.len(),
    ensures
        sources_kept(hs@, at@, r@),
{
    let mut r: Vec<usize> = Vec::new();
    let mut a: usize = 0;
    while a < at.len()
        invariant
            a <= at@.len(),
            forall|a: int| 0 <= a < at@.len() ==> (#[trigger] at@[a]) < hs@.len(),
            forall|m: int| 0 <= m < r@.len() ==> (#[trigger] r@[m]) < a,
            forall|m: int, k: int|
                0 <= m < k < r@.len() ==> (#[trigger] r@[m]) < (#[trigger] r@[k]),
            forall|c: usize|
                c < a && is_source(hs@[#[trigger] at@[c as int] as int]) ==> r@.contains(c),
        decreases at@.len() - a,
    {
        let ghost was = r@;
        if kind_is_source(hs[at[a]].kind) {
            r.push(a);
            assert(r@[was.len() as int] == a);
        }
        assert forall|c: usize|
            c < a + 1 && is_source(hs@[#[trigger] at@[c as int] as int]) implies r@.contains(c) by {
            if c < a {
                assert(was.contains(c));
                let m = was.index_of(c);
                assert(r@[m] == c);
            }
        }
        a += 1;
    }
    proof {
        reveal(sources_kept);
        assert(at.len() == at@.len());
    }
    r
}

/// Between two consecutive entries of `srcs`, no home gets a name.
proof fn lemma_none_between(
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    srcs: Seq<usize>,
    m: int,
    a: int,
    b: int,
)
    requires
        sources_kept(made, at, srcs) && 0 <= m <= srcs.len() && 0 <= a && b <= at.len(),
        forall|k: int| 0 <= k < m ==> (#[trigger] srcs[k]) < a,
        m < srcs.len() ==> b <= srcs[m],
    ensures
        forall|c: int| a <= c < b ==> !is_source(made[(#[trigger] at[c]) as int]),
{
    reveal(sources_kept);
    assert forall|c: int| a <= c < b implies !is_source(made[(#[trigger] at[c]) as int]) by {
        if is_source(made[at[c] as int]) {
            assert(at[(c as usize) as int] == at[c]);
            assert(srcs.contains(c as usize));
            let k = srcs.index_of(c as usize);
            assert(srcs[k] == c);
        }
    }
}

/// The home of every allocation is in the list.
proof fn lemma_homes_there(f: FrameData, hs: Seq<AllocationRange>, at: Seq<usize>)
    requires
        allocation_ranges_ok(f, hs, at),
    ensures
        forall|a: int| 0 <= a < at.len() ==> (#[trigger] at[a]) < hs.len(),
{
    reveal(allocation_ranges_ok);
    assert forall|a: int| 0 <= a < at.len() implies (#[trigger] at[a]) < hs.len() by {
        assert(super::allocation_fits_range(f, hs, at, a));
    }
}

/// **Allocations whose homes get no name are skipped**: what holds up to `a` holds up to `b`. `hs`:
/// the homes as they were made, and the current ones. `log`: the names, and from which entry and
/// which address on they belong to this record.
proof fn lemma_skipped(
    d: DeploymentData,
    hs: (Seq<AllocationRange>, Seq<AllocationRange>),
    log: (Seq<AllocationRange>, int, int),
    named: Seq<(usize, LiveHostSlice)>,
    at: Seq<usize>,
    a: int,
    b: int,
)
    requires
        0 <= a <= b <= at.len(),
        allocation_ranges_since_open(d, hs.0, hs.1, log.2) && allocation_ranges_below(
            hs.0,
            log.2 - 1,
        ),
        forall|c: int| 0 <= c < at.len() ==> (#[trigger] at[c]) < hs.1.len(),
        forall|c: int| a <= c < b ==> !is_source(hs.0[(#[trigger] at[c]) as int]),
        named_of(named, at, a),
        named_between(log.0, log.1, log.0.len() as int, hs.1, at.take(a), log.2),
        sources_named(hs.1, at.take(a), log.2),
    ensures
        named_of(named, at, b),
        named_between(log.0, log.1, log.0.len() as int, hs.1, at.take(b), log.2),
        sources_named(hs.1, at.take(b), log.2),
    decreases b - a,
{
    if a < b {
        let i = at[a] as int;
        assert(hs.1[i] == hs.0[i]) by {
            reveal(allocation_ranges_since_open);
            assert(hs.1[i] == hs.0[i] || is_renamed_allocation_range(d, hs.0[i], hs.1[i], log.2));
        }
        lemma_no_name(d, hs.0, hs.1, i, log.2);
        lemma_named_more(named, at, a);
        lemma_named_one(log.0, log.1, hs.1, at, a, log.2);
        lemma_sources_more(hs.1, hs.1, at, a, log.2);
        lemma_skipped(d, hs, log, named, at, a + 1, b);
    }
}

/// `hg` is `given` with each buffer's home, `at` the homes of the allocations of `f`.
#[verifier::opaque]
spec fn homes_of(
    f: FrameData,
    at: Seq<usize>,
    given: Seq<(u64, AllocationSourceBytes)>,
    hg: Seq<(usize, AllocationSourceBytes)>,
) -> bool {
    hg.len() <= given.len() && forall|n: int|
        0 <= n < hg.len() ==> home_of(f, at, given[n], #[trigger] hg[n])
}

/// `x` is `g` with the buffer replaced by its home.
spec fn home_of(
    f: FrameData,
    at: Seq<usize>,
    g: (u64, AllocationSourceBytes),
    x: (usize, AllocationSourceBytes),
) -> bool {
    &&& g.0 < f.buffers@.len() && f.buffers@[g.0 as int].alloc < at.len()
    &&& x.0 == at[f.buffers@[g.0 as int].alloc as int] && x.1 == g.1
}

/// The two statements hold for empty lists.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
proof fn lemma_none_out(
    f: FrameData,
    h: (Seq<AllocationRange>, Seq<usize>, (SessionId, Seq<(DevRange, Seq<u8>)>)),
    given: Seq<(u64, AllocationSourceBytes)>,
)
    ensures
        homes_of(f, h.1, given, Seq::empty()),
        given_named(f, h.0, h.1, h.2, given.take(0), Seq::empty()),
{
    reveal(homes_of);
    reveal(given_named);
}

/// If a list has no home twice, it still has none twice after adding a home that it did not have.
proof fn lemma_new_home(hg: Seq<(usize, AllocationSourceBytes)>, i: usize, x: AllocationSourceBytes)
    requires
        forall|m: int, m2: int|
            0 <= m < m2 < hg.len() ==> (#[trigger] hg[m]).0 != (#[trigger] hg[m2]).0,
        forall|j: int| 0 <= j < hg.len() ==> (#[trigger] hg[j]).0 != i,
    ensures
        forall|m: int, m2: int|
            0 <= m < m2 < hg.len() + 1 ==> (#[trigger] hg.push((i, x))[m]).0 != (#[trigger] hg.push(
                (i, x),
            )[m2]).0,
{
    let t = hg.push((i, x));
    assert forall|m: int, m2: int| 0 <= m < m2 < t.len() implies (#[trigger] t[m]).0 != (
    #[trigger] t[m2]).0 by {
        assert(t[m] == hg[m]);
        if m2 < hg.len() {
            assert(t[m2] == hg[m2]);
        }
    }
}

/// Adds the next buffer with its home.
proof fn lemma_one_home(
    f: FrameData,
    at: Seq<usize>,
    given: Seq<(u64, AllocationSourceBytes)>,
    hg: Seq<(usize, AllocationSourceBytes)>,
    x: (usize, AllocationSourceBytes),
)
    requires
        homes_of(f, at, given, hg),
        hg.len() < given.len(),
        home_of(f, at, given[hg.len() as int], x),
    ensures
        homes_of(f, at, given, hg.push(x)),
{
    reveal(homes_of);
    let t = hg.push(x);
    assert forall|n: int| 0 <= n < t.len() implies home_of(f, at, given[n], #[trigger] t[n]) by {
        if n < hg.len() {
            assert(t[n] == hg[n]);
        }
    }
}

/// The slice at the home of the next buffer has that buffer's bytes: `named[m]` is this slice, and
/// `g.1` lists no home twice. `h`: the homes, the homes of the plan's allocations, and the session
/// with its names.
// verus-lint: allow(bytes): the names' host bytes, as `HostAddresses` lists them
proof fn lemma_one_out(
    f: FrameData,
    h: (Seq<AllocationRange>, Seq<usize>, (SessionId, Seq<(DevRange, Seq<u8>)>)),
    g: (Seq<(u64, AllocationSourceBytes)>, Seq<(usize, AllocationSourceBytes)>),
    named: Seq<(usize, LiveHostSlice)>,
    out: Seq<(u64, LiveHostSlice)>,
    m: int,
)
    requires
        g.1.len() == g.0.len(),
        out.len() < g.0.len(),
        homes_of(f, h.1, g.0, g.1),
        forall|x: int, y: int|
            0 <= x < y < g.1.len() ==> (#[trigger] g.1[x]).0 != (#[trigger] g.1[y]).0,
        named_ranges_hold_bytes(h.0, named, h.2.0, h.2.1),
        bytes_given(g.1, named),
        given_named(f, h.0, h.1, h.2, g.0.take(out.len() as int), out),
        0 <= m < named.len(),
        named[m].0 == g.1[out.len() as int].0,
    ensures
        given_named(
            f,
            h.0,
            h.1,
            h.2,
            g.0.take(out.len() as int + 1),
            out.push((g.0[out.len() as int].0, named[m].1)),
        ),
{
    let (hs, at, of) = h;
    reveal(homes_of);
    reveal(named_ranges_hold_bytes);
    reveal(bytes_given);
    reveal(given_named);
    let n = out.len() as int;
    let (i, s) = named[m];
    assert(home_of(f, at, g.0[n], g.1[n]));
    assert(s@ == g.0[n].1@) by {
        reveal(first_for);
        assert(g.1[n].0 == i);
        let c = choose|c: int| #[trigger] first_for(g.1, i, c) && g.1[c].1@ == s@;
        assert(first_for(g.1, i, c));
        assert(c == n);
    }
    let t = out.push((g.0[n].0, s));
    assert forall|x: int| 0 <= x < t.len() implies {
        let (b, s) = #[trigger] t[x];
        let i = at[f.buffers@[b as int].alloc as int] as int;
        &&& b == g.0.take(n + 1)[x].0 && s@ == g.0.take(n + 1)[x].1@ && s.sid() == of.0
        &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < at.len() && i < hs.len()
        &&& s.range().base() == hs[i].first && s.range().device() == DeviceId(hs[i].device as nat)
        &&& of.1.contains((s.range(), s@))
    } by {
        if x < n {
            assert(t[x] == out[x]);
            assert(g.0.take(n)[x] == g.0.take(n + 1)[x]);
        }
    }
}

/// The homes and offsets of plan `p` are right for the list `hs`.
#[verifier::opaque]
spec fn plan_fits(
    d: DeploymentData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Seq<u64>,
    p: int,
) -> bool {
    &&& allocation_ranges_ok(d.plans@[p].frame, hs, at)
    &&& offsets_fixed(d.plans@[p].frame, hs, at, os)
}

/// From `a` to `b`, the homes and the names advance together: the session, its first name and every
/// plan's homes stay the same, and names are only added.
#[verifier::opaque]
pub open spec fn names_grew(
    a: (SessionAllocations, HostAddresses),
    b: (SessionAllocations, HostAddresses),
) -> bool {
    &&& b.0.follows(b.1) && b.1.sid() == a.1.sid() && a.1.names().is_prefix_of(b.1.names())
    &&& b.0.first_name() == a.0.first_name() && a.0.next_name() <= b.0.next_name()
    &&& b.0.at_open() == a.0.at_open() && b.0.allocation_ranges_of_plans()
        == a.0.allocation_ranges_of_plans()
    &&& a.0.log().is_prefix_of(b.0.log())
}

/// `x` holds the arguments of a record of plan `p` with the parameters `ints`: every buffer lies in
/// its home, with one base each in the order of the buffers, and each source of the plan has a name
/// that was given between `a` and `b`.
#[verifier::opaque]
pub open spec fn framed(
    d: DeploymentData,
    p: int,
    ints: Seq<i64>,
    a: SessionAllocations,
    b: SessionAllocations,
    x: InvocationFrame,
) -> bool {
    &&& placed(d.plans@[p].frame, b.homes(), b.of_plan(p), frame_args(x)) && bases_in_order(
        d.plans@[p].frame,
        x,
    )
    &&& frame_args(x).ints == ints_den(ints)
    &&& named_between(
        b.log(),
        a.log().len() as int,
        b.log().len() as int,
        b.homes(),
        b.of_plan(p),
        b.first_name(),
    )
    &&& sources_named(b.homes(), b.of_plan(p), b.first_name())
}

/// `names_grew` holds if nothing changed.
proof fn lemma_names_grew_refl(a: (SessionAllocations, HostAddresses))
    requires
        a.0.follows(a.1),
    ensures
        names_grew(a, a),
{
    reveal(names_grew);
    assert(a.1.names().is_prefix_of(a.1.names()));
    assert(a.0.log().is_prefix_of(a.0.log()));
}

impl SessionAllocations {
    /// The current homes.
    pub closed spec fn homes(&self) -> Seq<AllocationRange> {
        self.list@
    }

    /// The homes as they were at startup.
    pub closed spec fn at_open(&self) -> Seq<AllocationRange> {
        self.made@
    }

    /// The homes of plan `p`'s allocations.
    pub closed spec fn of_plan(&self, p: int) -> Seq<usize> {
        self.allocation_homes@[p]
    }

    /// The homes of every plan's allocations, one row per plan, as `kept_allocation_ranges_ok`
    /// reads them.
    pub closed spec fn allocation_ranges_of_plans(&self) -> Ragged<usize> {
        self.allocation_homes
    }

    /// Every home made at startup ends below this address, and every name of an inbox or a weight
    /// starts here or above.
    pub closed spec fn first_name(&self) -> int {
        self.start@
    }

    /// The next name starts here or above, and every earlier name ends here or below.
    pub closed spec fn next_name(&self) -> int {
        self.next@
    }

    /// What verified startup fixed for plan `p`.
    pub closed spec fn stays(&self, p: int) -> StartupLayout {
        StartupLayout {
            made: self.made@,
            allocation_homes: self.allocation_homes@[p],
            buffer_offsets: self.offsets@[p],
            startup_bases: self.bases@[p],
        }
    }

    /// For each plan, the allocations whose home gets a name.
    pub closed spec fn named_apart(&self) -> Ragged<usize> {
        self.sources
    }

    /// `x` is the frame of plan `p` that a record has: its bases are those of verified startup,
    /// except the ones that each record writes and those of the buffers `out`.
    pub closed spec fn lent(
        &self,
        d: DeploymentData,
        p: int,
        x: InvocationFrame,
        out: ISet<int>,
    ) -> bool {
        spare_right(d.plans@[p].frame, self.stays(p), x, out)
    }

    /// The offsets of plan `p` are right for the current homes.
    pub proof fn lemma_offsets(&self, d: DeploymentData, p: int)
        requires
            self.fits(d) && 0 <= p < d.plans@.len(),
        ensures
            offsets_fixed(
                d.plans@[p].frame,
                self.homes(),
                self.of_plan(p),
                self.stays(p).buffer_offsets,
            ) && self.stays(p).buffer_offsets.len() == d.plans@[p].frame.buffers@.len(),
    {
        assert(plan_fits(d, self.list@, self.allocation_homes@[p], self.offsets@[p], p));
        reveal(plan_fits);
        reveal(offsets_fixed);
    }

    /// What `lent` and `stays` say, for proofs outside this module.
    pub proof fn lemma_lent(&self, d: DeploymentData, p: int)
        ensures
            self.stays(p).allocation_homes == self.of_plan(p) && self.stays(p).made
                == self.at_open(),
            forall|x: InvocationFrame, out: ISet<int>| #[trigger]
                self.lent(d, p, x, out) == spare_right(d.plans@[p].frame, self.stays(p), x, out),
    {
    }

    /// `self` has the same homes, names and plans as `o`; the frames for the next records may
    /// differ.
    pub closed spec fn but_spare(&self, o: &Self) -> bool {
        &&& self.list == o.list && self.allocation_homes == o.allocation_homes && self.offsets
            == o.offsets && self.bases == o.bases && self.sources == o.sources
        &&& self.sid == o.sid && self.start == o.start && self.next == o.next && self.made == o.made
            && self.log == o.log
    }

    /// Then everything that a proof reads of the two is equal.
    pub proof fn lemma_but_spare(&self, o: &Self, names: HostAddresses)
        requires
            self.but_spare(o),
        ensures
            self.homes() == o.homes() && self.at_open() == o.at_open()
                && self.allocation_ranges_of_plans() == o.allocation_ranges_of_plans() && self.log()
                == o.log(),
            self.first_name() == o.first_name() && self.next_name() == o.next_name()
                && self.follows(names) == o.follows(names),
            forall|p: int| #[trigger]
                self.of_plan(p) == o.of_plan(p) && self.stays(p) == o.stays(p),
    {
    }

    /// The homes and `names` belong together: the same session and first name, and every home ends
    /// at or below the next name.
    pub closed spec fn follows(&self, names: HostAddresses) -> bool {
        self.sid@ == names.sid() && self.start@ == names.start() && self.next@ <= names.next()
    }

    /// Every name given since startup, as the home that got it, in the order given.
    pub closed spec fn log(&self) -> Seq<AllocationRange> {
        self.log@
    }

    /// **Everything that was checked at startup still holds**: no two homes share a byte, the homes
    /// fit every plan of `d`, a kept value has one home in all of them, and the offsets of each
    /// plan are right. The homes shared no address at startup, whatever their devices, and only
    /// inboxes and weights on hosts got other addresses since.
    pub closed spec fn fits(&self, d: DeploymentData) -> bool {
        &&& ranges_apart(self.list@) && self.start@ <= self.next@
        &&& allocation_ranges_below(self.list@, self.next@)
        &&& one_memory_apart(self.made@) && allocation_ranges_below(self.made@, self.start@ - 1)
        &&& names_log_ok(self.list@, self.log@, self.start@, self.next@)
        &&& allocation_ranges_since_open(d, self.made@, self.list@, self.start@)
        &&& kept_allocation_ranges_ok(d, self.allocation_homes) && copied_allocation_ranges_ok(
            d,
            self.allocation_homes,
        )
        &&& self.allocation_homes@.len() == d.plans@.len() && self.offsets@.len() == d.plans@.len()
        &&& forall|p: int|
            0 <= p < d.plans@.len() ==> #[trigger] plan_fits(
                d,
                self.list@,
                self.allocation_homes@[p],
                self.offsets@[p],
                p,
            )
        &&& self.bases@.len() == d.plans@.len()
        &&& forall|p: int|
            0 <= p < d.plans@.len() ==> bases_kept(
                d.plans@[p].frame,
                self.made@,
                self.allocation_homes@[p],
                self.offsets@[p],
                #[trigger] self.bases@[p],
            )
        &&& self.sources@.len() == d.plans@.len()
        &&& forall|p: int|
            0 <= p < d.plans@.len() ==> sources_kept(
                self.made@,
                self.allocation_homes@[p],
                #[trigger] self.sources@[p],
            )
        &&& self.spare@.len() == d.plans@.len()
        &&& forall|p: int|
            0 <= p < d.plans@.len() ==> (#[trigger] self.spare@[p] matches Some(x) ==> self.lent(
                d,
                p,
                x,
                ISet::empty(),
            ))
    }

    /// What `fits` gives for a record of plan `p`.
    pub proof fn lemma_fits(&self, d: DeploymentData, p: int)
        requires
            self.fits(d),
            0 <= p < d.plans@.len(),
        ensures
            ranges_apart(self.homes()),
            allocation_ranges_ok(d.plans@[p].frame, self.homes(), self.of_plan(p)),
            kept_allocation_ranges_ok(d, self.allocation_ranges_of_plans())
                && self.allocation_ranges_of_plans()@[p] == self.of_plan(p),
            one_memory_apart(self.at_open()) && allocation_ranges_below(
                self.at_open(),
                self.first_name(),
            ),
            allocation_ranges_since_open(d, self.at_open(), self.homes(), self.first_name())
                && allocation_ranges_below(self.homes(), self.next_name()),
            names_log_ok(self.homes(), self.log(), self.first_name(), self.next_name()),
    {
        lemma_below_more(self.made@, self.start@ - 1, self.start@);
        assert(plan_fits(d, self.list@, self.allocation_homes@[p], self.offsets@[p], p));
        reveal(plan_fits);
    }

    /// Every kept value has one home, also for a deployment without plans.
    pub proof fn lemma_kept(&self, d: DeploymentData)
        requires
            self.fits(d),
        ensures
            kept_allocation_ranges_ok(d, self.allocation_ranges_of_plans()),
    {
    }

    /// No upload of a step writes where a copy between a page and the host's memory writes.
    pub proof fn lemma_copied(&self, d: DeploymentData)
        requires
            self.fits(d),
        ensures
            copied_allocation_ranges_ok(d, self.allocation_ranges_of_plans()) && one_memory_apart(
                self.at_open(),
            ),
    {
    }

    /// The log of names is right, and every home made at startup ends below the first name. This is
    /// about no particular plan.
    pub proof fn lemma_log(&self, d: DeploymentData)
        requires
            self.fits(d),
        ensures
            names_log_ok(self.homes(), self.log(), self.first_name(), self.next_name()),
            allocation_ranges_below(self.at_open(), self.first_name() - 1),
    {
    }

    /// What `follows` says about the names, for a reader outside this module.
    pub proof fn lemma_follows(&self, names: HostAddresses)
        requires
            self.follows(names),
        ensures
            self.first_name() == names.start() && self.next_name() <= names.next(),
    {
    }

    /// **Checks the homes of a session at startup.** `list` holds every home of the session, on
    /// GPUs and on hosts, including the slots and the outboxes. Row `p` of `of` has the
    /// homes of plan `p`'s allocations. No two homes share an address, whatever their devices, and
    /// the names of inboxes are above all of them.
    ///
    /// `grain` is that of the backend's slots, for the speed of that comparison alone.
    ///
    /// The homes of all devices are compared with each other, also those of two machines. A session
    /// over two machines would need this check for each machine separately.
    pub fn open(
        d: &DeploymentData,
        list: Vec<AllocationRange>,
        of: Ragged<usize>,
        names: &HostAddresses,
        grain: u64,
    ) -> (r: Result<Self, AllocationRangesRefusal>)
        requires
            names.start() == names.next(),
        ensures
            r matches Ok(h) ==> h.follows(*names),
            r matches Ok(h) ==> {
                &&& h.fits(*d) && h.homes() == list@ && h.at_open() == list@
                    && h.allocation_ranges_of_plans() == of
                &&& forall|p: int| 0 <= p < d.plans@.len() ==> h.of_plan(p) == #[trigger] of@[p]
                &&& h.first_name() == h.next_name() && h.log() == Seq::<AllocationRange>::empty()
            },
    {
        if let Err(why) = check_host_memory(list.as_slice(), grain) {
            return Err(AllocationRangesRefusal::Homes(why));
        }
        if of.rows() != d.plans.len() {
            return Err(AllocationRangesRefusal::PlanCount);
        }
        if let Err(why) = check_kept_allocation_ranges(d, &of, list.len()) {
            return Err(AllocationRangesRefusal::Homes(why));
        }
        if let Err(why) = check_copied_allocation_ranges(d, &of, list.len()) {
            return Err(AllocationRangesRefusal::Homes(why));
        }
        let mut offsets: Ragged<u64> = Ragged::with_capacity(d.plans.len(), 0);
        let mut bases: Vec<StartupBases> = Vec::with_capacity(d.plans.len());
        let mut sources: Ragged<usize> = Ragged::with_capacity(d.plans.len(), 0);
        let mut spare: Vec<Option<InvocationFrame>> = Vec::with_capacity(d.plans.len());
        let mut p: usize = 0;
        while p < d.plans.len()
            invariant
                p <= d.plans@.len() == of@.len(),
                offsets@.len() == p && bases@.len() == p && spare@.len() == p && sources@.len()
                    == p,
                forall|q: int| 0 <= q < p ==> sources_kept(list@, of@[q], #[trigger] sources@[q]),
                forall|q: int|
                    0 <= q < p ==> (#[trigger] spare@[q] matches Some(x) ==> spare_right(
                        d.plans@[q].frame,
                        StartupLayout {
                            made: list@,
                            allocation_homes: of@[q],
                            buffer_offsets: offsets@[q],
                            startup_bases: bases@[q],
                        },
                        x,
                        ISet::empty(),
                    )),
                forall|q: int|
                    0 <= q < p ==> #[trigger] plan_fits(*d, list@, of@[q], offsets@[q], q),
                forall|q: int|
                    0 <= q < p ==> bases_kept(
                        d.plans@[q].frame,
                        list@,
                        of@[q],
                        offsets@[q],
                        #[trigger] bases@[q],
                    ),
            decreases d.plans@.len() - p,
        {
            let f = &d.plans[p].frame;
            let at = of.row(p);
            if let Err(why) = check_allocation_ranges(f, list.as_slice(), at) {
                return Err(AllocationRangesRefusal::Plan { plan: p, why });
            }
            let o = match offsets_at_open(f, list.as_slice(), at) {
                Ok(o) => o,
                Err(why) => return Err(AllocationRangesRefusal::Plan { plan: p, why }),
            };
            assert(plan_fits(*d, list@, of@[p as int], o@, p as int)) by {
                reveal(plan_fits);
            }
            let kept = match keep_bases(f, list.as_slice(), at, o.as_slice()) {
                Ok(k) => k,
                Err(why) => return Err(AllocationRangesRefusal::Plan { plan: p, why }),
            };
            spare.push(
                Some(
                    spare_of(
                        Ghost(*f),
                        Ghost(
                            StartupLayout {
                                made: list@,
                                allocation_homes: at@,
                                buffer_offsets: o@,
                                startup_bases: kept,
                            },
                        ),
                        &kept,
                        f.params.len(),
                    ),
                ),
            );
            proof {
                reveal(allocation_ranges_ok);
                assert forall|a: int| 0 <= a < at@.len() implies (#[trigger] at@[a])
                    < list@.len() by {
                    assert(super::allocation_fits_range(*f, list@, at@, a));
                }
            }
            let named = sources_of(list.as_slice(), at);
            sources.push_row(named.as_slice());
            offsets.push_row(o.as_slice());
            bases.push(kept);
            p += 1;
        }
        let free = names.first_free();
        if free == 0 || !all_below(list.as_slice(), free - 1) {
            return Err(AllocationRangesRefusal::NoNames);
        }
        let (made, log) = (Ghost(list@), Ghost(Seq::empty()));
        proof {
            lemma_below_more(list@, names.start() - 1, names.next());
            lemma_log_empty(list@, names.start());
        }
        assert(allocation_ranges_since_open(*d, made@, list@, names.start())) by {
            reveal(allocation_ranges_since_open);
        }
        Ok(
            SessionAllocations {
                list,
                allocation_homes: of,
                offsets,
                bases,
                sources,
                spare,
                copied: 0,
                sid: Ghost(names.sid()),
                start: Ghost(names.start()),
                next: Ghost(names.next()),
                made,
                log,
            },
        )
    }

    /// **Gives the inbox or the weight at home `i` a name of its own**, with the bytes that the
    /// next record has there: the same device and size, at addresses that no home and no earlier
    /// name has. `None`, with the homes and names unchanged: there is no such home on a host,
    /// the bytes are not of its kind, or `HostAddresses` refused (`name`, `weight`).
    pub fn name_allocation_range<'a>(
        &mut self,
        names: &mut HostAddresses,
        d: &DeploymentData,
        i: usize,
        bytes: AllocationSourceBytes<'a>,
    ) -> (r: Option<LiveHostSlice<'a>>)
        requires
            old(self).fits(*d),
            old(self).follows(*old(names)),
        ensures
            final(self).follows(*final(names)) && final(names).sid() == old(names).sid()
                && final(names).loaded() == old(names).loaded(),
            r matches Some(s) ==> final(names).names() == old(names).names().push((s.range(), s@)),
            r is None ==> final(names).names() == old(names).names(),
            r matches Some(s) ==> s@ == bytes@ && s.sid() == old(names).sid() && s.range().len()
                == bytes@.len() && s.range().base() == final(self).homes()[i as int].first
                && s.range().device() == DeviceId(final(self).homes()[i as int].device as nat),
            final(self).fits(*d),
            final(self).first_name() == old(self).first_name() && old(self).next_name()
                <= final(self).next_name(),
            final(self).at_open() == old(self).at_open(),
            final(self).allocation_ranges_of_plans() == old(self).allocation_ranges_of_plans(),
            forall|p: int|
                0 <= p < d.plans@.len() ==> #[trigger] final(self).of_plan(p) == old(self).of_plan(
                    p,
                ),
            r is Some ==> i < old(self).homes().len() && renamed(
                old(self).homes(),
                final(self).homes(),
                i as int,
            ) && old(self).first_name() <= old(self).next_name()
                <= final(self).homes()[i as int].first && final(self).homes()[i as int].first
                + final(self).homes()[i as int].size <= final(self).next_name(),
            r is Some ==> final(self).log() == old(self).log().push(final(self).homes()[i as int]),
            final(self).named_apart() == old(self).named_apart(),
            r is None ==> final(self).homes() == old(self).homes() && final(self).log() == old(
                self,
            ).log(),
    {
        if i >= self.list.len() {
            return None;
        }
        let device = self.list[i].device;
        if device >= d.devices.len() as u64
            || !matches!(d.devices[device as usize].kind, DeviceKindData::Host) {
            return None;
        }
        let ghost (s, n) = (self.list@, self.next@);
        let room = self.list[i].size;
        let named = match (self.list[i].kind, bytes) {
            (AllocationRangeKind::Inbox, AllocationSourceBytes::Inbox(b)) => names.name(
                device,
                b,
                room,
            ),
            (AllocationRangeKind::Weight, AllocationSourceBytes::Weight(t)) => names.weight(
                device,
                &t,
                room,
            ),
            _ => None,
        };
        let ok = named.is_some();
        if let Some(x) = &named {
            let first = x.at().base_addr();
            let top = names.first_free();
            rename(&mut self.list, i, first, Ghost((n, top as int)));
            self.next = Ghost(names.next());
            self.log = Ghost(self.log@.push(self.list@[i as int]));
        }
        proof {
            let t = self.list@;
            if !ok {
                lemma_below_more(self.log@, n - name_gap(), self.next@ - name_gap());
            }
            if ok {
                lemma_named_since(*d, self.made@, s, t, i as int, self.start@);
                assert(t[i as int].first + t[i as int].size <= self.next@ - name_gap());
                lemma_log_named(s, t, old(self).log@, i as int, self.start@, n, self.next@);
                assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] plan_fits(
                    *d,
                    t,
                    self.allocation_homes@[p],
                    self.offsets@[p],
                    p,
                ) by {
                    assert(plan_fits(*d, s, self.allocation_homes@[p], self.offsets@[p], p));
                    reveal(plan_fits);
                    let f = d.plans@[p].frame;
                    lemma_renamed_fits(f, s, t, self.allocation_homes@[p], i as int);
                    lemma_moved_home(f, s, t, self.allocation_homes@[p], self.offsets@[p]);
                }
            }
        }
        named
    }

    /// **The arguments of a record of plan `p`** with the parameters `ints`: each in its range, and
    /// every buffer in its home. Refused by name: a wrong parameter.
    pub fn frame(&self, d: &DeploymentData, p: usize, ints: &[i64]) -> (r: Result<
        InvocationFrame,
        FrameFault,
    >)
        requires
            self.fits(*d),
            p < d.plans@.len(),
        ensures
            r matches Ok(x) ==> placed(
                d.plans@[p as int].frame,
                self.homes(),
                self.of_plan(p as int),
                frame_args(x),
            ) && frame_args(x).ints == ints_den(ints@) && bases_in_order(
                d.plans@[p as int].frame,
                x,
            ),
    {
        proof {
            assert(plan_fits(
                *d,
                self.list@,
                self.allocation_homes@[p as int],
                self.offsets@[p as int],
                p as int,
            ));
            reveal(plan_fits);
            assert(allocation_ranges_unchanged(self.made@, self.list@)) by {
                reveal(allocation_ranges_since_open);
                reveal(allocation_ranges_unchanged);
            }
            assert(bases_kept(
                d.plans@[p as int].frame,
                self.made@,
                self.allocation_homes@[p as int],
                self.offsets@[p as int],
                self.bases@[p as int],
            ));
        }
        let (f, hs, at) = (&d.plans[p].frame, self.list.as_slice(), self.allocation_homes.row(p));
        frame_at(f, hs, at, self.offsets.row(p), &self.bases[p], ints, Ghost(self.made@))
    }

    /// `frame`, written into the frame of the plan's last record. No list is copied as long as each
    /// record gives its frame back (`return_spare_frame`).
    fn frame_next(&mut self, d: &DeploymentData, p: usize, ints: &[i64]) -> (r: Result<
        InvocationFrame,
        FrameFault,
    >)
        requires
            old(self).fits(*d),
            p < d.plans@.len(),
        ensures
            final(self).fits(*d) && final(self).but_spare(old(self)),
            r matches Ok(x) ==> placed(
                d.plans@[p as int].frame,
                old(self).homes(),
                old(self).of_plan(p as int),
                frame_args(x),
            ) && frame_args(x).ints == ints_den(ints@) && bases_in_order(
                d.plans@[p as int].frame,
                x,
            ) && final(self).lent(*d, p as int, x, ISet::empty()),
    {
        proof {
            assert(plan_fits(
                *d,
                self.list@,
                self.allocation_homes@[p as int],
                self.offsets@[p as int],
                p as int,
            ));
            reveal(plan_fits);
            assert(allocation_ranges_unchanged(self.made@, self.list@)) by {
                reveal(allocation_ranges_since_open);
                reveal(allocation_ranges_unchanged);
            }
            assert(bases_kept(
                d.plans@[p as int].frame,
                self.made@,
                self.allocation_homes@[p as int],
                self.offsets@[p as int],
                self.bases@[p as int],
            ));
        }
        let ghost x = self.stays(p as int);
        let mut spare: Option<InvocationFrame> = None;
        self.spare.set_and_swap(p, &mut spare);
        let spare = match spare {
            Some(s) => s,
            None => {
                self.copied = self.copied.saturating_add(1);
                spare_of(
                    Ghost(d.plans@[p as int].frame),
                    Ghost(x),
                    &self.bases[p],
                    d.plans[p].frame.params.len(),
                )
            },
        };
        match frame_again(
            &d.plans[p].frame,
            self.list.as_slice(),
            (self.allocation_homes.row(p), self.offsets.row(p)),
            &self.bases[p],
            ints,
            spare,
            Ghost(x),
        ) {
            Ok(y) => Ok(y),
            Err((why, back)) => {
                self.spare.set(p, Some(back));
                Err(why)
            },
        }
    }

    /// Gives buffer `b` of a record's frame its base from verified startup back, after a slot stood
    /// in for its home.
    pub fn base_back(
        &self,
        d: Ghost<DeploymentData>,
        p: usize,
        frame: &mut InvocationFrame,
        b: usize,
        out: Ghost<ISet<int>>,
    )
        requires
            self.fits(d@) && p < d@.plans@.len() && b < d@.plans@[p as int].frame.buffers@.len(),
            self.lent(d@, p as int, *old(frame), out@),
        ensures
            self.lent(d@, p as int, *final(frame), out@.remove(b as int)),
    {
        proof {
            assert(plan_fits(
                d@,
                self.list@,
                self.allocation_homes@[p as int],
                self.offsets@[p as int],
                p as int,
            ));
            reveal(plan_fits);
            reveal(offsets_fixed);
            assert(bases_kept(
                d@.plans@[p as int].frame,
                self.made@,
                self.allocation_homes@[p as int],
                self.offsets@[p as int],
                self.bases@[p as int],
            ));
        }
        put_back(
            Ghost(d@.plans@[p as int].frame),
            Ghost(self.stays(p as int)),
            &self.bases[p],
            frame,
            b,
            out,
        );
    }

    /// How many records had to copy the list of their bases since verified startup. It stays 0
    /// while each frame is given back.
    pub fn frame_copies(&self) -> u64 {
        self.copied
    }

    /// Gives a record's frame back, for the plan's next record.
    pub fn return_spare_frame(&mut self, d: Ghost<DeploymentData>, p: usize, frame: InvocationFrame)
        requires
            old(self).fits(d@) && p < d@.plans@.len(),
            old(self).lent(d@, p as int, frame, ISet::empty()),
        ensures
            final(self).fits(d@) && final(self).but_spare(old(self)),
    {
        self.spare.set(p, Some(frame));
    }

    /// **The next record's arguments, over names of its own**: every inbox and weight in which plan
    /// `p` has an allocation gets a new name, then the record is placed (`frame_next`). So each
    /// home of the plan at or above `first_name` has a name given in this call, whichever plan's
    /// record used that home before. `given` has the bytes of host buffers, each the only one of
    /// its allocation; an inbox that it does not list gets no bytes. The result lists the same
    /// buffers in the same order, each with its bytes as a slice at the buffer's home. In the
    /// engine, `HostAddresses::name` and `HostAddresses::weight` are called only on behalf of this
    /// function. Refused by name: a home without a new name, a buffer that `given` lists twice or
    /// that is in no source's home, or a wrong parameter. A refused call may have given names,
    /// which no later record gets. Whether a weight may still get a name does not change.
    ///
    /// The caller of `open` marks as an inbox (`AllocationRangeKind::Inbox`) every host buffer that
    /// a host unit of any plan reads, that no event of the plan writes and that no fact of the plan
    /// states as a weight. What the facts of a serving plan state on a host, such as a request's
    /// words, is an inbox. The home of a weight is marked a weight, whether the weight is copied
    /// whole or cut (`check_sources_placed`).
    pub fn record_frame<'a>(
        &mut self,
        names: &mut HostAddresses,
        d: &DeploymentData,
        p: usize,
        ints: &[i64],
        given: &[(u64, AllocationSourceBytes<'a>)],
    ) -> (r: Result<(InvocationFrame, Vec<(u64, LiveHostSlice<'a>)>), FrameFault>)
        requires
            old(self).fits(*d),
            old(self).follows(*old(names)),
            p < d.plans@.len(),
        ensures
            names_grew((*old(self), *old(names)), (*final(self), *final(names)))
                && final(names).loaded() == old(names).loaded(),
            final(self).fits(*d),
            r matches Ok(y) ==> given_named(
                d.plans@[p as int].frame,
                final(self).homes(),
                final(self).of_plan(p as int),
                (old(names).sid(), final(names).names()),
                given@,
                y.1@,
            ) && framed(*d, p as int, ints@, *old(self), *final(self), y.0) && named_once(y.1@)
                && final(self).lent(*d, p as int, y.0, ISet::empty()),
    {
        let f = &d.plans[p].frame;
        let ghost at = self.allocation_homes@[p as int];
        let mut hg: Vec<(usize, AllocationSourceBytes<'a>)> = Vec::with_capacity(given.len());
        proof {
            lemma_names_grew_refl((*self, *names));
            lemma_none_out(*f, (self.list@, at, (old(names).sid(), names.names())), given@);
        }
        let mut n: usize = 0;
        while n < given.len()
            invariant
                p < d.plans@.len() && *f == d.plans@[p as int].frame,
                p < self.allocation_homes@.len() && at == self.allocation_homes@[p as int],
                *self == *old(self) && *names == *old(names),
                names_grew((*old(self), *old(names)), (*self, *names)),
                n <= given@.len() && hg@.len() == n,
                homes_of(*f, at, given@, hg@),
                forall|m: int, m2: int|
                    0 <= m < m2 < n ==> (#[trigger] hg@[m]).0 != (#[trigger] hg@[m2]).0,
                self.fits(*d),
            decreases given@.len() - n,
        {
            let b = given[n].0;
            if b >= f.buffers.len() as u64 {
                return Err(FrameFault::NoBuffer(b));
            }
            let a = f.buffers[b as usize].alloc;
            let homes = self.allocation_homes.row(p);
            if a >= homes.len() as u64 {
                return Err(FrameFault::Buffer(b as usize));
            }
            let i = homes[a as usize];
            if given_for(hg.as_slice(), i).is_some() {
                return Err(FrameFault::Buffer(b as usize));
            }
            let ghost before = hg@;
            hg.push((i, given[n].1));
            proof {
                lemma_one_home(*f, at, given@, before, hg@[n as int]);
                lemma_new_home(before, i, given@[n as int].1);
            }
            n += 1;
        }
        let (frame, named) = self.frame_with_new_names(names, d, p, ints, hg.as_slice())?;
        let mut out: Vec<(u64, LiveHostSlice<'a>)> = Vec::with_capacity(given.len());
        let ghost of = (old(names).sid(), names.names());
        proof {
            reveal(names_grew);
            lemma_none_out(*f, (self.list@, at, of), given@);
        }
        let mut n: usize = 0;
        while n < given.len()
            invariant
                n <= given@.len() && out@.len() == n && hg@.len() == given@.len(),
                homes_of(*f, at, given@, hg@),
                forall|m: int, m2: int|
                    0 <= m < m2 < hg@.len() ==> (#[trigger] hg@[m]).0 != (#[trigger] hg@[m2]).0,
                named_ranges_hold_bytes(self.list@, named@, of.0, of.1) && bytes_given(hg@, named@),
                names_grew((*old(self), *old(names)), (*self, *names)) && self.fits(*d)
                    && names.loaded() == old(names).loaded(),
                self.allocation_homes@[p as int] == at,
                given_named(*f, self.list@, at, of, given@.take(n as int), out@),
            decreases given@.len() - n,
        {
            let Some((s, m)) = slice_at(named.as_slice(), hg[n].0) else {
                return Err(FrameFault::NoName(hg[n].0));
            };
            proof {
                lemma_one_out(*f, (self.list@, at, of), (given@, hg@), named@, out@, m@);
            }
            out.push((given[n].0, s));
            n += 1;
        }
        proof {
            assert(given@.take(n as int) =~= given@);
            lemma_named_once(*f, (self.list@, at, of), given@, hg@, out@);
        }
        Ok((frame, out))
    }

    /// **The load record's arguments**: `record_frame`, after which no weight gets a name any more.
    pub fn load_frame<'a>(
        &mut self,
        names: &mut HostAddresses,
        d: &DeploymentData,
        p: usize,
        ints: &[i64],
        given: &[(u64, AllocationSourceBytes<'a>)],
    ) -> (r: Result<(InvocationFrame, Vec<(u64, LiveHostSlice<'a>)>), FrameFault>)
        requires
            old(self).fits(*d),
            old(self).follows(*old(names)),
            p < d.plans@.len(),
        ensures
            names_grew((*old(self), *old(names)), (*final(self), *final(names)))
                && final(names).loaded(),
            final(self).fits(*d),
            r matches Ok(y) ==> given_named(
                d.plans@[p as int].frame,
                final(self).homes(),
                final(self).of_plan(p as int),
                (old(names).sid(), final(names).names()),
                given@,
                y.1@,
            ) && framed(*d, p as int, ints@, *old(self), *final(self), y.0) && named_once(y.1@)
                && final(self).lent(*d, p as int, y.0, ISet::empty()),
    {
        let r = self.record_frame(names, d, p, ints, given);
        names.close_weights();
        proof {
            reveal(names_grew);
        }
        r
    }

    /// Gives every inbox and weight in which plan `p` has an allocation a new name, with the bytes
    /// that `given` has for the home. An inbox for which it has none gets no bytes. Then
    /// `frame_next` places the record. See `record_frame`.
    fn frame_with_new_names<'a>(
        &mut self,
        names: &mut HostAddresses,
        d: &DeploymentData,
        p: usize,
        ints: &[i64],
        given: &[(usize, AllocationSourceBytes<'a>)],
    ) -> (r: Result<(InvocationFrame, Vec<(usize, LiveHostSlice<'a>)>), FrameFault>)
        requires
            old(self).fits(*d),
            old(self).follows(*old(names)),
            p < d.plans@.len(),
        ensures
            names_grew((*old(self), *old(names)), (*final(self), *final(names)))
                && final(names).loaded() == old(names).loaded(),
            final(self).fits(*d),
            r matches Ok(y) ==> named_ranges_hold_bytes(
                final(self).homes(),
                y.1@,
                old(names).sid(),
                final(names).names(),
            ) && bytes_given(given@, y.1@) && framed(
                *d,
                p as int,
                ints@,
                *old(self),
                *final(self),
                y.0,
            ) && final(self).lent(*d, p as int, y.0, ISet::empty()),
    {
        let ghost n = self.allocation_homes@[p as int].len() as int;
        let ghost (at, lo, start) = (
            self.allocation_homes@[p as int],
            self.log@.len() as int,
            self.start@,
        );
        proof {
            reveal(named_between);
            reveal(sources_named);
        }
        let mut named: Vec<(usize, LiveHostSlice<'a>)> = Vec::new();
        proof {
            lemma_none_named(self.list@, named@, at, (old(names).sid(), names.names()), given@);
        }
        let ghost (srcs, made) = (self.sources@[p as int], self.made@);
        let mut m: usize = 0;
        // The first `done` allocations were handled.
        let ghost mut done: int = 0;
        proof {
            assert(sources_kept(made, at, srcs));
            reveal(sources_kept);
        }
        while m < self.sources.row(p).len()
            invariant
                p < d.plans@.len() && 0 <= done <= n == at.len(),
                self.sources@[p as int] == srcs && p < self.sources@.len() && self.made@ == made
                    && sources_kept(made, at, srcs),
                m <= srcs.len(),
                forall|k: int| 0 <= k < m ==> (#[trigger] srcs[k]) < done,
                forall|k: int| m <= k < srcs.len() ==> done <= (#[trigger] srcs[k]),
                self.fits(*d),
                self.follows(*names) && names.sid() == old(names).sid(),
                named_ranges_hold_bytes(self.list@, named@, old(names).sid(), names.names())
                    && bytes_given(given@, named@),
                old(names).names().is_prefix_of(names.names()) && old(names).loaded()
                    == names.loaded(),
                named_of(named@, at, done),
                self.allocation_homes == old(self).allocation_homes
                    && self.allocation_homes@[p as int] == at,
                self.made@ == old(self).made@ && self.start@ == old(self).start@ == start,
                old(self).next@ <= self.next@,
                lo == old(self).log@.len() && old(self).log@.is_prefix_of(self.log@),
                named_between(
                    self.log@,
                    lo,
                    self.log@.len() as int,
                    self.list@,
                    at.take(done),
                    start,
                ),
                sources_named(self.list@, at.take(done), start),
            decreases srcs.len() - m,
        {
            let a = self.sources.row(p)[m];
            proof {
                reveal(sources_kept);
                lemma_none_between(made, at, srcs, m as int, done, a as int);
                self.lemma_fits(*d, p as int);
                lemma_homes_there(d.plans@[p as int].frame, self.list@, at);
                lemma_skipped(
                    *d,
                    (made, self.list@),
                    (self.log@, lo, start),
                    named@,
                    at,
                    done,
                    a as int,
                );
            }
            let i = self.allocation_homes.row(p)[a];
            let ghost (s, names0) = (self.list@, self.log@);
            proof {
                self.lemma_fits(*d, p as int);
                reveal(allocation_ranges_ok);
                assert(super::allocation_fits_range(d.plans@[p as int].frame, s, at, a as int));
            }
            if kind_is_source(self.list[i].kind) {
                let m = given_for(given, i);
                let none: &[u8] = &[];
                let bytes = match m {
                    Some(m) => given[m].1,
                    None => AllocationSourceBytes::Inbox(none),
                };
                let ghost log0 = names.names();
                let Some(x) = self.name_allocation_range(names, d, i, bytes) else {
                    proof {
                        reveal(names_grew);
                    }
                    return Err(FrameFault::NoName(i));
                };
                let ghost named0 = named@;
                named.push((i, x));
                proof {
                    assert forall|b: int| 0 <= b < at.take(a as int).len() implies (
                    #[trigger] at.take(a as int)[b]) < s.len() && at.take(a as int)[b] != i by {
                        assert(super::allocation_fits_range(d.plans@[p as int].frame, s, at, b));
                        assert(at[b] != at[a as int]);
                    }
                    assert forall|b: int| 0 <= b < a implies #[trigger] at[b] != at[a as int] by {
                        assert(at.take(a as int)[b] == at[b]);
                    }
                    lemma_one_named(
                        (s, self.list@),
                        named0,
                        x,
                        at,
                        a as int,
                        (old(names).sid(), log0),
                    );
                    lemma_bytes_more(given@, named0, i, x, m);
                    lemma_named_kept(names0, lo, s, self.list@, i as int, at.take(a as int), start);
                }
            } else {
                proof {
                    lemma_no_name(*d, self.made@, s, i as int, start);
                    lemma_named_more(named@, at, a as int);
                }
            }
            proof {
                lemma_named_one(self.log@, lo, self.list@, at, a as int, start);
                assert forall|b: int| 0 <= b < a implies self.list@[(#[trigger] at[b]) as int]
                    == s[at[b] as int] by {
                    assert(super::allocation_fits_range(d.plans@[p as int].frame, s, at, b) && at[b]
                        != at[a as int]);
                }
                lemma_sources_more(s, self.list@, at, a as int, start);
                reveal(sources_kept);
            }
            proof {
                done = a + 1;
            }
            m += 1;
        }
        proof {
            lemma_none_between(made, at, srcs, m as int, done, n);
            self.lemma_fits(*d, p as int);
            lemma_homes_there(d.plans@[p as int].frame, self.list@, at);
            lemma_skipped(*d, (made, self.list@), (self.log@, lo, start), named@, at, done, n);
            assert(at.take(n) =~= at);
            reveal(names_grew);
            reveal(framed);
        }
        Ok((self.frame_next(d, p, ints)?, named))
    }
}

} // verus!
